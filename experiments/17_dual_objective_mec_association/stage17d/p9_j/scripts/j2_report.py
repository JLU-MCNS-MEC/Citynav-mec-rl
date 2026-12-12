#!/usr/bin/env python3
"""P9-J2/J3 report: prediction-driven association vs Max-Quality / Oracle."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

P9J = Path(__file__).resolve().parents[1]
P9I = P9J.parent / "p9_i"
REF = Path("/data/citynav_mec/runs/p9_i/max_quality/replay")
ORACLE = Path("/data/citynav_mec/runs/p9_i/max_quality/closed")
PLOTS = P9J / "plots"


def load_journals(root):
    out = {}
    for s in (0, 1, 2):
        p = root / f"shard{s}/journal.jsonl" if (root / f"shard{s}").exists() else root / "journal.jsonl"
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
                out[r["episode_id"]] = r
            except json.JSONDecodeError:
                pass
    return out


def mcnemar(a, b):
    b01 = sum(1 for k in a if a[k]["success"] and not b.get(k, {}).get("success", False))
    b10 = sum(1 for k in a if (not a[k]["success"]) and b.get(k, {}).get("success", False))
    nd = b01 + b10
    if nd == 0:
        return b01, b10, 1.0
    k = min(b01, b10)
    tail = sum(math.comb(nd, i) for i in range(k + 1)) / 2 ** nd
    return b01, b10, min(1.0, 2 * tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    run = Path(args.run_dir)
    rows = load_journals(run)
    ref = load_journals(REF)
    orc = load_journals(ORACLE)
    ids = sorted(rows.keys() & ref.keys() & orc.keys())
    print("episodes", len(rows), "paired", len(ids))
    d_pred = np.array([rows[i]["d_sum_ms"] for i in ids])
    d_net = np.array([rows[i]["d_sum_ms"] + rows[i]["predictor_ms_total"] for i in ids])
    d_ref = np.array([ref[i]["d_sum_ms"] for i in ids])
    d_orc = np.array([orc[i]["d_sum_ms"] for i in ids])
    s_pred = np.array([bool(rows[i]["success"]) for i in ids])
    s_ref = np.array([bool(ref[i]["success"]) for i in ids])
    s_orc = np.array([bool(orc[i]["success"]) for i in ids])
    traj_eq = np.array([rows[i].get("traj_hash") == ref[i].get("traj_hash")
                        for i in ids])
    steps_eq = np.array([rows[i]["steps"] == ref[i]["steps"] for i in ids])
    b01, b10, p = mcnemar(ref, rows)
    oracle_gap = d_ref - d_orc
    cap_gross = float((d_ref - d_pred).sum() / max(oracle_gap.sum(), 1e-9))
    cap_net = float((d_ref - d_net).sum() / max(oracle_gap.sum(), 1e-9))
    out = {
        "n": len(ids),
        "sr": float(s_pred.mean()), "sr_ref": float(s_ref.mean()),
        "sr_oracle": float(s_orc.mean()),
        "spl": float(np.mean([rows[i]["spl"] for i in ids])),
        "spl_ref": float(np.mean([ref[i]["spl"] for i in ids])),
        "d_pred_ms": float(d_pred.mean()), "d_net_ms": float(d_net.mean()),
        "d_ref_ms": float(d_ref.mean()), "d_oracle_ms": float(d_orc.mean()),
        "predictor_ms_mean": float(np.mean(
            [rows[i]["predictor_ms_total"] for i in ids])),
        "regret_mean": float(np.nanmean([rows[i].get("regret_mean") or np.nan
                                         for i in ids])),
        "regret_ref": float(np.nanmean([ref[i].get("latency_regret_mean") or np.nan
                                        for i in ids])),
        "traj_eq_rate": float(traj_eq.mean()),
        "steps_eq_rate": float(steps_eq.mean()),
        "swap_rate": float(np.mean([rows[i]["swap_rate"] for i in ids])),
        "error_swap_rate": float(
            sum(rows[i]["n_error_swap"] for i in ids)
            / max(sum(rows[i]["n_diagnosed_swaps"] for i in ids), 1)),
        "gated_rate": float(np.mean([rows[i]["n_gated"] / max(rows[i]["steps"], 1)
                                     for i in ids])),
        "mcnemar_ref_success_pred_fail": b01,
        "mcnemar_ref_fail_pred_success": b10,
        "mcnemar_p": p,
        "capture_gross": cap_gross, "capture_net": cap_net,
        "delta_e2e_ms": float((d_pred - d_ref).mean()),
        "delta_net_ms": float((d_net - d_ref).mean()),
        "paired_ids": ids,
    }
    (run / "paired_summary.json").write_text(json.dumps(out, indent=1) + "\n")

    L = [f"# P9-J2 闭环结果：{run.name}", "",
         "| 指标 | Max-Quality | Max-Quality-Oracle | 预测关联 |",
         "|---|---:|---:|---:|",
         f"| SR | {100*out['sr_ref']:.2f}% | {100*out['sr_oracle']:.2f}% | "
         f"**{100*out['sr']:.2f}%** |",
         f"| SPL | {100*out['spl_ref']:.2f}% | - | {100*out['spl']:.2f}% |",
         f"| 原始累积 E2E | {out['d_ref_ms']:.0f} ms | {out['d_oracle_ms']:.0f} ms | "
         f"**{out['d_pred_ms']:.0f} ms** |",
         f"| 预测器开销 | - | - | {out['predictor_ms_mean']:.3f} ms |",
         f"| 净累积 E2E | {out['d_ref_ms']:.0f} ms | {out['d_oracle_ms']:.0f} ms | "
         f"**{out['d_net_ms']:.0f} ms** |",
         f"| Regret | {out['regret_ref']:.2f} ms | 1.10 ms | {out['regret_mean']:.2f} ms |",
         "", f"- 轨迹一致率：{100*out['traj_eq_rate']:.2f}%；步数一致率："
         f"{100*out['steps_eq_rate']:.2f}%",
         f"- 专家替换率：{100*out['swap_rate']:.2f}%；错误替换率："
         f"{100*out['error_swap_rate']:.2f}%；回退比例：{100*out['gated_rate']:.2f}%",
         f"- McNemar：参考成功→预测失败 {b01}，参考失败→预测成功 {b10}，p={p:.3g}",
         f"- Oracle 收益捕获：gross {100*cap_gross:.1f}%，net {100*cap_net:.1f}%", ""]
    (run / ("report.md" if not args.out else args.out)).write_text("\n".join(L) + "\n")

    # plots
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=150)
    names = ["Max-Quality", "Oracle", "Prediction"]
    axes[0].bar(names, [100 * out["sr_ref"], 100 * out["sr_oracle"], 100 * out["sr"]],
                color=["#4C72B0", "#8c8c8c", "#C44E52"])
    axes[0].set_title("SR (%)"); axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(names, [out["d_ref_ms"], out["d_oracle_ms"], out["d_net_ms"]],
                color=["#4C72B0", "#8c8c8c", "#C44E52"])
    axes[1].set_title("Net cumulative E2E (ms)"); axes[1].grid(axis="y", alpha=0.3)
    axes[2].bar(["gross", "net"], [100 * cap_gross, 100 * cap_net],
                color=["#55A868", "#8172B2"])
    axes[2].set_title("Oracle saving capture (%)"); axes[2].grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(PLOTS / f"j2_{run.name}_bars.png")
    plt.close(fig)
    print(json.dumps({k: out[k] for k in
                      ("sr", "d_pred_ms", "d_net_ms", "capture_net",
                       "error_swap_rate")}, indent=1))


if __name__ == "__main__":
    main()
