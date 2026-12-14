#!/usr/bin/env python3
"""Automatic K6-D/E/F weight selection for the follow-up SAC training."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P9K = HERE.parents[2]
sys.path.insert(0, str(P9K / "k6_reward_weight_ablation"
                        "/k6b_val_seen_evaluation/scripts"))
from k6b_analysis import compute_metrics, load_merged  # noqa: E402

EXT = Path("/data/citynav_mec/runs/p9_k/k6_ext")
K6 = Path("/data/citynav_mec/runs/p9_k/k6")
LOGD = Path("/data/citynav_mec/logs/p9_k6ext")
REP_DEF = P9K / "k6_reward_weight_ablation/k6_def_extension/reports"
REP_SEL = HERE.parent / "reports"
WEIGHTS = {"D": (0.30, 0.70), "E": (0.40, 0.60), "F": (0.50, 0.50)}
TRAIN_RUN = {"D": "D_dqn", "E": "E_dqn", "F": "F_dqn"}
DEV_PREFIX = {"D": "D_dqn", "E": "E_dqn", "F": "F_dqn"}
REF_CAP = 0.01
SR_MIN_GAIN = 0.01
E2E_CAP = 1.25


def load_hist(p):
    p = Path(p)
    return ([json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            if p.exists() else [])


def metrics(rows, n):
    r = rows[-n:]
    if not r:
        return None
    sr = float(np.mean([x["success"] for x in r]))
    d = float(np.mean([x["d_sum_ms"] for x in r]))
    ref = float(np.mean([0.1 * (1 if x["success"] else 0)
                         + 0.9 * (1 - x["d_sum_ms"] / 80000) for x in r]))
    reg = [x.get("latency_regret_mean") for x in r
           if x.get("latency_regret_mean") is not None]
    succ = [x["d_sum_ms"] for x in r if x["success"]]
    return {"n": len(r), "actual": float(np.mean([x["reward"] for x in r])),
            "ref": ref, "sr": sr, "e2e": d,
            "e2e_succ": float(np.mean(succ)) if succ else float("nan"),
            "regret": float(np.mean(reg)) if reg else float("nan"),
            "sr_weighted_e2e": d / sr if sr > 0 else float("inf")}


def done_train(run):
    return (EXT / run / "DONE").exists()


def main():
    REP_SEL.mkdir(parents=True, exist_ok=True)
    REP_DEF.mkdir(parents=True, exist_ok=True)
    # require D/E/F training complete
    missing_train = [r for r in TRAIN_RUN.values() if not done_train(r)]
    if missing_train:
        print("WAIT_TRAIN", missing_train); return 2
    # require dev300 ep4500/5000 for D/E/F and K6-B dqn
    dev = {}
    need = [("K6-B", "dqn_ep4500"), ("K6-B", "dqn_ep5000")]
    for g in "DEF":
        need += [(g, f"{DEV_PREFIX[g]}_ep4500"), (g, f"{DEV_PREFIX[g]}_ep5000")]
    for g, method in need:
        rows, info = load_merged("dev300", method)
        if not info["complete"]:
            print("WAIT_DEV300", method, info["n"], "/", info["expected"]); return 2
        dev[(g, method)] = compute_metrics(rows)
    kb_hist = load_hist(K6 / "B_dqn/history.jsonl")
    kb500 = metrics(kb_hist, 500)
    kb_dev = dev[("K6-B", "dqn_ep5000")]
    kb_dev_best = max([dev[("K6-B", "dqn_ep4500")], kb_dev],
                      key=lambda m: m["k6b_reward"])

    results = {}
    for g in "DEF":
        hist = load_hist(EXT / TRAIN_RUN[g] / "history.jsonl")
        first = metrics(hist[:500], 500)
        l1000, l500, l100 = (metrics(hist, n) for n in (1000, 500, 100))
        d45 = dev[(g, f"{DEV_PREFIX[g]}_ep4500")]
        d50 = dev[(g, f"{DEV_PREFIX[g]}_ep5000")]
        devpick = max([d45, d50], key=lambda m: m["k6b_reward"])
        devpick_ep = 4500 if devpick is d45 else 5000
        checks = {
            "reward_improved": l500["ref"] >= first["ref"],
            "late_stable": l500["ref"] >= l1000["ref"] - REF_CAP,
            "e2e_improved": l500["e2e"] <= first["e2e"],
            "sr_improved_vs_k6b": l500["sr"] >= kb500["sr"] + SR_MIN_GAIN,
            "sr_no_late_drop": l500["sr"] >= l1000["sr"] - 0.02,
            "delay_not_severe": l500["e2e"] <= E2E_CAP * kb500["e2e"],
            "dev300_sr_improved": devpick["sr"] >= kb_dev_best["sr"],
            "dev300_delay_ok": devpick["e2e_ms"]
            <= E2E_CAP * kb_dev_best["e2e_ms"],
        }
        results[g] = {"first500": first, "last1000": l1000, "last500": l500,
                      "last100": l100, "dev4500": d45, "dev5000": d50,
                      "devpick": devpick, "devpick_ep": devpick_ep,
                      "checks": checks, "qualified": all(checks.values())}
    qualified = [g for g in "DEF" if results[g]["qualified"]]
    selected = None
    reason = ""
    if qualified:
        # balanced ranking: higher Fixed Ref last500, tie lower SR-weighted E2E
        qualified.sort(key=lambda g: (-results[g]["last500"]["ref"],
                                      results[g]["last500"]["sr_weighted_e2e"]))
        selected = qualified[0]
        reason = (f"通过全部联合条件；在合格候选中按 last500 Fixed Ref 最高"
                  f"（{results[selected]['last500']['ref']:.4f}）、"
                  f"SR 加权 E2E 更低排序")
    else:
        reason = "D/E/F 均未同时满足 SR 改善、时延学习与 Dev-300 支持条件，跳过 SAC 训练"

    lines = ["# K6-D/E/F 权重筛选报告", "",
             f"K6-B-DQN 训练基准 last500：SR {kb500['sr']*100:.1f}%，"
             f"E2E {kb500['e2e']:.0f} ms，Fixed Ref {kb500['ref']:.4f}。", "",
             "| 配置 | 权重 | last500 SR | last500 E2E | last500 Ref | "
             "first500 Ref | first500 E2E | Dev300 SR | Dev300 E2E | 合格 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for g in "DEF":
        r = results[g]
        lines.append(
            f"| K6-{g} | {WEIGHTS[g][0]:.2f}/{WEIGHTS[g][1]:.2f} | "
            f"{r['last500']['sr']*100:.1f}% | {r['last500']['e2e']:.0f} | "
            f"{r['last500']['ref']:.4f} | {r['first500']['ref']:.4f} | "
            f"{r['first500']['e2e']:.0f} | {r['devpick']['sr']*100:.1f}% | "
            f"{r['devpick']['e2e_ms']:.0f} | {'是' if r['qualified'] else '否'} |")
    lines += ["", "## 判定条件", "",
              f"- Reward 学习提升：last500 Fixed Ref ≥ first500 Fixed Ref",
              f"- 后期稳定：last500 Fixed Ref ≥ last1000 Fixed Ref − {REF_CAP}",
              "- E2E 下降：last500 平均累积 E2E ≤ first500",
              f"- SR 相比 K6-B 改善：last500 SR ≥ K6-B + {SR_MIN_GAIN*100:.0f}pp",
              "- 后期 SR 未明显退化：last500 SR ≥ last1000 SR − 2pp",
              f"- 时延未严重恶化：last500 E2E ≤ {E2E_CAP:.2f}×K6-B last500 E2E",
              "- Dev-300 冻结表现支持：选中 checkpoint SR ≥ K6-B 基准且 E2E ≤ 1.25×基准", ""]
    for g in "DEF":
        fails = [k for k, v in results[g]["checks"].items() if not v]
        lines.append(f"- K6-{g}: " + ("全部通过" if not fails else "未通过：" + ", ".join(fails)))
    lines += ["", f"**筛选结果**：{('K6-' + selected) if selected else '未选出'}。{reason}。", ""]
    (REP_DEF / "K6_DEF_WEIGHT_SELECTION_REPORT.md").write_text("\n".join(lines) + "\n")
    out = {"selected": selected, "reason": reason,
           "weights": {g: WEIGHTS[g] for g in "DEF"},
           "metrics": {g: {k: results[g][k] for k in ("last500", "first500",
                                                      "last1000", "devpick",
                                                      "devpick_ep", "checks",
                                                      "qualified")}
                       for g in "DEF"},
           "k6b_baseline": {"last500": kb500, "dev300_best": kb_dev_best}}
    (LOGD / "selected_weight.json").write_text(json.dumps(out, indent=1) + "\n")
    (REP_SEL / "K6_DEF_WEIGHT_SELECTION_REPORT.md").write_text(
        "\n".join(lines) + "\n")
    # CSV of training metrics
    rows_csv = []
    for g in "DEF":
        for win, m in (("first500", results[g]["first500"]),
                       ("last1000", results[g]["last1000"]),
                       ("last500", results[g]["last500"]),
                       ("last100", results[g]["last100"])):
            rows_csv.append({"config": f"K6-{g}", "window": win,
                             "a": WEIGHTS[g][0], "b": WEIGHTS[g][1], **m})
    with (REP_DEF / "k6_def_final_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
        w.writeheader(); w.writerows(rows_csv)
    print("SELECTED", selected, reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
