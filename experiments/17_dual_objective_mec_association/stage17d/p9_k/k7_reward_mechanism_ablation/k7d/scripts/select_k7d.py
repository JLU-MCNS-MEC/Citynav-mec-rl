#!/usr/bin/env python3
"""K7-D Dev-300 checkpoint selection (per algorithm or all available)."""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k7d_analysis as A  # noqa: E402
K7D = HERE.parent
REP = K7D / "reports"; REP.mkdir(parents=True, exist_ok=True)
LOGD = Path("/data/citynav_mec/logs/p9_k7d"); LOGD.mkdir(parents=True, exist_ok=True)
FIELDS = ["algorithm", "episode", "checkpoint", "checkpoint_sha256", "method",
          "n", "n_success", "average_reward", "linear_identity_diff",
          "max_online_vs_offline_diff", "sr", "e2e_ms", "e2e_success_ms",
          "e2e_failure_ms", "sr_weighted_e2e_ms", "regret_mean", "steps_mean",
          "steps_success", "steps_failure", "premature_stop", "step_cap",
          "out_of_bounds", "collision", "no_feasible_mec",
          "energy_budget_exhausted", "invalid_mec_action", "sr_hist_mean",
          "sr_hist_last", "expert_small", "expert_medium", "expert_ts",
          "expert_tm", "expert_large", "selected"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", default="", choices=["", "dqn", "sac", "td3", "ddpg", "ppo"])
    args = ap.parse_args()
    manp = REP / "K7D_SELECTED_CHECKPOINT_MANIFEST.json"
    man = json.loads(manp.read_text()) if manp.exists() else {
        "protocol": "k7d_dynamic_sr_v1", "experiment": "K7-D",
        "reward_family": "K7-D", "reward_a": 0.3, "reward_b": 0.7,
        "dev300_manifest": str(A.DEV_MANIFEST),
        "dev300_manifest_sha256": A.sha256_file(A.DEV_MANIFEST),
        "candidates": A.EPS,
        "selection_rule": "max average K7-D reward; within 0.005: lower SR-weighted E2E, higher SR, smaller episode",
        "selected": {}}
    all_metrics = {}
    for algo in A.ALGOS:
        cands = []
        missing = []
        for ep in A.EPS:
            method = A.method_name(algo, ep)
            rows, info = A.load_dynamic_journal("dev300", method)
            ckpt = A.TRAINROOT / f"D_{algo}" / f"stage_{ep}.pt"
            if rows is None or not info["complete"]:
                missing.append(f"{method}:{info.get('n', 0)}/{info.get('expected', 300)}")
                continue
            if not ckpt.exists():
                missing.append(f"{method}:no_ckpt"); continue
            m = A.compute_metrics_k7d(rows)
            rec = {"algorithm": algo, "episode": ep, "checkpoint": str(ckpt),
                   "checkpoint_sha256": A.sha256_file(ckpt), "method": method,
                   **{k: m.get(k) for k in FIELDS if k in m},
                   "validation": {k: info.get(k) for k in ("complete", "order_ok", "prefix_ok", "duplicates", "missing", "extra")}}
            cands.append(rec)
        all_metrics[algo] = cands
        if len(cands) == len(A.EPS):
            pick, close = A.select_from_metrics(cands)
            man["selected"][algo] = {
                "episode": pick["episode"], "method": pick["method"],
                "checkpoint": pick["checkpoint"],
                "checkpoint_sha256": pick["checkpoint_sha256"],
                "metrics": {k: pick[k] for k in (
                    "average_reward", "linear_identity_diff", "max_online_vs_offline_diff",
                    "sr", "e2e_ms", "sr_weighted_e2e_ms", "regret_mean",
                    "steps_mean")},
                "close_candidates_within_0.005": [c["episode"] for c in close],
                "selected_at": __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        else:
            if args.algorithm == algo:
                print("WAIT", algo, missing[:6]); return 1
    manp.write_text(json.dumps(man, indent=1) + "\n")
    (LOGD / "selected_k7d.json").write_text(json.dumps(man, indent=1) + "\n")
    # CSV all evaluated candidates
    table = [r for a in A.ALGOS for r in all_metrics[a]]
    sel_eps = {a: man["selected"][a]["episode"] for a in man["selected"]}
    with (REP / "K7D_DEV300_CHECKPOINT_METRICS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in table:
            r2 = {k: r.get(k) for k in FIELDS if k != "selected"}
            r2["selected"] = bool(r["algorithm"] in sel_eps
                                  and sel_eps[r["algorithm"]] == r["episode"])
            w.writerow(r2)
    # report update
    lines = ["# K7-D Dev-300 Checkpoint 选择", "",
             "协议：k7d_dynamic_sr_v1；Dev-300 300条任务（SHA `" +
             A.sha256_file(A.DEV_MANIFEST) + "`）；空历史SR状态窗口初始0.5、逐任务更新（仅状态通道，不进入K7-D奖励）；"
             "K7-D奖励 G=0.3S+0.7(1-D/80000)；冻结确定性评测动作、完整非分片。",
             "选择规则：平均K7-D实际奖励最高；与最高值差<0.005时依次比较SR加权平均累积E2E更低、SR更高、Episode更小。", "",
             "| 算法 | 选中ckpt | 平均K7-D奖励 | SR | 平均累积E2E ms | SR加权E2E ms | Regret ms | SHA256 | 状态 |",
             "|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for algo in A.ALGOS:
        if algo in man["selected"]:
            s = man["selected"][algo]; m = s["metrics"]
            lines.append(f"| {algo.upper()} | ep{s['episode']} | {m['average_reward']:.4f} | "
                         f"{m['sr']*100:.2f}% | {m['e2e_ms']:.0f} | {m['sr_weighted_e2e_ms']:.0f} | "
                         f"{m['regret_mean']:.1f} | `{s['checkpoint_sha256']}` | 已选 |")
        else:
            lines.append(f"| {algo.upper()} | – | – | – | – | – | – | – | 评测中/待完成 |")
    lines += ["", "全部候选指标见 `K7D_DEV300_CHECKPOINT_METRICS.csv`；已选SHA与指标见 `K7D_SELECTED_CHECKPOINT_MANIFEST.json`。",
              "注：同一K7-D奖励公式下，Dev-300平均奖励满足线性恒等式 `Avg = 0.3*SR + 0.7*(1-E2E/80000)`，逐Run校验误差≤1e-12。", ""]
    (REP / "K7D_DEV300_CHECKPOINT_SELECTION.md").write_text("\n".join(lines) + "\n")
    print("SELECTED", {a: man["selected"][a]["episode"] for a in man["selected"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
