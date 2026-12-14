#!/usr/bin/env python3
"""Dev-300 checkpoint selection for the five K6-B DRL algorithms."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from k6b_analysis import compute_metrics, load_merged

P9K = Path(__file__).resolve().parents[3]
REP = P9K / "k6_reward_weight_ablation/k6b_five_algorithm_training/reports"
LOGD = Path("/data/citynav_mec/logs/p9_k6ext")
JOBS = LOGD / "eval_jobs.json"
EPS = [1000, 2000, 3000, 4000, 4500, 5000]
ALGOS = {"dqn": "/data/citynav_mec/runs/p9_k/k6/B_dqn",
         "sac": "/data/citynav_mec/runs/p9_k/k6/B_sac",
         "td3": "/data/citynav_mec/runs/p9_k/k6_ext/B_td3",
         "ddpg": "/data/citynav_mec/runs/p9_k/k6_ext/B_ddpg",
         "ppo": "/data/citynav_mec/runs/p9_k/k6_ext/B_ppo"}
CLOSE = 0.005


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    REP.mkdir(parents=True, exist_ok=True)
    table = []
    selected = {}
    missing = []
    for algo in ALGOS:
        cands = []
        for ep in EPS:
            method = f"{algo}_ep{ep}"
            rows, info = load_merged("dev300", method)
            if not info["complete"]:
                missing.append(f"{method}:{info['n']}/{info['expected']}")
                continue
            m = compute_metrics(rows)
            ckpt = f"{ALGOS[algo]}/stage_{ep}.pt"
            rec = {"algorithm": algo, "episode": ep, "checkpoint": ckpt,
                   "method": method, **m}
            cands.append(rec)
            table.append(rec)
        if len(cands) != len(EPS):
            continue
        best = max(c["k6b_reward"] for c in cands)
        close = [c for c in cands if c["k6b_reward"] >= best - CLOSE]
        close.sort(key=lambda c: (c["sr_weighted_e2e_ms"]
                                  if c["sr_weighted_e2e_ms"] is not None else 1e18,
                                  -c["sr"], c["episode"]))
        pick = close[0]
        selected[algo] = pick
    if missing:
        print("WAITING/INCOMPLETE:", missing[:10], "n_missing", len(missing))
        if len(selected) < len(ALGOS):
            return 1
    (REP / "k6b_dev300_checkpoint_metrics.csv").write_text("")  # placeholder
    fields = ["algorithm", "episode", "checkpoint", "k6b_reward",
              "fixed_ref_reward", "sr", "e2e_ms", "e2e_success_ms",
              "e2e_failure_ms", "sr_weighted_e2e_ms", "regret_mean",
              "steps_mean", "steps_success", "steps_failure",
              "premature_stop", "step_cap", "out_of_bounds", "collision",
              "sr_hist_mean", "sr_hist_last", "expert_small", "expert_medium",
              "expert_ts", "expert_tm", "expert_large", "selected"]
    with (REP / "k6b_dev300_checkpoint_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in table:
            sel = selected.get(r["algorithm"])
            r2 = {k: r.get(k) for k in fields if k != "selected"}
            r2["selected"] = bool(sel and sel["episode"] == r["episode"]
                                  and sel["algorithm"] == r["algorithm"])
            w.writerow(r2)
    lines = ["# K6-B 五算法 Dev-300 checkpoint 选择", "",
             "评测协议：固定 Dev-300 300 条任务，冻结策略，统一历史SR状态上下文 0.5；"
             "K6-B Reward（0.10/0.90，历史SR分母）按原始任务顺序离线顺序重算；"
             "Fixed Ref = 0.1S+0.9(1−D/80000)。选择规则：先取 K6-B 平均奖励最高者；"
             f"若候选与最高奖励相差 < {CLOSE}，依次比较 SR加权E2E 更低、SR 更高、"
             "episode 更小。", "",
             "| 算法 | 选中 ckpt | K6-B Reward | SR | E2E ms | SR加权E2E ms | Fixed Ref | 理由 |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for algo in ("dqn", "sac", "ppo", "td3", "ddpg"):
        p = selected.get(algo)
        if not p:
            lines.append(f"| {algo.upper()} | 缺失 | | | | | | |")
            continue
        close = [c for c in table if c["algorithm"] == algo
                 and c["k6b_reward"] >= max(x["k6b_reward"] for x in table
                                            if x["algorithm"] == algo) - CLOSE]
        reason = ("最高平均奖励" if len(close) == 1 else
                  f"奖励差<{CLOSE}，选择SR加权E2E更低/SR更合理者")
        lines.append(
            f"| {algo.upper()} | ep{p['episode']} | {p['k6b_reward']:.4f} | "
            f"{p['sr']*100:.1f}% | {p['e2e_ms']:.0f} | "
            f"{p['sr_weighted_e2e_ms']:.0f} | {p['fixed_ref_reward']:.4f} | {reason} |")
    lines += ["", "完整候选指标见 `k6b_dev300_checkpoint_metrics.csv`。", ""]
    (REP / "K6B_DEV300_CHECKPOINT_SELECTION.md").write_text("\n".join(lines) + "\n")
    man = {"protocol": {"split": "dev300", "n_tasks": 300,
                        "sr_context": 0.5, "reward": "K6-B 0.10/0.90 historical-SR denominator",
                        "selection_rule": f"max K6-B reward; within {CLOSE} choose lower SR-weighted E2E, then higher SR"},
           "selected": {}}
    for algo, p in selected.items():
        man["selected"][algo] = {
            "episode": p["episode"], "checkpoint": p["checkpoint"],
            "sha256": sha(p["checkpoint"]),
            "metrics": {k: p[k] for k in ("k6b_reward", "fixed_ref_reward", "sr",
                                          "e2e_ms", "e2e_success_ms",
                                          "sr_weighted_e2e_ms", "regret_mean")}}
    (REP / "K6B_SELECTED_CHECKPOINT_MANIFEST.json").write_text(
        json.dumps(man, indent=1) + "\n")
    LOGD.mkdir(parents=True, exist_ok=True)
    (LOGD / "selected_checkpoints.json").write_text(json.dumps(man, indent=1) + "\n")
    # Append Val-Seen jobs (idempotent)
    jobs = json.loads(JOBS.read_text()) if JOBS.exists() else []
    have = {(j["split"], j["method"]) for j in jobs}
    for algo, p in selected.items():
        method = f"k6b_{algo}_ep{p['episode']}"
        if ("val_seen", method) not in have:
            jobs.append({"split": "val_seen", "method": method,
                         "algorithm": algo, "ckpt": p["checkpoint"],
                         "episode": p["episode"], "num_shards": 2})
    for pol in ("min_latency", "max_quality", "weighted05"):
        method = f"fixed_{pol}"
        if ("val_seen", method) not in have:
            jobs.append({"split": "val_seen", "method": method,
                         "policy": pol, "num_shards": 2})
    JOBS.write_text(json.dumps(jobs, indent=1))
    (LOGD / "K6B_SELECTION_DONE").touch()
    print("selected:", {a: p["episode"] for a, p in selected.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
