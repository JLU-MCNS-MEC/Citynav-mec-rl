#!/usr/bin/env python3
"""500-episode trend report for K6 extension runs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RUNS = Path("/data/citynav_mec/runs/p9_k/k6_ext")
K6 = Path("/data/citynav_mec/runs/p9_k/k6")
OUT = Path(__file__).resolve().parents[1] / "reports/K6_DEF_TREND_ANALYSIS.md"
META = {
    "D_dqn": ("K6-D-DQN", "0.30/0.70"), "E_dqn": ("K6-E-DQN", "0.40/0.60"),
    "F_dqn": ("K6-F-DQN", "0.50/0.50"), "B_td3": ("K6-B-TD3", "0.10/0.90"),
    "B_ddpg": ("K6-B-DDPG", "0.10/0.90"), "B_ppo": ("K6-B-PPO", "0.10/0.90"),
}


def load(run, root=RUNS):
    p = root / run / "history.jsonl"
    return ([json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            if p.exists() else [])


def win(rows, lo, hi):
    r = rows[lo:hi]
    if not r:
        return None
    sr = np.mean([x["success"] for x in r])
    d = np.mean([x["d_sum_ms"] for x in r])
    succ = [x["d_sum_ms"] for x in r if x["success"]]
    ref = np.mean([0.1 * (1 if x["success"] else 0)
                   + 0.9 * (1 - x["d_sum_ms"] / 80000) for x in r])
    reg = [x.get("latency_regret_mean") for x in r
           if x.get("latency_regret_mean") is not None]
    return {"n": len(r), "rew": np.mean([x["reward"] for x in r]),
            "ref": ref, "sr": sr, "d": d,
            "d_succ": np.mean(succ) if succ else float("nan"),
            "reg": np.mean(reg) if reg else float("nan"),
            "dsr": d / sr if sr > 0 else float("nan")}


def main():
    lines = ["# K6 拓展实验每 500 Episode 趋势", "",
             "Actual=真实训练奖励；Ref=统一参考 0.1S+0.9(1−D/80000)。", ""]
    for run, (lab, w) in META.items():
        rows = load(run)
        lines += [f"## {lab}（{w}）", ""]
        if not rows:
            lines += ["尚未开始。", ""]; continue
        lines += ["| 区间 | n | Actual | Ref | SR | E2E | E2E_succ | E2E/SR | Regret | ΔSR | ΔE2E |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        prev = None
        for lo in range(0, len(rows), 500):
            wk = win(rows, lo, lo + 500)
            if not wk:
                continue
            dsr = "-" if prev is None else f"{(wk['sr']-prev['sr'])*100:+.1f} pp"
            dd = "-" if prev is None else f"{wk['d']-prev['d']:+.0f} ms"
            lines.append(f"| {lo+1}-{lo+wk['n']} | {wk['n']} | {wk['rew']:.4f} | "
                         f"{wk['ref']:.4f} | {wk['sr']*100:.1f}% | {wk['d']:.0f} | "
                         f"{wk['d_succ']:.0f} | {wk['dsr']:.0f} | {wk['reg']:.1f} | {dsr} | {dd} |")
            prev = wk
        lines.append("")
    lines += ["## D/E/F 三权重同阶段对比（含 K6-B-DQN 基准）", ""]
    weights = {"K6-B-DQN": load("B_dqn", K6), "K6-D-DQN": load("D_dqn"),
               "K6-E-DQN": load("E_dqn"), "K6-F-DQN": load("F_dqn")}
    counts = {k: len(v) for k, v in weights.items()}
    for stage in range(500, 5001, 500):
        if any(v < stage for v in counts.values()):
            lines.append(f"- 阶段 {stage}: 尚未全部达到（{counts}）")
            continue
        lines.append(f"### 阶段 {stage}")
        parts = []
        for lab, rows in weights.items():
            wk = win(rows, stage - 500, stage)
            parts.append(f"{lab} SR {wk['sr']*100:.1f}%, E2E {wk['d']:.0f}ms, "
                         f"Ref {wk['ref']:.3f}, Reg {wk['reg']:.1f}")
        lines.append("- " + " | ".join(parts))
        lines.append("")
    lines += ["## K6-B 五算法同阶段对比", ""]
    five = {"DQN": load("B_dqn", K6), "SAC": load("B_sac", K6),
            "TD3": load("B_td3"), "DDPG": load("B_ddpg"), "PPO": load("B_ppo")}
    counts5 = {k: len(v) for k, v in five.items()}
    for stage in range(500, 5001, 500):
        if any(v < stage for v in counts5.values()):
            lines.append(f"- 阶段 {stage}: 尚未全部达到（{counts5}）")
            continue
        lines.append(f"### 阶段 {stage}")
        parts = []
        for lab, rows in five.items():
            wk = win(rows, stage - 500, stage)
            parts.append(f"{lab} SR {wk['sr']*100:.1f}%, E2E {wk['d']:.0f}ms, "
                         f"Ref {wk['ref']:.3f}")
        lines.append("- " + " | ".join(parts))
        lines.append("")
    OUT.write_text("\n".join(lines) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
