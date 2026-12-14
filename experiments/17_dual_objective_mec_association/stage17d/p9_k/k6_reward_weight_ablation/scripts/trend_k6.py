#!/usr/bin/env python3
"""K6 500-episode trend report."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RUNS = Path("/data/citynav_mec/runs/p9_k/k6")
OUT = Path(__file__).resolve().parents[1] / "reports/K6_TREND_ANALYSIS.md"
META = {"A_dqn": ("A", "DQN", 0.01, 0.99), "A_sac": ("A", "SAC", 0.01, 0.99),
        "B_dqn": ("B", "DQN", 0.10, 0.90), "B_sac": ("B", "SAC", 0.10, 0.90),
        "C_dqn": ("C", "DQN", 0.20, 0.80), "C_sac": ("C", "SAC", 0.20, 0.80)}


def load(run):
    p = RUNS / run / "history.jsonl"
    return ([json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            if p.exists() else [])


def win(rows, lo, hi):
    r = rows[lo:hi]
    if not r:
        return None
    sr = np.mean([x["success"] for x in r])
    d = np.mean([x["d_sum_ms"] for x in r])
    return {"n": len(r), "rew": np.mean([x["reward"] for x in r]),
            "sr": sr, "d": d, "reg": np.mean([x["latency_regret_mean"] for x in r]),
            "dsr": d / sr if sr > 0 else float("nan")}


def main():
    lines = ["# K6 每 500 Episode 趋势", ""]
    for run, (g, algo, a, b) in META.items():
        rows = load(run)
        lines += [f"## K6-{g}-{algo}（{a:.2f}/{b:.2f}）", ""]
        if not rows:
            lines += ["尚未开始。", ""]; continue
        lines += ["| 区间 | n | Reward | SR | E2E | E2E/SR | Regret | ΔSR | ΔE2E |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        prev = None
        for lo in range(0, len(rows), 500):
            w = win(rows, lo, lo + 500)
            if not w:
                continue
            dsr = "-" if prev is None else f"{(w['sr']-prev['sr'])*100:+.1f} pp"
            dd = "-" if prev is None else f"{w['d']-prev['d']:+.0f} ms"
            lines.append(f"| {lo+1}-{lo+w['n']} | {w['n']} | {w['rew']:.4f} | "
                         f"{w['sr']*100:.1f}% | {w['d']:.0f} ms | "
                         f"{w['dsr']:.0f} ms | {w['reg']:.1f} ms | {dsr} | {dd} |")
            prev = w
        lines.append("")
    lines += ["## 同阶段权重对比", "",
              "仅比较各 Run 都已完成的共同 Episode 区间。", ""]
    for stage in range(500, 5001, 500):
        avail = {r: len(load(r)) for r in META}
        if any(v < stage for v in avail.values()):
            lines.append(f"- 阶段 {stage}: 尚未全部达到（{avail}）")
            continue
        lines.append(f"### 阶段 {stage}")
        for algo in ("DQN", "SAC"):
            vals = []
            for g in ("A", "B", "C"):
                run = f"{g}_{algo.lower()}"
                w = win(load(run), stage - 500, stage)
                vals.append(f"{g} SR {w['sr']*100:.1f}%, E2E {w['d']:.0f}ms, "
                            f"Reward {w['rew']:.3f}")
            lines.append(f"- {algo}: " + " | ".join(vals))
        lines.append("")
    OUT.write_text("\n".join(lines) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
