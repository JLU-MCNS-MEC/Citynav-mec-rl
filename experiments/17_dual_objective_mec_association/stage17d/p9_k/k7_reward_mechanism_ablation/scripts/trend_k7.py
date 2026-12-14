#!/usr/bin/env python3
"""K7 500-episode trend report, including K6-B same-stage comparison."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RUNS = Path("/data/citynav_mec/runs/p9_k/k7")
K6 = Path("/data/citynav_mec/runs/p9_k/k6")
OUT = Path(__file__).resolve().parents[1] / "reports/K7_TREND_ANALYSIS.md"
META = {"A_dqn": ("A", "DQN"), "A_sac": ("A", "SAC"),
        "B_dqn": ("B", "DQN"), "B_sac": ("B", "SAC"),
        "C_dqn": ("C", "DQN"), "C_sac": ("C", "SAC")}
MECH = {"A": "固定尺度", "B": "成功终止+逐步时延", "C": "纯成功门控"}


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
    return {"n": len(r), "rew": np.mean([x["reward"] for x in r]),
            "ref": ref, "sr": sr, "d": d,
            "d_succ": np.mean(succ) if succ else float("nan"),
            "reg": np.mean([x["latency_regret_mean"] for x in r]),
            "dsr": d / sr if sr > 0 else float("nan")}


def main():
    lines = ["# K7 每 500 Episode 趋势", "",
             "Reward 为各 Run 真实训练奖励；Ref 为统一参考 "
             "`0.1S+0.9(1−D/80000)`；跨机制比较以 Ref/SR/E2E 为准。", ""]
    for run, (g, algo) in META.items():
        rows = load(run)
        lines += [f"## K7-{g}-{algo}（{MECH[g]}）", ""]
        if not rows:
            lines += ["尚未开始。", ""]; continue
        lines += ["| 区间 | n | Actual Reward | Ref | SR | E2E | E2E_succ | E2E/SR | Regret | ΔSR | ΔE2E |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        prev = None
        for lo in range(0, len(rows), 500):
            w = win(rows, lo, lo + 500)
            if not w:
                continue
            dsr = "-" if prev is None else f"{(w['sr']-prev['sr'])*100:+.1f} pp"
            dd = "-" if prev is None else f"{w['d']-prev['d']:+.0f} ms"
            lines.append(f"| {lo+1}-{lo+w['n']} | {w['n']} | {w['rew']:.4f} | "
                         f"{w['ref']:.4f} | {w['sr']*100:.1f}% | {w['d']:.0f} ms | "
                         f"{w['d_succ']:.0f} ms | {w['dsr']:.0f} ms | {w['reg']:.1f} ms | "
                         f"{dsr} | {dd} |")
            prev = w
        lines.append("")
    lines += ["## 同阶段机制对比（K7-A/B/C）", "",
              "仅比较各 Run 都已完成的共同 Episode 区间。", ""]
    counts = {r: len(load(r)) for r in META}
    for stage in range(500, 5001, 500):
        if any(v < stage for v in counts.values()):
            lines.append(f"- 阶段 {stage}: 尚未全部达到（{counts}）")
            continue
        lines.append(f"### 阶段 {stage}")
        for algo in ("DQN", "SAC"):
            vals = []
            for g in ("A", "B", "C"):
                w = win(load(f"{g}_{algo.lower()}"), stage - 500, stage)
                vals.append(f"{g} SR {w['sr']*100:.1f}%, E2E {w['d']:.0f}ms, "
                            f"Ref {w['ref']:.3f}, Act {w['rew']:.3f}")
            lines.append(f"- {algo}: " + " | ".join(vals))
        lines.append("")
    lines += ["## K6-B 同阶段对照（同一 Episode 区间）", ""]
    k6 = {a: load(a, K6) for a in ("dqn", "sac")}
    for stage in range(500, 5001, 500):
        if any(counts[f"{g}_{a}"] < stage for g in "ABC" for a in ("dqn", "sac")):
            lines.append(f"- 阶段 {stage}: K7 尚未全部达到")
            continue
        if any(len(k6[a]) < stage for a in ("dqn", "sac")):
            continue
        lines.append(f"### 阶段 {stage}")
        for algo, a in (("DQN", "dqn"), ("SAC", "sac")):
            kb = win(k6[a], stage - 500, stage)
            parts = [f"K6-B SR {kb['sr']*100:.1f}%, E2E {kb['d']:.0f}ms, Ref {kb['ref']:.3f}"]
            for g in "ABC":
                w = win(load(f"{g}_{a}"), stage - 500, stage)
                parts.append(f"K7-{g} SR {w['sr']*100:.1f}%, E2E {w['d']:.0f}ms, Ref {w['ref']:.3f}")
            lines.append(f"- {algo}: " + " | ".join(parts))
        lines.append("")
    OUT.write_text("\n".join(lines) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
