#!/usr/bin/env python3
"""P9-K 500-episode trend and same-task cross-round report."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RUNS = Path("/data/citynav_mec/runs/p9_k")
OUT = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
           "17_dual_objective_mec_association/stage17d/p9_k/reports/K_TREND.md")
ALGOS = ("dqn", "sac", "ppo", "td3", "ddpg")
GROUPS = ("k1", "k2")
NODES = (500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000)


def load(p):
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def agg(rows):
    if not rows:
        return None
    return {"n": len(rows),
            "g_base": float(np.mean([r["g_base"] for r in rows])),
            "sr": float(np.mean([r["success"] for r in rows])),
            "e2e": float(np.mean([r["d_sum_ms"] for r in rows])),
            "regret": float(np.mean([r["latency_regret_mean"] for r in rows
                                     if r.get("latency_regret_mean") is not None]))
            if any(r.get("latency_regret_mean") is not None for r in rows) else None,
            "mu": float(np.mean([r.get("mu_sr_end") or 0 for r in rows])),
            "steps": float(np.mean([r["steps"] for r in rows]))}


def main():
    lines = ["# P9-K 500-Episode 趋势与同任务跨轮次报告", ""]
    for group in GROUPS:
        lines += [f"## {group.upper()}", "",
                  "| 算法 | 窗口 | g_base | SR | 累积E2E | Regret | mu_sr_end | Δg_base | ΔSR(pp) | ΔE2E | 约束 | 趋势 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        for algo in ALGOS:
            rows = load(RUNS / group / algo / "history.jsonl")
            if not rows:
                continue
            prev = None
            for node in NODES:
                w = [r for r in rows if node - 499 <= r["episode"] <= node]
                a = agg(w)
                if not a:
                    continue
                dg = (a["g_base"] - prev["g_base"]) if prev else None
                ds = 100 * (a["sr"] - prev["sr"]) if prev else None
                de = (a["e2e"] - prev["e2e"]) if prev else None
                ok = "满足" if a["sr"] >= 0.5 else "违反"
                if dg is None:
                    trend = "-"
                elif dg > 0.01 and ds >= 0 and de <= 0:
                    trend = "联合改善"
                elif dg > 0.005:
                    trend = "小幅提升"
                elif ds >= 1 and de > 0:
                    trend = "SR改善/时延退化"
                elif de < -100 and ds < -1:
                    trend = "时延改善/SR退化"
                elif abs(dg) < 0.005 and abs(ds) < 1:
                    trend = "初步稳定"
                else:
                    trend = "波动无明显趋势"
                fmt = lambda v, f: "-" if v is None else f.format(v)
                lines.append(
                    f"| {algo} | {node-499}-{node} | {a['g_base']:.4f} | "
                    f"{100*a['sr']:.1f}% | {a['e2e']:.0f} | "
                    f"{fmt(a['regret'], '{:.1f}')} | {a['mu']:.4f} | "
                    f"{fmt(dg, '{:+.4f}')} | {fmt(ds, '{:+.1f}')} | "
                    f"{fmt(de, '{:+.0f}')} | {ok} | {trend} |")
                prev = a
            # same-task across rounds (task means per round)
            by_task = defaultdict(lambda: defaultdict(list))
            for r in rows:
                by_task[r["task_index"]][r["round"]].append(r)
            rounds = sorted({r["round"] for r in rows})
            if len(rounds) >= 2:
                r1, rl = rounds[0], rounds[-1]
                g1, gl, s1, sl, e1, el = [], [], [], [], [], []
                for t, rd in by_task.items():
                    if r1 in rd and rl in rd:
                        g1.append(np.mean([x["g_base"] for x in rd[r1]]))
                        gl.append(np.mean([x["g_base"] for x in rd[rl]]))
                        s1.append(np.mean([x["success"] for x in rd[r1]]))
                        sl.append(np.mean([x["success"] for x in rd[rl]]))
                        e1.append(np.mean([x["d_sum_ms"] for x in rd[r1]]))
                        el.append(np.mean([x["d_sum_ms"] for x in rd[rl]]))
                if g1:
                    lines.append(
                        f"| {algo} | 同任务 R{r1}→R{rl} (n={len(g1)}) | "
                        f"{np.mean(g1):.4f}→{np.mean(gl):.4f} | "
                        f"{100*np.mean(s1):.1f}%→{100*np.mean(sl):.1f}% | "
                        f"{np.mean(e1):.0f}→{np.mean(el):.0f} | - | - | "
                        f"{np.mean(gl)-np.mean(g1):+.4f} | "
                        f"{100*(np.mean(sl)-np.mean(s1)):+.1f} | "
                        f"{np.mean(el)-np.mean(e1):+.0f} | - | - |")
        lines.append("")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
