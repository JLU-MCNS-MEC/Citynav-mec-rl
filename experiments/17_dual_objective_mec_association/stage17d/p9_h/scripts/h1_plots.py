#!/usr/bin/env python3
"""P9-H1 comparison plots: G1-C (lambda=1) / H1-A (0.95) / H1-B (0.90) / G1-E (0).

Same algorithm keeps one colour; gate settings differ by line style.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P9H = Path(__file__).resolve().parents[1]
P9G = P9H.parent / "p9_g_revised"
OUT = P9H / "plots"
H1RUNS = P9H / "runs"
REF = P9G / "runs"
COLORS = {"dqn": "#1f77b4", "sac": "#ff7f0e"}
GATES = [
    ("G1-C (λ=1)", REF / "G1-C", "--"),
    ("H1-A (λ=0.95)", H1RUNS / "H1-A", ":"),
    ("H1-B (λ=0.90)", H1RUNS / "H1-B", "-."),
    ("G1-E (λ=0)", REF / "G1-E", "-"),
]
METRICS = [("reward", "Reward (MA100)"),
           ("success", "SR (MA100)"),
           ("d_sum_ms", "Cumulative E2E ms (MA100)"),
           ("latency_regret_mean", "Latency regret ms (MA100)")]


def load(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def ma100(vals):
    v = np.asarray(vals, float)
    out = np.full_like(v, np.nan)
    for i in range(len(v)):
        seg = v[max(0, i - 99):i + 1]
        seg = seg[np.isfinite(seg)]
        if len(seg) >= 20:
            out[i] = seg.mean()
    return out


def series(rows, col):
    ep = np.asarray([r["episode"] for r in rows], float)
    v = np.asarray([np.nan if r.get(col) is None else float(r[col])
                    for r in rows], float)
    return ep, ma100(v)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for algo in ("dqn", "sac"):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=160)
        for ax, (col, lab) in zip(axes.ravel(), METRICS):
            for name, base, ls in GATES:
                rows = load(base / algo / "history.jsonl")
                if not rows:
                    continue
                ep, v = series(rows, col)
                ax.plot(ep, v * (100 if col == "success" else 1),
                        color=COLORS[algo], ls=ls, lw=1.4, label=name)
            ax.set_xlabel("Episode"); ax.set_ylabel(lab)
            ax.grid(alpha=0.3); ax.set_xlim(0, 4000)
        axes[0][0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"{algo.upper()}: partial success gating "
                     f"(G1-C / H1-A / H1-B / G1-E)")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(OUT / f"h1_{algo}_compare.png"); plt.close(fig)

    # compact 2x3 summary
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=160)
    for r, algo in enumerate(("dqn", "sac")):
        for c, (col, lab) in enumerate(METRICS[:3]):
            ax = axes[r][c]
            for name, base, ls in GATES:
                rows = load(base / algo / "history.jsonl")
                if not rows:
                    continue
                ep, v = series(rows, col)
                ax.plot(ep, v * (100 if col == "success" else 1),
                        color=COLORS[algo], ls=ls, lw=1.3, label=name)
            ax.set_xlabel("Episode"); ax.set_ylabel(f"{algo.upper()} {lab}")
            ax.grid(alpha=0.3); ax.set_xlim(0, 4000)
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "h1_summary_2x3.png"); plt.close(fig)
    print("plots written to", OUT)


if __name__ == "__main__":
    main()
