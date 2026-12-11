#!/usr/bin/env python3
"""P9-G revised MA100 plots.

Fixed colours: DQN blue, SAC orange, PPO green.  Same colour for an
algorithm across groups; groups differ by line style.  Reads only real
history.jsonl rows (MA100 = trailing 100-episode mean).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"dqn": "#1f77b4", "sac": "#ff7f0e", "ppo": "#2ca02c",
          "td3": "#9467bd", "ddpg": "#8c564b"}
STYLES = {"G1-A": "-", "G1-B": "--", "G2-500": "-", "G2-250": ":"}
ALGOS = ("dqn", "sac", "ppo")
METRICS = [
    ("reward", "Episode reward", "reward_ma100"),
    ("success", "SR (train, MA100)", "sr_ma100"),
    ("d_sum_ms", "Cumulative E2E delay ms (MA100)", "e2e_ms_ma100"),
    ("latency_regret_mean", "Latency regret ms (MA100)", "regret_ma100"),
    ("g_ref", "Unified reference reward (MA100)", "gref_ma100"),
]


def load(path: Path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def series(rows, col):
    ep = np.asarray([r["episode"] for r in rows], dtype=float)
    val = np.asarray([np.nan if r.get(col) is None else float(r[col])
                      for r in rows], dtype=float)
    return ep, val


def ma100(v):
    out = np.full_like(v, np.nan, dtype=float)
    for i in range(len(v)):
        lo = max(0, i - 99)
        seg = v[lo:i + 1]
        seg = seg[~np.isnan(seg)]
        if len(seg) >= 20:
            out[i] = seg.mean()
    return out


def plot_group(root: Path, out: Path, group: str, algos=ALGOS):
    rows = {a: load(root / group / a / "history.jsonl") for a in algos}
    figs = {}
    for col, ylab, stem in METRICS:
        fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
        for a in algos:
            ep, v = series(rows[a], col)
            if len(ep) == 0:
                continue
            ax.plot(ep, ma100(v), color=COLORS[a], lw=1.6, label=a.upper())
        ax.set_xlabel("Episode"); ax.set_ylabel(ylab)
        ax.grid(alpha=0.3); ax.legend(frameon=False, ncol=3)
        fig.tight_layout()
        fig.savefig(out / f"{group}_{stem}.png"); plt.close(fig)
        figs[stem] = True
    # three-panel summary: reward / SR / E2E
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=150)
    for ax, (col, ylab, _) in zip(axes, METRICS[:3]):
        for a in algos:
            ep, v = series(rows[a], col)
            if len(ep) == 0:
                continue
            ax.plot(ep, ma100(v), color=COLORS[a], lw=1.5, label=a.upper())
        ax.set_xlabel("Episode"); ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / f"{group}_summary_3panel.png"); plt.close(fig)


def plot_cross(root: Path, out: Path, groups=("G1-A", "G1-B"), algos=ALGOS):
    for col, ylab, stem in METRICS:
        fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
        for g in groups:
            for a in algos:
                rows = load(root / g / a / "history.jsonl")
                ep, v = series(rows, col)
                if len(ep) == 0:
                    continue
                ax.plot(ep, ma100(v), color=COLORS[a], ls=STYLES.get(g, "-"),
                        lw=1.5, label=f"{g}-{a.upper()}")
        ax.set_xlabel("Episode"); ax.set_ylabel(ylab)
        ax.grid(alpha=0.3); ax.legend(frameon=False, ncol=3, fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"cross_{stem}.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs")
    ap.add_argument("--out", default="reports/plots")
    ap.add_argument("--groups", default="G1-A,G1-B")
    ap.add_argument("--algos", default="dqn,sac,ppo")
    ap.add_argument("--cross", action="store_true")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = [g for g in args.groups.split(",") if g]
    algos = [a for a in args.algos.split(",") if a]
    for g in groups:
        plot_group(root, out, g, algos)
    if args.cross:
        plot_cross(root, out, groups, algos)
    print("plots written to", out)


if __name__ == "__main__":
    main()
