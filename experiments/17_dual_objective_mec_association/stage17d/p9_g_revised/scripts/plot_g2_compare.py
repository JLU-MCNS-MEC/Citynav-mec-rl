#!/usr/bin/env python3
"""G2 task-size comparison: 1000 / 500 / 250 tasks x five DRL algorithms.

For each algorithm one 3x3 figure:
  rows    = reward / SR / cumulative E2E (trailing-100 means)
  columns = 1000 tasks (G1-E), 500 tasks (G2-500), 250 tasks (G2-250)

Y ticks are fixed per metric across every panel of every algorithm so the
curves are directly comparable.  Missing or still-running runs are plotted
up to their current history length and annotated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator

HERE = Path(__file__).resolve().parent
P9 = HERE.parent
ALGOS = ("dqn", "sac", "ppo", "td3", "ddpg")
CONDS = (("1000", "G1-E", "#1f77b4"), ("500", "G2-500", "#ff7f0e"),
         ("250", "G2-250", "#2ca02c"))
METRICS = (("reward", "Reward", 1.0),
           ("success", "SR (%)", 100.0),
           ("d_sum_ms", "Cumulative E2E (ms)", 1.0))
TARGET = 6000


def load(path: Path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def ma100(v):
    out = np.full_like(v, np.nan, dtype=float)
    for i in range(len(v)):
        seg = v[max(0, i - 99):i + 1]
        seg = seg[~np.isnan(seg)]
        if len(seg) >= 20:
            out[i] = seg.mean()
    return out


def series(rows, col):
    ep = np.asarray([r["episode"] for r in rows], dtype=float)
    v = np.asarray([np.nan if r.get(col) is None else float(r[col]) for r in rows],
                   dtype=float)
    return ep, ma100(v)


def nice_ticks(lo, hi, n=6):
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return [lo, hi]
    raw = np.linspace(lo, hi, n)
    step = (hi - lo) / (n - 1)
    mag = 10 ** np.floor(np.log10(step))
    for m in (1, 2, 2.5, 5, 10):
        if step <= m * mag:
            step = m * mag
            break
    start = np.ceil(lo / step) * step
    ticks = np.arange(start, hi + 1e-9, step)
    return [float(t) for t in ticks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(P9 / "reports/plots/g2_compare_1000_500_250"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = {}
    status = {}
    for cname, group, _ in CONDS:
        for a in ALGOS:
            rows = load(P9 / "runs" / group / a / "history.jsonl")
            data[(cname, a)] = rows
            status[(cname, a)] = len(rows)

    # global limits per metric across every available curve
    limits = {}
    for col, _, scale in METRICS:
        vals = []
        for key, rows in data.items():
            if not rows:
                continue
            _, v = series(rows, col)
            v = v * scale
            vals.extend(v[np.isfinite(v)].tolist())
        lo, hi = min(vals), max(vals)
        pad = 0.06 * (hi - lo)
        lo, hi = lo - pad, hi + pad
        ticks = nice_ticks(lo, hi)
        lo = min(lo, ticks[0])
        hi = max(hi, ticks[-1])
        limits[col] = (lo, hi, ticks)

    for a in ALGOS:
        fig, axes = plt.subplots(3, 3, figsize=(15.5, 11.5), dpi=140,
                                 sharex=True)
        for r, (col, ylab, scale) in enumerate(METRICS):
            lo, hi, ticks = limits[col]
            for c, (cname, group, color) in enumerate(CONDS):
                ax = axes[r][c]
                rows = data[(cname, a)]
                if rows:
                    ep, v = series(rows, col)
                    ax.plot(ep, v * scale, color=color, lw=1.5)
                    last = v[np.isfinite(v)]
                    if len(last):
                        vv = last[-1] * scale
                        if col == "success":
                            txt = f"last {vv:.0f}%"
                        elif col == "d_sum_ms":
                            txt = f"last {vv:,.0f}"
                        else:
                            txt = f"last {vv:.3f}"
                        ax.annotate(txt, xy=(0.98, 0.04),
                                    xycoords="axes fraction",
                                    ha="right", va="bottom", fontsize=8,
                                    color="#333333")
                else:
                    ax.text(0.5, 0.5, "not started", ha="center", va="center",
                            transform=ax.transAxes, color="#888888")
                n = status[(cname, a)]
                if 0 < n < TARGET:
                    ax.annotate(f"{n}/{TARGET} running",
                                xy=(0.02, 0.96), xycoords="axes fraction",
                                ha="left", va="top", fontsize=8, color="#b22222")
                ax.set_ylim(lo, hi)
                ax.yaxis.set_major_locator(FixedLocator(ticks))
                ax.grid(alpha=0.3)
                if r == 0:
                    ax.set_title(f"{cname} tasks", fontsize=11)
                if c == 0:
                    ax.set_ylabel(ylab, fontsize=10)
                if r == 2:
                    ax.set_xlabel("Episode")
                    ax.set_xlim(0, TARGET)
        fig.suptitle(f"{a.upper()}: 1000 vs 500 vs 250 tasks (MA100, "
                     f"reward a=0.01/b=0.99, 6000 episodes)", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        path = out / f"{a}_3x3.png"
        fig.savefig(path)
        plt.close(fig)
        print("wrote", path)

    (out / "README.md").write_text(
        "# G2 task-size comparison (1000 / 500 / 250 tasks)\n\n"
        "Each algorithm has one 3x3 figure: rows = Reward / SR / cumulative E2E\n"
        "(trailing-100 means); columns = 1000 tasks (G1-E), 500 tasks (G2-500),\n"
        "250 tasks (G2-250).  Y ticks are fixed per metric across all figures.\n\n"
        "Protocols: gated reward G=S*[0.01+0.99*(1-D/80000)], failure=0, five\n"
        "frozen stage14r experts, 6000 episodes.  G1-E used the original\n"
        "4000-episode LR/epsilon schedule and held it for episodes 4001-6000;\n"
        "G2-500 (12 rounds) and G2-250 (24 rounds) decay over the full 6000.\n\n"
        "Panels marked 'running' are partial curves and will be regenerated\n"
        "when the run reaches 6000.\n")


if __name__ == "__main__":
    main()
