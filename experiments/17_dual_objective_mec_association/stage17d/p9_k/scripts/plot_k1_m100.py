#!/usr/bin/env python3
"""K1 M100 curves: one 3-panel figure per algorithm, shared y-limits.

Panels: G1-C reward, success rate, cumulative collaborative latency, each a
trailing 100-episode mean against episode.  The y-limits of every metric are
computed once across all five algorithms and reused in all five figures so
the images are directly comparable.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = Path("/data/citynav_mec/runs/p9_k/k1")
OUT = Path(__file__).resolve().parents[1] / "plots/k1"
ALGOS = ("dqn", "sac", "ppo", "td3", "ddpg")
COLORS = {"dqn": "#2a78d6", "sac": "#eb6834", "ppo": "#1baf7a",
          "td3": "#eda100", "ddpg": "#e87ba4"}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
W = 100


def m100(y: np.ndarray, w: int = W) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(y, dtype=np.float64)])
    idx = np.arange(1, len(y) + 1)
    lo = np.maximum(1, idx - w + 1)
    return (c[idx] - c[lo - 1]) / (idx - lo + 1)


def load(algo):
    rows = [json.loads(ln) for ln in
            (RUNS / algo / "history.jsonl").read_text().splitlines() if ln.strip()]
    ep = np.asarray([r["episode"] for r in rows], float)
    rew = m100(np.asarray([r["reward"] for r in rows], float))
    sr = m100(np.asarray([1.0 if r["success"] else 0.0 for r in rows], float))
    dly = m100(np.asarray([r["d_sum_ms"] for r in rows], float))
    return ep, rew, sr, dly


def nice_bounds(all_curves):
    lo = min(float(c.min()) for c in all_curves)
    hi = max(float(c.max()) for c in all_curves)
    pad = max(0.01 * (hi - lo), 1e-3)
    lo = np.floor((lo - pad) * 20) / 20
    hi = np.ceil((hi + pad) * 20) / 20
    return lo, hi


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=9, length=3)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_color(INK2)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {a: load(a) for a in ALGOS}
    # The first 99 points are the ramp-in of the 100-episode average; plotting
    # starts once the window is full, and the shared limits use that range.
    warm = W - 1
    data = {a: tuple(v[warm:] for v in data[a]) for a in ALGOS}
    r_lo, r_hi = nice_bounds([data[a][1] for a in ALGOS])
    d_hi = max(float(data[a][3].max()) for a in ALGOS)
    d_hi = float(np.ceil(d_hi / 2000.0) * 2000.0)

    for algo in ALGOS:
        ep, rew, sr, dly = data[algo]
        fig, axes = plt.subplots(3, 1, figsize=(9.2, 7.4), sharex=True)
        fig.patch.set_facecolor(SURFACE)
        panels = [
            (axes[0], rew, COLORS[algo], "Reward G1-C (M100)", (r_lo, r_hi),
             f"{rew[-1]:.3f}"),
            (axes[1], sr, COLORS[algo], "Success rate (M100)", (0.0, 1.0),
             f"{sr[-1]:.1%}"),
            (axes[2], dly, COLORS[algo],
             "Cumulative collaborative delay (ms, M100)", (0.0, d_hi),
             f"{dly[-1]:.0f} ms"),
        ]
        for ax, y, color, label, ylim, final in panels:
            ax.plot(ep, y, color=color, lw=1.8, solid_capstyle="round",
                    zorder=3)
            ax.set_ylim(*ylim)
            ax.set_ylabel(label, color=INK2, fontsize=10)
            style(ax)
            ax.text(0.992, 0.90, final, transform=ax.transAxes,
                    ha="right", va="top", color=INK, fontsize=9,
                    fontweight="bold")
        axes[1].axhline(0.5, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=2)
        axes[1].text(ep[-1], 0.515, "constraint 50%", ha="right", va="bottom",
                     color=MUTED, fontsize=8)
        axes[2].set_xlabel("Episode", color=INK2, fontsize=10)
        axes[2].set_xlim(float(ep[0]), float(ep[-1]))
        fig.suptitle(f"P9-K1 {algo.upper()} — 129-d state, 6000 episodes",
                     color=INK, fontsize=13, fontweight="bold", x=0.065,
                     ha="left", y=0.985)
        fig.text(0.065, 0.947,
                 "Trailing 100-episode mean, plotted from episode 100; "
                 "y-limits shared across all five algorithm figures",
                 color=MUTED, fontsize=8.5, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        path = OUT / f"k1_{algo}_m100.png"
        fig.savefig(path, dpi=160, facecolor=SURFACE)
        plt.close(fig)
        print("wrote", path)


if __name__ == "__main__":
    main()
