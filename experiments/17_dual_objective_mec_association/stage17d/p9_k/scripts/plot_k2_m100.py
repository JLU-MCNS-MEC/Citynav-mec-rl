#!/usr/bin/env python3
"""K2 M100 curves: one 3-panel figure per algorithm, shared y-limits."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_k_common as pc  # noqa: E402

OUT = pc.P9K / "plots/k2"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for algo in pc.ALGOS:
        ep, rew, sr, dly = pc.load("k2", algo)
        fig, axes = plt.subplots(3, 1, figsize=(9.2, 7.4), sharex=True)
        fig.patch.set_facecolor(pc.SURFACE)
        pc.panels(ep, rew, sr, dly, pc.COLORS[algo], fig, axes)
        axes[2].set_xlabel("Episode", color=pc.INK2, fontsize=10)
        axes[2].set_xlim(float(ep[0]), float(ep[-1]))
        fig.suptitle(f"P9-K2 {algo.upper()} — 159-d state, 6000 episodes",
                     color=pc.INK, fontsize=13, fontweight="bold", x=0.065,
                     ha="left", y=0.985)
        fig.text(0.065, 0.947,
                 "Trailing 100-episode mean, plotted from episode 100; "
                 "y-limits shared across K1/K2 figures",
                 color=pc.MUTED, fontsize=8.5, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(OUT / f"k2_{algo}_m100.png", dpi=160,
                    facecolor=pc.SURFACE)
        plt.close(fig)
        print("wrote", OUT / f"k2_{algo}_m100.png")


if __name__ == "__main__":
    main()
