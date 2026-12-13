#!/usr/bin/env python3
"""Six-panel K1 vs K2 M100 comparison: 2 rows (phases) x 3 metrics.

Every metric uses one identical y-range across both rows and across the five
algorithms, so the K1 and K2 panels are directly comparable.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_k_common as pc  # noqa: E402

OUT = pc.P9K / "plots/compare"
METRICS = (("rew", "Reward G1-C (M100)", pc.REWARD_LIM),
           ("sr", "Success rate (M100)", pc.SR_LIM),
           ("dly", "Cumulative collaborative delay (ms, M100)", pc.DELAY_LIM))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {(ph, a): pc.load(ph, a) for ph in ("k1", "k2") for a in pc.ALGOS}
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), sharex=True)
    fig.patch.set_facecolor(pc.SURFACE)
    for i, ph in enumerate(("k1", "k2")):
        for j, (key, label, lim) in enumerate(METRICS):
            ax = axes[i, j]
            for a in pc.ALGOS:
                ep, rew, sr, dly = data[(ph, a)]
                y = {"rew": rew, "sr": sr, "dly": dly}[key]
                ax.plot(ep, y, color=pc.COLORS[a], lw=1.25, alpha=0.95,
                        solid_capstyle="round", zorder=3)
            ax.set_ylim(*lim)
            ax.set_xlim(float(ep[0]), float(ep[-1]))
            pc.style(ax)
            if i == 0:
                ax.set_title(label, color=pc.INK2, fontsize=11, pad=8)
            if i == 1:
                ax.set_xlabel("Episode", color=pc.INK2, fontsize=10)
            if key == "sr":
                ax.axhline(0.5, color=pc.MUTED, lw=0.9, ls=(0, (4, 3)),
                           zorder=2)
    fig.text(0.015, 0.668, "K1\n129-d", rotation=90, va="center",
             ha="center", color=pc.INK, fontsize=11, fontweight="bold")
    fig.text(0.015, 0.242, "K2\n159-d", rotation=90, va="center",
             ha="center", color=pc.INK, fontsize=11, fontweight="bold")
    handles = [Line2D([0], [0], color=pc.COLORS[a], lw=2.2,
                      label=a.upper()) for a in pc.ALGOS]
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.93), ncol=5, frameon=False,
               fontsize=10, handlelength=1.6, columnspacing=1.4)
    fig.suptitle("P9-K M100 comparison — K1 (129-d state) vs K2 (159-d state)",
                 color=pc.INK, fontsize=15, fontweight="bold", x=0.06,
                 ha="left", y=0.985)
    fig.text(0.06, 0.957,
             "Trailing 100-episode mean, plotted from episode 100; identical "
             "y-range per metric in both rows and in all individual figures",
             color=pc.MUTED, fontsize=9, ha="left")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.84, bottom=0.07,
                        wspace=0.20, hspace=0.24)
    path = OUT / "k1_k2_m100_compare.png"
    fig.savefig(path, dpi=160, facecolor=pc.SURFACE)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()
