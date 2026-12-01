#!/usr/bin/env python3
"""Plot DQN/DDPG/TD3/SAC/PPO MA100 convergence on the P4 expert pool.

Reads each algorithm's per-episode history.jsonl, computes a 100-episode
rolling mean (minimum 100 episodes), and renders one figure with three
stacked panels: reward, success rate, cumulative delay.

Output: figures/p4_convergence_ma100.png (+ .pdf)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

P4 = Path(__file__).resolve().parent
OUT = P4 / "figures"
OUT.mkdir(exist_ok=True)

ALGOS = ["dqn", "ddpg", "td3", "sac", "ppo"]
LABELS = {"dqn": "DQN", "ddpg": "DDPG", "td3": "TD3", "sac": "SAC", "ppo": "PPO"}
# Fixed categorical slots 1..5 (light surface), assigned by entity.
COLORS = {
    "dqn": "#257de0",
    "ddpg": "#f47230",
    "td3": "#00b894",
    "sac": "#f2a600",
    "ppo": "#ee7fac",
}
TEXT = "#333333"
MUTED = "#666666"
GRID = "#e6e6e6"
WINDOW = 100


def load(algo: str) -> pd.DataFrame:
    rows = []
    with (P4 / algo / "history.jsonl").open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    df = pd.DataFrame(rows).sort_values("episode").reset_index(drop=True)
    df["success"] = df["success"].astype(int)
    df["sr"] = df["success"]
    df["delay_s"] = df["d_sum_ms"] / 1000.0
    for col in ("reward", "sr", "delay_s"):
        df[f"{col}_ma100"] = df[col].rolling(WINDOW, min_periods=WINDOW).mean()
    return df


def add_end_labels(ax, ends, fmt):
    """Right-edge direct labels with collision avoidance and leader lines."""
    lo, hi = ax.get_ylim()
    gap = 0.07 * (hi - lo)
    items = sorted(ends, key=lambda x: x[0])
    ys = []
    for y, label, color in items:
        yy = y
        if ys and yy - ys[-1] < gap:
            yy = ys[-1] + gap
        ys.append(yy)
    h_pt = ax.get_window_extent().height * 72.0 / ax.figure.dpi
    for (y, label, color), yy in zip(items, ys):
        ax.scatter([4000], [y], s=16, color=color, zorder=6,
                   edgecolor="white", linewidth=0.7, clip_on=False)
        off = (yy - y) / (hi - lo) * h_pt
        ax.annotate(fmt(y), xy=(4000, y), xytext=(14, off),
                    textcoords="offset points", va="center", ha="left",
                    fontsize=8.5, color=TEXT, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color="#c8c8c8",
                                    lw=0.6, shrinkA=0, shrinkB=3))


def main():
    data = {a: load(a) for a in ALGOS}

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.edgecolor": "#cccccc",
        "axes.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TEXT,
    })
    fig, axes = plt.subplots(3, 1, figsize=(11.2, 8.6), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.885, top=0.88, bottom=0.09,
                        hspace=0.22)

    specs = [
        ("reward_ma100", "Reward (MA100)", lambda v: f"{v:.3f}", None),
        ("sr_ma100", "Success rate (MA100)",
         lambda v: f"{v * 100:.1f}%", (0, 0.8)),
        ("delay_s_ma100", "Cumulative delay (s, MA100)",
         lambda v: f"{v:.1f} s", (8, 20)),
    ]

    for ax, (col, title, fmt, ylim) in zip(axes, specs):
        ends = []
        for algo in ALGOS:
            df = data[algo]
            x = df["episode"].to_numpy()
            y = df[col].to_numpy()
            mask = ~np.isnan(y)
            ax.plot(x[mask], y[mask], color=COLORS[algo], linewidth=1.7,
                    label=LABELS[algo], solid_capstyle="round", zorder=3)
            last = np.where(mask)[0][-1]
            ends.append((float(y[last]), float(y[last]), COLORS[algo]))
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="semibold",
                     pad=7)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.set_xlim(0, 4400)
        if ylim is None:
            ax.margins(y=0.12)
        else:
            ax.set_ylim(*ylim)
        add_end_labels(ax, ends, fmt)

    axes[1].yaxis.set_major_formatter(
        plt.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    axes[2].set_xlabel("Episode", labelpad=8)
    axes[2].set_xticks(np.arange(0, 4001, 500))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.935), handlelength=1.7,
               columnspacing=1.6, fontsize=9.5)

    fig.suptitle("Stage 17-P4 DRL training convergence on the P4 expert pool",
                 x=0.085, y=0.975, ha="left", fontsize=13.5,
                 fontweight="semibold")
    fig.text(0.085, 0.015,
             "MA100 = rolling mean over 100 episodes (minimum 100). "
             "Source: p4/<algo>/history.jsonl, 4,000 episodes each; "
             "curves stop at the final episode.",
             ha="left", va="bottom", fontsize=8.2, color=MUTED)

    png = OUT / "p4_convergence_ma100.png"
    pdf = OUT / "p4_convergence_ma100.pdf"
    fig.savefig(png, dpi=200, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    print(f"wrote {png}")
    print(f"wrote {pdf}")

    for algo in ALGOS:
        df = data[algo]
        last = df.dropna(subset=["reward_ma100"]).iloc[-1]
        print(f"{algo}: ep={int(last['episode'])} "
              f"reward={last['reward_ma100']:.4f} "
              f"sr={last['sr_ma100']:.4f} "
              f"delay={last['delay_s_ma100']:.2f}s")


if __name__ == "__main__":
    main()
