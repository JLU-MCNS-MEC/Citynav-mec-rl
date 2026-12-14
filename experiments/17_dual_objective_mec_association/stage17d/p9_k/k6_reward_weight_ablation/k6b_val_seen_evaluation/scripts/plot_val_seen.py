#!/usr/bin/env python3
"""Val-Seen 8-method 4-metric bar chart (2x2) + five-algorithm chart."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REP = HERE.parent / "reports"
PLOT = HERE.parent / "plots"
PLOT.mkdir(exist_ok=True)
COL = {"DQN": "#2a78d6", "SAC": "#eb6834", "PPO": "#1b9e77",
       "TD3": "#8e44ad", "DDPG": "#9c6644", "min_latency": "#7f7f7f",
       "max_quality": "#17becf", "weighted05": "#c2185b"}
HATCH = {"min_latency": "///", "max_quality": "\\\\", "weighted05": ".."}


def main():
    entries = json.loads((REP / "val_seen_summary.json").read_text())["entries"]
    names = [e["method"] for e in entries]
    metrics = [("k6b_reward", "Average Reward (K6-B)", 1.0, "{:.4f}"),
               ("sr", "Success Rate (%)", 100.0, "{:.1f}%"),
               ("e2e_ms", "Average Cumulative E2E (ms)", 1.0, "{:.0f}"),
               ("sr_weighted_e2e_ms", "SR-weighted Avg E2E (ms)", 1.0, "{:.0f}")]
    x = np.arange(len(names))
    fig, axs = plt.subplots(2, 2, figsize=(14, 9))
    fig.patch.set_facecolor("#fcfcfb")
    for ax, (key, title, scale, fmt) in zip(axs.flat, metrics):
        vals = [e[key] * scale for e in entries]
        bars = ax.bar(x, vals, width=0.7,
                      color=[COL[n] for n in names],
                      hatch=[HATCH.get(n, "") for n in names],
                      edgecolor="#333333", linewidth=0.8)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v),
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", color="#e1e0d9", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, max(vals) * 1.16)
        if key == "sr":
            ax.set_ylabel("%")
    fig.suptitle("K6-B Val-Seen 2498 tasks: five DRL algorithms vs three fixed policies",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(PLOT / "k6b_val_seen_8methods_4metrics.png", dpi=300)
    fig.savefig(PLOT / "k6b_val_seen_8methods_4metrics.pdf")
    plt.close(fig)

    drl = entries[:5]
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    fig.patch.set_facecolor("#fcfcfb")
    for ax, (key, title, scale, fmt) in zip(axs.flat, metrics):
        vals = [e[key] * scale for e in drl]
        colors = [COL[e["method"]] for e in drl]
        bars = ax.bar(range(len(drl)), vals, color=colors, width=0.65)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v),
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(drl)))
        ax.set_xticklabels([e["method"] for e in drl])
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", color="#e1e0d9", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, max(vals) * 1.16)
    fig.suptitle("K6-B five DRL algorithms on Val-Seen 2498 tasks", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOT / "k6b_val_seen_five_algorithms_4metrics.png", dpi=300)
    fig.savefig(PLOT / "k6b_val_seen_five_algorithms_4metrics.pdf")
    plt.close(fig)
    print("wrote plots", PLOT)


if __name__ == "__main__":
    main()
