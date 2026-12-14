#!/usr/bin/env python3
"""Plots for K6 frozen-policy checkpoint diagnostics."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DIAG = HERE.parent
REP = DIAG / "reports"
OUT = DIAG / "plots"
OUT.mkdir(exist_ok=True)
EPS = [1000, 2000, 3000, 4000, 4500, 5000]
RUNS = ["A_dqn", "A_sac", "B_dqn", "B_sac"]
COL = {"A_dqn": "#2a78d6", "A_sac": "#eb6834",
       "B_dqn": "#1b9e77", "B_sac": "#8c564b"}
EXP = ["small", "medium", "ts", "tm", "large"]
ECOL = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#9d755d"]


def main():
    d = {k: v for k, v in json.loads(
        (REP / "k6_diagnostic_summary.json").read_text()).items()}
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    fig.patch.set_facecolor("#fcfcfb")
    specs = [("sr", "SR", 100.0), ("e2e", "Cumulative E2E (ms)", 1.0),
             ("regret", "Latency regret (ms)", 1.0),
             ("low_cost_share", "Low-cost expert share", 100.0)]
    for ax, (key, title, scale) in zip(axs.flat, specs):
        for run in RUNS:
            xs, ys = [], []
            for ep in EPS:
                a = d.get(f"{run}@{ep}")
                if a:
                    xs.append(ep); ys.append(a[key] * scale)
            if xs:
                ax.plot(xs, ys, marker="o", ms=4, lw=1.6, color=COL[run],
                        label=run.replace("_", "-"))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Checkpoint episode")
        ax.set_xlim(800, 5200)
        ax.grid(axis="y", color="#e1e0d9", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0, 0].legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "k6_checkpoint_sr_e2e.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, run in zip(axes, RUNS):
        bottoms = np.zeros(len(EPS))
        for e, c in zip(EXP, ECOL):
            vals = np.array([d.get(f"{run}@{ep}", {}).get("shares", {}).get(e, 0)
                             for ep in EPS]) * 100
            ax.bar(range(len(EPS)), vals, bottom=bottoms, color=c, width=0.75,
                   label=e, edgecolor="#fcfcfb", linewidth=1.0)
            bottoms += vals
        ax.set_xticks(range(len(EPS)))
        ax.set_xticklabels([str(e) for e in EPS], rotation=45, fontsize=8)
        ax.set_title(run.replace("_", "-"), fontsize=10)
        ax.set_xlabel("Checkpoint episode")
        ax.grid(axis="y", color="#e1e0d9", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Expert selection share (%)")
    axes[-1].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "k6_expert_selection_distribution.png", dpi=300)
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
