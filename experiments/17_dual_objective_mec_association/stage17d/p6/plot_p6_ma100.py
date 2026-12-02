#!/usr/bin/env python3
"""Plot P6 MA100 curves with a fixed 0-4000 episode x-axis.

Lines stop at each run's available data; no smoothing beyond MA100.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

RUNS = [
    ("R1 DQN", HERE / "runs/stage1/R1_dqn"),
    ("R1 PPO", HERE / "runs/stage1/R1_ppo"),
    ("R2 DQN", HERE / "runs/stage2/R2_dqn"),
    ("R2 PPO", HERE / "runs/stage2/R2_ppo_fixed"),
    ("R3 DQN", HERE / "runs/stage3/R3_dqn"),
    ("R3 PPO", HERE / "runs/stage3/R3_ppo_fixed"),
    ("R4 DQN", HERE / "runs/stage1/R4_dqn"),
    ("R4 PPO", HERE / "runs/stage1/R4_ppo"),
    ("DDPG R3", HERE / "runs/stage4/ddpg"),
    ("SAC R3", HERE / "runs/stage4/sac"),
]
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac",
          "#008a17", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]


def main():
    data = {}
    for name, d in RUNS:
        hp = d / "history.jsonl"
        if not hp.exists():
            continue
        rows = [json.loads(x) for x in hp.read_text().splitlines() if x.strip()]
        if len(rows) < 100:
            continue
        df = pd.DataFrame(rows).sort_values("episode").reset_index(drop=True)
        df["success"] = df["success"].astype(int)
        if "reward_base" not in df:
            df["reward_base"] = df["reward"]
        data[name] = df

    fig, axes = plt.subplots(3, 1, figsize=(12.5, 10.5), sharex=True)
    specs = [("reward_base", "Original task return (MA100)"),
             ("success", "Success rate (MA100)"),
             ("d_sum_ms", "Cumulative E2E delay (ms, MA100)")]
    for ax, (col, title) in zip(axes, specs):
        for i, (name, df) in enumerate(data.items()):
            ma = df[col].rolling(100, min_periods=100).mean()
            ax.plot(df["episode"], ma, color=COLORS[i % len(COLORS)],
                    lw=1.5, label=f"{name} ({len(df)})")
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="semibold")
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.set_xlim(0, 4000)
        ax.margins(y=0.08)
    axes[-1].set_xlabel("Episode")
    axes[-1].set_xticks(np.arange(0, 4001, 500))
    axes[0].legend(frameon=False, ncol=3, fontsize=7.5, loc="best")
    fig.suptitle("Stage 17-P6 reward comparisons — MA100 (available data; x-axis 0–4000)",
                 x=0.07, y=0.985, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "p6_ma100_4000.png", dpi=200)
    fig.savefig(OUT / "p6_ma100_4000.pdf")
    plt.close(fig)

    # per-algorithm split for readability: DQN-family and PPO-family
    for family, names in (("dqn", [n for n in data if "DQN" in n]),
                          ("ppo", [n for n in data if "PPO" in n])):
        if not names:
            continue
        fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
        for ax, (col, title) in zip(axes, specs):
            for i, name in enumerate(names):
                df = data[name]
                ma = df[col].rolling(100, min_periods=100).mean()
                ax.plot(df["episode"], ma, color=COLORS[i % len(COLORS)],
                        lw=1.6, label=f"{name} ({len(df)})")
            ax.set_title(title, loc="left", fontsize=11, fontweight="semibold")
            ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            ax.set_xlim(0, 4000)
        axes[-1].set_xlabel("Episode"); axes[-1].set_xticks(np.arange(0, 4001, 500))
        axes[0].legend(frameon=False, ncol=2, fontsize=8)
        fig.suptitle(f"P6 {family.upper()} reward comparisons — MA100 (0–4000)",
                     x=0.07, y=0.985, ha="left", fontsize=13, fontweight="semibold")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(OUT / f"p6_ma100_4000_{family}.png", dpi=200)
        plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
