#!/usr/bin/env python3
"""Regenerate the per-action accuracy chart from metrics.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
KEYS = ["small", "medium", "ts", "tm", "large"]
CLASSES = ["Stop", "Forward", "TurnLeft", "TurnRight"]
COLORS = {"small": "#257de0", "medium": "#f47230", "ts": "#00b894",
          "tm": "#f2a600", "large": "#ee7fac"}


def main():
    for d in sorted(HERE.glob("results_*")):
        mp = d / "metrics.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text())
        rows = m["stratified"]["action"]
        fig, ax = plt.subplots(figsize=(9, 3.4))
        x = np.arange(len(rows)); w = 0.15
        for i, k in enumerate(KEYS):
            ax.bar(x + (i - 2) * w, [r[k] for r in rows], w,
                   color=COLORS[k], label=k)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{CLASSES[i]}\nn={r['n']}"
                            for i, r in enumerate(rows)], fontsize=8)
        ax.set_ylim(0, 1.0); ax.set_ylabel("accuracy")
        ax.set_title("Accuracy by action", loc="left", fontsize=10.5,
                     fontweight="semibold")
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, ncol=5, fontsize=7.5)
        fig.tight_layout()
        fig.savefig(d / "accuracy_by_action.png", dpi=200)
        plt.close(fig)
        print("updated", d / "accuracy_by_action.png")


if __name__ == "__main__":
    main()
