#!/usr/bin/env python3
"""Regenerate the complementary-correctness heatmap from metrics.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
KEYS = ["small", "medium", "ts", "tm", "large"]


def main():
    for d in sorted(HERE.glob("results_*")):
        mp = d / "metrics.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text())
        M = np.full((5, 5), np.nan)
        for i, a in enumerate(KEYS):
            for j, b in enumerate(KEYS):
                if i == j:
                    continue
                key = f"{a}|{b}" if f"{a}|{b}" in m["pairwise"] else f"{b}|{a}"
                M[i, j] = m["pairwise"][key]["complementary_correct"]
        fig, ax = plt.subplots(figsize=(4.8, 4.0))
        im = ax.imshow(M, cmap="Blues", vmin=np.nanmin(M), vmax=np.nanmax(M))
        ax.set_xticks(range(5)); ax.set_xticklabels(KEYS)
        ax.set_yticks(range(5)); ax.set_yticklabels(KEYS)
        mid = (np.nanmax(M) + np.nanmin(M)) / 2
        for i in range(5):
            for j in range(5):
                v = M[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            fontsize=7.5, color="white" if v > mid else "#222")
        ax.set_title("Complementary correctness\n(exactly one correct)",
                     loc="left", fontsize=10.5, fontweight="semibold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(d / "pairwise_complementary.png", dpi=200)
        plt.close(fig)
        print("updated", d / "pairwise_complementary.png")


if __name__ == "__main__":
    main()
