#!/usr/bin/env python3
"""Shared P9-K plotting helpers and globally consistent axis limits.

Limits are computed once from all K1 and K2 M100 curves after the 100-episode
warm-up, so every individual figure and the six-panel comparison share exactly
the same y-range per metric.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RUNS = Path("/data/citynav_mec/runs/p9_k")
P9K = Path(__file__).resolve().parents[1]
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
# K1+K2, all algorithms, trailing-100 means from episode 100 onwards.
REWARD_LIM = (0.75, 0.95)
SR_LIM = (0.0, 1.0)
DELAY_LIM = (0.0, 18000.0)


def m100(y: np.ndarray, w: int = W) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(y, dtype=np.float64)])
    idx = np.arange(1, len(y) + 1)
    lo = np.maximum(1, idx - w + 1)
    return (c[idx] - c[lo - 1]) / (idx - lo + 1)


def load(phase: str, algo: str):
    rows = [json.loads(ln) for ln in
            (RUNS / phase / algo / "history.jsonl").read_text().splitlines()
            if ln.strip()]
    ep = np.asarray([r["episode"] for r in rows], float)
    rew = m100(np.asarray([r["reward"] for r in rows], float))
    sr = m100(np.asarray([1.0 if r["success"] else 0.0 for r in rows], float))
    dly = m100(np.asarray([r["d_sum_ms"] for r in rows], float))
    warm = W - 1
    return ep[warm:], rew[warm:], sr[warm:], dly[warm:]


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


def panels(ep, rew, sr, dly, color, fig, axes):
    """Draw the standard three panels used by the per-algorithm figures."""
    specs = [
        (rew, "Reward G1-C (M100)", REWARD_LIM, f"{rew[-1]:.3f}"),
        (sr, "Success rate (M100)", SR_LIM, f"{sr[-1]:.1%}"),
        (dly, "Cumulative collaborative delay (ms, M100)", DELAY_LIM,
         f"{dly[-1]:.0f} ms"),
    ]
    for ax, (y, label, ylim, final) in zip(axes, specs):
        ax.plot(ep, y, color=color, lw=1.8, solid_capstyle="round", zorder=3)
        ax.set_ylim(*ylim)
        ax.set_ylabel(label, color=INK2, fontsize=10)
        style(ax)
        ax.text(0.992, 0.90, final, transform=ax.transAxes, ha="right",
                va="top", color=INK, fontsize=9, fontweight="bold")
    axes[1].axhline(0.5, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=2)
    axes[1].text(ep[-1], 0.515, "constraint 50%", ha="right", va="bottom",
                 color=MUTED, fontsize=8)
