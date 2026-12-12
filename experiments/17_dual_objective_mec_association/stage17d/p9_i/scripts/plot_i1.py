#!/usr/bin/env python3
"""P9-I1 figures from oracle_analysis.json and raw per-step records."""
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
P9I = HERE.parent
OUT = P9I / "plots"
COMP = P9I / "i1_action_consistent_oracle/comparison"
RUNS = Path("/data/citynav_mec/runs/p9_i")
ACTIONS = ("stop", "forward", "turn_left", "turn_right")
COLORS = {"min_latency": "#8c8c8c", "weighted05": "#4C72B0",
          "max_quality": "#C44E52", "DQN": "#1f77b4", "SAC": "#ff7f0e",
          "PPO": "#2ca02c", "TD3": "#9467bd", "DDPG": "#8c564b",
          "weighted05-Oracle": "#55A868", "max_quality-Oracle": "#E377C2"}


def load_steps(ref, mode="replay"):
    for shard in (0, 1):
        p = RUNS / ref / mode / f"shard{shard}/steps.jsonl.gz"
        if not p.exists():
            continue
        with gzip.open(p, "rt") as f:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads((COMP / "oracle_analysis.json").read_text())
    methods = data["methods"]
    front = set(data["pareto_front"])

    # 1) metric bars
    metrics = [("sr", "SR (%)", 100.0), ("spl", "SPL (%)", 100.0),
               ("d_sum_ms", "Cumulative E2E (ms)", 1.0),
               ("latency_regret_mean", "Latency regret (ms)", 1.0)]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=150)
    names = [m["method"] for m in methods]
    for ax, (key, lab, scale) in zip(axes.ravel(), metrics):
        vals = [m[key] * scale for m in methods]
        cols = [COLORS.get(n, "#333333") for n in names]
        bars = ax.bar(range(len(names)), vals, color=cols,
                      edgecolor=["black" if n in front else "none" for n in names])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel(lab); ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.5)
    fig.suptitle("P9-I1: fixed policies, historical DRL and ACML-Oracles "
                 "(2498 Val-Seen)\n(black edge = empirical SR-E2E Pareto front)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "i1_metric_bars.png"); plt.close(fig)

    # 2) SR-E2E scatter
    fig, ax = plt.subplots(figsize=(8, 5.8), dpi=150)
    for m in methods:
        x, y = 100 * m["sr"], m["d_sum_ms"]
        ax.scatter(x, y, s=110, color=COLORS.get(m["method"], "#333"),
                   marker="o" if m["method"] in front else "x",
                   edgecolor="k" if m["method"] in front else "none",
                   zorder=3)
        ax.annotate(m["method"], (x, y), textcoords="offset points",
                    xytext=(5, 5), fontsize=8)
    ax.set_xlabel("SR (%)"); ax.set_ylabel("Cumulative E2E (ms)")
    ax.grid(alpha=0.3)
    ax.set_title("P9-I1: SR vs cumulative E2E (circled/front = non-dominated)")
    fig.tight_layout(); fig.savefig(OUT / "i1_sr_e2e.png"); plt.close(fig)

    # 3) per-step savings and episode savings distributions
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)
    for ref, col in (("weighted05", "#4C72B0"), ("max_quality", "#C44E52")):
        if ref not in data["refs"]:
            continue
        saved = np.asarray([float(s["ref_d_ms"]) - float(s["or_d_ms"])
                            for s in load_steps(ref, "replay")
                            if "or_node" in s], float)
        axes[0].hist(saved, bins=120, range=(0, np.percentile(saved, 99.5)),
                     alpha=0.55, color=col, label=ref, density=True)
        axes[1].hist(saved, bins=np.logspace(-1, np.log10(max(saved.max(), 1)), 80),
                     alpha=0.55, color=col, label=ref, density=True)
        axes[1].set_xscale("log")
        # per-episode savings from merged journal
        er = []
        for shard in (0, 1):
            p = RUNS / ref / "replay" / f"shard{shard}/journal.jsonl"
            if p.exists():
                for line in p.read_text().splitlines():
                    try:
                        er.append(json.loads(line)["savings_ratio"])
                    except Exception:
                        pass
        axes[2].hist(np.asarray(er) * 100, bins=60, alpha=0.55, color=col,
                     label=ref, density=True)
    axes[0].set_xlabel("Per-step latency saving (ms)"); axes[0].set_ylabel("density")
    axes[1].set_xlabel("Per-step saving (ms, log)"); axes[1].set_ylabel("density")
    axes[2].set_xlabel("Per-episode saving ratio (%)"); axes[2].set_ylabel("density")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend()
    fig.suptitle("P9-I1: latency savings of the action-consistent oracle "
                 "(fixed-trajectory replay)")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "i1_savings_hist.png"); plt.close(fig)

    # 4) replacement matrix heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    for ax, ref in zip(axes, ("weighted05", "max_quality")):
        if ref not in data["refs"]:
            ax.set_visible(False); continue
        mat = data["refs"][ref]["steps"]["replacement_matrix"]
        types = ["small", "medium", "ts", "tm", "large"]
        M = np.zeros((5, 5))
        for i, a in enumerate(types):
            for j, b in enumerate(types):
                M[i, j] = mat.get(f"{a}|{b}", 0)
        M = M / max(M.sum(), 1)
        im = ax.imshow(M, cmap="viridis")
        ax.set_xticks(range(5)); ax.set_xticklabels(types, rotation=30)
        ax.set_yticks(range(5)); ax.set_yticklabels(types)
        ax.set_xlabel("oracle expert type"); ax.set_ylabel("reference expert type")
        ax.set_title(f"{ref}: expert replacement matrix")
        for i in range(5):
            for j in range(5):
                if M[i, j] >= 0.01:
                    ax.text(j, i, f"{100*M[i,j]:.0f}", ha="center", va="center",
                            color="white" if M[i, j] < 0.3 else "black",
                            fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "i1_replacement_matrix.png"); plt.close(fig)

    # 5) consistent candidate counts + savings by group
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)
    for ref, col in (("weighted05", "#4C72B0"), ("max_quality", "#C44E52")):
        if ref not in data["refs"]:
            continue
        hist = data["refs"][ref]["steps"]["consistent_nodes_hist"]
        ks = sorted(int(k) for k in hist)
        axes[0].plot(ks, [hist[str(k)] for k in ks], "o-", color=col, label=ref)
        grp = data["refs"][ref]["steps"]["saved_unanimous_vs_divergent"]
        axes[1].bar([f"{ref}\n{name}" for name in grp],
                    [grp[name]["mean"] or 0 for name in grp],
                    color=col, alpha=0.7)
        act = data["refs"][ref]["steps"]["saved_by_ref_action"]
        xs = range(len(ACTIONS))
        axes[2].bar([x + (0.2 if ref == "max_quality" else -0.2) for x in xs],
                    [act.get(a, {}).get("mean", 0) for a in ACTIONS],
                    width=0.4, color=col, alpha=0.75, label=ref)
    axes[0].set_xlabel("Number of action-consistent MEC nodes")
    axes[0].set_ylabel("count"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].set_ylabel("Mean saving (ms)"); axes[1].grid(axis="y", alpha=0.3)
    axes[1].tick_params(axis="x", labelsize=7)
    axes[2].set_xticks(range(len(ACTIONS)))
    axes[2].set_xticklabels(ACTIONS, rotation=25); axes[2].set_ylabel("Mean saving (ms)")
    axes[2].legend(); axes[2].grid(axis="y", alpha=0.3)
    fig.suptitle("P9-I1: action-consistent candidate set and savings by state type")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "i1_candidate_savings.png"); plt.close(fig)
    print("plots written to", OUT)


if __name__ == "__main__":
    main()
