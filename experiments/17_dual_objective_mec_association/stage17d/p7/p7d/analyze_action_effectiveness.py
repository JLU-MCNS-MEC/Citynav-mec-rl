#!/usr/bin/env python3
"""P7-D offline agreement analysis of the five experts on identical states."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
TYPES = ["small", "medium", "ts", "tm", "large"]
ACTIONS = ["Stop", "Forward", "TurnLeft", "TurnRight"]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(HERE))
    args = ap.parse_args()
    src = Path(args.dir)
    out = src / "results"; out.mkdir(exist_ok=True)
    states = [json.loads(x) for x in (src / "states.jsonl").read_text().splitlines()
              if x.strip()]
    meta = json.loads((src / "meta.json").read_text())
    nodes = meta["expert_nodes"]
    A = np.asarray([[s["expert_actions"][k] for k in TYPES] for s in states])
    phase = np.asarray([s["phase"] for s in states])
    n = len(A)
    all_agree = np.mean((A == A[:, :1]).all(1))
    unique = np.asarray([len(set(row)) for row in A])
    pairwise = {}
    for i, a in enumerate(TYPES):
        for j, b in enumerate(TYPES):
            if i < j:
                pairwise[f"{a}|{b}"] = float(np.mean(A[:, i] == A[:, j]))
    bins = [("early", 0, 1 / 3), ("mid", 1 / 3, 2 / 3), ("late", 2 / 3, 1.01)]
    by_phase = {}
    for name, lo, hi in bins:
        m = (phase >= lo) & (phase < hi)
        if m.any():
            by_phase[name] = {"n": int(m.sum()),
                              "all_agree": float(np.mean((A[m] == A[m, :1]).all(1))),
                              "mean_unique": float(unique[m].mean())}
    # same-action latency differences using S1 per-node latency (first 50 dims)
    lat = []
    for s in states:
        s1 = np.asarray(s["s1"])
        per_node = s1[:50].reshape(10, 5)[:, 0] * 400.0
        acts = s["expert_actions"]
        by_action = {}
        for k in TYPES:
            by_action.setdefault(acts[k], []).append(per_node[nodes[k]])
        for a, vals in by_action.items():
            if len(vals) >= 2:
                lat.append(float(max(vals) - min(vals)))
    # plots
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].hist(unique, bins=np.arange(0.5, 6.5, 1), color="#257de0",
                 rwidth=0.8)
    axes[0].set_xticks(range(1, 6))
    axes[0].set_xlabel("number of distinct expert actions")
    axes[0].set_ylabel("states")
    axes[0].set_title("Action diversity per state", loc="left")
    M = np.full((5, 5), np.nan)
    for i, a in enumerate(TYPES):
        for j, b in enumerate(TYPES):
            if i == j:
                continue
            M[i, j] = np.mean(A[:, i] == A[:, j])
    im = axes[1].imshow(M, vmin=0, vmax=1, cmap="Blues")
    axes[1].set_xticks(range(5)); axes[1].set_xticklabels(TYPES)
    axes[1].set_yticks(range(5)); axes[1].set_yticklabels(TYPES)
    for i in range(5):
        for j in range(5):
            if np.isfinite(M[i, j]):
                axes[1].text(j, i, f"{M[i,j]:.2f}", ha="center", va="center",
                             fontsize=7, color="white" if M[i, j] > 0.7 else "#222")
    axes[1].set_title("Pairwise action agreement", loc="left")
    for ax in axes:
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "action_diversity.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    ax.hist(lat, bins=20, color="#00b894")
    ax.set_xlabel("same-action service-latency spread (ms)")
    ax.set_ylabel("state/action groups")
    ax.set_title("Latency spread for equal expert actions", loc="left",
                 fontsize=10.5, fontweight="semibold")
    ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "same_action_latency_spread.png", dpi=200)
    plt.close(fig)
    summary = {"n_states": n, "all_agree": float(all_agree),
               "mean_unique_actions": float(unique.mean()),
               "unique_hist": {int(k): int(v) for k, v in zip(*np.unique(unique, return_counts=True))},
               "pairwise": pairwise, "by_phase": by_phase,
               "same_action_latency_spread_ms": {
                   "n": len(lat), "mean": float(np.mean(lat)) if lat else None,
                   "p95": float(np.percentile(lat, 95)) if lat else None}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
