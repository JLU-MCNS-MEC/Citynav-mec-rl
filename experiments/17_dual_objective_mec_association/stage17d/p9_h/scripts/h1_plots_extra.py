#!/usr/bin/env python3
"""H1 supplementary plots: success/failure conditional latency + expert shares.

Uses the first 4000 episodes of every gate setting (fair budget vs H1).
Rolling window = 500 episodes for conditional means and expert shares.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

P9H = Path(__file__).resolve().parents[1]
P9G = P9H.parent / "p9_g_revised"
OUT = P9H / "plots"
H1RUNS = P9H / "runs"
REF = P9G / "runs"
COLORS = {"dqn": "#1f77b4", "sac": "#ff7f0e"}
GATES = [
    ("G1-C (λ=1)", REF / "G1-C", "--"),
    ("H1-A (λ=0.95)", H1RUNS / "H1-A", ":"),
    ("H1-B (λ=0.90)", H1RUNS / "H1-B", "-."),
    ("G1-E (λ=0)", REF / "G1-E", "-"),
]
EXPERTS = ("small", "medium", "ts", "tm", "large")
EXP_COLORS = {"small": "#4C72B0", "medium": "#55A868", "ts": "#C44E52",
              "tm": "#8172B2", "large": "#CCB974"}
WIN = 500


def load(path, max_ep=4000):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("episode", 0) <= max_ep:
                rows.append(r)
    return rows


def rolling_cond(rows, success_value):
    ep, vals = [], []
    for i in range(len(rows)):
        lo = max(0, i - WIN + 1)
        seg = [r for r in rows[lo:i + 1]
               if bool(r.get("success")) == success_value
               and r.get("d_sum_ms") is not None]
        if len(seg) >= 50:
            ep.append(rows[i]["episode"])
            vals.append(float(np.mean([r["d_sum_ms"] for r in seg])))
    return np.asarray(ep, float), np.asarray(vals, float)


def rolling_shares(rows):
    ep, shares = [], []
    for i in range(len(rows)):
        lo = max(0, i - WIN + 1)
        counts = {k: 0.0 for k in EXPERTS}
        for r in rows[lo:i + 1]:
            es = r.get("expert_selection") or {}
            for k in EXPERTS:
                counts[k] += float(es.get(k, 0))
        tot = sum(counts.values())
        if tot > 0:
            ep.append(rows[i]["episode"])
            shares.append([counts[k] / tot for k in EXPERTS])
    return np.asarray(ep, float), np.asarray(shares, float)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # 1) success/failure conditional cumulative E2E
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=160, sharex=True)
    for c, algo in enumerate(("dqn", "sac")):
        for r, (sval, slab) in enumerate(((True, "success"),
                                          (False, "failure"))):
            ax = axes[r][c]
            for name, base, ls in GATES:
                rows = load(base / algo / "history.jsonl")
                if not rows:
                    continue
                ep, v = rolling_cond(rows, sval)
                ax.plot(ep, v, color=COLORS[algo], ls=ls, lw=1.3, label=name)
            ax.set_ylabel(f"{slab} conditional E2E (ms)")
            ax.set_xlabel("Episode")
            ax.grid(alpha=0.3)
            ax.set_title(f"{algo.upper()} — {slab}")
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("P9-H1: success/failure conditional cumulative E2E "
                 f"(rolling {WIN} episodes, first 4000)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "h1_cond_latency.png")
    plt.close(fig)

    # 2) expert selection shares
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), dpi=160, sharex=True,
                             sharey=True)
    for r, algo in enumerate(("dqn", "sac")):
        for c, (name, base, _ls) in enumerate(GATES):
            ax = axes[r][c]
            rows = load(base / algo / "history.jsonl")
            if not rows:
                ax.set_visible(False)
                continue
            ep, sh = rolling_shares(rows)
            ax.stackplot(ep, sh[:, 0], sh[:, 1], sh[:, 2], sh[:, 3],
                         sh[:, 4], labels=list(EXPERTS),
                         colors=[EXP_COLORS[k] for k in EXPERTS], alpha=0.9)
            ax.set_title(f"{algo.upper()} — {name}", fontsize=9)
            ax.set_ylim(0, 1)
            ax.set_xlim(0, 4000)
            ax.set_xlabel("Episode")
            if c == 0:
                ax.set_ylabel("expert share")
    handles = [plt.Rectangle((0, 0), 1, 1, color=EXP_COLORS[k])
               for k in EXPERTS]
    fig.legend(handles, list(EXPERTS), loc="upper center", ncol=5,
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle(f"P9-H1: expert selection shares (rolling {WIN}, first 4000)",
                 y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(OUT / "h1_expert_share.png")
    plt.close(fig)
    print("wrote", OUT / "h1_cond_latency.png", OUT / "h1_expert_share.png")


if __name__ == "__main__":
    main()
