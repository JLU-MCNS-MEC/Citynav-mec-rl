#!/usr/bin/env python3
"""Final K7 plots: 9-panel, K6-B/K7 12-panel, per-algorithm comparisons."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/data/citynav_mec/runs/p9_k")
OUT = Path(__file__).resolve().parents[1] / "plots"
DATA = Path(__file__).resolve().parents[1] / "reports/k7_plot_data.csv"
OUT.mkdir(exist_ok=True)
RUNS = {  # label -> history path
    "K6-B": {"dqn": ROOT / "k6/B_dqn/history.jsonl",
             "sac": ROOT / "k6/B_sac/history.jsonl"},
    "K7-A": {"dqn": ROOT / "k7/A_dqn/history.jsonl",
             "sac": ROOT / "k7/A_sac/history.jsonl"},
    "K7-B": {"dqn": ROOT / "k7/B_dqn/history.jsonl",
             "sac": ROOT / "k7/B_sac/history.jsonl"},
    "K7-C": {"dqn": ROOT / "k7/C_dqn/history.jsonl",
             "sac": ROOT / "k7/C_sac/history.jsonl"},
}
ALGO_COL = {"dqn": "#2a78d6", "sac": "#eb6834"}
MECH_COL = {"K6-B": "#6b6b6b", "K7-A": "#2a78d6", "K7-B": "#eb6834",
            "K7-C": "#1b9e77"}
MECH = {"K7-A": "fixed scale", "K7-B": "success terminal",
        "K7-C": "success gated"}


def load(p):
    if not p.exists():
        return None
    rs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    if not rs:
        return None
    ep = np.array([r["episode"] for r in rs], float)
    rew = np.array([r["reward"] for r in rs], float)
    sr = np.array([1.0 if r["success"] else 0.0 for r in rs])
    e2e = np.array([r["d_sum_ms"] for r in rs], float)
    reg = np.array([r.get("latency_regret_mean") or 0.0 for r in rs], float)
    ref = np.array([r.get("ref_reward", 0.0) for r in rs], float)
    se2e = np.array([r["d_sum_ms"] if r["success"] else np.nan for r in rs])
    return {"ep": ep, "rew": rew, "sr": sr, "e2e": e2e, "reg": reg,
            "ref": ref, "se2e": se2e, "rows": rs}


def m100(y, w=100):
    y = np.asarray(y, float)
    if np.isnan(y).any():
        v = np.nan_to_num(y, nan=0.0)
        c = np.cumsum(np.r_[0.0, v]); k = np.cumsum(np.r_[0, (~np.isnan(y)).astype(int)])
        i = np.arange(1, len(y) + 1); lo = np.maximum(1, i - w + 1)
        n = k[i] - k[lo - 1]
        return np.where(n > 0, (c[i] - c[lo - 1]) / np.maximum(n, 1), np.nan)
    c = np.cumsum(np.r_[0.0, y]); i = np.arange(1, len(y) + 1)
    lo = np.maximum(1, i - w + 1)
    return (c[i] - c[lo - 1]) / (i - lo + 1)


def main():
    d = {(lab, a): load(p) for lab, ps in RUNS.items() for a, p in ps.items()}
    # Plot data
    with DATA.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "algo", "episode", "reward_ma100", "sr_ma100",
                    "e2e_ma100", "regret_ma100", "ref_ma100", "e2e_succ_ma100"])
        for (lab, a), v in d.items():
            if v is None:
                continue
            r, s, e, g, rf, se = (m100(v[k]) for k in
                                  ("rew", "sr", "e2e", "reg", "ref", "se2e"))
            for i in range(len(v["ep"])):
                w.writerow([lab, a.upper(), int(v["ep"][i]), r[i], s[i], e[i],
                            g[i], rf[i], se[i]])
    # 9-panel K7
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), sharex=True)
    fig.patch.set_facecolor("#fcfcfb")
    titles = ["Actual reward MA100", "Success rate MA100",
              "Cumulative E2E MA100 (ms)"]
    keys = ["rew", "sr", "e2e"]
    letters = "abcdefghi"; k = 0
    for row in range(3):
        ydata = []
        for g in ("A", "B", "C"):
            for a in ("dqn", "sac"):
                v = d.get((f"K7-{g}", a))
                if v is not None:
                    ydata.append(m100(v[keys[row]]))
        allv = np.concatenate([y for y in ydata if len(y)]) if ydata else np.array([0])
        lo, hi = np.nanmin(allv), np.nanmax(allv)
        pad = 0.05 * (hi - lo if hi > lo else 1.0)
        for col, g in enumerate(("A", "B", "C")):
            ax = axes[row, col]; k += 1
            for a in ("dqn", "sac"):
                v = d.get((f"K7-{g}", a))
                if v is None:
                    continue
                ax.plot(v["ep"], m100(v[keys[row]]), color=ALGO_COL[a],
                        lw=1.3, label=a.upper())
            ax.set_xlim(0, 5000)
            if row == 1:
                ax.set_ylim(0, 1)
            else:
                ax.set_ylim(lo - pad, hi + pad)
            ax.set_title(f"({letters[k-1]}) K7-{g} ({MECH[f'K7-{g}']}) "
                         f"{titles[row]}", fontsize=9)
            ax.grid(axis="y", color="#e1e0d9", lw=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 2:
                ax.set_xlabel("Episode")
    axes[0, 0].legend(frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "k7_ma100_9panel.png", dpi=300)
    fig.savefig(OUT / "k7_ma100_9panel.pdf")
    plt.close(fig)

    # Per-metric 1x3
    for key, name in (("rew", "k7_reward_ma100"), ("sr", "k7_sr_ma100"),
                      ("e2e", "k7_e2e_ma100"), ("reg", "k7_regret_ma100"),
                      ("ref", "k7_reference_reward_ma100")):
        fig, axs = plt.subplots(1, 3, figsize=(15, 4))
        fig.patch.set_facecolor("#fcfcfb")
        for j, g in enumerate(("A", "B", "C")):
            for a in ("dqn", "sac"):
                v = d.get((f"K7-{g}", a))
                if v is None:
                    continue
                axs[j].plot(v["ep"], m100(v[key]), color=ALGO_COL[a], lw=1.1,
                            label=a.upper())
            axs[j].set_title(f"K7-{g} ({MECH[f'K7-{g}']})")
            axs[j].set_xlim(0, 5000)
            if key == "sr":
                axs[j].set_ylim(0, 1)
            axs[j].grid(axis="y", color="#e1e0d9", lw=0.7)
            axs[j].spines[["top", "right"]].set_visible(False)
        axs[0].legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(OUT / f"{name}.png", dpi=300)
        plt.close(fig)

    # K6-B / K7 12-panel
    fig, axes = plt.subplots(3, 4, figsize=(18, 11), sharex=True)
    fig.patch.set_facecolor("#fcfcfb")
    labs = ["K6-B", "K7-A", "K7-B", "K7-C"]
    letters = "abcdefghijkl"
    for row, key in enumerate(("rew", "sr", "e2e")):
        ydata = [m100(d[(lab, a)][key]) for lab in labs for a in ("dqn", "sac")
                 if d.get((lab, a)) is not None]
        allv = np.concatenate(ydata)
        lo, hi = np.nanmin(allv), np.nanmax(allv)
        pad = 0.05 * (hi - lo if hi > lo else 1.0)
        for col, lab in enumerate(labs):
            ax = axes[row, col]
            for a in ("dqn", "sac"):
                v = d.get((lab, a))
                if v is None:
                    continue
                ax.plot(v["ep"], m100(v[key]), color=ALGO_COL[a], lw=1.2,
                        label=a.upper())
            ax.set_xlim(0, 5000)
            if key == "sr":
                ax.set_ylim(0, 1)
            else:
                ax.set_ylim(lo - pad, hi + pad)
            ax.set_title(f"({letters[row*4+col]}) {lab} "
                         f"{['Actual reward','Success rate','E2E'][row]} MA100",
                         fontsize=9)
            ax.grid(axis="y", color="#e1e0d9", lw=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 2:
                ax.set_xlabel("Episode")
    axes[0, 0].legend(frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "k6b_k7_ma100_12panel.png", dpi=300)
    fig.savefig(OUT / "k6b_k7_ma100_12panel.pdf")
    plt.close(fig)

    # Per-algorithm K6-B vs K7-A/B/C (6 panels)
    for a in ("dqn", "sac"):
        fig, axs = plt.subplots(2, 3, figsize=(15, 8))
        fig.patch.set_facecolor("#fcfcfb")
        specs = [("rew", "Actual reward"), ("ref", "Fixed reference reward"),
                 ("sr", "Success rate"), ("e2e", "Cumulative E2E (ms)"),
                 ("se2e", "Success E2E (ms)"), ("reg", "Latency regret (ms)")]
        for ax, (key, title) in zip(axs.flat, specs):
            for lab in labs:
                v = d.get((lab, a))
                if v is None:
                    continue
                ax.plot(v["ep"], m100(v[key]), color=MECH_COL[lab], lw=1.2,
                        label=lab)
            ax.set_title(title, fontsize=10)
            ax.set_xlim(0, 5000)
            if key == "sr":
                ax.set_ylim(0, 1)
            ax.grid(axis="y", color="#e1e0d9", lw=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlabel("Episode")
        axs[0, 0].legend(frameon=False, fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(OUT / f"k6b_k7_{a}_comparison.png", dpi=300)
        plt.close(fig)

    # Success/failure analysis per 500 episodes
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
    fig.patch.set_facecolor("#fcfcfb")
    for lab in labs:
        for a in ("dqn", "sac"):
            v = d.get((lab, a))
            if v is None:
                continue
            rows = v["rows"]
            xs, succ_e2e, fail_e2e, succ_steps = [], [], [], []
            for lo in range(0, len(rows), 500):
                r = rows[lo:lo + 500]
                sc = [x["d_sum_ms"] for x in r if x["success"]]
                fc = [x["d_sum_ms"] for x in r if not x["success"]]
                xs.append(lo + len(r) / 2)
                succ_e2e.append(np.mean(sc) if sc else np.nan)
                fail_e2e.append(np.mean(fc) if fc else np.nan)
                succ_steps.append(np.mean([x["steps"] for x in r if x["success"]])
                                  if sc else np.nan)
            axs[0].plot(xs, succ_e2e, color=MECH_COL[lab], lw=1.2,
                        ls="-" if a == "dqn" else "--", label=f"{lab}-{a.upper()}")
            axs[1].plot(xs, fail_e2e, color=MECH_COL[lab], lw=1.2,
                        ls="-" if a == "dqn" else "--")
            axs[2].plot(xs, succ_steps, color=MECH_COL[lab], lw=1.2,
                        ls="-" if a == "dqn" else "--")
    for ax, title in zip(axs, ["Success task E2E (ms)",
                               "Failure task E2E (ms)",
                               "Success task steps"]):
        ax.set_title(title, fontsize=10); ax.set_xlabel("Episode")
        ax.grid(axis="y", color="#e1e0d9", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "k7_success_failure_analysis.png", dpi=300)
    plt.close(fig)

    # Expert selection distribution per 500 episodes
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    fig.patch.set_facecolor("#fcfcfb")
    types = ["small", "medium", "ts", "tm", "large"]
    cols = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#9d755d"]
    for ax, lab in zip(axes, labs):
        v = d.get((lab, "dqn"))
        rows = v["rows"] if v else []
        xs = list(range(0, len(rows), 500))
        bottoms = np.zeros(len(xs))
        for t, c in zip(types, cols):
            vals = []
            for lo in xs:
                r = rows[lo:lo + 500]
                tot = sum(sum(x["expert_selection"].values()) for x in r) or 1
                vals.append(sum(x["expert_selection"].get(t, 0) for x in r) / tot * 100)
            vals = np.array(vals)
            ax.bar(range(len(xs)), vals, bottom=bottoms, color=c, width=0.75,
                   label=t, edgecolor="#fcfcfb", linewidth=1.0)
            bottoms += vals
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([str(x + 1) for x in xs], rotation=45, fontsize=7)
        ax.set_title(f"{lab} DQN", fontsize=10)
        ax.set_xlabel("Episode window start")
        ax.grid(axis="y", color="#e1e0d9", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Expert selection share (%)")
    axes[-1].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "k7_expert_selection_distribution.png", dpi=300)
    plt.close(fig)
    print("wrote", OUT, "and", DATA)


if __name__ == "__main__":
    main()
