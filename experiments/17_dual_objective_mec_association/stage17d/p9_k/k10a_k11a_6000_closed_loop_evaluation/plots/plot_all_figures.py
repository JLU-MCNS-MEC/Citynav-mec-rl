#!/usr/bin/env python3
"""Reproducible generation of all 7 required figures (PNG >=300dpi + vector PDF)
from source CSVs in plots/source/.  Run from any cwd with python -I."""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = HERE / "source"
OUT = HERE
DATA = ROOT / "data"

GROUPS = ["K10-A", "K11-A"]
DRL_ORDER = ["DQN", "DDQN", "Dueling DQN", "PPO", "SAC", "TD3", "DDPG"]
FIXED_ORDER = ["Min-Latency", "Max-Quality-SR", "RAGA-SR", "RAGA-F1"]
ALL_ORDER = DRL_ORDER + FIXED_ORDER
COLORS = {
    "DQN": "#1f77b4", "DDQN": "#08306b", "Dueling DQN": "#6baed6",
    "PPO": "#d62728", "SAC": "#ff7f0e", "TD3": "#9467bd", "DDPG": "#2ca02c",
    "Min-Latency": "#9e9e9e", "Max-Quality-SR": "#8b9daf",
    "RAGA-SR": "#607d8b", "RAGA-F1": "#37474f",
}
HATCH = {"Min-Latency": "//", "Max-Quality-SR": "\\\\", "RAGA-SR": "xx", "RAGA-F1": ".."}
STRATEGY_KEY = {
    "DQN": "dqn", "DDQN": "ddqn", "Dueling DQN": "dueling_dqn",
    "PPO": "ppo", "SAC": "sac", "TD3": "td3", "DDPG": "ddpg",
    "Min-Latency": "min_latency", "Max-Quality-SR": "max_quality_sr",
    "RAGA-SR": "raga_sr", "RAGA-F1": "raga_f1",
}
KEY_STRATEGY = {v: k for k, v in STRATEGY_KEY.items()}


def read_csv(name):
    p = SRC / name
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    if x is None or x == "" or x == "None":
        return None
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def save(fig, stem, dpi=320):
    fig.savefig(OUT / f"{stem}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def alg_legend(ax_or_fig, algos=ALL_ORDER, ncol=6, loc="upper center", bbox=None, fontsize=10):
    handles = []
    for a in algos:
        handles.append(Patch(facecolor=COLORS[a], edgecolor="#263238" if a in FIXED_ORDER else COLORS[a],
                             hatch=HATCH.get(a, ""), linewidth=0.7, label=a))
    if hasattr(ax_or_fig, "legend") and not hasattr(ax_or_fig, "suptitle"):
        return ax_or_fig.legend(handles=handles, ncol=ncol, loc=loc, bbox_to_anchor=bbox, fontsize=fontsize, frameon=False)
    return ax_or_fig.legend(handles=handles, ncol=ncol, loc=loc, bbox_to_anchor=bbox, fontsize=fontsize, frameon=False)


def fig1():
    rows = read_csv("fig1_source.csv")
    metrics = [
        ("avg_original_reward", "Avg Original Reward ↑", "{:.4f}", True),
        ("sr_pct", "SR (%) ↑", "{:.2f}%", True),
        ("success_mean_step_latency_ms", "Successful Mean Step Latency (ms) ↓", "{:.2f}", False),
        ("success_cumulative_latency_ms", "Successful Cumulative Latency (ms) ↓", "{:.1f}", False),
    ]
    vals = {(r["experiment"], r["algorithm"], r["metric"]): fnum(r["value"]) for r in rows}
    # shared metric-axis range across both groups
    ranges = {}
    for mkey, _, _, _ in metrics:
        allv = [vals[(g, a, mkey)] for g in GROUPS for a in ALL_ORDER if vals.get((g, a, mkey)) is not None]
        vmax = max(allv) if allv else 1.0
        ranges[mkey] = (0.0, vmax * 1.28 if vmax > 0 else 1.0)
    fig, axes = plt.subplots(2, 4, figsize=(26, 12.8))
    fig.suptitle("Figure 1. Four core Val-Seen closed-loop metrics (N=2498 tasks; 7 DRL + 4 fixed strategies; horizontal bars; shared value-axis per metric across K10-A/K11-A)",
                 fontsize=14.5, y=0.985)
    ylabels = list(reversed(ALL_ORDER))
    for ri, g in enumerate(GROUPS):
        for ci, (mkey, title, fmt, _) in enumerate(metrics):
            ax = axes[ri, ci]
            ys = np.arange(len(ylabels))
            vv = [vals.get((g, a, mkey)) or 0.0 for a in ylabels]
            colors = [COLORS[a] for a in ylabels]
            hatches = [HATCH.get(a, "") for a in ylabels]
            edges = ["#263238" if a in FIXED_ORDER else COLORS[a] for a in ylabels]
            bars = ax.barh(ys, vv, color=colors, edgecolor=edges, linewidth=0.8, height=0.72)
            for b, h in zip(bars, hatches):
                if h:
                    b.set_hatch(h)
            xmax = ranges[mkey][1]
            ax.set_xlim(*ranges[mkey])
            for y, a in zip(ys, ylabels):
                v = vals.get((g, a, mkey))
                if v is None:
                    txt = "N/A"
                else:
                    txt = fmt.format(v)
                ax.text(v + xmax * 0.012, y, txt, va="center", ha="left", fontsize=8.6, color="#212121")
            ax.set_yticks(ys)
            if ci == 0:
                ax.set_yticklabels(ylabels, fontsize=9.5)
            else:
                ax.set_yticklabels([])
            ax.set_title(f"{g} — {title}" if ci == 0 else title, fontsize=10.8, pad=6)
            ax.set_xlabel("Value", fontsize=8.5)
            ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.55)
            ax.set_axisbelow(True)
            ax.tick_params(axis="x", labelsize=8)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    alg_legend(fig, ALL_ORDER, ncol=11, loc="upper center", bbox=(0.5, 0.948), fontsize=10.5)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.865, bottom=0.06, hspace=0.34, wspace=0.07)
    save(fig, "fig1_four_core_metrics")
    return {"figure": 1, "file_stem": "fig1_four_core_metrics", "panels": "2 rows x 4 cols", "shared_axis_ranges": ranges}


def fig2():
    rows = read_csv("fig2_source.csv")
    metrics = [("swse_x100", "SWSE × 100 ↑", "{:.4f}"),
               ("lcsr_120_pct", "LCSR@120 ms (%) ↑", "{:.2f}%")]
    vals = {(r["experiment"], r["algorithm"], r["metric"]): fnum(r["value"]) for r in rows}
    flags = {(r["experiment"], r["algorithm"], r["metric"]): r for r in rows}
    ranges = {}
    for mkey, _, _ in metrics:
        allv = [vals[(g, a, mkey)] for g in GROUPS for a in ALL_ORDER if vals.get((g, a, mkey)) is not None]
        vmax = max(allv) if allv else 1.0
        ranges[mkey] = (0.0, vmax * 1.55 if vmax > 0 else 1.0)
    fig, axes = plt.subplots(2, 2, figsize=(18, 12.5))
    fig.suptitle("Figure 2. SWSE and LCSR@120 (N=2498; 11 strategies per group; ★ overall highest, ◆ best DRL, ▲ best fixed)",
                 fontsize=14.5, y=0.985)
    ylabels = list(reversed(ALL_ORDER))
    for ri, g in enumerate(GROUPS):
        for ci, (mkey, title, fmt) in enumerate(metrics):
            ax = axes[ri, ci]
            ys = np.arange(len(ylabels))
            vv = [vals.get((g, a, mkey)) or 0.0 for a in ylabels]
            colors = [COLORS[a] for a in ylabels]
            edges = ["#263238" if a in FIXED_ORDER else COLORS[a] for a in ylabels]
            bars = ax.barh(ys, vv, color=colors, edgecolor=edges, linewidth=0.8, height=0.72)
            for b, a in zip(bars, ylabels):
                if a in HATCH:
                    b.set_hatch(HATCH[a])
            xmax = ranges[mkey][1]
            ax.set_xlim(*ranges[mkey])
            for y, a in zip(ys, ylabels):
                v = vals.get((g, a, mkey))
                f = flags.get((g, a, mkey), {})
                tags = []
                marker = ""
                if str(f.get("is_overall_highest")).lower() == "true":
                    marker = "★"
                    tags.append("overall highest")
                if str(f.get("is_best_drl")).lower() == "true":
                    if not marker:
                        marker = "◆"
                    tags.append("best DRL")
                if str(f.get("is_best_fixed")).lower() == "true":
                    if not marker:
                        marker = "▲"
                    elif marker == "★":
                        marker = "★▲"
                    tags.append("best fixed")
                txt = fmt.format(v) if v is not None else "N/A"
                if tags:
                    txt += "  " + " ".join(tags)
                ax.text((v or 0.0) + xmax * 0.01, y, txt, va="center", ha="left", fontsize=8.6, color="#212121")
                if marker:
                    ax.text(max((v or 0.0) - xmax * 0.015, 0.5), y, marker, va="center", ha="left",
                            fontsize=10.5, color="black", fontweight="bold")
            ax.set_yticks(ys)
            if ci == 0:
                ax.set_yticklabels(ylabels, fontsize=10)
            else:
                ax.set_yticklabels([])
            ax.set_title(f"{g} — {title}" if ci == 0 else title, fontsize=11.5, pad=6)
            ax.set_xlabel("Value", fontsize=9)
            ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.55)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    alg_legend(fig, ALL_ORDER, ncol=11, loc="upper center", bbox=(0.5, 0.948), fontsize=10.5)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.87, bottom=0.06, hspace=0.30, wspace=0.08)
    save(fig, "fig2_swse_lcsr120")
    return {"figure": 2, "file_stem": "fig2_swse_lcsr120", "shared_axis_ranges": ranges}


def fig3():
    rows = read_csv("fig3_lcsr_curves.csv")
    data = defaultdict(list)
    for r in rows:
        tau = fnum(r["tau_ms"]); v = fnum(r["lcsr_pct"])
        if tau is None or v is None:
            continue
        data[(r["experiment"], r["algorithm"])].append((tau, v))
    ymax = max(v for vals in data.values() for _, v in vals)
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.6), sharey=True)
    fig.suptitle("Figure 3. LCSR(τ) full curve vs per-step latency budget (0–400 ms; denominator always N=2498; dashed line = 120 ms)",
                 fontsize=13.5, y=0.985)
    for ax, g in zip(axes, GROUPS):
        for a in ALL_ORDER:
            vals = sorted(data.get((g, a), []))
            if not vals:
                continue
            xs = [x for x, _ in vals]; ys = [y for _, y in vals]
            ls = "-" if a in DRL_ORDER else ("--" if a in ("Min-Latency", "Max-Quality-SR") else "-.")
            lw = 1.7 if a in DRL_ORDER else 1.5
            ax.plot(xs, ys, label=a, color=COLORS[a], linestyle=ls, linewidth=lw)
        ax.axvline(120, color="#424242", linestyle="--", linewidth=1.2)
        ax.text(121, ymax * 0.08, "120 ms", fontsize=8.5, color="#424242")
        ax.set_xlim(0, 400)
        ax.set_ylim(0, ymax * 1.06)
        ax.set_title(g, fontsize=12)
        ax.set_xlabel("Latency budget τ (ms, per-task average single-step latency)", fontsize=10)
        ax.grid(linestyle=":", linewidth=0.5, alpha=0.55)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("LCSR(τ) (%)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.015), fontsize=9, frameon=False)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.90, bottom=0.16, wspace=0.08)
    save(fig, "fig3_lcsr_latency_budget_curves")
    return {"figure": 3, "file_stem": "fig3_lcsr_latency_budget_curves"}


def fig4():
    rows = read_csv("fig4_pareto_source.csv")
    bnd = read_csv("fig4_fixed_mixture_boundary_source.csv")
    fig, axes = plt.subplots(1, 2, figsize=(19, 8.2))
    fig.suptitle("Figure 4. Pareto trade-off: successful mean step latency (x) vs SR% (y), with non-dominated frontier and fixed-policy random mixture reference",
                 fontsize=13.5, y=0.985)
    for ax, g in zip(axes, GROUPS):
        pts = [r for r in rows if r["experiment"] == g]
        # fixed mixture boundary
        bp = []
        for r in bnd:
            if r["experiment"] != g:
                continue
            x = fnum(r["l_mix_ms"]); y = fnum(r["sr_pct"])
            if x is not None and y is not None:
                bp.append((x, y))
        bp.sort()
        if bp:
            ax.plot([x for x, _ in bp], [y for _, y in bp], color="#212121", linestyle="--", linewidth=1.6,
                    label="Fixed-policy random mixture reference boundary", zorder=2)
        # Pareto frontier staircase (non-dominated points sorted by latency ascending -> SR ascending)
        front = sorted([r for r in pts if str(r["pareto_frontier"]).lower() == "true"],
                       key=lambda r: fnum(r["l_succ_ms"]))
        if front:
            fx = [fnum(r["l_succ_ms"]) for r in front]; fy = [fnum(r["sr_pct"]) for r in front]
            ax.plot(fx, fy, color="#616161", linestyle="-", linewidth=1.2, alpha=0.8, label="Non-dominated frontier")
        # scatter
        for r in pts:
            alg = r["algorithm"]
            x = fnum(r["l_succ_ms"]); y = fnum(r["sr_pct"])
            if x is None or y is None:
                continue
            is_f = alg in FIXED_ORDER
            marker = "s" if is_f else "o"
            ax.scatter([x], [y], s=105, marker=marker, color=COLORS[alg],
                       edgecolor="#263238" if is_f else COLORS[alg], linewidth=1.0, zorder=5)
        # non-overlapping-ish labels with deterministic offset rotation
        offsets = [(7, 6), (7, -12), (-7, 7), (-7, -12), (9, 16), (9, -22), (-9, 16), (-9, -22),
                   (14, 0), (-14, 0), (0, 11), (0, -15), (16, 9), (-16, -9)]
        for i, r in enumerate(sorted(pts, key=lambda z: (fnum(z["sr_pct"]), fnum(z["l_succ_ms"])))):
            alg = r["algorithm"]; x = fnum(r["l_succ_ms"]); y = fnum(r["sr_pct"])
            if x is None or y is None:
                continue
            dx, dy = offsets[i % len(offsets)]
            # annotate with bbox
            ax.annotate(alg, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.4,
                        color="#212121", ha="left" if dx >= 0 else "right",
                        va="bottom" if dy >= 0 else "top",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.72), zorder=8)
        ax.set_xlabel("Successful Mean Step Latency L_succ (ms) ↓", fontsize=10.5)
        ax.set_ylabel("SR (%) ↑", fontsize=10.5)
        ax.set_title(f"{g} — Pareto (7 DRL + 4 fixed)", fontsize=11.5)
        ax.grid(linestyle=":", linewidth=0.5, alpha=0.55)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    # add algorithm legend below
    alg_handles = []
    for a in ALL_ORDER:
        alg_handles.append(Line2D([0], [0], marker="s" if a in FIXED_ORDER else "o", color="none",
                                  markerfacecolor=COLORS[a], markeredgecolor="#263238" if a in FIXED_ORDER else COLORS[a],
                                  markersize=9, label=a))
    fig.legend(handles=alg_handles + [Line2D([0], [0], color="#212121", linestyle="--", linewidth=1.5, label="Fixed-policy random mixture boundary"),
                                      Line2D([0], [0], color="#616161", linestyle="-", linewidth=1.2, label="Non-dominated frontier")],
               ncol=7, loc="lower center", bbox_to_anchor=(0.5, -0.045), fontsize=8.9, frameon=False)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.89, bottom=0.18, wspace=0.13)
    save(fig, "fig4_pareto_tradeoff_fixed_mixture")
    return {"figure": 4, "file_stem": "fig4_pareto_tradeoff_fixed_mixture"}


def fig5():
    rows = read_csv("fig5_reward_decomposition_source.csv")
    vals = {(r["experiment"], r["algorithm"]): (fnum(r["reward_success_contrib"]), fnum(r["reward_failure_contrib"]),
                                                fnum(r["avg_reward"])) for r in rows}
    maxv = max((a or 0) + (b or 0) for a, b, _ in vals.values())
    fig, axes = plt.subplots(1, 2, figsize=(19, 8.2), sharex=True)
    fig.suptitle("Figure 5. Reward contribution decomposition: success vs failure (1/N Σ S_i R_i + 1/N Σ (1−S_i) R_i = R_avg; N=2498)",
                 fontsize=13.3, y=0.985)
    ylabels = list(reversed(ALL_ORDER))
    ys = np.arange(len(ylabels))
    for ax, g in zip(axes, GROUPS):
        succ = [vals[(g, a)][0] for a in ylabels]
        fail = [vals[(g, a)][1] for a in ylabels]
        tot = [vals[(g, a)][2] for a in ylabels]
        ax.barh(ys, succ, color="#4c78a8", edgecolor="#263238", linewidth=0.5, height=0.72, label="R_success_contrib (=SWSE)")
        ax.barh(ys, fail, left=succ, color="#f58518", edgecolor="#263238", linewidth=0.5, height=0.72, label="R_failure_contrib")
        ax.set_xlim(0, maxv * 1.30)
        for y, a, s, f, t in zip(ys, ylabels, succ, fail, tot):
            ax.text(t + maxv * 0.015, y, f"total {t:.4f}", va="center", ha="left", fontsize=8.6, color="#212121")
        ax.set_yticks(ys)
        ax.set_yticklabels(ylabels if g == GROUPS[0] else [], fontsize=9.8)
        ax.set_title(f"{g} — stacked reward contributions", fontsize=11.5)
        ax.set_xlabel("Contribution to mean reward (R_avg)", fontsize=10)
        ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.55)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    # shared bars need same ylabels; use first axis labels for second too
    axes[1].set_yticks(ys); axes[1].set_yticklabels(ylabels, fontsize=9.8)
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.90, bottom=0.10, wspace=0.10)
    save(fig, "fig5_reward_contribution_decomposition")
    return {"figure": 5, "file_stem": "fig5_reward_contribution_decomposition"}


def fig6():
    rows = read_csv("fig6_dev300_screening_source.csv")
    by = defaultdict(list)
    for r in rows:
        by[(r["experiment"], r["algorithm"])].append(r)
    exp_alg_vals = {}
    for r in rows:
        exp_alg_vals.setdefault((r["experiment"], r["algorithm"]), []).append(r)
    yall = [fnum(r["dev300_avg_reward"]) for r in rows if fnum(r["dev300_avg_reward"]) is not None]
    ymin, ymax = min(yall), max(yall)
    pad = (ymax - ymin) * 0.10 if ymax > ymin else 0.05
    fig, axes = plt.subplots(1, 2, figsize=(17, 8.0), sharey=True)
    fig.suptitle("Figure 6. Dev-300 C1 checkpoint re-screening (Ep 1000–6000, 11 candidates per algorithm; y = Dev-300 mean original reward; selected C1 marked ★)",
                 fontsize=13.2, y=0.985)
    for ax, g in zip(axes, GROUPS):
        for a in DRL_ORDER:
            pts = sorted(exp_alg_vals.get((g, a), []), key=lambda r: int(r["episode"]))
            if not pts:
                continue
            xs = [int(r["episode"]) for r in pts]
            ys = [fnum(r["dev300_avg_reward"]) for r in pts]
            ax.plot(xs, ys, marker="o", markersize=4.2, linewidth=1.6, color=COLORS[a], label=a)
            for r, x, y in zip(pts, xs, ys):
                if str(r["is_selected_c1"]).lower() == "true":
                    ax.scatter([x], [y], marker="*", s=300, color=COLORS[a], edgecolor="black", linewidth=0.9, zorder=10)
                    ax.annotate(f"{a}\nep{x}\n{y:.4f}", (x, y), xytext=(8, 8), textcoords="offset points",
                                fontsize=7.8, color="#111111",
                                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#555555", lw=0.5, alpha=0.9), zorder=11)
        ax.set_xlim(900, 6100)
        ax.set_ylim(ymin - pad, ymax + pad)
        ax.set_xticks([1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000])
        ax.tick_params(axis="x", rotation=30, labelsize=8.5)
        ax.set_xlabel("Candidate checkpoint episode (max allowed = 6000)", fontsize=10)
        ax.set_title(g, fontsize=12)
        ax.grid(linestyle=":", linewidth=0.5, alpha=0.55)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Dev-300 mean original reward J_C1", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=7, loc="lower center", bbox_to_anchor=(0.5, -0.025), fontsize=9.5, frameon=False)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.89, bottom=0.19, wspace=0.08)
    save(fig, "fig6_dev300_checkpoint_screening")
    return {"figure": 6, "file_stem": "fig6_dev300_checkpoint_screening"}


def fig7():
    rows = read_csv("fig7_training_m100_source.csv")
    bounds = json.loads((DATA / "fig7_bounds.json").read_text())
    # shared axis bounds across both groups (real data, no truncation)
    rmin, rmax = bounds["reward_m100_min"], bounds["reward_m100_max"]
    rpad = (rmax - rmin) * 0.05 if rmax > rmin else 0.02
    lmin, lmax = bounds["latency_m100_ms_min"], bounds["latency_m100_ms_max"]
    lpad = (lmax - lmin) * 0.05 if lmax > lmin else 5.0
    smin, smax = bounds["sr_m100_pct_min"], bounds["sr_m100_pct_max"]
    spad = (smax - smin) * 0.05 if smax > smin else 5.0
    data = defaultdict(lambda: defaultdict(list))
    for r in rows:
        g = r["experiment"]; a = r["algorithm"]; ep = int(r["episode"])
        data[(g, a)]["ep"].append(ep)
        data[(g, a)]["reward_m100"].append(fnum(r["reward_m100"]))
        data[(g, a)]["sr_m100_pct"].append(fnum(r["sr_m100_pct"]))
        data[(g, a)]["latency_m100_ms"].append(fnum(r["latency_m100_ms"]))
    cols = [("reward_m100", "Original Reward M100", (rmin - rpad, rmax + rpad)),
            ("sr_m100_pct", "SR M100 (%)", (max(0.0, smin - spad), min(100.0, smax + spad))),
            ("latency_m100_ms", "Successful Mean Step Latency M100 (ms)", (max(0.0, lmin - lpad), lmax + lpad))]
    fig, axes = plt.subplots(2, 3, figsize=(22, 11.5), sharex=True)
    fig.suptitle("Figure 7. Training M100 curves (Episodes 1–6000; exact sliding window [max(1,e−99),e]; 7 DRL; latency M100 only successful episodes in window; shared real-data y-axis, no truncation)",
                 fontsize=13.2, y=0.992)
    for ri, g in enumerate(GROUPS):
        for ci, (key, title, ylim) in enumerate(cols):
            ax = axes[ri, ci]
            for a in DRL_ORDER:
                d = data.get((g, a))
                if not d:
                    continue
                xs = np.array(d["ep"], dtype=float)
                ys = np.array([np.nan if v is None else v for v in d[key]], dtype=float)
                ax.plot(xs, ys, color=COLORS[a], linewidth=1.0, label=a, alpha=0.95)
            ax.set_xlim(1, 6000)
            ax.set_ylim(*ylim)
            ax.set_title(f"{g} — {title}" if ri == 0 else title, fontsize=10.8)
            ax.set_xlabel("Episode", fontsize=9)
            if ci == 0:
                ax.set_ylabel("M100 value", fontsize=9)
            ax.grid(linestyle=":", linewidth=0.45, alpha=0.55)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    handles = [Line2D([0], [0], color=COLORS[a], linewidth=1.6, label=a) for a in DRL_ORDER]
    fig.legend(handles=handles, ncol=7, loc="upper center", bbox_to_anchor=(0.5, 0.965), fontsize=10.5, frameon=False)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.89, bottom=0.07, hspace=0.28, wspace=0.10)
    save(fig, "fig7_training_m100_curves")
    return {"figure": 7, "file_stem": "fig7_training_m100_curves", "shared_y_bounds": {
        "reward_m100": [rmin - rpad, rmax + rpad], "sr_m100_pct": [max(0.0, smin - spad), min(100.0, smax + spad)],
        "latency_m100_ms": [max(0.0, lmin - lpad), lmax + lpad]}}


def main():
    manifest = []
    for fn in (fig1, fig2, fig3, fig4, fig5, fig6, fig7):
        info = fn()
        stem = info["file_stem"]
        png = OUT / f"{stem}.png"; pdf = OUT / f"{stem}.pdf"
        info.update({"png": str(png.relative_to(ROOT)), "pdf": str(pdf.relative_to(ROOT)),
                     "png_bytes": png.stat().st_size, "pdf_bytes": pdf.stat().st_size,
                     "png_sha256": __import__("hashlib").sha256(png.read_bytes()).hexdigest(),
                     "pdf_sha256": __import__("hashlib").sha256(pdf.read_bytes()).hexdigest()})
        manifest.append(info)
    (OUT / "plots_manifest.json").write_text(json.dumps({"schema": "k10a_k11a_6000_plots_manifest_v1",
                                                        "generated_at": __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                                        "dpi": 320, "figures": manifest}, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"ok": True, "figures": [m["file_stem"] for m in manifest]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
