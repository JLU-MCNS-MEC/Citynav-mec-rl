#!/usr/bin/env python3
"""All figures for K11-A-NetSize (8 required figures + zoom/full-range variants).

All curves solid lines, no extra smoothing, white background; reward main y
0.5-1.0, SR 0-100%, latency unified real range; x 0-4000. Every figure saved
as PNG >=300dpi + PDF + source CSV, with reproducible script + manifest.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ns_common as ns

ROOT = ns.ROOT
DATA = ns.DATA
PLOTS = ns.PLOTS
SRC = PLOTS / "source"
PLOTS.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
DPI = 320
ALGOS = ["ddqn", "ddpg", "td3", "sac"]
ALGO_LABEL = {"ddqn": "DDQN", "ddpg": "DDPG", "td3": "TD3", "sac": "SAC"}
ALGO_COLOR = {"ddqn": "#9467bd", "ddpg": "#1f77b4", "td3": "#ff7f0e", "sac": "#2ca02c"}
ALGO_MARKER = {"ddqn": "o", "ddpg": "s", "td3": "^", "sac": "D"}
STRUCTS = ["baseline_256_256", "hidden_128_128", "hidden_256_128"]
STRUCT_LABEL = {"baseline_256_256": "[256,256]", "hidden_128_128": "[128,128]", "hidden_256_128": "[256,128]"}
STRUCT_COLOR = {"baseline_256_256": "#1f77b4", "hidden_128_128": "#ff7f0e", "hidden_256_128": "#2ca02c"}
STRUCT_MARKER = {"baseline_256_256": "o", "hidden_128_128": "s", "hidden_256_128": "^"}
# 12 distinct colors for Fig5/zoom big plot: algorithm hue family, dark->light by structure order
FIG5_COLOR = {
    ("ddqn", "baseline_256_256"): "#4b2e83", ("ddqn", "hidden_128_128"): "#9467bd", ("ddqn", "hidden_256_128"): "#c5b0d5",
    ("ddpg", "baseline_256_256"): "#08306b", ("ddpg", "hidden_128_128"): "#2171b5", ("ddpg", "hidden_256_128"): "#9ecae1",
    ("td3", "baseline_256_256"): "#8c2d04", ("td3", "hidden_128_128"): "#ff7f0e", ("td3", "hidden_256_128"): "#fdae6b",
    ("sac", "baseline_256_256"): "#005a32", ("sac", "hidden_128_128"): "#2ca02c", ("sac", "hidden_256_128"): "#a1d99b",
}
STRUCT_ORDER = [(a, s) for a in ALGOS for s in STRUCTS]


def read_csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fnum(x, default=None):
    try:
        if x is None or str(x).strip() in ("", "None", "nan", "NaN"):
            return default
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#555555"); ax.spines["bottom"].set_color("#555555")
    ax.tick_params(colors="#333333", labelsize=8.5)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#dddddd", linewidth=0.6, alpha=0.8)
        ax.set_axisbelow(True)


def save_fig(fig, stem):
    png = PLOTS / f"{stem}.png"; pdf = PLOTS / f"{stem}.pdf"
    fig.savefig(png, dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(png), str(pdf)


def load_curves():
    rows = read_csv(DATA / "m100_curves_all12.csv")
    out = {}
    for r in rows:
        key = (r["structure"], r["algorithm"])
        out.setdefault(key, []).append({
            "episode": int(r["episode"]),
            "reward_m100": fnum(r.get("reward_m100")),
            "sr_pct_m100": fnum(r.get("sr_pct_m100")),
            "l_succ_m100_ms": fnum(r.get("l_succ_m100_ms")),
        })
    for k in out:
        out[k].sort(key=lambda x: x["episode"])
    return out


def lat_limits(curves):
    vals = [r["l_succ_m100_ms"] for v in curves.values() for r in v if r["l_succ_m100_ms"] is not None]
    if not vals:
        return 0.0, 1.0
    lo, hi = min(vals), max(vals)
    pad = max(5.0, (hi - lo) * 0.08)
    return max(0.0, lo - pad), hi + pad


def reward_limits_real(curves):
    vals = [r["reward_m100"] for v in curves.values() for r in v if r["reward_m100"] is not None]
    return (min(vals), max(vals)) if vals else (0.5, 1.0)


def source_copy(rows, filename, cols=None):
    p = SRC / filename
    ns.write_csv(p, rows, cols)
    return str(p)


def plot_fig1(curves, lat_lim):
    rows = read_csv(DATA / "m100_curves_all12.csv")
    src = source_copy(rows, "fig1_three_structures_3x3_m100.csv")
    fig, axes = plt.subplots(3, 3, figsize=(18.5, 12.2), sharex=True)
    for i, st in enumerate(STRUCTS):
        for j, (field, ylab, title) in enumerate([
            ("reward_m100", "Reward M100", "Episode Reward M100"),
            ("sr_pct_m100", "SR M100 (%)", "Success Rate M100 (%)"),
            ("l_succ_m100_ms", "L_success M100 (ms)", "Successful avg single-step latency M100 (ms)"),
        ]):
            ax = axes[i, j]
            for algo in ALGOS:
                sub = curves[(st, algo)]
                xs = [r["episode"] for r in sub if r[field] is not None]
                ys = [r[field] for r in sub if r[field] is not None]
                ax.plot(xs, ys, color=ALGO_COLOR[algo], linewidth=1.35, linestyle="-", label=ALGO_LABEL[algo], alpha=0.95)
            if field == "reward_m100":
                ax.set_ylim(0.5, 1.0)
            elif field == "sr_pct_m100":
                ax.set_ylim(0, 100)
            else:
                ax.set_ylim(*lat_lim)
            ax.set_xlim(0, 4000); ax.set_xlabel("Episode", fontsize=8.5)
            if i == 0:
                ax.set_title(title, fontsize=10.5, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{STRUCT_LABEL[st]}\n{ylab}", fontsize=9.5)
            style_ax(ax, "y")
    handles = [Line2D([0], [0], color=ALGO_COLOR[a], linewidth=1.8, label=ALGO_LABEL[a]) for a in ALGOS]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Fig. 1  K11-A-NetSize: three network structures × four algorithms (M100 curves; solid lines; no extra smoothing)",
                 fontsize=13.5, fontweight="bold", y=1.012)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    png, pdf = save_fig(fig, "fig1_three_structures_3x3_m100")
    return {"figure": "Fig1", "title": "3 structures x 3 metrics (4 algorithms each) M100 curves",
            "png": png, "pdf": pdf, "source_csv": src, "dpi": DPI,
            "notes": "Rows Original [256,256], [128,128], [256,128]; columns Reward/SR/L_success M100; reward y 0.5-1.0; all solid lines, no extra smoothing."}


def plot_fig2(curves):
    rows = read_csv(DATA / "m100_curves_all12.csv")
    src = source_copy(rows, "fig2_four_algorithms_reward_m100.csv")
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), sharex=True, sharey=True)
    for ax, algo in zip(axes.ravel(), ALGOS):
        for st in STRUCTS:
            sub = curves[(st, algo)]
            xs = [r["episode"] for r in sub if r["reward_m100"] is not None]
            ys = [r["reward_m100"] for r in sub if r["reward_m100"] is not None]
            ax.plot(xs, ys, color=STRUCT_COLOR[st], linewidth=1.45, linestyle="-", label=STRUCT_LABEL[st])
        ax.set_title(f"({chr(97+ALGOS.index(algo))}) {ALGO_LABEL[algo]}", fontsize=11.5, fontweight="bold")
        ax.set_ylim(0.5, 1.0); ax.set_xlim(0, 4000)
        ax.set_xlabel("Episode", fontsize=9.5); ax.set_ylabel("Episode Reward M100", fontsize=9.5)
        style_ax(ax, "y")
    handles = [Line2D([0], [0], color=STRUCT_COLOR[s], linewidth=1.8, label=STRUCT_LABEL[s]) for s in STRUCTS]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Fig. 2  Network structure reward comparison per algorithm (Reward M100; y 0.5–1.0; solid lines)",
                 fontsize=12.8, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    png, pdf = save_fig(fig, "fig2_reward_struct_compare_2x2")
    return {"figure": "Fig2", "title": "4 algorithms x 3 structures Reward M100 2x2",
            "png": png, "pdf": pdf, "source_csv": src, "dpi": DPI}


def plot_fig3(curves):
    rows = read_csv(DATA / "m100_curves_all12.csv")
    src = source_copy(rows, "fig3_four_algorithms_sr_m100.csv")
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), sharex=True, sharey=True)
    for ax, algo in zip(axes.ravel(), ALGOS):
        for st in STRUCTS:
            sub = curves[(st, algo)]
            xs = [r["episode"] for r in sub if r["sr_pct_m100"] is not None]
            ys = [r["sr_pct_m100"] for r in sub if r["sr_pct_m100"] is not None]
            ax.plot(xs, ys, color=STRUCT_COLOR[st], linewidth=1.45, linestyle="-", label=STRUCT_LABEL[st])
        ax.set_title(f"({chr(97+ALGOS.index(algo))}) {ALGO_LABEL[algo]}", fontsize=11.5, fontweight="bold")
        ax.set_ylim(0, 100); ax.set_xlim(0, 4000)
        ax.set_xlabel("Episode", fontsize=9.5); ax.set_ylabel("SR M100 (%)", fontsize=9.5)
        style_ax(ax, "y")
    handles = [Line2D([0], [0], color=STRUCT_COLOR[s], linewidth=1.8, label=STRUCT_LABEL[s]) for s in STRUCTS]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Fig. 3  Network structure SR comparison per algorithm (SR M100; y 0–100%; solid lines)",
                 fontsize=12.8, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    png, pdf = save_fig(fig, "fig3_sr_struct_compare_2x2")
    return {"figure": "Fig3", "title": "4 algorithms x 3 structures SR M100 2x2",
            "png": png, "pdf": pdf, "source_csv": src, "dpi": DPI}


def plot_fig4(curves, lat_lim):
    rows = read_csv(DATA / "m100_curves_all12.csv")
    src = source_copy(rows, "fig4_four_algorithms_latency_m100.csv")
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), sharex=True, sharey=True)
    for ax, algo in zip(axes.ravel(), ALGOS):
        for st in STRUCTS:
            sub = curves[(st, algo)]
            xs = [r["episode"] for r in sub if r["l_succ_m100_ms"] is not None]
            ys = [r["l_succ_m100_ms"] for r in sub if r["l_succ_m100_ms"] is not None]
            ax.plot(xs, ys, color=STRUCT_COLOR[st], linewidth=1.45, linestyle="-", label=STRUCT_LABEL[st])
        ax.set_title(f"({chr(97+ALGOS.index(algo))}) {ALGO_LABEL[algo]}", fontsize=11.5, fontweight="bold")
        ax.set_ylim(*lat_lim); ax.set_xlim(0, 4000)
        ax.set_xlabel("Episode", fontsize=9.5); ax.set_ylabel("Successful avg single-step latency M100 (ms)", fontsize=9.5)
        style_ax(ax, "y")
    handles = [Line2D([0], [0], color=STRUCT_COLOR[s], linewidth=1.8, label=STRUCT_LABEL[s]) for s in STRUCTS]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Fig. 4  Network structure successful single-step latency comparison (M100; unified real y range; solid lines)",
                 fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    png, pdf = save_fig(fig, "fig4_latency_struct_compare_2x2")
    return {"figure": "Fig4", "title": "4 algorithms x 3 structures L_success M100 2x2",
            "png": png, "pdf": pdf, "source_csv": src, "dpi": DPI, "latency_ylim": list(lat_lim)}


def plot_fig5(curves, zoom=False):
    rows = read_csv(DATA / "m100_curves_all12.csv")
    src = source_copy(rows, "fig5_twelve_groups_reward_m100.csv" if not zoom else "fig6c_fig5_reward_zoom.csv")
    fig, ax = plt.subplots(figsize=(23.0, 13.0))
    for algo, st in STRUCT_ORDER:
        sub = curves[(st, algo)]
        xs = [r["episode"] for r in sub if r["reward_m100"] is not None]
        ys = [r["reward_m100"] for r in sub if r["reward_m100"] is not None]
        ax.plot(xs, ys, color=FIG5_COLOR[(algo, st)], linewidth=1.75, linestyle="-",
                label=f"{ALGO_LABEL[algo]}-{STRUCT_LABEL[st][1:-1].replace(',', '-')}")
    if zoom:
        rmin, rmax = reward_limits_real(curves)
        pad = max(0.01, (rmax - rmin) * 0.06)
        ax.set_ylim(rmin - pad, rmax + pad)
        ax.set_title("Fig. 6c  Reward M100 12-group comparison — zoom_reward (same global real-data range; solid lines)", fontsize=16, fontweight="bold")
        stem = "fig6c_fig5_reward_zoom"
    else:
        ax.set_ylim(0.5, 1.0)
        ax.set_title("Fig. 5  Twelve training groups Reward M100 comparison (3 structures × 4 algorithms; y 0.5–1.0; solid lines)", fontsize=16, fontweight="bold")
        stem = "fig5_twelve_groups_reward_m100"
    ax.set_xlim(0, 4000); ax.set_xlabel("Episode", fontsize=13); ax.set_ylabel("Episode Reward M100", fontsize=13)
    # legend grouped by algorithm
    handles, labels = ax.get_legend_handles_labels()
    groups = {}
    for h, lab in zip(handles, labels):
        groups.setdefault(lab.split("-")[0], []).append((h, lab))
    # place 4 group boxes/legends; use single legend with grouped order/blank separators via figure legends
    lg1 = fig.legend([x[0] for x in groups["DDQN"]] + [x[0] for x in groups["DDPG"]],
                     [x[1] for x in groups["DDQN"]] + [x[1] for x in groups["DDPG"]],
                     loc="upper left", bbox_to_anchor=(0.08, 0.985), ncol=2, frameon=False, fontsize=10.5, title="DDQN (purple) / DDPG (blue)")
    lg2 = fig.legend([x[0] for x in groups["TD3"]] + [x[0] for x in groups["SAC"]],
                     [x[1] for x in groups["TD3"]] + [x[1] for x in groups["SAC"]],
                     loc="upper right", bbox_to_anchor=(0.92, 0.985), ncol=2, frameon=False, fontsize=10.5, title="TD3 (orange) / SAC (green)")
    fig.add_artist(lg1); fig.add_artist(lg2)
    style_ax(ax, "y")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    png, pdf = save_fig(fig, stem)
    return {"figure": "Fig6c" if zoom else "Fig5", "title": "12-group Reward M100 big plot" + (" zoom_reward" if zoom else ""),
            "png": png, "pdf": pdf, "source_csv": src, "dpi": DPI}


def plot_fig6a(curves):
    rmin, rmax = reward_limits_real(curves)
    pad = max(0.01, (rmax - rmin) * 0.06)
    rows = read_csv(DATA / "m100_curves_all12.csv")
    src = source_copy(rows, "fig6a_fig1_reward_zoom.csv")
    fig, axes = plt.subplots(3, 1, figsize=(13.5, 11.0), sharex=True, sharey=True)
    for ax, st in zip(axes, STRUCTS):
        for algo in ALGOS:
            sub = curves[(st, algo)]
            xs = [r["episode"] for r in sub if r["reward_m100"] is not None]
            ys = [r["reward_m100"] for r in sub if r["reward_m100"] is not None]
            ax.plot(xs, ys, color=ALGO_COLOR[algo], linewidth=1.35, linestyle="-", label=ALGO_LABEL[algo])
        ax.set_ylim(rmin - pad, rmax + pad); ax.set_xlim(0, 4000)
        ax.set_ylabel(f"{STRUCT_LABEL[st]}\nReward M100", fontsize=9.5); ax.set_xlabel("Episode", fontsize=9)
        style_ax(ax, "y")
    handles = [Line2D([0], [0], color=ALGO_COLOR[a], linewidth=1.8, label=ALGO_LABEL[a]) for a in ALGOS]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"Fig. 6a  Fig.1 reward column zoom_reward (global M100 range {rmin:.4f}–{rmax:.4f}; solid lines)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    png, pdf = save_fig(fig, "fig6a_fig1_reward_zoom")
    return {"figure": "Fig6a", "title": "Fig1 reward-column zoom_reward", "png": png, "pdf": pdf,
            "source_csv": src, "dpi": DPI, "ylim": [rmin - pad, rmax + pad]}


def plot_fig6b(curves):
    rmin, rmax = reward_limits_real(curves)
    pad = max(0.01, (rmax - rmin) * 0.06)
    rows = read_csv(DATA / "m100_curves_all12.csv")
    src = source_copy(rows, "fig6b_fig2_reward_zoom.csv")
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), sharex=True, sharey=True)
    for ax, algo in zip(axes.ravel(), ALGOS):
        for st in STRUCTS:
            sub = curves[(st, algo)]
            xs = [r["episode"] for r in sub if r["reward_m100"] is not None]
            ys = [r["reward_m100"] for r in sub if r["reward_m100"] is not None]
            ax.plot(xs, ys, color=STRUCT_COLOR[st], linewidth=1.45, linestyle="-", label=STRUCT_LABEL[st])
        ax.set_title(f"({chr(97+ALGOS.index(algo))}) {ALGO_LABEL[algo]}", fontsize=11.5, fontweight="bold")
        ax.set_ylim(rmin - pad, rmax + pad); ax.set_xlim(0, 4000)
        ax.set_xlabel("Episode", fontsize=9); ax.set_ylabel("Reward M100 (zoom)", fontsize=9)
        style_ax(ax, "y")
    handles = [Line2D([0], [0], color=STRUCT_COLOR[s], linewidth=1.8, label=STRUCT_LABEL[s]) for s in STRUCTS]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"Fig. 6b  Fig.2 reward comparison zoom_reward (global M100 range {rmin:.4f}–{rmax:.4f}; solid lines)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    png, pdf = save_fig(fig, "fig6b_fig2_reward_zoom")
    return {"figure": "Fig6b", "title": "Fig2 reward zoom_reward", "png": png, "pdf": pdf,
            "source_csv": src, "dpi": DPI, "ylim": [rmin - pad, rmax + pad]}


def plot_fig7():
    rows = read_csv(DATA / "action_heatmap_bins.csv")
    src = source_copy(rows, "fig7_action_heatmap_bins.csv")
    bins = sorted(set(int(r["bin_start"]) for r in rows))
    fig, axes = plt.subplots(3, 4, figsize=(18.0, 9.6), sharex=True, sharey=True)
    im = None
    cmap = plt.get_cmap("viridis").copy(); cmap.set_bad(color="#dddddd")
    for i, st in enumerate(STRUCTS):
        for j, algo in enumerate(ALGOS):
            ax = axes[i, j]
            mat = np.full((10, len(bins)), np.nan)
            for r in rows:
                if r["structure"] == st and r["algorithm"] == algo:
                    b = int(r["bin_start"]); node = int(r["mec_node"]); sh = fnum(r.get("share"))
                    if sh is not None:
                        mat[node, bins.index(b)] = sh
            im = ax.imshow(mat, aspect="auto", origin="lower", cmap=cmap, vmin=0.0, vmax=1.0,
                           extent=[bins[0], bins[-1] + 100, -0.5, 9.5], interpolation="nearest")
            ax.set_title(f"{ALGO_LABEL[algo]}", fontsize=10.5, fontweight="bold")
            if i == 2:
                ax.set_xlabel("Episode (100-ep bins)", fontsize=8.5)
            if j == 0:
                ax.set_ylabel(f"{STRUCT_LABEL[st]}\nMEC node id", fontsize=9.5)
            ax.set_yticks(range(10))
            ax.set_xticks([1, 501, 1001, 1501, 2001, 2501, 3001, 3501, 4001])
            ax.tick_params(labelsize=7.5)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, pad=0.012, location="right")
    cbar.set_label("Selection frequency within 100-episode window", fontsize=9.5)
    fig.suptitle("Fig. 7  MEC action selection distribution heatmaps (3 network structures × 4 algorithms; unified color scale 0–1; missing data grey)",
                 fontsize=13.0, fontweight="bold", y=0.995)
    png, pdf = save_fig(fig, "fig7_action_selection_heatmaps_3x4")
    return {"figure": "Fig7", "title": "Action selection distribution heatmaps 3x4",
            "png": png, "pdf": pdf, "source_csv": src, "dpi": DPI, "note": "Frequency over selected MEC service steps per 100-episode bin; unified 0-1 scale; grey=missing."}


def plot_fig8():
    rows = read_csv(DATA / "network_capacity_performance.csv")
    src = source_copy(rows, "fig8_network_capacity_performance.csv")
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.2))
    panels = [
        ("deployment_decision_parameters_action_path", "Deployment decision params (action path)", "reward_3501_4000", "Late500 avg reward", axes[0, 0]),
        ("single_decision_flops_action_path", "Theoretical decision FLOPs (MAC=2 FLOPs)", "reward_3501_4000", "Late500 avg reward", axes[0, 1]),
        ("deployment_decision_parameters_action_path", "Deployment decision params (action path)", "sr_3501_4000", "Late500 SR (%)", axes[0, 2]),
        ("single_decision_flops_action_path", "Theoretical decision FLOPs (MAC=2 FLOPs)", "sr_3501_4000", "Late500 SR (%)", axes[1, 0]),
        ("deployment_decision_parameters_action_path", "Deployment decision params (action path)", "l_succ_ms_3501_4000", "Late500 L_success (ms)", axes[1, 1]),
        ("single_decision_flops_action_path", "Theoretical decision FLOPs (MAC=2 FLOPs)", "l_succ_ms_3501_4000", "Late500 L_success (ms)", axes[1, 2]),
    ]
    for xk, xl, yk, yl, ax in panels:
        for st in STRUCTS:
            for algo in ALGOS:
                r = next((x for x in rows if x["structure"] == st and x["algorithm"] == algo), None)
                if not r:
                    continue
                xv = fnum(r.get(xk)); yv = fnum(r.get(yk))
                if xv is None or yv is None:
                    continue
                ax.scatter([xv], [yv], s=95, marker=STRUCT_MARKER[st], color=ALGO_COLOR[algo],
                           edgecolor="#222222", linewidth=0.8, alpha=0.9)
                ax.annotate(f"{ALGO_LABEL[algo]}\n{STRUCT_LABEL[st]}", (xv, yv), xytext=(5, 5), textcoords="offset points", fontsize=6.8)
        ax.set_xlabel(xl, fontsize=8.8); ax.set_ylabel(yl, fontsize=8.8)
        style_ax(ax, "both")
    # legends: algorithm colors, structure markers
    h1 = [Line2D([0], [0], marker="o", color="none", markerfacecolor=ALGO_COLOR[a], markeredgecolor="#222", markersize=8, label=ALGO_LABEL[a]) for a in ALGOS]
    h2 = [Line2D([0], [0], marker=STRUCT_MARKER[s], color="none", markerfacecolor="#888888", markeredgecolor="#222", markersize=9, label=STRUCT_LABEL[s]) for s in STRUCTS]
    fig.legend(handles=h1 + h2, loc="upper center", ncol=7, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Fig. 8  Network capacity / theoretical decision computation vs late training performance (FLOPs are theoretical, NOT measured latency)",
                 fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    png, pdf = save_fig(fig, "fig8_network_capacity_vs_performance")
    return {"figure": "Fig8", "title": "Network parameters / theoretical FLOPs vs performance",
            "png": png, "pdf": pdf, "source_csv": src, "dpi": DPI,
            "note": "Theoretical FLOPs use MAC=2 FLOPs convention; not measured inference latency; Critic/Target excluded from deployment action-path metrics."}


def full_range_figures(curves):
    out = {}
    rmin, rmax = reward_limits_real(curves)
    if rmin >= 0.5 and rmax <= 1.0:
        return out
    rows = read_csv(DATA / "m100_curves_all12.csv")
    # extra full-range for fig1/fig2/fig5 style
    for tag in ("fig1", "fig2", "fig5"):
        if tag == "fig1":
            fig, axes = plt.subplots(3, 1, figsize=(13.5, 11.0), sharex=True)
            for ax, st in zip(axes, STRUCTS):
                for algo in ALGOS:
                    sub = curves[(st, algo)]
                    ax.plot([r["episode"] for r in sub if r["reward_m100"] is not None],
                            [r["reward_m100"] for r in sub if r["reward_m100"] is not None],
                            color=ALGO_COLOR[algo], linewidth=1.3, linestyle="-", label=ALGO_LABEL[algo])
                ax.set_ylim(rmin - 0.01, rmax + 0.01); ax.set_xlim(0, 4000); ax.set_ylabel(STRUCT_LABEL[st], fontsize=9)
                ax.set_xlabel("Episode", fontsize=8); style_ax(ax, "y")
            stem = "fig1_fullrange_reward_m100"
        elif tag == "fig2":
            fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), sharex=True, sharey=True)
            for ax, algo in zip(axes.ravel(), ALGOS):
                for st in STRUCTS:
                    sub = curves[(st, algo)]
                    ax.plot([r["episode"] for r in sub if r["reward_m100"] is not None],
                            [r["reward_m100"] for r in sub if r["reward_m100"] is not None],
                            color=STRUCT_COLOR[st], linewidth=1.3, linestyle="-", label=STRUCT_LABEL[st])
                ax.set_title(ALGO_LABEL[algo]); ax.set_ylim(rmin - 0.01, rmax + 0.01); ax.set_xlim(0, 4000); style_ax(ax, "y")
            stem = "fig2_fullrange_reward_m100"
        else:
            fig, ax = plt.subplots(figsize=(20, 11))
            for algo, st in STRUCT_ORDER:
                sub = curves[(st, algo)]
                ax.plot([r["episode"] for r in sub if r["reward_m100"] is not None],
                        [r["reward_m100"] for r in sub if r["reward_m100"] is not None],
                        color=FIG5_COLOR[(algo, st)], linewidth=1.5, linestyle="-",
                        label=f"{ALGO_LABEL[algo]}-{STRUCT_LABEL[st][1:-1]}")
            ax.set_ylim(rmin - 0.01, rmax + 0.01); ax.set_xlim(0, 4000); ax.legend(fontsize=8, ncol=3); ax.set_xlabel("Episode"); ax.set_ylabel("Reward M100"); style_ax(ax, "y")
            stem = "fig5_fullrange_reward_m100"
        fig.suptitle(f"Full-range Reward M100 (real data range {rmin:.4f}–{rmax:.4f}; required extra because data exceeds 0.5–1.0)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        png, pdf = save_fig(fig, stem)
        src = source_copy(rows, stem + ".csv")
        out[tag + "_fullrange"] = {"png": png, "pdf": pdf, "source_csv": src, "dpi": DPI, "ylim": [rmin - 0.01, rmax + 0.01]}
    return out


def main():
    ns.ensure_dirs(); PLOTS.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
    summary = ns.read_json(DATA / "analysis_summary.json", None)
    if summary is None:
        raise SystemExit("analysis_summary.json missing; run ns_analysis.py first")
    curves = load_curves()
    lat_lim = lat_limits(curves)
    rmin, rmax = reward_limits_real(curves)
    out = {}
    out["fig1"] = plot_fig1(curves, lat_lim)
    out["fig2"] = plot_fig2(curves)
    out["fig3"] = plot_fig3(curves)
    out["fig4"] = plot_fig4(curves, lat_lim)
    out["fig5"] = plot_fig5(curves, zoom=False)
    out["fig6a"] = plot_fig6a(curves)
    out["fig6b"] = plot_fig6b(curves)
    out["fig6c"] = plot_fig5(curves, zoom=True)
    out["fig7"] = plot_fig7()
    out["fig8"] = plot_fig8()
    # also save source CSV for fig6 combined? manifest lists each; full-range extras if needed
    out["full_range_extras"] = full_range_figures(curves)
    manifest = {
        "schema": "k11a_netsize_plots_manifest_v1", "generated_at": ns.now_bjt(),
        "dpi": DPI, "formats": ["png>=300dpi", "pdf", "source_csv"],
        "reward_m100_real_range": [rmin, rmax],
        "reward_outside_required_0.5_1.0": bool(rmin < 0.5 or rmax > 1.0),
        "latency_ylim": list(lat_lim),
        "figures": out,
        "script": str(ROOT / "scripts" / "ns_plot.py"),
        "notes": ["All curves solid, no extra smoothing, white background",
                  "Main reward figures fixed y 0.5-1.0; if real M100 outside, full-range extras generated and reported",
                  "FLOPs are theoretical with MAC=2 FLOPs; not measured inference latency"],
    }
    ns.write_json_atomic(PLOTS / "plots_manifest.json", manifest)
    ns.write_json_atomic(DATA / "plots_done.json", {"time": ns.now_bjt(), "ok": True,
                                                    "reward_outside_0.5_1.0": manifest["reward_outside_required_0.5_1.0"]})
    print(json.dumps({"ok": True, "figures": list(out.keys()), "reward_range": [rmin, rmax],
                      "outside": manifest["reward_outside_required_0.5_1.0"], "lat_ylim": lat_lim}, ensure_ascii=False))


if __name__ == "__main__":
    main()
