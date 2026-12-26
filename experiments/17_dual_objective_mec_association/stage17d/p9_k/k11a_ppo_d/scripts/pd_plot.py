#!/usr/bin/env python3
"""Figures 1-7 (+ zooms) for K11-A-PPO-D with 320-dpi PNG, vector PDF, source CSVs."""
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
from matplotlib.colors import Normalize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pd_common as pd
import pd_analysis as ana

PLOTS = pd.PLOTS
SRC = PLOTS / "source"
PLOTS.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)

PPO_ORDER = ["Original_PPO", "PPO_NetDepth_FixedLR", "PPO_D1", "PPO_D3"]
PPO_LABEL = {"Original_PPO": "Original PPO", "PPO_NetDepth_FixedLR": "PPO-NetDepth-FixedLR",
             "PPO_D1": "PPO-D1", "PPO_D3": "PPO-D3"}
PPO_COLOR = {"Original_PPO": "#111111", "PPO_NetDepth_FixedLR": "#E69F00",
             "PPO_D1": "#56B4E9", "PPO_D3": "#6A3D9A"}
FIVE_ORDER = ["DDQN-NetDepth-FixedLR", "DDPG-NetDepth-FixedLR", "TD3-NetDepth-FixedLR",
              "SAC-NetDepth-FixedLR", "PPO-NetDepth-FixedLR"]
FIVE_COLOR = {"DDQN-NetDepth-FixedLR": "#0072B2", "DDPG-NetDepth-FixedLR": "#009E73",
              "TD3-NetDepth-FixedLR": "#D55E00", "SAC-NetDepth-FixedLR": "#CC79A7",
              "PPO-NetDepth-FixedLR": "#E69F00"}
EIGHT_ORDER = FIVE_ORDER[:4] + PPO_ORDER
EIGHT_COLOR = dict(FIVE_COLOR)
EIGHT_COLOR.update(PPO_COLOR)
EIGHT_LABEL = {"DDQN-NetDepth-FixedLR": "DDQN-NetDepth-FixedLR", "DDPG-NetDepth-FixedLR": "DDPG-NetDepth-FixedLR",
               "TD3-NetDepth-FixedLR": "TD3-NetDepth-FixedLR", "SAC-NetDepth-FixedLR": "SAC-NetDepth-FixedLR",
               "Original_PPO": "Original PPO", "PPO_NetDepth_FixedLR": "PPO-NetDepth-FixedLR",
               "PPO_D1": "PPO-D1", "PPO_D3": "PPO-D3"}

SOURCE_HIST = {
    "Original_PPO": Path(pd.HIST["original_ppo_history"]),
    "PPO_NetDepth_FixedLR": Path([t for t in pd.TASKS if t["variant"] == "netdepth_fixedlr"][0]["run_dir"]) / "history.jsonl",
    "PPO_D1": Path([t for t in pd.TASKS if t["variant"] == "d1"][0]["run_dir"]) / "history.jsonl",
    "PPO_D3": Path([t for t in pd.TASKS if t["variant"] == "d3"][0]["run_dir"]) / "history.jsonl",
    "DDQN-NetDepth-FixedLR": Path(pd.HIST["netdepth_histories"]["ddqn"]),
    "DDPG-NetDepth-FixedLR": Path(pd.HIST["netdepth_histories"]["ddpg"]),
    "TD3-NetDepth-FixedLR": Path(pd.HIST["netdepth_histories"]["td3"]),
    "SAC-NetDepth-FixedLR": Path(pd.HIST["netdepth_histories"]["sac"]),
}


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.color": "#D9D9D9", "grid.linewidth": 0.6, "grid.alpha": 0.8,
        "axes.edgecolor": "#555555", "axes.linewidth": 0.8,
        "lines.linewidth": 1.5, "lines.linestyle": "-", "legend.frameon": True,
        "legend.framealpha": 0.95, "legend.edgecolor": "#CCCCCC",
    })


def read_csv(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    pd.write_csv(path, rows)


def fnum(x):
    try:
        if x is None or str(x).strip() in ("", "None", "nan", "NaN"):
            return None
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def plot_xy(ax, xs, ys, color, label=None, lw=1.5, marker=None):
    pts = [(float(x), float(y)) for x, y in zip(xs, ys) if fnum(x) is not None and fnum(y) is not None]
    if not pts:
        return
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=lw, linestyle="-",
            label=label, marker=marker, markersize=3.5 if marker else None)


def save_fig(fig, base):
    png = PLOTS / f"{base}.png"; pdf = PLOTS / f"{base}.pdf"
    fig.savefig(png, dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf), "png_bytes": png.stat().st_size, "pdf_bytes": pdf.stat().st_size}


def zoom_limits(series_list, pad_frac=0.08, lo_clip=None, hi_clip=None):
    vals = [v for s in series_list for v in s if v is not None and math.isfinite(float(v))]
    if not vals:
        return 0.0, 1.0
    lo = min(vals); hi = max(vals)
    pad = max(1e-4, (hi - lo) * pad_frac)
    lo -= pad; hi += pad
    if lo_clip is not None:
        lo = max(lo_clip, lo)
    if hi_clip is not None:
        hi = min(hi_clip, hi)
    return lo, hi


def load_curve_csv(path):
    rows = read_csv(path)
    out = {}
    for r in rows:
        key = r.get("group") or r.get("label")
        w = int(float(r.get("window", 0)))
        out.setdefault((key, w), []).append({
            "episode": int(float(r["episode"])),
            "reward_m": fnum(r.get("reward_m")),
            "sr_pct_m": fnum(r.get("sr_pct_m")),
            "latency_ms_m": fnum(r.get("latency_ms_m"))})
    for k in out:
        out[k].sort(key=lambda x: x["episode"])
    return out


def main():
    style()
    pd.ensure_dirs()
    manifest = {"time": pd.now_bjt(), "experiment": "K11-A-PPO-D", "dpi": 320,
                "figures": {},
                "styles": "white background; solid lines only; no dash/dot algorithm differentiation; full backward sliding windows M100/M150/M200; no extra smoothing; same algorithm same color across figures",
                "palette": {"ppo": PPO_COLOR, "five": FIVE_COLOR, "eight": EIGHT_COLOR}}
    ppo_curves = load_curve_csv(pd.DATA / "ppo_curves_m100_m150_m200.csv")
    five_curves = load_curve_csv(pd.DATA / "five_algorithms_netdepth_curves.csv")
    for k in PPO_ORDER:
        if not ppo_curves.get((k, 100)) or not ppo_curves.get((k, 200)):
            raise SystemExit(f"missing PPO curves for {k}; run analysis after training completes")

    # ---------------- Figure 1: four PPO M100 1x3 + reward zoom ----------------
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.4))
    fig1_src = []
    for key in PPO_ORDER:
        c = ppo_curves[(key, 100)]
        xs = [x["episode"] for x in c]
        plot_xy(axes[0], xs, [x["reward_m"] for x in c], PPO_COLOR[key], PPO_LABEL[key])
        plot_xy(axes[1], xs, [x["sr_pct_m"] for x in c], PPO_COLOR[key], PPO_LABEL[key])
        plot_xy(axes[2], xs, [x["latency_ms_m"] for x in c], PPO_COLOR[key], PPO_LABEL[key])
        for x in c:
            fig1_src.append({"algorithm": PPO_LABEL[key], "group": key, **x})
    axes[0].set_title("(a) Reward M100"); axes[0].set_xlabel("Episode"); axes[0].set_ylabel("Reward M100")
    axes[0].set_xlim(0, 5000); axes[0].set_ylim(0.5, 1.0)
    axes[1].set_title("(b) Success Rate M100"); axes[1].set_xlabel("Episode"); axes[1].set_ylabel("Success Rate M100 (%)")
    axes[1].set_xlim(0, 5000); axes[1].set_ylim(0, 100)
    axes[2].set_title("(c) Successful Avg Single-step Latency M100"); axes[2].set_xlabel("Episode"); axes[2].set_ylabel("Latency (ms)")
    axes[2].set_xlim(0, 5000)
    axes[0].legend(loc="lower right")
    fig.suptitle("K11-A-PPO-D: Four PPO Groups — M100 Training Curves (Episode 0-5000)", y=1.02)
    fig.tight_layout()
    manifest["figures"]["fig1_four_ppos_m100_1x3"] = save_fig(fig, "fig1_four_ppos_m100_1x3")
    write_csv(SRC / "fig1_source.csv", fig1_src)
    # reward zoom (1x1)
    zlo, zhi = zoom_limits([[x["reward_m"] for x in ppo_curves[(k, 100)]] for k in PPO_ORDER])
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for key in PPO_ORDER:
        c = ppo_curves[(key, 100)]
        plot_xy(ax, [x["episode"] for x in c], [x["reward_m"] for x in c], PPO_COLOR[key], PPO_LABEL[key], 1.7)
    ax.set_xlim(0, 5000); ax.set_ylim(zlo, zhi)
    ax.set_title("K11-A-PPO-D: Reward M100 Zoom (unified y-range from four actual curves, Episode 0-5000)")
    ax.set_xlabel("Episode"); ax.set_ylabel("Reward M100"); ax.legend(loc="lower right")
    fig.tight_layout()
    manifest["figures"]["fig1b_four_ppos_m100_reward_zoom"] = save_fig(fig, "fig1b_four_ppos_m100_reward_zoom")
    manifest["figures"]["fig1b_four_ppos_m100_reward_zoom"]["zoom_ylim"] = [zlo, zhi]

    # ---------------- Figure 2: four PPO M200 1x3 + zoom reward version 1x3 ----------------
    fig2_src = []
    for key in PPO_ORDER:
        for x in ppo_curves[(key, 200)]:
            fig2_src.append({"algorithm": PPO_LABEL[key], "group": key, **x})

    def four_ppos_m200(tag, zoom=False):
        fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.4))
        for key in PPO_ORDER:
            c = ppo_curves[(key, 200)]
            xs = [x["episode"] for x in c]
            plot_xy(axes[0], xs, [x["reward_m"] for x in c], PPO_COLOR[key], PPO_LABEL[key])
            plot_xy(axes[1], xs, [x["sr_pct_m"] for x in c], PPO_COLOR[key], PPO_LABEL[key])
            plot_xy(axes[2], xs, [x["latency_ms_m"] for x in c], PPO_COLOR[key], PPO_LABEL[key])
        axes[0].set_title("(a) Reward M200%s" % (" (Zoom)" if zoom else ""))
        axes[0].set_xlabel("Episode"); axes[0].set_ylabel("Reward M200")
        axes[0].set_xlim(0, 5000)
        axes[0].set_ylim(zlo200, zhi200) if zoom else axes[0].set_ylim(0.5, 1.0)
        axes[1].set_title("(b) Success Rate M200"); axes[1].set_xlabel("Episode"); axes[1].set_ylabel("Success Rate M200 (%)")
        axes[1].set_xlim(0, 5000); axes[1].set_ylim(0, 100)
        axes[2].set_title("(c) Successful Avg Single-step Latency M200"); axes[2].set_xlabel("Episode"); axes[2].set_ylabel("Latency (ms)")
        axes[2].set_xlim(0, 5000)
        axes[0].legend(loc="lower right")
        fig.suptitle(f"K11-A-PPO-D: Four PPO Groups — M200 Training Curves (Episode 0-5000){' — Reward Zoom' if zoom else ''}", y=1.02)
        fig.tight_layout()
        out = save_fig(fig, tag)
        return out
    zlo200, zhi200 = zoom_limits([[x["reward_m"] for x in ppo_curves[(k, 200)]] for k in PPO_ORDER])
    manifest["figures"]["fig2_four_ppos_m200_1x3"] = four_ppos_m200("fig2_four_ppos_m200_1x3", zoom=False)
    manifest["figures"]["fig2b_four_ppos_m200_reward_zoom_1x3"] = four_ppos_m200("fig2b_four_ppos_m200_reward_zoom_1x3", zoom=True)
    manifest["figures"]["fig2b_four_ppos_m200_reward_zoom_1x3"]["zoom_ylim"] = [zlo200, zhi200]
    write_csv(SRC / "fig2_source.csv", fig2_src)

    # ---------------- Figure 3: five NetDepth-FixedLR algorithms M100 & M200 ----------------
    fig3_src = []
    for label in FIVE_ORDER:
        for W in (100, 200):
            for x in five_curves.get((label, W), []):
                fig3_src.append({"label": label, "window": W, **x})
    write_csv(SRC / "fig3_source.csv", fig3_src)
    for W, tag in ((100, "fig3_five_algorithms_netdepth_m100_1x3"), (200, "fig3b_five_algorithms_netdepth_m200_1x3")):
        fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.5))
        for label in FIVE_ORDER:
            c = five_curves.get((label, W), [])
            xs = [x["episode"] for x in c]
            plot_xy(axes[0], xs, [x["reward_m"] for x in c], FIVE_COLOR[label], label, 1.5)
            plot_xy(axes[1], xs, [x["sr_pct_m"] for x in c], FIVE_COLOR[label], label, 1.5)
            plot_xy(axes[2], xs, [x["latency_ms_m"] for x in c], FIVE_COLOR[label], label, 1.5)
        axes[0].set_title(f"(a) Reward M{W}"); axes[0].set_xlabel("Episode"); axes[0].set_ylabel(f"Reward M{W}")
        axes[0].set_xlim(0, 5000); axes[0].set_ylim(0.5, 1.0)
        axes[1].set_title(f"(b) Success Rate M{W}"); axes[1].set_xlabel("Episode"); axes[1].set_ylabel(f"Success Rate M{W} (%)")
        axes[1].set_xlim(0, 5000); axes[1].set_ylim(0, 100)
        axes[2].set_title(f"(c) Successful Avg Single-step Latency M{W}"); axes[2].set_xlabel("Episode"); axes[2].set_ylabel("Latency (ms)")
        axes[2].set_xlim(0, 5000)
        axes[0].legend(loc="lower right", fontsize=7.5)
        fig.suptitle(f"K11-A-NetDepth-FixedLR Five Algorithms — M{W} Training Curves (3x256 hidden, fixed LR 1e-4; 5000 episodes)", y=1.02)
        fig.tight_layout()
        manifest["figures"][tag] = save_fig(fig, tag)

    # ---------------- Figure 4: eight series reward comparison (raw, M150, M200) + second version ----------------
    # prepare M150/M200 curves and raw rewards keyed by display label
    m150 = {}; m200 = {}; raw = {}
    for key in PPO_ORDER:
        disp = EIGHT_LABEL[key]
        m150[disp] = {x["episode"]: x["reward_m"] for x in ppo_curves.get((key, 150), [])}
        m200[disp] = {x["episode"]: x["reward_m"] for x in ppo_curves.get((key, 200), [])}
        rows = ana.load_history(SOURCE_HIST[key], 5000)
        raw[disp] = {r["episode"]: r["reward"] for r in rows}
    for label in FIVE_ORDER[:4]:
        disp = EIGHT_LABEL[label]
        m150[disp] = {x["episode"]: x["reward_m"] for x in five_curves.get((label, 150), [])}
        m200[disp] = {x["episode"]: x["reward_m"] for x in five_curves.get((label, 200), [])}
        rows = ana.load_history(SOURCE_HIST[label], 5000)
        raw[disp] = {r["episode"]: r["reward"] for r in rows}
    fig4_src = []
    for key in EIGHT_ORDER:
        disp = EIGHT_LABEL[key]
        all_eps = sorted(set(raw.get(disp, {}).keys()) | set(m150.get(disp, {}).keys()) | set(m200.get(disp, {}).keys()))
        for ep in all_eps:
            fig4_src.append({"series": disp, "episode": ep,
                             "raw_reward": raw.get(disp, {}).get(ep),
                             "reward_m150": m150.get(disp, {}).get(ep),
                             "reward_m200": m200.get(disp, {}).get(ep)})
    write_csv(SRC / "fig4_source.csv", fig4_src)
    # pooled zoom range for M150 & M200 across eight series
    pooled150_200 = []
    for key in EIGHT_ORDER:
        disp = EIGHT_LABEL[key]
        pooled150_200 += [v for v in m150.get(disp, {}).values() if v is not None]
        pooled150_200 += [v for v in m200.get(disp, {}).values() if v is not None]
    zlo8, zhi8 = zoom_limits([pooled150_200])
    raw_all = [v for key in EIGHT_ORDER for v in raw.get(EIGHT_LABEL[key], {}).values() if v is not None]
    raw_lo = min(raw_all) - 0.02 if raw_all else 0.0
    raw_hi = max(raw_all) + 0.02 if raw_all else 1.0

    def fig4_plot(tag, mode):
        fig, axes = plt.subplots(1, 3, figsize=(23.0, 7.4))
        for key in EIGHT_ORDER:
            disp = EIGHT_LABEL[key]
            color = EIGHT_COLOR[key]
            r_eps = sorted(raw.get(disp, {})); r_vals = [raw[disp][e] for e in r_eps]
            axes[0].plot(r_eps, r_vals, color=color, linewidth=0.7, linestyle="-", label=disp, alpha=0.9)
            for ax, mdict in ((axes[1], m150), (axes[2], m200)):
                ee = sorted(mdict.get(disp, {})); vv = [mdict[disp][e] for e in ee]
                plot_xy(ax, ee, vv, color, disp, 1.5)
        axes[0].set_title("(a) Unsmoothed Episode Reward")
        axes[0].set_xlabel("Episode"); axes[0].set_ylabel("Episode Reward")
        axes[0].set_xlim(0, 5000)
        axes[0].set_ylim(0.5, 1.0) if mode == "standard" else axes[0].set_ylim(raw_lo, raw_hi)
        axes[1].set_title("(b) Reward M150"); axes[1].set_xlabel("Episode"); axes[1].set_ylabel("Reward M150")
        axes[1].set_xlim(0, 5000)
        axes[1].set_ylim(0.5, 1.0) if mode == "standard" else axes[1].set_ylim(zlo8, zhi8)
        axes[2].set_title("(c) Reward M200"); axes[2].set_xlabel("Episode"); axes[2].set_ylabel("Reward M200")
        axes[2].set_xlim(0, 5000)
        axes[2].set_ylim(0.5, 1.0) if mode == "standard" else axes[2].set_ylim(zlo8, zhi8)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, -0.06))
        title = ("K11-A-PPO-D: Eight Policies Reward Comparison (Raw, M150, M200)"
                 if mode == "standard" else "K11-A-PPO-D: Eight Policies Reward Comparison — Raw Full Range + Unified M150/M200 Zoom")
        fig.suptitle(title, y=1.02)
        fig.tight_layout(rect=(0, 0.04, 1, 0.98))
        out = save_fig(fig, tag)
        if mode != "standard":
            out["zoom_ylim_m150_m200"] = [zlo8, zhi8]
            out["raw_ylim"] = [raw_lo, raw_hi]
        return out
    manifest["figures"]["fig4_eight_policies_reward_raw_m150_m200"] = fig4_plot("fig4_eight_policies_reward_raw_m150_m200", "standard")
    manifest["figures"]["fig4b_eight_policies_reward_raw_full_m150_m200_zoom"] = fig4_plot("fig4b_eight_policies_reward_raw_full_m150_m200_zoom", "zoomed")

    # ---------------- Figure 5: gradient conflict & actual update behavior (Original vs D1) ----------------
    fig5 = read_csv(pd.DATA / "fig5_source.csv")
    def get_fig5(panel, algorithm, phase):
        for r in fig5:
            if r.get("panel") == panel and r.get("algorithm") == algorithm and r.get("phase") == phase:
                return fnum(r.get("value"))
        return None
    phases = [p[0] for p in ana.PHASES500]
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.8))
    panel_defs = [
        ("conflict_ratio", "(a) Gradient conflict ratio (cos_SL<0, valid MB)", "Conflict ratio", False, 0.0, None),
        ("strong_conflict_ratio", "(b) Strong gradient conflict ratio (cos_SL<-0.5)", "Strong conflict ratio", False, 0.0, None),
        ("projection_trigger_ratio", "(c) Projection trigger/applied ratio", "Ratio", False, 0.0, None),
        ("type_bars", "(d) Actual update Type I/II/III/IV proportions (overall)", "Proportion", False, 0.0, 1.0),
        ("R_grad_median", "(e) SR/latency gradient norm ratio R_grad median", "R_grad = 0.9||g_L|| / (0.1||g_S||)", False, 0.0, None),
        ("cos_J_delta_mean", "(f) Actual joint update direction: mean cos(g_joint, Δθ)", "cos(g_joint, Δθ_actual)", False, None, None),
    ]
    fig5_src_out = []
    for idx, (key, title, ylab, is_bar, ymin, ymax) in enumerate(panel_defs):
        ax = axes[idx // 3][idx % 3]
        if key == "type_bars":
            types = ["Type_I_good_both", "Type_II_success_up_latency_down",
                     "Type_III_latency_up_success_down", "Type_IV_bad_both"]
            type_labels = ["Type I\n(good both)", "Type II\n(SR up, lat down)", "Type III\n(lat up, SR down)", "Type IV\n(bad both)"]
            width = 0.36
            x = np.arange(len(types))
            for j, alg in enumerate(("Original_PPO", "PPO_D1")):
                vals = [get_fig5(f"type_{t}", alg, "overall") or 0.0 for t in types]
                bars = ax.bar(x + (j - 0.5) * width, [100.0 * v for v in vals], width=width,
                              color=PPO_COLOR[alg], label=PPO_LABEL[alg], edgecolor="white", linewidth=0.4)
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{100*v:.1f}%",
                            ha="center", va="bottom", fontsize=6.5, color="#333333")
                for t, v in zip(types, vals):
                    fig5_src_out.append({"panel": "update_type", "algorithm": alg, "group": t, "value": v})
            ax.set_xticks(x); ax.set_xticklabels(type_labels, fontsize=7.5)
            ax.set_ylabel("Proportion of minibatches (%)"); ax.set_title(title)
            ax.set_ylim(0, 100)
            ax.legend(fontsize=7.5)
        else:
            for alg in ("Original_PPO", "PPO_D1"):
                vals = [get_fig5(key, alg, ph) for ph in phases]
                xs = list(range(len(phases)))
                plot_xy(ax, xs, vals, PPO_COLOR[alg], PPO_LABEL[alg], 1.6, marker="o" if key != "type_bars" else None)
                for ph, v in zip(phases, vals):
                    fig5_src_out.append({"panel": key, "algorithm": alg, "group": ph, "value": v})
            ax.set_xticks(list(range(len(phases))))
            ax.set_xticklabels(phases, rotation=45, ha="right", fontsize=7.5)
            ax.set_ylabel(ylab); ax.set_title(title)
            if ymin is not None:
                ax.set_ylim(bottom=ymin)
            if ymax is not None:
                ax.set_ylim(top=ymax)
            if key in ("conflict_ratio", "strong_conflict_ratio", "projection_trigger_ratio"):
                vals_all = [get_fig5(key, a, ph) for a in ("Original_PPO", "PPO_D1") for ph in phases if get_fig5(key, a, ph) is not None]
                if vals_all:
                    ax.set_ylim(0, max(0.05, min(1.0, max(vals_all) * 1.25)))
            ax.legend(fontsize=7.5)
    fig.suptitle("K11-A-PPO-D: Gradient Conflict & Actual Update Behavior — Original PPO vs PPO-D1", y=1.01)
    fig.tight_layout()
    manifest["figures"]["fig5_gradient_conflict_actual_update"] = save_fig(fig, "fig5_gradient_conflict_actual_update")
    write_csv(SRC / "fig5_source.csv", fig5_src_out)

    # ---------------- Figure 6: long/short-term credit assignment Original vs D3 ----------------
    d3_rem = read_csv(pd.DATA / "d3_credit_by_remaining.csv")
    d3_prog = read_csv(pd.DATA / "d3_credit_by_progress.csv")
    d3_sf = read_csv(pd.DATA / "d3_credit_by_success_failure.csv")
    d3_var = read_csv(pd.DATA / "d3_advantage_variance_by_phase.csv")
    d3_kl = read_csv(pd.DATA / "d3_kl_clip_by_phase.csv")
    d3_hist = read_csv(pd.DATA / "d3_advantage_histograms.csv")
    def group_map(rows, group_key="group"):
        out = {}
        for r in rows:
            out[(r.get("algorithm"), r.get(group_key))] = r
        return out
    rem_map = group_map(d3_rem); prog_map = group_map(d3_prog); sf_map = group_map(d3_sf)
    var_map = {(r["algorithm"], r["phase"]): r for r in d3_var}
    kl_map = {(r["algorithm"], r["phase"]): r for r in d3_kl}
    fig6_src = []
    fig, axes = plt.subplots(2, 4, figsize=(21.0, 8.8))
    # (a) remaining bins |A_S|
    rem_bins = ["1-10", "11-25", "26-50", "51-100", "100+"]
    for alg in ("Original_PPO", "PPO_D3"):
        vals = []
        for b in rem_bins:
            v = fnum(rem_map.get((alg, b), {}).get("mean_abs_advS_used"))
            vals.append(v)
            fig6_src.append({"panel": "remaining_bin_abs_advS", "algorithm": alg, "group": b, "metric": "mean_abs_advS_used", "value": v})
        plot_xy(axes[0, 0], list(range(len(rem_bins))), vals, PPO_COLOR[alg], PPO_LABEL[alg], 1.7, marker="o")
    axes[0, 0].set_xticks(list(range(len(rem_bins)))); axes[0, 0].set_xticklabels(rem_bins)
    axes[0, 0].set_xlabel("Remaining steps bin"); axes[0, 0].set_ylabel("Mean |A_S| (joint-scale used)")
    axes[0, 0].set_title("(a) Success advantage |A_S| by remaining steps"); axes[0, 0].legend(fontsize=7.5)
    # (b) progress bins |A_S|
    prog_bins = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]
    for alg in ("Original_PPO", "PPO_D3"):
        vals = []
        for b in prog_bins:
            v = fnum(prog_map.get((alg, b), {}).get("mean_abs_advS_used"))
            vals.append(v)
            fig6_src.append({"panel": "progress_bin_abs_advS", "algorithm": alg, "group": b, "metric": "mean_abs_advS_used", "value": v})
        plot_xy(axes[0, 1], list(range(len(prog_bins))), vals, PPO_COLOR[alg], PPO_LABEL[alg], 1.7, marker="o")
    axes[0, 1].set_xticks(list(range(len(prog_bins)))); axes[0, 1].set_xticklabels(prog_bins, rotation=25, ha="right")
    axes[0, 1].set_xlabel("Task progress bin"); axes[0, 1].set_ylabel("Mean |A_S| (joint-scale used)")
    axes[0, 1].set_title("(b) Success advantage |A_S| by task progress"); axes[0, 1].legend(fontsize=7.5)
    # (c) success vs failure |A_S| grouped bars
    for j, alg in enumerate(("Original_PPO", "PPO_D3")):
        for k, grp in enumerate(("success", "failure")):
            v = fnum(sf_map.get((alg, grp), {}).get("mean_abs_advS_used"))
            fig6_src.append({"panel": "success_failure_abs_advS", "algorithm": alg, "group": grp, "metric": "mean_abs_advS_used", "value": v})
    x = np.arange(2); width = 0.36
    for j, alg in enumerate(("Original_PPO", "PPO_D3")):
        vals = [fnum(sf_map.get((alg, g), {}).get("mean_abs_advS_used")) or 0.0 for g in ("success", "failure")]
        bars = axes[0, 2].bar(x + (j - 0.5) * width, vals, width=width, color=PPO_COLOR[alg], label=PPO_LABEL[alg], edgecolor="white")
        for b, v in zip(bars, vals):
            axes[0, 2].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    axes[0, 2].set_xticks(x); axes[0, 2].set_xticklabels(["Success tasks", "Failure tasks"])
    axes[0, 2].set_ylabel("Mean |A_S| (joint-scale used)"); axes[0, 2].set_title("(c) Success advantage: success vs failure tasks")
    axes[0, 2].legend(fontsize=7.5)
    # (d) latency advantage distribution (histogram, common bins)
    hist_l = [r for r in d3_hist if r.get("subset") == "all_complete" and r.get("metric") == "advL_used"]
    for alg in ("Original_PPO", "PPO_D3"):
        sub = [r for r in hist_l if r.get("algorithm") == alg]
        sub.sort(key=lambda r: fnum(r["bin_left"]) or 0.0)
        centers = [(fnum(r["bin_left"]) + fnum(r["bin_right"])) / 2 for r in sub]
        fracs = [fnum(r["fraction"]) for r in sub]
        plot_xy(axes[0, 3], centers, fracs, PPO_COLOR[alg], PPO_LABEL[alg], 1.5)
        for r in sub:
            fig6_src.append({"panel": "latency_advantage_distribution", "algorithm": alg,
                             "group": r["bin_left"], "metric": "fraction", "value": r["fraction"]})
    axes[0, 3].set_xlabel("A_L used (latency advantage)"); axes[0, 3].set_ylabel("Fraction of transitions")
    axes[0, 3].set_title("(d) Latency advantage distribution (complete chunks)"); axes[0, 3].legend(fontsize=7.5)
    # (e) joint advantage variance by phase
    for alg in ("Original_PPO", "PPO_D3"):
        vals = []
        for ph, _, _ in ana.PHASES500:
            v = fnum(var_map.get((alg, ph), {}).get("var_raw_joint"))
            vals.append(v)
            fig6_src.append({"panel": "joint_advantage_variance", "algorithm": alg, "group": ph, "metric": "var_raw_joint", "value": v})
        plot_xy(axes[1, 0], list(range(len(ana.PHASES500))), vals, PPO_COLOR[alg], PPO_LABEL[alg], 1.6, marker="o")
    axes[1, 0].set_xticks(list(range(len(ana.PHASES500)))); axes[1, 0].set_xticklabels([p[0] for p in ana.PHASES500], rotation=45, ha="right", fontsize=7)
    axes[1, 0].set_ylabel("Var of raw joint advantage"); axes[1, 0].set_title("(e) Joint advantage variance by phase"); axes[1, 0].legend(fontsize=7.5)
    # (f) approx_kl by phase
    for alg in ("Original_PPO", "PPO_D3"):
        vals = []
        for ph, _, _ in ana.PHASES500:
            v = fnum(kl_map.get((alg, ph), {}).get("approx_kl_mean"))
            vals.append(v)
            fig6_src.append({"panel": "approx_kl", "algorithm": alg, "group": ph, "metric": "approx_kl_mean", "value": v})
        plot_xy(axes[1, 1], list(range(len(ana.PHASES500))), vals, PPO_COLOR[alg], PPO_LABEL[alg], 1.6, marker="o")
    axes[1, 1].set_xticks(list(range(len(ana.PHASES500)))); axes[1, 1].set_xticklabels([p[0] for p in ana.PHASES500], rotation=45, ha="right", fontsize=7)
    axes[1, 1].set_ylabel("Approx KL"); axes[1, 1].set_title("(f) PPO approximate KL by phase"); axes[1, 1].legend(fontsize=7.5)
    # (g) clip fraction by phase
    for alg in ("Original_PPO", "PPO_D3"):
        vals = []
        for ph, _, _ in ana.PHASES500:
            v = fnum(kl_map.get((alg, ph), {}).get("clip_fraction_mean"))
            vals.append(v)
            fig6_src.append({"panel": "clip_fraction", "algorithm": alg, "group": ph, "metric": "clip_fraction_mean", "value": v})
        plot_xy(axes[1, 2], list(range(len(ana.PHASES500))), vals, PPO_COLOR[alg], PPO_LABEL[alg], 1.6, marker="o")
    axes[1, 2].set_xticks(list(range(len(ana.PHASES500)))); axes[1, 2].set_xticklabels([p[0] for p in ana.PHASES500], rotation=45, ha="right", fontsize=7)
    axes[1, 2].set_ylabel("Clip fraction"); axes[1, 2].set_title("(g) PPO clip fraction by phase"); axes[1, 2].legend(fontsize=7.5)
    # (h) latency advantage |A_L| success vs failure
    for alg in ("Original_PPO", "PPO_D3"):
        vals = [fnum(sf_map.get((alg, g), {}).get("mean_abs_advL_used")) or 0.0 for g in ("success", "failure")]
        for g, v in zip(("success", "failure"), vals):
            fig6_src.append({"panel": "success_failure_abs_advL", "algorithm": alg, "group": g, "metric": "mean_abs_advL_used", "value": v})
    for j, alg in enumerate(("Original_PPO", "PPO_D3")):
        vals = [fnum(sf_map.get((alg, g), {}).get("mean_abs_advL_used")) or 0.0 for g in ("success", "failure")]
        bars = axes[1, 3].bar(x + (j - 0.5) * width, vals, width=width, color=PPO_COLOR[alg], label=PPO_LABEL[alg], edgecolor="white")
        for b, v in zip(bars, vals):
            axes[1, 3].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    axes[1, 3].set_xticks(x); axes[1, 3].set_xticklabels(["Success tasks", "Failure tasks"])
    axes[1, 3].set_ylabel("Mean |A_L| (joint-scale used)"); axes[1, 3].set_title("(h) Latency advantage: success vs failure tasks")
    axes[1, 3].legend(fontsize=7.5)
    fig.suptitle("K11-A-PPO-D: Long/Short-term Credit Assignment — Original PPO vs PPO-D3 (lambda_S=1.00, lambda_L=0.99)", y=1.01)
    fig.tight_layout()
    manifest["figures"]["fig6_credit_assignment_original_vs_d3"] = save_fig(fig, "fig6_credit_assignment_original_vs_d3")
    write_csv(SRC / "fig6_source.csv", fig6_src)

    # ---------------- Figure 7: action selection heatmaps (MEC nodes + experts) ----------------
    node_rows = read_csv(pd.DATA / "action_heatmap_mec_nodes.csv")
    expert_rows = read_csv(pd.DATA / "action_heatmap_experts.csv")

    def heat_matrix(rows, ykey, y_order, group_key):
        sub = [r for r in rows if (r.get("group") == group_key or r.get("label") == group_key)]
        bins = sorted(set((int(float(r["episode_start"])), int(float(r["episode_end"]))) for r in sub))
        mat = np.full((len(y_order), len(bins)), np.nan)
        lookup = {(int(float(r["episode_start"])), int(float(r["episode_end"]))): r for r in sub}
        for bi, b in enumerate(bins):
            for yi, y in enumerate(y_order):
                if ykey == "mec_node":
                    r = next((r for r in sub if int(float(r["episode_start"])) == b[0] and str(r.get("mec_node")) == str(y)), None)
                else:
                    r = next((r for r in sub if int(float(r["episode_start"])) == b[0] and str(r.get("expert")) == str(y)), None)
                if r is not None:
                    mat[yi, bi] = fnum(r.get("share")) or 0.0
        return bins, mat
    # MEC node heatmap 1x4
    node_order = [str(i) for i in range(10)]
    mats = {}; bins_ref = None
    for key in PPO_ORDER:
        bins, mat = heat_matrix(node_rows, "mec_node", node_order, key)
        mats[key] = mat; bins_ref = bins_ref or bins
    vmax_node = float(np.nanmax([np.nanmax(m) for m in mats.values() if m.size])) if mats else 0.1
    vmax_node = max(vmax_node, 1e-9)
    fig, axes = plt.subplots(1, 4, figsize=(21.0, 5.2), sharey=True)
    im = None
    for ai, key in enumerate(PPO_ORDER):
        ax = axes[ai]
        mat = mats[key]
        im = ax.imshow(mat, aspect="auto", origin="lower", cmap="Blues", vmin=0.0, vmax=vmax_node,
                       interpolation="nearest", extent=(-0.5, len(bins_ref) - 0.5, -0.5, 9.5))
        ax.set_title(f"({'abcd'[ai]}) {PPO_LABEL[key]}")
        ax.set_xlabel("Episode phase (200-ep bins)")
        ax.set_yticks(range(10)); ax.set_yticklabels([str(i) for i in range(10)])
        xt = list(range(0, len(bins_ref), 4))
        ax.set_xticks(xt); ax.set_xticklabels([f"{bins_ref[i][0]}-{bins_ref[i][1]}" for i in xt], rotation=45, ha="right", fontsize=6.5)
        ax.grid(False)
    axes[0].set_ylabel("MEC candidate node index")
    fig.suptitle("K11-A-PPO-D: MEC Node Action Selection Heatmap — Four PPO Groups (shared color scale)", y=1.02)
    fig.tight_layout()
    cbar = fig.colorbar(im, ax=list(axes.flat), fraction=0.012, pad=0.015)
    cbar.set_label("Within-phase selection share")
    manifest["figures"]["fig7_four_ppos_mec_node_action_heatmap"] = save_fig(fig, "fig7_four_ppos_mec_node_action_heatmap")
    manifest["figures"]["fig7_four_ppos_mec_node_action_heatmap"]["color_scale_max"] = vmax_node
    shutil.copy2(pd.DATA / "action_heatmap_mec_nodes.csv", SRC / "fig7_source.csv")
    # Expert heatmap 1x4
    expert_keys = sorted(set(r.get("expert") for r in expert_rows if r.get("expert") is not None))
    emats = {}
    for key in PPO_ORDER:
        bins, mat = heat_matrix(expert_rows, "expert", expert_keys, key)
        emats[key] = mat
        if key == PPO_ORDER[0]:
            ebins = bins
    vmax_exp = float(np.nanmax([np.nanmax(m) for m in emats.values() if m.size])) if emats else 0.1
    vmax_exp = max(vmax_exp, 1e-9)
    fig, axes = plt.subplots(1, 4, figsize=(21.0, 4.0), sharey=True)
    im2 = None
    for ai, key in enumerate(PPO_ORDER):
        ax = axes[ai]
        im2 = ax.imshow(emats[key], aspect="auto", origin="lower", cmap="Blues", vmin=0.0, vmax=vmax_exp,
                        interpolation="nearest", extent=(-0.5, len(ebins) - 0.5, -0.5, len(expert_keys) - 0.5))
        ax.set_title(f"({'abcd'[ai]}) {PPO_LABEL[key]}")
        ax.set_xlabel("Episode phase (200-ep bins)")
        ax.set_yticks(range(len(expert_keys))); ax.set_yticklabels(expert_keys, fontsize=7)
        xt = list(range(0, len(ebins), 4))
        ax.set_xticks(xt); ax.set_xticklabels([f"{ebins[i][0]}-{ebins[i][1]}" for i in xt], rotation=45, ha="right", fontsize=6.5)
        ax.grid(False)
    axes[0].set_ylabel("Frozen expert type")
    fig.suptitle("K11-A-PPO-D: Frozen Expert Selection Heatmap — Four PPO Groups (shared color scale)", y=1.02)
    fig.tight_layout()
    cbar = fig.colorbar(im2, ax=list(axes.flat), fraction=0.012, pad=0.015)
    cbar.set_label("Within-phase expert-selection share")
    manifest["figures"]["fig7b_four_ppos_expert_selection_heatmap"] = save_fig(fig, "fig7b_four_ppos_expert_selection_heatmap")
    manifest["figures"]["fig7b_four_ppos_expert_selection_heatmap"]["color_scale_max"] = vmax_exp
    shutil.copy2(pd.DATA / "action_heatmap_experts.csv", SRC / "fig7b_source.csv")

    # validate
    for name, rec in manifest["figures"].items():
        for k in ("png", "pdf"):
            p = Path(rec[k])
            if not p.exists() or p.stat().st_size < 10000:
                raise SystemExit(f"invalid figure {name} {k} size")
    manifest["n_figures"] = len(manifest["figures"])
    manifest["n_source_csv"] = len(list(SRC.glob("fig*_source.csv")))
    pd.write_json_atomic(PLOTS / "plots_manifest.json", manifest)
    pd.write_json_atomic(pd.DATA / "plots_done.json", {"time": pd.now_bjt(), "figures": len(manifest["figures"]),
                                                        "source_csv": manifest["n_source_csv"]})
    print(json.dumps({"ok": True, "n_figures": manifest["n_figures"],
                      "n_source_csv": manifest["n_source_csv"],
                      "figures": {k: {"png_bytes": v["png_bytes"], "pdf_bytes": v["pdf_bytes"]} for k, v in manifest["figures"].items()}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
