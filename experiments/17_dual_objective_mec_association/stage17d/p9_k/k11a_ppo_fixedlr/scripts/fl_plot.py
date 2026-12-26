#!/usr/bin/env python3
"""Figures 1-6 (+ zoom/fixed/extra versions) for K11-A-PPO-FixedLR."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fl_common as fl
import fl_analysis as ana

PLOTS = fl.PLOTS; SRC = PLOTS / "source"
PLOTS.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
PPO_ORDER = ["Original_PPO", "PPO_FixedLR_2", "PPO_FixedLR_3"]
PPO_LABEL = {"Original_PPO": "Original PPO", "PPO_FixedLR_2": "PPO-FixedLR-2", "PPO_FixedLR_3": "PPO-FixedLR-3"}
PPO_COLOR = {"Original_PPO": "#1F3A93", "PPO_FixedLR_2": "#009E73", "PPO_FixedLR_3": "#D55E00"}
SEVEN_ORDER = ["DDQN-NetDepth-FixedLR", "DDPG-NetDepth-FixedLR", "TD3-NetDepth-FixedLR", "SAC-NetDepth-FixedLR",
               "Original PPO", "PPO-FixedLR-2", "PPO-FixedLR-3"]
SEVEN_COLOR = {"DDQN-NetDepth-FixedLR": "#56B4E9", "DDPG-NetDepth-FixedLR": "#8E44AD",
               "TD3-NetDepth-FixedLR": "#8C564B", "SAC-NetDepth-FixedLR": "#E69F00",
               "Original PPO": "#1F3A93", "PPO-FixedLR-2": "#009E73", "PPO-FixedLR-3": "#D55E00"}
HIST_PATHS = {"Original_PPO": Path(fl.HIST["original_ppo_7000_history"])}
for t in fl.TASKS:
    HIST_PATHS["PPO_FixedLR_2" if t["variant"] == "fixedlr_2" else "PPO_FixedLR_3"] = Path(t["run_dir"]) / "history.jsonl"


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True,
        "grid.color": "#D9D9D9", "grid.linewidth": 0.6, "grid.alpha": 0.8, "axes.edgecolor": "#555555",
        "axes.linewidth": 0.8, "lines.linewidth": 1.5, "lines.linestyle": "-", "legend.frameon": True,
        "legend.framealpha": 0.95, "legend.edgecolor": "#CCCCCC"})


def read_csv(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    fl.write_csv(path, rows)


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
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=lw, linestyle="-",
                label=label, marker=marker, markersize=3.5 if marker else None)


def save_fig(fig, base):
    png = PLOTS / f"{base}.png"; pdf = PLOTS / f"{base}.pdf"
    fig.savefig(png, dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf), "png_bytes": png.stat().st_size, "pdf_bytes": pdf.stat().st_size}


def zoom_limits(vals_list, pad_frac=0.08):
    vals = [v for s in vals_list for v in s if v is not None and math.isfinite(float(v))]
    if not vals:
        return 0.0, 1.0
    lo = min(vals); hi = max(vals); pad = max(1e-4, (hi - lo) * pad_frac)
    return lo - pad, hi + pad


def load_curves(path):
    out = {}
    for r in read_csv(path):
        key = r.get("group") or r.get("label")
        W = int(float(r.get("window", 0)))
        out.setdefault((key, W), []).append({"episode": int(float(r["episode"])),
                                             "reward_m": fnum(r.get("reward_m")),
                                             "sr_pct_m": fnum(r.get("sr_pct_m")),
                                             "latency_ms_m": fnum(r.get("latency_ms_m"))})
    for k in out:
        out[k].sort(key=lambda x: x["episode"])
    return out


def main():
    style()
    fl.ensure_dirs()
    manifest = {"time": fl.now_bjt(), "experiment": "K11-A-PPO-FixedLR", "dpi": 320, "figures": {},
                "styles": "white background; solid lines; colors consistent per algorithm; full backward sliding windows M100 from100, M150 from150, M200 from200; no extra smoothing",
                "palette": {"ppo": PPO_COLOR, "seven": SEVEN_COLOR}}
    curves = load_curves(fl.DATA / "ppo_curves_m100_m150_m200.csv")
    for k in PPO_ORDER:
        if not curves.get((k, 100)) or not curves.get((k, 200)):
            raise SystemExit(f"missing curves for {k}; run analysis after training completes")
    # ---------------- Figure 1: 2x3 M100/M200 core metrics, reward zoom ----------------
    zoom_vals = [[x["reward_m"] for x in curves[(k, W)]] for k in PPO_ORDER for W in (100, 200)]
    rlo, rhi = zoom_limits(zoom_vals)
    sr_vals = [x["sr_pct_m"] for k in PPO_ORDER for W in (100, 200) for x in curves[(k, W)]]
    sr_lo, sr_hi = zoom_limits([sr_vals], 0.05)
    lat_vals = [x["latency_ms_m"] for k in PPO_ORDER for W in (100, 200) for x in curves[(k, W)] if x["latency_ms_m"] is not None]
    lat_lo, lat_hi = zoom_limits([lat_vals], 0.05)
    fig1_src = []
    for k in PPO_ORDER:
        for W in (100, 200):
            for x in curves[(k, W)]:
                fig1_src.append({"algorithm": PPO_LABEL[k], "group": k, "window": f"M{W}", **x})
    def fig1(tag, reward_ylim):
        fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.4), sharex=True)
        for ri, W in enumerate((100, 200)):
            for k in PPO_ORDER:
                c = curves[(k, W)]
                xs = [x["episode"] for x in c]
                plot_xy(axes[ri, 0], xs, [x["reward_m"] for x in c], PPO_COLOR[k], PPO_LABEL[k])
                plot_xy(axes[ri, 1], xs, [x["sr_pct_m"] for x in c], PPO_COLOR[k], PPO_LABEL[k])
                plot_xy(axes[ri, 2], xs, [x["latency_ms_m"] for x in c], PPO_COLOR[k], PPO_LABEL[k])
            axes[ri, 0].set_title(f"Episode Reward M{W}"); axes[ri, 0].set_ylabel(f"Reward M{W}")
            axes[ri, 0].set_ylim(reward_ylim); axes[ri, 0].set_xlim(0, 6000)
            axes[ri, 1].set_title(f"Navigation Success Rate M{W}"); axes[ri, 1].set_ylabel(f"SR M{W} (%)")
            axes[ri, 1].set_ylim(sr_lo, sr_hi); axes[ri, 1].set_xlim(0, 6000)
            axes[ri, 2].set_title(f"Success Avg Single-Step Latency M{W}"); axes[ri, 2].set_ylabel("Latency (ms)")
            axes[ri, 2].set_ylim(lat_lo, lat_hi); axes[ri, 2].set_xlim(0, 6000)
            axes[ri, 0].legend(loc="lower right")
            for ci in range(3):
                axes[ri, ci].set_xlabel("Episode")
        title = ("K11-A-PPO-FixedLR: Three Learning-Rate Configs — Core Metrics (M100/M200, reward unified zoom)"
                 if reward_ylim != (0.5, 1.0) else "K11-A-PPO-FixedLR: Three Learning-Rate Configs — Core Metrics (M100/M200, reward fixed y 0.5-1.0)")
        fig.suptitle(title, y=1.01)
        fig.tight_layout()
        out = save_fig(fig, tag)
        out["reward_ylim"] = list(reward_ylim); out["sr_ylim"] = [sr_lo, sr_hi]; out["latency_ylim"] = [lat_lo, lat_hi]
        return out
    manifest["figures"]["fig1_three_lr_core_m100_m200_zoom"] = fig1("fig1_three_lr_core_m100_m200_zoom", (rlo, rhi))
    manifest["figures"]["fig1b_three_lr_core_m100_m200_reward_0p5_1p0"] = fig1("fig1b_three_lr_core_m100_m200_reward_0p5_1p0", (0.5, 1.0))
    write_csv(SRC / "fig1_source.csv", fig1_src)
    # ---------------- Figure 2: raw / M150 / M200 two versions ----------------
    raw_rows = []
    raw = {}
    for k in PPO_ORDER:
        hist = ana.load_history(HIST_PATHS[k], 6000)
        raw[k] = {r["episode"]: r["reward"] for r in hist}
        for r in hist:
            raw_rows.append({"algorithm": PPO_LABEL[k], "group": k, "episode": r["episode"], "raw_reward": r["reward"]})
    fig2_src = []
    m150 = {k: {x["episode"]: x["reward_m"] for x in curves.get((k, 150), [])} for k in PPO_ORDER}
    m200 = {k: {x["episode"]: x["reward_m"] for x in curves.get((k, 200), [])} for k in PPO_ORDER}
    for k in PPO_ORDER:
        all_eps = sorted(set(raw[k].keys()) | set(m150[k].keys()) | set(m200[k].keys()))
        for ep in all_eps:
            fig2_src.append({"algorithm": PPO_LABEL[k], "group": k, "episode": ep, "raw_reward": raw[k].get(ep),
                             "reward_m150": m150[k].get(ep), "reward_m200": m200[k].get(ep)})
    write_csv(SRC / "fig2_source.csv", fig2_src)
    raw_all = [v for k in PPO_ORDER for v in raw[k].values() if v is not None]
    raw_lo, raw_hi = min(raw_all) - 0.02, max(raw_all) + 0.02
    m150_200_all = [[v for k in PPO_ORDER for v in m150[k].values() if v is not None],
                    [v for k in PPO_ORDER for v in m200[k].values() if v is not None]]
    z150_lo, z150_hi = zoom_limits(m150_200_all, 0.08)
    outs_check = {}
    for k in PPO_ORDER:
        outs_check[k] = sum(1 for v in raw[k].values() if v is not None and (v < 0.5 or v > 1.0))
    manifest["raw_rewards_outside_0p5_1p0_counts"] = outs_check
    def fig2(tag, mode):
        fig, axes = plt.subplots(1, 3, figsize=(21.0, 7.0))
        for k in PPO_ORDER:
            eps = sorted(raw[k]); vals = [raw[k][e] for e in eps]
            axes[0].plot(eps, vals, color=PPO_COLOR[k], lw=0.7, linestyle="-", label=PPO_LABEL[k], alpha=0.9)
            plot_xy(axes[1], sorted(m150[k]), [m150[k][e] for e in sorted(m150[k])], PPO_COLOR[k], PPO_LABEL[k], 1.5)
            plot_xy(axes[2], sorted(m200[k]), [m200[k][e] for e in sorted(m200[k])], PPO_COLOR[k], PPO_LABEL[k], 1.5)
        axes[0].set_title("(a) Raw Per-Episode Reward"); axes[0].set_xlabel("Episode"); axes[0].set_ylabel("Episode Reward")
        axes[0].set_xlim(0, 6000)
        if mode == "fixed":
            axes[0].set_ylim(0.5, 1.0)
            axes[0].text(0.02, 0.03, "Note: raw rewards outside 0.5-1.0 are clipped from display; all points in source CSV.",
                         transform=axes[0].transAxes, fontsize=7.2, color="#444444")
            axes[1].set_ylim(0.5, 1.0); axes[2].set_ylim(0.5, 1.0)
            title = "K11-A-PPO-FixedLR: Reward Comparison — Fixed y 0.5-1.0 (Raw / M150 / M200)"
        else:
            axes[0].set_ylim(raw_lo, raw_hi)
            axes[1].set_ylim(z150_lo, z150_hi); axes[2].set_ylim(z150_lo, z150_hi)
            title = "K11-A-PPO-FixedLR: Reward Comparison — Raw Full Range + Unified M150/M200 Zoom"
        axes[1].set_title("(b) Reward M150"); axes[1].set_xlabel("Episode"); axes[1].set_ylabel("Reward M150"); axes[1].set_xlim(0, 6000)
        axes[2].set_title("(c) Reward M200"); axes[2].set_xlabel("Episode"); axes[2].set_ylabel("Reward M200"); axes[2].set_xlim(0, 6000)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.05))
        fig.suptitle(title, y=1.01)
        fig.tight_layout(rect=(0, 0.03, 1, 0.98))
        out = save_fig(fig, tag)
        out["raw_rewards_outside_0p5_1p0_counts"] = outs_check
        if mode == "zoom":
            out["raw_ylim"] = [raw_lo, raw_hi]; out["m150_m200_ylim"] = [z150_lo, z150_hi]
        return out
    manifest["figures"]["fig2_three_lr_reward_raw_m150_m200_fixed_0p5_1p0"] = fig2("fig2_three_lr_reward_raw_m150_m200_fixed_0p5_1p0", "fixed")
    manifest["figures"]["fig2b_three_lr_reward_raw_full_m150_m200_zoom"] = fig2("fig2b_three_lr_reward_raw_full_m150_m200_zoom", "zoom")
    # ---------------- Figure 3: LR & update stability 2x3 ----------------
    lr_phase = read_csv(fl.DATA / "lr_by_phase.csv")
    upd = read_csv(fl.DATA / "update_stability_by_phase.csv")
    phases = [p[0] for p in ana.PHASES500]
    def row_for(rows, alg_label, phase):
        for r in rows:
            if r.get("algorithm") == alg_label and r.get("phase") == phase:
                return r
        return {}
    def plot_panel(ax, metric_key, title, ylab, source_rows, use_lr=False):
        for key in PPO_ORDER:
            label = PPO_LABEL[key]
            vals = []
            for ph in phases:
                if use_lr:
                    r = row_for(source_rows, label, ph)
                    v = fnum(r.get("lr_mean"))
                else:
                    r = row_for(source_rows, label, ph)
                    v = fnum(r.get(metric_key))
                vals.append(v)
                if v is not None:
                    fig3_src.append({"panel": metric_key, "algorithm": label, "phase": ph, "value": v})
            plot_xy(ax, list(range(len(phases))), vals, PPO_COLOR[key], label, 1.6, marker="o")
        ax.set_xticks(list(range(len(phases)))); ax.set_xticklabels(phases, rotation=45, ha="right", fontsize=7)
        ax.set_title(title); ax.set_ylabel(ylab); ax.legend(fontsize=7.2)
    fig3_src = []
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.8))
    plot_panel(axes[0, 0], "lr_mean", "(a) Actual Learning Rate", "Learning Rate", lr_phase, use_lr=True)
    plot_panel(axes[0, 1], "approx_kl_mean", "(b) PPO Approximate KL", "Approx KL", upd)
    plot_panel(axes[0, 2], "policy_entropy_mean", "(c) Policy Entropy", "Entropy", upd)
    plot_panel(axes[1, 0], "clip_fraction_mean", "(d) Clip Fraction", "Clip Fraction", upd)
    plot_panel(axes[1, 1], "gradient_norm_before_clip_mean", "(e) Gradient Norm (before clip)", "Gradient norm", upd)
    plot_panel(axes[1, 2], "value_loss_mean", "(f) Value Loss", "Value loss", upd)
    fig.text(0.5, 0.005,
             "Note: Original PPO update-level logs from GD cover episodes 1-5000 only; 5001-6000 are missing and not fabricated (curves end at 5000). "
             "Gradient norm shown is pre-clip; after-clip norm for new runs is in data/update_stability_by_phase.csv; Original after-clip norm/explained variance/early-stop flags absent in historical logs.",
             ha="center", fontsize=7.2, color="#444444")
    fig.suptitle("K11-A-PPO-FixedLR: Learning Rate & PPO Update Stability (500-episode phase means)", y=1.01)
    fig.tight_layout(rect=(0, 0.025, 1, 0.98))
    manifest["figures"]["fig3_lr_and_update_stability_2x3"] = save_fig(fig, "fig3_lr_and_update_stability_2x3")
    write_csv(SRC / "fig3_source.csv", fig3_src)
    # ---------------- Figure 4: action heatmaps (3 PPO groups; nodes + experts) ----------------
    node_rows = read_csv(fl.DATA / "action_heatmap_mec_nodes.csv")
    expert_rows = read_csv(fl.DATA / "action_heatmap_experts.csv")
    node_order = [str(i) for i in range(10)]
    bins = sorted(set((int(float(r["episode_start"])), int(float(r["episode_end"]))) for r in node_rows))
    def get_mat(rows, yfield, yvals, group):
        sub = [r for r in rows if r.get("group") == group]
        mat = np.full((len(yvals), len(bins)), np.nan)
        for r in sub:
            a = int(float(r["episode_start"])); b = int(float(r["episode_end"]))
            if (a, b) not in bins:
                continue
            bi = bins.index((a, b))
            yv = str(r.get(yfield))
            if yv in yvals:
                mat[yvals.index(yv), bi] = fnum(r.get("share")) or 0.0
        return mat
    node_mats = {k: get_mat(node_rows, "mec_node", node_order, k) for k in PPO_ORDER}
    vmax_node = max(float(np.nanmax(m)) for m in node_mats.values() if m.size)
    expert_keys = sorted(set(r.get("expert") for r in expert_rows if r.get("expert") is not None))
    exp_mats = {k: get_mat(expert_rows, "expert", expert_keys, k) for k in PPO_ORDER}
    vmax_exp = max(float(np.nanmax(m)) for m in exp_mats.values() if m.size)
    fig, axes = plt.subplots(2, 3, figsize=(18.0, 8.2), sharex=True)
    for yi, (mats, ylabels, vmax, ylabel) in enumerate(((node_mats, node_order, vmax_node, "MEC candidate node index"),
                                                        (exp_mats, expert_keys, vmax_exp, "Frozen expert type"))):
        for ai, key in enumerate(PPO_ORDER):
            ax = axes[yi, ai]
            im = ax.imshow(mats[key], aspect="auto", origin="lower", cmap="Blues", vmin=0.0, vmax=vmax,
                           interpolation="nearest", extent=(-0.5, len(bins) - 0.5, -0.5, len(ylabels) - 0.5))
            ax.set_title(f"({'abc'[ai]}) {PPO_LABEL[key]}" + (" — MEC nodes" if yi == 0 else " — experts"))
            ax.set_yticks(range(len(ylabels))); ax.set_yticklabels(ylabels, fontsize=7)
            xt = list(range(0, len(bins), 4))
            ax.set_xticks(xt); ax.set_xticklabels([f"{bins[i][0]}-{bins[i][1]}" for i in xt], rotation=45, ha="right", fontsize=6.5)
            ax.grid(False)
            if ai == 0:
                ax.set_ylabel(ylabel)
            if yi == 1:
                ax.set_xlabel("Episode phase (300-ep bins)")
        fig.colorbar(im, ax=list(axes[yi].flat), fraction=0.015, pad=0.015, label="Within-phase selection share (shared per row)")
    fig.suptitle("K11-A-PPO-FixedLR: Action Selection Heatmaps — Three PPO LR Configs (same color scale per row)", y=1.01)
    fig.tight_layout()
    manifest["figures"]["fig4_three_ppos_action_heatmaps"] = save_fig(fig, "fig4_three_ppos_action_heatmaps")
    manifest["figures"]["fig4_three_ppos_action_heatmaps"]["node_color_scale_max"] = vmax_node
    manifest["figures"]["fig4_three_ppos_action_heatmaps"]["expert_color_scale_max"] = vmax_exp
    write_csv(SRC / "fig4_source.csv", [{"kind": "mec_node", **r} for r in node_rows] + [{"kind": "expert", **r} for r in expert_rows])
    # ---------------- Figure 5: bar charts last500 + last1000 ----------------
    win_rows = read_csv(fl.DATA / "ppo_window_metrics.csv")
    wm = {(r.get("group"), r.get("window")): r for r in win_rows}
    def bars(win, tag, title):
        metrics = [("reward_mean", "Mean Reward", 4, ""), ("sr_pct", "Success Rate (%)", 2, "%"),
                   ("success_avg_single_step_latency_ms", "Success Avg Single-step Latency (ms)", 2, " ms"),
                   ("sle_train_proxy", "Training SLE Proxy", 4, "")]
        fig, axes = plt.subplots(1, 4, figsize=(17.0, 4.4))
        src = []
        for ai, (mk, mlabel, nd, suffix) in enumerate(metrics):
            ax = axes[ai]
            xs = np.arange(len(PPO_ORDER)); vals = []
            for ki, key in enumerate(PPO_ORDER):
                v = fnum(wm.get((key, win), {}).get(mk))
                vals.append(v if v is not None else 0.0)
                src.append({"window": win, "algorithm": PPO_LABEL[key], "metric": mk, "value": v})
            bars_ = ax.bar(xs, vals, color=[PPO_COLOR[k] for k in PPO_ORDER], edgecolor="white", width=0.62)
            for b, v in zip(bars_, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.{nd}f}{suffix}",
                        ha="center", va="bottom", fontsize=7.2, color="#222222")
            ax.set_xticks(xs); ax.set_xticklabels([PPO_LABEL[k].replace("PPO-", "P-\n") for k in PPO_ORDER], fontsize=7.5)
            ax.set_title(mlabel)
            ymax = max(vals) if vals else 1.0
            ax.set_ylim(0, ymax * 1.18 if ymax > 0 else 1.0)
            ax.grid(axis="y", color="#DDDDDD", linewidth=0.6); ax.grid(axis="x", visible=False)
        fig.suptitle(title, y=1.02)
        fig.tight_layout()
        out = save_fig(fig, tag)
        return out, src
    o5, s5 = bars("5501-6000", "fig5_last500_stage_bars", "K11-A-PPO-FixedLR: Last 500 Episodes (5501-6000) Stage Metrics")
    o5b, s5b = bars("5001-6000", "fig5b_last1000_stage_bars", "K11-A-PPO-FixedLR: Last 1000 Episodes (5001-6000) Stage Metrics")
    manifest["figures"]["fig5_last500_stage_bars"] = o5
    manifest["figures"]["fig5b_last1000_stage_bars"] = o5b
    write_csv(SRC / "fig5_source.csv", s5 + s5b)
    # ---------------- Figure 6: seven algorithms first5000 M100/M200 ----------------
    seven = load_curves(fl.DATA / "seven_algorithms_curves_first5000.csv")
    for label in SEVEN_ORDER:
        if not seven.get((label, 100)) or not seven.get((label, 200)):
            raise SystemExit(f"missing seven-algorithm curves for {label}")
    sr7 = [x["sr_pct_m"] for l in SEVEN_ORDER for W in (100, 200) for x in seven[(l, W)]]
    sr7_lo, sr7_hi = zoom_limits([sr7], 0.05)
    lat7 = [x["latency_ms_m"] for l in SEVEN_ORDER for W in (100, 200) for x in seven[(l, W)] if x["latency_ms_m"] is not None]
    lat7_lo, lat7_hi = zoom_limits([lat7], 0.05)
    r7lo, r7hi = zoom_limits([[x["reward_m"] for x in seven[(l, W)]] for l in SEVEN_ORDER for W in (100, 200)])
    fig6_src = []
    for l in SEVEN_ORDER:
        for W in (100, 200):
            for x in seven[(l, W)]:
                fig6_src.append({"series": l, "window": f"M{W}", **x})
    write_csv(SRC / "fig6_source.csv", fig6_src)
    def fig6(tag, reward_ylim):
        fig, axes = plt.subplots(2, 3, figsize=(20.0, 10.0), sharex=True)
        for ri, W in enumerate((100, 200)):
            for l in SEVEN_ORDER:
                c = seven[(l, W)]
                xs = [x["episode"] for x in c]
                plot_xy(axes[ri, 0], xs, [x["reward_m"] for x in c], SEVEN_COLOR[l], l, 1.4)
                plot_xy(axes[ri, 1], xs, [x["sr_pct_m"] for x in c], SEVEN_COLOR[l], l, 1.4)
                plot_xy(axes[ri, 2], xs, [x["latency_ms_m"] for x in c], SEVEN_COLOR[l], l, 1.4)
            axes[ri, 0].set_title(f"Episode Reward M{W}"); axes[ri, 0].set_ylabel(f"Reward M{W}")
            axes[ri, 0].set_ylim(reward_ylim); axes[ri, 0].set_xlim(0, 5000)
            axes[ri, 1].set_title(f"Navigation Success Rate M{W}"); axes[ri, 1].set_ylabel(f"SR M{W} (%)")
            axes[ri, 1].set_ylim(sr7_lo, sr7_hi); axes[ri, 1].set_xlim(0, 5000)
            axes[ri, 2].set_title(f"Success Avg Single-Step Latency M{W}"); axes[ri, 2].set_ylabel("Latency (ms)")
            axes[ri, 2].set_ylim(lat7_lo, lat7_hi); axes[ri, 2].set_xlim(0, 5000)
            for ci in range(3):
                axes[ri, ci].set_xlabel("Episode")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.0, bbox_to_anchor=(0.5, -0.04))
        title = ("K11-A-PPO-FixedLR vs Four NetDepth-FixedLR DRL (first 5000 episodes; 4 non-PPO are 3x256 fixed 1e-4; 3 PPO are 2x256 LR configs) — Reward Zoom"
                 if reward_ylim != (0.5, 1.0) else
                 "K11-A-PPO-FixedLR vs Four NetDepth-FixedLR DRL (first 5000 episodes; 4 non-PPO 3x256 fixed1e-4; 3 PPO 2x256 LR configs) — Reward Fixed 0.5-1.0")
        fig.suptitle(title, y=1.01)
        fig.tight_layout(rect=(0, 0.035, 1, 0.98))
        out = save_fig(fig, tag)
        out["reward_ylim"] = list(reward_ylim); out["sr_ylim"] = [sr7_lo, sr7_hi]; out["latency_ylim"] = [lat7_lo, lat7_hi]
        out["note_network_config_not_strict_same"] = "Four non-PPO algorithms are 3-hidden 256-256-256 fixed LR 1e-4; three PPO configs are 2-hidden 256-256 with different LR; not a strictly same-network comparison."
        return out
    manifest["figures"]["fig6_seven_algorithms_first5000_m100_m200_zoom"] = fig6("fig6_seven_algorithms_first5000_m100_m200_zoom", (r7lo, r7hi))
    manifest["figures"]["fig6b_seven_algorithms_first5000_m100_m200_fixed_0p5_1p0"] = fig6("fig6b_seven_algorithms_first5000_m100_m200_fixed_0p5_1p0", (0.5, 1.0))
    # validate & save
    for name, rec in manifest["figures"].items():
        for k in ("png", "pdf"):
            p = Path(rec[k])
            if not p.exists() or p.stat().st_size < 10000:
                raise SystemExit(f"invalid figure {name} {k}")
    manifest["n_figures"] = len(manifest["figures"])
    manifest["n_source_csv"] = len(list(SRC.glob("fig*_source.csv")))
    fl.write_json_atomic(PLOTS / "plots_manifest.json", manifest)
    fl.write_json_atomic(fl.DATA / "plots_done.json", {"time": fl.now_bjt(), "figures": manifest["n_figures"],
                                                       "source_csv": manifest["n_source_csv"]})
    print(json.dumps({"ok": True, "n_figures": manifest["n_figures"], "n_source_csv": manifest["n_source_csv"],
                      "figures": list(manifest["figures"].keys())}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
