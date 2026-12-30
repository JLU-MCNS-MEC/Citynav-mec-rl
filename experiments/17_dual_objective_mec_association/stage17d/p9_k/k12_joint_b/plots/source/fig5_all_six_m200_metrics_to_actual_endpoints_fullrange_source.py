#!/usr/bin/env python3
"""K12-Joint-B Figures 1–9: exact layouts, algorithm colors, PNG300dpi + PDF + source CSV + reproducible script.
No secondary smoothing: only strict M100/M150/M200 rolling means from raw per-episode histories (or bar-window means).
Modes: routeA (Fig1,2,8), routeB (Fig3,9), all (all Fig1–9)."""
from __future__ import annotations
import argparse, json, math, shutil, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc
import j_export as je
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROUTE_A = ["sac", "ddqn", "dqn"]; ROUTE_B = ["ppo", "ddpg", "td3"]; ALL6 = ["ppo", "sac", "ddqn", "ddpg", "dqn", "td3"]
LABEL = jc.ALGO_LABEL
COL = {"ppo": "#1F4E79", "sac": "#2E8B57", "ddpg": "#C2185B", "ddqn": "#6A3D9A", "dqn": "#E67E22", "td3": "#5F7A8A"}
OLDC = "#7F8C8D"; EARLY = "#B0BEC5"; LATE = "#1F4E79"
OLD_DIRS = {"ppo": "K12-Joint-A-PPO-LR5-Decay", "sac": "K12-Joint-A-SAC-S3", "ddqn": "K12-Joint-A-DDQN-D3-B128",
            "ddpg": "K12-Joint-A-DDPG-D2-B64", "dqn": "K12-Joint-A-DQN-Standard-B128", "td3": "K12-Joint-A-TD3-T0"}
MAN = []

def run_dir(aid): return Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]["run_dir"])
def rows_new(aid): return je.load_rows(run_dir(aid))
def rows_old(aid):
    t = jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]
    sd = t.get("source_tasks_dir")
    p = Path(sd) if sd else (Path(jc.SERVER_ROOT).parent / "k12_joint_a" / "runs" / OLD_DIRS[aid])
    return je.load_rows(p)
def curves(rows, windows=(100, 150, 200)):
    return je.rolling_series(rows, windows=windows)
def in_reward_range(vals):
    vv = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return (not vv) or (min(vv) >= 0.4 - 1e-12 and max(vv) <= 0.8 + 1e-12)

def setup():
    plt.rcParams.update({"axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.7,
                         "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10.5,
                         "legend.fontsize": 8.5, "figure.titlesize": 14, "savefig.bbox": "tight",
                         "figure.facecolor": "white", "axes.facecolor": "white"})

def style(ax, title, xlab="", ylab=""):
    ax.set_facecolor("white"); ax.grid(True, color="#dddddd", linewidth=0.7, alpha=0.9)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    if title: ax.set_title(title, fontsize=12)
    if xlab: ax.set_xlabel(xlab, fontsize=10.5)
    if ylab: ax.set_ylabel(ylab, fontsize=10.5)
    ax.tick_params(labelsize=9)

def save_fig(fig, figid, stem, csvs):
    jc.PLOTS.mkdir(parents=True, exist_ok=True); jc.SRC.mkdir(parents=True, exist_ok=True)
    png = jc.PLOTS / f"{stem}.png"; pdf = jc.PLOTS / f"{stem}.pdf"; src = jc.SRC / f"{stem}_source.py"
    fig.savefig(png, dpi=300); fig.savefig(pdf); plt.close(fig)
    shutil.copyfile(__file__, src)
    MAN.append({"figure": figid, "stem": stem, "png": str(png), "pdf": str(pdf),
                "source_csv": [str(x) for x in csvs], "source_script": str(src), "dpi": 300, "time": jc.now_bjt()})

def wcsv(name, rows, fields=None):
    p = jc.SRC / name; p.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        jc.write_csv(p, rows, fieldnames=fields or list(rows[0].keys()))
    else: p.write_text("", encoding="utf-8")
    return p

def maybe_full(flag, fig_builder, figid, stem, csvs):
    save_fig(fig_builder(False), figid, stem, csvs)
    if flag:
        save_fig(fig_builder(True), figid + "_fullrange", stem + "_fullrange", csvs)

# ---------------- Figure 1 ----------------
def fig1():
    old = {a: curves(rows_old(a), (100, 200)) for a in ROUTE_A}
    new = {a: curves(rows_new(a), (100, 200)) for a in ROUTE_A}
    rows = []
    for tag, data in (("K12-A_old", old), ("K12-B_new", new)):
        for aid in ROUTE_A:
            eps, c = data[aid]
            for i, ep in enumerate(eps):
                rows.append({"configuration": tag, "algorithm": aid, "Algorithm": LABEL[aid], "episode": ep,
                             "reward_m100": c[100]["reward"][i], "reward_m200": c[200]["reward"][i]})
    csv = wcsv("fig1_routeA_old_vs_new_reward_m100_m200_source.csv", rows)
    vals = [r[k] for r in rows for k in ("reward_m100", "reward_m200") if r[k] is not None]
    flag = not in_reward_range(vals)
    def build(full):
        fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), sharex=True)
        for ri, W in enumerate((100, 200)):
            for ci, aid in enumerate(ROUTE_A):
                ax = axes[ri, ci]
                for tag, data, col, lab in (("old", old, OLDC, "K12-A old"), ("new", new, COL[aid], "K12-B new")):
                    eps, c = data[aid]
                    xs = [eps[i] for i, v in enumerate(c[W]["reward"]) if v is not None]
                    ys = [v for v in c[W]["reward"] if v is not None]
                    ax.plot(xs, ys, color=col, linewidth=2.2, linestyle="-", label=lab)
                style(ax, f"{LABEL[aid]} — Reward M{W}", "Episode" if ri == 1 else "", "Reward")
                ax.set_xlim(0, 4000)
                if not full: ax.set_ylim(0.4, 0.8)
                ax.legend(loc="best", frameon=False)
        fig.suptitle("Figure 1. Route A (restored original hyperparameters) vs K12-A old — Reward M100 / M200 (Ep1–4000)" + (" — FULL Y RANGE" if full else ""), y=0.995)
        fig.tight_layout(); return fig
    maybe_full(flag, build, "Figure1", "fig1_routeA_old_vs_new_reward_m100_m200", [csv])

# ---------------- Figure 2 ----------------
def fig2():
    data = {a: curves(rows_new(a), (200,)) for a in ROUTE_A}
    rows = []
    for aid in ROUTE_A:
        eps, c = data[aid]
        for i, ep in enumerate(eps):
            rows.append({"algorithm": aid, "Algorithm": LABEL[aid], "episode": ep,
                         "reward_m200": c[200]["reward"][i], "sr_pct_m200": (c[200]["sr"][i] * 100.0 if c[200]["sr"][i] is not None else None),
                         "L_success_ms_m200": c[200]["lat"][i]})
    csv = wcsv("fig2_routeA_restored_training_curves_m200_source.csv", rows)
    flag = not in_reward_range([r["reward_m200"] for r in rows])
    latmax = max([r["L_success_ms_m200"] for r in rows if r["L_success_ms_m200"] is not None] or [350.0])
    def build(full):
        fig, axes = plt.subplots(3, 3, figsize=(17, 12.5), sharex=True)
        specs = [("reward_m200", "Reward", "Reward"), ("sr_pct_m200", "Success Rate (%)", "SR (%)"), ("L_success_ms_m200", "Successful-task avg single-step latency (ms)", "Latency (ms)")]
        for ri, aid in enumerate(ROUTE_A):
            eps, c = data[aid]
            for ci, (key, title, ylab) in enumerate(specs):
                ax = axes[ri, ci]
                if key == "reward_m200": xs = [eps[i] for i, v in enumerate(c[200]["reward"]) if v is not None]; ys = [v for v in c[200]["reward"] if v is not None]
                elif key == "sr_pct_m200": xs = [eps[i] for i, v in enumerate(c[200]["sr"]) if v is not None]; ys = [v * 100.0 for v in c[200]["sr"] if v is not None]
                else: xs = [eps[i] for i, v in enumerate(c[200]["lat"]) if v is not None]; ys = [v for v in c[200]["lat"] if v is not None]
                ax.plot(xs, ys, color=COL[aid], linewidth=2.2, linestyle="-", label=LABEL[aid])
                style(ax, f"{LABEL[aid]} — {title}", "Episode" if ri == 2 else "", ylab)
                ax.set_xlim(0, 4000)
                if key == "reward_m200" and not full: ax.set_ylim(0.4, 0.8)
                elif key == "sr_pct_m200": ax.set_ylim(0, 100)
                elif key == "L_success_ms_m200": ax.set_ylim(0, max(350.0, latmax * 1.05))
                ax.legend(loc="best", frameon=False)
        fig.suptitle("Figure 2. Route A restored original hyperparameters — training metrics M200 (Ep1–4000)" + (" — FULL Y RANGE" if full else ""), y=0.995)
        fig.tight_layout(); return fig
    maybe_full(flag, build, "Figure2", "fig2_routeA_restored_training_curves_m200", [csv])

# ---------------- Figure 3 ----------------
def fig3():
    data = {a: curves(rows_new(a), (200,)) for a in ROUTE_B}
    rows = []
    for aid in ROUTE_B:
        eps, c = data[aid]
        for i, ep in enumerate(eps):
            rows.append({"algorithm": aid, "Algorithm": LABEL[aid], "episode": ep,
                         "reward_m200": c[200]["reward"][i], "sr_pct_m200": (c[200]["sr"][i] * 100.0 if c[200]["sr"][i] is not None else None),
                         "L_success_ms_m200": c[200]["lat"][i]})
    csv = wcsv("fig3_routeB_continuation_m200_metrics_ep1_6000_source.csv", rows)
    flag = not in_reward_range([r["reward_m200"] for r in rows])
    latmax = max([r["L_success_ms_m200"] for r in rows if r["L_success_ms_m200"] is not None] or [350.0])
    def build(full):
        fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))
        specs = [("reward", "Reward M200", "Reward"), ("sr", "Success Rate M200", "SR (%)"), ("lat", "Latency M200", "Successful-task avg single-step latency (ms)")]
        for ci, (key, title, ylab) in enumerate(specs):
            ax = axes[ci]
            for aid in ROUTE_B:
                eps, c = data[aid]
                if key == "reward": xs = [eps[i] for i, v in enumerate(c[200]["reward"]) if v is not None]; ys = [v for v in c[200]["reward"] if v is not None]
                elif key == "sr": xs = [eps[i] for i, v in enumerate(c[200]["sr"]) if v is not None]; ys = [v * 100.0 for v in c[200]["sr"] if v is not None]
                else: xs = [eps[i] for i, v in enumerate(c[200]["lat"]) if v is not None]; ys = [v for v in c[200]["lat"] if v is not None]
                ax.plot(xs, ys, color=COL[aid], linewidth=2.2, linestyle="-", label=LABEL[aid])
            ax.axvline(4000, color="#555555", linestyle="--", linewidth=1.3)
            ax.text(4000, 0.98, " Ep4000 continuation boundary", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=8.5, color="#444444")
            style(ax, title, "Episode (merged K12-A Ep1–4000 + new Ep4001–6000)", ylab)
            ax.set_xlim(0, 6000)
            if key == "reward" and not full: ax.set_ylim(0.4, 0.8)
            elif key == "sr": ax.set_ylim(0, 100)
            elif key == "lat": ax.set_ylim(0, max(350.0, latmax * 1.05))
            ax.legend(loc="best", frameon=False)
        fig.suptitle("Figure 3. Route B full-state continuation PPO / DDPG / TD3 — M200 metrics Ep1–6000 (no reset at Ep4000)" + (" — FULL Y RANGE" if full else ""), y=1.01)
        fig.tight_layout(); return fig
    maybe_full(flag, build, "Figure3", "fig3_routeB_continuation_m200_metrics_ep1_6000", [csv])

# ---------------- Figure 4 ----------------
def fig4():
    data = {a: curves(rows_new(a), (100, 150, 200)) for a in ALL6}
    rows = []
    for aid in ALL6:
        eps, c = data[aid]
        for i, ep in enumerate(eps):
            rows.append({"algorithm": aid, "Algorithm": LABEL[aid], "route": jc.ROUTE[aid], "episode": ep,
                         "reward_m100": c[100]["reward"][i], "reward_m150": c[150]["reward"][i], "reward_m200": c[200]["reward"][i]})
    csv = wcsv("fig4_all_six_reward_m100_m150_m200_source.csv", rows)
    vals = [r[k] for r in rows for k in ("reward_m100", "reward_m150", "reward_m200") if r[k] is not None]
    flag = not in_reward_range(vals)
    def build(full):
        fig, axes = plt.subplots(1, 3, figsize=(19, 5.8), sharey=True)
        for ci, W in enumerate((100, 150, 200)):
            ax = axes[ci]
            for aid in ALL6:
                eps, c = data[aid]
                xs = [eps[i] for i, v in enumerate(c[W]["reward"]) if v is not None]
                ys = [v for v in c[W]["reward"] if v is not None]
                ax.plot(xs, ys, color=COL[aid], linewidth=2.0, linestyle="-", label=LABEL[aid])
            style(ax, f"Reward M{W}", "Episode", "Reward" if ci == 0 else "")
            ax.set_xlim(0, 6000)
            if not full: ax.set_ylim(0.4, 0.8)
            ax.legend(loc="best", frameon=False, fontsize=8)
        fig.suptitle("Figure 4. All six algorithms — Reward M100/M150/M200 (Route B to Ep6000, Route A to Ep4000; no extrapolation)" + (" — FULL Y RANGE" if full else ""), y=1.01)
        fig.tight_layout(); return fig
    maybe_full(flag, build, "Figure4", "fig4_all_six_reward_m100_m150_m200_to_actual_endpoints", [csv])

# ---------------- Figure 5 ----------------
def fig5():
    data = {a: curves(rows_new(a), (200,)) for a in ALL6}
    rows = []
    for aid in ALL6:
        eps, c = data[aid]
        for i, ep in enumerate(eps):
            rows.append({"algorithm": aid, "Algorithm": LABEL[aid], "route": jc.ROUTE[aid], "episode": ep,
                         "reward_m200": c[200]["reward"][i], "sr_pct_m200": (c[200]["sr"][i] * 100.0 if c[200]["sr"][i] is not None else None),
                         "L_success_ms_m200": c[200]["lat"][i]})
    csv = wcsv("fig5_all_six_m200_metrics_source.csv", rows)
    flag = not in_reward_range([r["reward_m200"] for r in rows])
    latmax = max([r["L_success_ms_m200"] for r in rows if r["L_success_ms_m200"] is not None] or [350.0])
    def build(full):
        fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))
        specs = [("reward", "Reward M200", "Reward"), ("sr", "Success Rate M200", "SR (%)"), ("lat", "Latency M200", "Successful-task avg single-step latency (ms)")]
        for ci, (key, title, ylab) in enumerate(specs):
            ax = axes[ci]
            for aid in ALL6:
                eps, c = data[aid]
                if key == "reward": xs = [eps[i] for i, v in enumerate(c[200]["reward"]) if v is not None]; ys = [v for v in c[200]["reward"] if v is not None]
                elif key == "sr": xs = [eps[i] for i, v in enumerate(c[200]["sr"]) if v is not None]; ys = [v * 100.0 for v in c[200]["sr"] if v is not None]
                else: xs = [eps[i] for i, v in enumerate(c[200]["lat"]) if v is not None]; ys = [v for v in c[200]["lat"] if v is not None]
                ax.plot(xs, ys, color=COL[aid], linewidth=2.0, linestyle="-", label=LABEL[aid])
            style(ax, title, "Episode", ylab)
            ax.set_xlim(0, 6000)
            if key == "reward" and not full: ax.set_ylim(0.4, 0.8)
            elif key == "sr": ax.set_ylim(0, 100)
            elif key == "lat": ax.set_ylim(0, max(350.0, latmax * 1.05))
            ax.legend(loc="best", frameon=False, fontsize=8)
        fig.suptitle("Figure 5. All six algorithms — M200 Reward / SR / Latency (Route B to Ep6000, Route A to Ep4000)" + (" — FULL Y RANGE" if full else ""), y=1.01)
        fig.tight_layout(); return fig
    maybe_full(flag, build, "Figure5", "fig5_all_six_m200_metrics_to_actual_endpoints", [csv])

# ---------------- Figure 6 ----------------
def fig6():
    old = {a: curves(rows_old(a), (200,)) for a in ALL6}
    new = {a: curves(rows_new(a)[:4000], (200,)) for a in ALL6}
    rows = []
    for tag, data in (("Old_K12A", old), ("New_K12B", new)):
        for aid in ALL6:
            eps, c = data[aid]
            for i, ep in enumerate(eps):
                rows.append({"configuration": tag, "algorithm": aid, "Algorithm": LABEL[aid], "episode": ep,
                             "reward_m200": c[200]["reward"][i],
                             "sr_pct_m200": (c[200]["sr"][i] * 100.0 if c[200]["sr"][i] is not None else None),
                             "L_success_ms_m200": c[200]["lat"][i]})
    csv = wcsv("fig6_old_k12a_vs_new_k12b_six_m200_unified_ep1_4000_source.csv", rows)
    flag = not in_reward_range([r["reward_m200"] for r in rows])
    latmax = max([r["L_success_ms_m200"] for r in rows if r["L_success_ms_m200"] is not None] or [350.0])
    def build(full):
        fig, axes = plt.subplots(2, 3, figsize=(17, 10.5), sharex=True)
        specs = [("reward", "Reward M200", "Reward"), ("sr", "Success Rate M200", "SR (%)"), ("lat", "Latency M200", "Successful-task avg single-step latency (ms)")]
        for ri, (tag, data, rowlab) in enumerate((("Old K12-A", old, "Old K12-A (Ep1–4000)"), ("New K12-B", new, "New K12-B (Ep1–4000 unified)"))):
            for ci, (key, title, ylab) in enumerate(specs):
                ax = axes[ri, ci]
                for aid in ALL6:
                    eps, c = data[aid]
                    if key == "reward": xs = [eps[i] for i, v in enumerate(c[200]["reward"]) if v is not None]; ys = [v for v in c[200]["reward"] if v is not None]
                    elif key == "sr": xs = [eps[i] for i, v in enumerate(c[200]["sr"]) if v is not None]; ys = [v * 100.0 for v in c[200]["sr"] if v is not None]
                    else: xs = [eps[i] for i, v in enumerate(c[200]["lat"]) if v is not None]; ys = [v for v in c[200]["lat"] if v is not None]
                    ax.plot(xs, ys, color=COL[aid], linewidth=2.0, linestyle="-", label=LABEL[aid])
                style(ax, f"{rowlab} — {title}", "Episode" if ri == 1 else "", ylab)
                ax.set_xlim(0, 4000)
                if key == "reward" and not full: ax.set_ylim(0.4, 0.8)
                elif key == "sr": ax.set_ylim(0, 100)
                elif key == "lat": ax.set_ylim(0, max(350.0, latmax * 1.05))
                ax.legend(loc="best", frameon=False, fontsize=7.5)
        fig.suptitle("Figure 6. Old K12-A six algorithms vs New K12-B six algorithms — unified Ep1–4000 M200 comparison" + (" — FULL Y RANGE" if full else ""), y=0.995)
        fig.tight_layout(); return fig
    maybe_full(flag, build, "Figure6", "fig6_old_k12a_vs_new_k12b_six_m200_unified_ep1_4000", [csv])

# ---------------- Figure 7 ----------------
def fig7():
    data = {a: curves(rows_new(a), (200,)) for a in ALL6}
    rows = []
    for aid in ALL6:
        eps, c = data[aid]
        for i, ep in enumerate(eps):
            bw = c[200]["bandwidth_hz"][i]
            rows.append({"algorithm": aid, "Algorithm": LABEL[aid], "route": jc.ROUTE[aid], "episode": ep,
                         "mean_power_w_m200": c[200]["power"][i],
                         "mean_bandwidth_mhz_m200": (bw / 1e6 if bw is not None else None),
                         "joint_sat95_pct_m200": (c[200]["joint_sat95"][i] * 100.0 if c[200]["joint_sat95"][i] is not None else None)})
    csv = wcsv("fig7_resource_curves_source.csv", rows)
    def build():
        fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))
        specs = [("mean_power_w_m200", "Mean Power M200", "Mean transmit power P (W)", (0.05, 0.2)),
                 ("mean_bandwidth_mhz_m200", "Mean Bandwidth M200", "Mean bandwidth B (MHz)", (2.0, 10.0)),
                 ("joint_sat95_pct_m200", "Joint Saturation@95 M200", "Joint saturation@95 (%)", (0.0, 100.0))]
        for ci, (key, title, ylab, ylim) in enumerate(specs):
            ax = axes[ci]
            for aid in ALL6:
                eps, c = data[aid]
                if key == "mean_power_w_m200": xs = [eps[i] for i, v in enumerate(c[200]["power"]) if v is not None]; ys = [v for v in c[200]["power"] if v is not None]
                elif key == "mean_bandwidth_mhz_m200": xs = [eps[i] for i, v in enumerate(c[200]["bandwidth_hz"]) if v is not None]; ys = [v / 1e6 for v in c[200]["bandwidth_hz"] if v is not None]
                else: xs = [eps[i] for i, v in enumerate(c[200]["joint_sat95"]) if v is not None]; ys = [v * 100.0 for v in c[200]["joint_sat95"] if v is not None]
                ax.plot(xs, ys, color=COL[aid], linewidth=2.0, linestyle="-", label=LABEL[aid])
            style(ax, title, "Episode", ylab); ax.set_xlim(0, 6000); ax.set_ylim(*ylim)
            ax.legend(loc="best", frameon=False, fontsize=8)
        fig.suptitle("Figure 7. Resource optimization curves — Mean P, Mean B, Joint saturation@95 (M200; six algorithms to actual endpoints)", y=1.01)
        fig.tight_layout(); return fig
    save_fig(build(), "Figure7", "fig7_resource_curves_meanP_meanB_jointSat95_m200_to_endpoints", [csv])

# ---------------- Figure 8 ----------------
def window_bar_metrics(rows, s, e):
    m = je.summarize_window(rows, s, e)
    return {"Reward": m.get("reward_mean"), "SR": m.get("sr_pct"), "Latency": m.get("L_success_ms"), "SLE": m.get("training_sle")}

def grouped_bars(figid, stem, algos, series, metric_cols, csv_rows, ylabels, title, reward_panel=True, ylims=None):
    vals_reward = [r["value"] for r in csv_rows if r["metric"] == "Reward" and r["value"] is not None]
    flag = reward_panel and not in_reward_range(vals_reward)
    def build(full):
        fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
        x = np.arange(len(algos)); width = 0.36
        for ax, metric in zip(axes.ravel(), metric_cols):
            for si, (tag, vals_by_algo, col, hatch) in enumerate(series):
                ys = [vals_by_algo[a][metric] for a in algos]
                xs = x + (si - 0.5) * width
                bars = ax.bar(xs, [0 if v is None else v for v in ys], width=width * 0.94, color=col, edgecolor="white", linewidth=0.8, hatch=hatch, label=tag)
                for bi, (b, v) in enumerate(zip(bars, ys)):
                    if v is None: continue
                    txt = f"{v:.3f}" if metric == "Reward" else (f"{v:.2f}" if metric in ("SR", "Latency") else f"{v:.3f}")
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), txt, ha="center", va="bottom", fontsize=7.5, color="#222222")
            style(ax, f"{metric}", "", ylabels[metric])
            ax.set_xticks(x); ax.set_xticklabels([LABEL[a] for a in algos], fontsize=8.5)
            ax.set_xlim(-0.6, len(algos) - 0.4)
            if metric == "Reward":
                if not full: ax.set_ylim(0.4, 0.8)
            elif metric == "SR": ax.set_ylim(0, 105)
            elif ylims and metric in ylims: ax.set_ylim(*ylims[metric])
            else:
                mx = max([v for r in csv_rows if r["metric"] == metric for v in [r["value"]] if v is not None] or [1.0])
                ax.set_ylim(0, mx * 1.15 if mx > 0 else 1.0)
            ax.legend(loc="best", frameon=False, fontsize=8.5)
        fig.suptitle(title + (" — FULL Y RANGE" if full else ""), y=0.995)
        fig.tight_layout(); return fig
    csv = wcsv(f"{stem}_source.csv", csv_rows, fields=["algorithm", "Algorithm", "metric", "series", "window", "value"])
    save_fig(build(False), figid, stem, [csv])
    if flag: save_fig(build(True), figid + "_fullrange", stem + "_fullrange", [csv])

def fig8():
    old = {a: window_bar_metrics(rows_old(a), 3501, 4000) for a in ROUTE_A}
    new = {a: window_bar_metrics(rows_new(a), 3501, 4000) for a in ROUTE_A}
    metrics = ["Reward", "SR", "Latency", "SLE"]
    rows = []
    for aid in ROUTE_A:
        for m in metrics:
            rows.append({"algorithm": aid, "Algorithm": LABEL[aid], "metric": m, "series": "K12-A old", "window": "3501-4000", "value": old[aid][m]})
            rows.append({"algorithm": aid, "Algorithm": LABEL[aid], "metric": m, "series": "K12-B new", "window": "3501-4000", "value": new[aid][m]})
    series = [("K12-A old", old, OLDC, None), ("K12-B new", new, None, None)]
    # per-algo color for new series handled via custom wrapper below
    # build custom because new bars differ by algorithm
    csv = wcsv("fig8_routeA_last500_old_vs_new_bars_source.csv", rows, fields=["algorithm", "Algorithm", "metric", "series", "window", "value"])
    vals_reward = [r["value"] for r in rows if r["metric"] == "Reward" and r["value"] is not None]
    flag = not in_reward_range(vals_reward)
    ylabels = {"Reward": "Reward mean", "SR": "SR (%)", "Latency": "Successful-task avg single-step latency (ms)", "SLE": "SLE_train"}
    def build(full):
        fig, axes = plt.subplots(2, 2, figsize=(13, 9.5)); x = np.arange(len(ROUTE_A)); width = 0.36
        for ax, metric in zip(axes.ravel(), metrics):
            for si, (tag, data) in enumerate([("K12-A old", old), ("K12-B new", new)]):
                ys = [data[a][metric] for a in ROUTE_A]; xs = x + (si - 0.5) * width
                cols = [OLDC] * len(ROUTE_A) if si == 0 else [COL[a] for a in ROUTE_A]
                for xi, yi, ci in zip(xs, ys, cols):
                    b = ax.bar(xi, 0 if yi is None else yi, width=width * 0.94, color=ci, edgecolor="white", linewidth=0.8)
                    if yi is not None:
                        txt = f"{yi:.3f}" if metric in ("Reward", "SLE") else (f"{yi:.2f}")
                        ax.text(xi, b[0].get_height(), txt, ha="center", va="bottom", fontsize=7.5, color="#222222")
            # legend proxies
            ax.bar([], [], color=OLDC, label="K12-A old"); ax.bar([], [], color="#4C6A92", label="K12-B new (algorithm color)")
            style(ax, metric, "", ylabels[metric]); ax.set_xticks(x); ax.set_xticklabels([LABEL[a] for a in ROUTE_A], fontsize=8.5)
            ax.set_xlim(-0.6, len(ROUTE_A) - 0.4)
            if metric == "Reward":
                if not full: ax.set_ylim(0.4, 0.8)
            elif metric == "SR": ax.set_ylim(0, 105)
            else:
                mx = max([r["value"] for r in rows if r["metric"] == metric and r["value"] is not None] or [1.0]); ax.set_ylim(0, mx * 1.15 if mx > 0 else 1.0)
            ax.legend(loc="best", frameon=False, fontsize=8.5)
        fig.suptitle("Figure 8. Route A old vs new (Ep3501–4000) — Reward / SR / Latency / SLE bars" + (" — FULL Y RANGE" if full else ""), y=0.995)
        fig.tight_layout(); return fig
    save_fig(build(False), "Figure8", "fig8_routeA_last500_old_vs_new_bars", [csv])
    if flag: save_fig(build(True), "Figure8_fullrange", "fig8_routeA_last500_old_vs_new_bars_fullrange", [csv])

# ---------------- Figure 9 ----------------
def fig9():
    early = {a: window_bar_metrics(rows_new(a), 3501, 4000) for a in ROUTE_B}
    late = {a: window_bar_metrics(rows_new(a), 5501, 6000) for a in ROUTE_B}
    metrics = ["Reward", "SR", "Latency", "SLE"]
    rows = []
    for aid in ROUTE_B:
        for m in metrics:
            rows.append({"algorithm": aid, "Algorithm": LABEL[aid], "metric": m, "series": "Ep3501-4000", "window": "3501-4000", "value": early[aid][m]})
            rows.append({"algorithm": aid, "Algorithm": LABEL[aid], "metric": m, "series": "Ep5501-6000", "window": "5501-6000", "value": late[aid][m]})
    csv = wcsv("fig9_routeB_last500_ep3501_4000_vs_ep5501_6000_bars_source.csv", rows, fields=["algorithm", "Algorithm", "metric", "series", "window", "value"])
    vals_reward = [r["value"] for r in rows if r["metric"] == "Reward" and r["value"] is not None]
    flag = not in_reward_range(vals_reward)
    ylabels = {"Reward": "Reward mean", "SR": "SR (%)", "Latency": "Successful-task avg single-step latency (ms)", "SLE": "SLE_train"}
    def build(full):
        fig, axes = plt.subplots(2, 2, figsize=(13, 9.5)); x = np.arange(len(ROUTE_B)); width = 0.36
        for ax, metric in zip(axes.ravel(), metrics):
            for si, (tag, data) in enumerate([("Ep3501–4000", early), ("Ep5501–6000", late)]):
                ys = [data[a][metric] for a in ROUTE_B]; xs = x + (si - 0.5) * width
                cols = [EARLY] * len(ROUTE_B) if si == 0 else [COL[a] for a in ROUTE_B]
                for xi, yi, ci in zip(xs, ys, cols):
                    b = ax.bar(xi, 0 if yi is None else yi, width=width * 0.94, color=ci, edgecolor="white", linewidth=0.8)
                    if yi is not None:
                        txt = f"{yi:.3f}" if metric in ("Reward", "SLE") else (f"{yi:.2f}")
                        ax.text(xi, b[0].get_height(), txt, ha="center", va="bottom", fontsize=7.5, color="#222222")
            ax.bar([], [], color=EARLY, label="Ep3501–4000 (before continuation window)"); ax.bar([], [], color="#4C6A92", label="Ep5501–6000 (after continuation, algorithm color)")
            style(ax, metric, "", ylabels[metric]); ax.set_xticks(x); ax.set_xticklabels([LABEL[a] for a in ROUTE_B], fontsize=8.5)
            ax.set_xlim(-0.6, len(ROUTE_B) - 0.4)
            if metric == "Reward":
                if not full: ax.set_ylim(0.4, 0.8)
            elif metric == "SR": ax.set_ylim(0, 105)
            else:
                mx = max([r["value"] for r in rows if r["metric"] == metric and r["value"] is not None] or [1.0]); ax.set_ylim(0, mx * 1.15 if mx > 0 else 1.0)
            ax.legend(loc="best", frameon=False, fontsize=8)
        fig.suptitle("Figure 9. Route B continuation PPO / DDPG / TD3 — Ep3501–4000 vs Ep5501–6000 bars" + (" — FULL Y RANGE" if full else ""), y=0.995)
        fig.tight_layout(); return fig
    save_fig(build(False), "Figure9", "fig9_routeB_last500_ep3501_4000_vs_ep5501_6000_bars", [csv])
    if flag: save_fig(build(True), "Figure9_fullrange", "fig9_routeB_last500_ep3501_4000_vs_ep5501_6000_bars_fullrange", [csv])

def dump_manifest(mode):
    jc.write_json_atomic(jc.PLOTS / "plots_manifest.json", {"time": jc.now_bjt(), "mode": mode, "figures": MAN})
    return MAN

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scope", choices=["routeA", "routeB", "all"], required=True); args = ap.parse_args()
    setup(); jc.ensure_dirs(); MAN.clear()
    if args.scope in ("routeA", "all"): fig1(); fig2(); fig8()
    if args.scope in ("routeB", "all"): fig3(); fig9()
    if args.scope == "all": fig4(); fig5(); fig6(); fig7()
    m = dump_manifest(args.scope)
    print(json.dumps({"ok": True, "scope": args.scope, "n_figures": len(m), "stems": [x["stem"] for x in m]}, ensure_ascii=False)); return 0
if __name__ == "__main__":
    sys.exit(main())
