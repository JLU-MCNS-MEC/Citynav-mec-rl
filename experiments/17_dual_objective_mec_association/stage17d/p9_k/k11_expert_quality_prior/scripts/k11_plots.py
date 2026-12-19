#!/usr/bin/env python3
"""Generate the 7 required K11 figures (PNG 300dpi + PDF + source CSV).
English legends/titles; fixed algorithm colors: DQN blue, DDPG brown, PPO green,
SAC orange, TD3 purple."""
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
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11_common as kc
ROOT = kc.K11_ROOT
DATA = ROOT / "data"
PLOTS = ROOT / "plots"
(PLOTS / "data").mkdir(parents=True, exist_ok=True)

COLORS = {"dqn": "#1f77b4", "ddpg": "#8c564b", "ppo": "#2ca02c", "sac": "#ff7f0e", "td3": "#9467bd"}
ALGOS = ["dqn", "ddpg", "ppo", "td3", "sac"]
ALGOS_AB = ["dqn", "ddpg", "ppo"]
DISPLAY = {"dqn": "DQN", "ddpg": "DDPG", "ppo": "PPO", "td3": "TD3", "sac": "SAC"}
HEUR_COLORS = {"min_latency": "#7f7f7f", "max_quality_sr": "#111111", "weighted05_sr": "#bcbd22"}
HEUR_NAMES = {"min_latency": "Min-Latency", "max_quality_sr": "Max-Quality-SR", "weighted05_sr": "Weighted05-SR"}
HEUR_LS = {"min_latency": "-", "max_quality_sr": "--", "weighted05_sr": "-."}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fieldnames=None):
    if not rows:
        Path(path).write_text("")
        return
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r:
                if k not in fieldnames: fieldnames.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def savefig(fig, name):
    fig.savefig(PLOTS / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(PLOTS / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fv(x):
    if x is None or x == "" or x == "None": return None
    try: return float(x)
    except: return None


def load_all():
    metrics = read_csv(ROOT / "K11_ALL_METRICS.csv")
    curves = read_csv(ROOT / "K11_LCSR_CURVES.csv")
    ws = read_csv(ROOT / "K11_WEIGHT_SENSITIVITY.csv")
    tstats = json.loads((DATA / "k11_training_stats.json").read_text())
    pareto = json.loads((DATA / "k11_pareto.json").read_text())
    sel = json.loads((DATA / "k11c_dev300_reselection.json").read_text())
    return metrics, curves, ws, tstats, pareto, sel


def no_axes(ax):
    ax.grid(True, alpha=0.25, linewidth=0.6)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def fig1(metrics, curves, ws, tstats, pareto, sel):
    # 3x3 rows K10-A/K11-A/K11-B, cols reward/SR/latency M100; DQN/DDPG/PPO
    rows = [r for r in tstats["m100_curves"] if r["algorithm"] in ALGOS_AB]
    src = []
    for r in rows:
        src.append({"variant": r["variant"], "algorithm": r["algorithm"], "episode": r["episode"],
                    "reward_m100": r["reward_m100"], "sr_m100": r["sr_m100"],
                    "latency_m100_ms": r["latency_m100_ms"], "m100_window_len": r["m100_window_len"]})
    write_csv(PLOTS / "data" / "fig1_source.csv", src)
    latmax = max([fv(r["latency_m100_ms"]) or 0 for r in rows if r["variant"] in ("K10-A", "K11-A", "K11-B")] + [1.0])
    lat_upper = max(50.0, math.ceil(latmax * 1.15 / 50.0) * 50.0)
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), sharex=True)
    metric_cols = [("reward_m100", "Episode Reward M100", 0.0, 1.0),
                   ("sr_m100", "Success Rate M100 (%)", 0.0, 100.0),
                   ("latency_m100_ms", "Successful-task Avg Single-step Latency M100 (ms)", 0.0, lat_upper)]
    for ri, variant in enumerate(["K10-A", "K11-A", "K11-B"]):
        for ci, (key, ylabel, ymin, ymax) in enumerate(metric_cols):
            ax = axes[ri, ci]
            for algo in ALGOS_AB:
                sub = [r for r in rows if r["variant"] == variant and r["algorithm"] == algo]
                if not sub: continue
                xs = [int(r["episode"]) for r in sub]
                ys = []
                for r in sub:
                    v = fv(r[key])
                    ys.append((v * 100.0) if (key == "sr_m100" and v is not None) else (v if v is not None else np.nan))
                ax.plot(xs, ys, color=COLORS[algo], label=DISPLAY[algo], linewidth=1.8)
            ax.set_xlim(0, 5000); ax.set_ylim(ymin, ymax)
            if ri == 0: ax.set_title(ylabel, fontsize=11)
            if ci == 0: ax.set_ylabel(f"{variant}\n" + ("Reward" if False else "M100"), fontsize=10)
            if ri == 2: ax.set_xlabel("Training Episode", fontsize=10)
            no_axes(ax)
            if ri == 0 and ci == 0:
                ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle("Figure 1. Training Curves M100: K10-A vs K11-A vs K11-B (DQN, DDPG, PPO)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    savefig(fig, "fig1_k10a_k11a_k11b_training_curves_3x3")


def fig2(metrics, curves, ws, tstats, pareto, sel):
    rows = [r for r in tstats["m100_curves"] if r["algorithm"] in ALGOS_AB]
    src = [{"variant": r["variant"], "algorithm": r["algorithm"], "episode": r["episode"],
            "reward_m100": r["reward_m100"], "sr_m100": r["sr_m100"],
            "latency_m100_ms": r["latency_m100_ms"]} for r in rows]
    write_csv(PLOTS / "data" / "fig2_source.csv", src)
    latmax = max([fv(r["latency_m100_ms"]) or 0 for r in rows if r["variant"] in ("K10-A", "K11-A", "K11-B")] + [1.0])
    lat_upper = max(50.0, math.ceil(latmax * 1.15 / 50.0) * 50.0)
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), sharex=True)
    styles = {"K10-A": "-", "K11-A": "--", "K11-B": ":"}
    metric_cols = [("reward_m100", "Episode Reward M100", 0.0, 1.0),
                   ("sr_m100", "Success Rate M100 (%)", 0.0, 100.0),
                   ("latency_m100_ms", "Successful-task Avg Single-step Latency M100 (ms)", 0.0, lat_upper)]
    for ri, algo in enumerate(ALGOS_AB):
        for ci, (key, ylabel, ymin, ymax) in enumerate(metric_cols):
            ax = axes[ri, ci]
            for variant in ["K10-A", "K11-A", "K11-B"]:
                sub = [r for r in rows if r["variant"] == variant and r["algorithm"] == algo]
                if not sub: continue
                xs = [int(r["episode"]) for r in sub]
                ys = []
                for r in sub:
                    v = fv(r[key])
                    ys.append((v * 100.0) if (key == "sr_m100" and v is not None) else (v if v is not None else np.nan))
                ax.plot(xs, ys, color=COLORS[algo], linestyle=styles[variant], label=variant, linewidth=1.8)
            ax.set_xlim(0, 5000); ax.set_ylim(ymin, ymax)
            if ri == 0: ax.set_title(ylabel, fontsize=11)
            if ci == 0: ax.set_ylabel(f"{DISPLAY[algo]}\n" + ("Reward" if False else "M100"), fontsize=10)
            if ri == 2: ax.set_xlabel("Training Episode", fontsize=10)
            no_axes(ax)
            if ri == 0 and ci == 0:
                ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle("Figure 2. Per-Algorithm State Design Comparison: K10-A vs K11-A vs K11-B", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    savefig(fig, "fig2_per_algorithm_k10a_k11a_k11b_3x3")


def fig3(metrics, curves, ws, tstats, pareto, sel):
    # Dev-300 checkpoint selection sensitivity + Val-Seen selected criteria comparison
    dev = [r for r in metrics if r["group"] == "k10a_dev300"]
    src = []
    for r in dev:
        src.append({"panel": "dev300", "algorithm": r["algorithm"], "episode": r["checkpoint_episode"],
                    "avg_reward": r["avg_reward"], "sr": r["sr"],
                    "success_avg_single_step_latency_ms": r["success_avg_single_step_latency_ms"],
                    "lcsr_120": r["lcsr_120"], "audit_pass": r["audit_pass"]})
    # Val-Seen criteria comparison rows from selection JSON
    crit_rows = []
    for srow in sel["selections"]:
        crit = srow["criterion"]; algo = srow["selected_algorithm"]; ep = srow["selected_episode"]
        # find ValSeen metric row: match K10A formal/supplement or K11C new or reused
        vm = None
        for r in metrics:
            if r["split"] == "val_seen" and r["algorithm"] == algo and str(r["checkpoint_episode"]) == str(ep) and r["group"] in ("k10a_val_seen_formal", "k10a_val_seen_ep5000_supplement", "k11c_val_seen_new"):
                vm = r; break
        row = {"panel": "val_seen_selected", "criterion": crit, "algorithm": algo, "episode": ep,
               "selected_checkpoint": srow.get("selected_checkpoint"),
               "dev300_avg_reward": srow["metrics"].get("dev300_avg_reward"),
               "dev300_sr": srow["metrics"].get("dev300_sr"),
               "dev300_latency_ms": srow["metrics"].get("dev300_success_avg_single_step_latency_ms"),
               "dev300_lcsr_120": srow["metrics"].get("dev300_lcsr_120")}
        if vm:
            row.update({"val_seen_avg_reward": vm["avg_reward"], "val_seen_sr": vm["sr"],
                        "val_seen_success_avg_single_step_latency_ms": vm["success_avg_single_step_latency_ms"],
                        "val_seen_success_avg_cumulative_latency_ms": vm["success_avg_cumulative_latency_ms"],
                        "val_seen_lcsr_120": vm["lcsr_120"], "val_seen_source": vm["result_source"]})
        crit_rows.append(row)
        src.append(row)
    write_csv(PLOTS / "data" / "fig3_source.csv", src)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    panels = [("avg_reward", "Dev-300 Mean K10-A Reward", 1.0),
              ("sr", "Dev-300 Success Rate (%)", 100.0),
              ("success_avg_single_step_latency_ms", "Dev-300 Successful-task Avg Single-step Latency (ms)", 1.0),
              ("lcsr_120", "Dev-300 LCSR@120ms (%)", 100.0)]
    # map criteria to selected checkpoints for markers
    crit_markers = {"C1": ("*", 14), "C2": ("D", 9), "C3": ("P", 9), "C4": ("X", 9)}
    axes_list = [axes[0,0], axes[0,1], axes[0,2], axes[1,0]]
    for ax, (key, title, scale) in zip(axes_list, panels):
        for algo in ALGOS:
            sub = sorted([r for r in dev if r["algorithm"] == algo], key=lambda r: int(r["checkpoint_episode"]))
            xs = [int(r["checkpoint_episode"]) for r in sub]
            ys = [(fv(r[key]) * scale if fv(r[key]) is not None else np.nan) for r in sub]
            ax.plot(xs, ys, marker="o", markersize=3.5, linewidth=1.6, color=COLORS[algo], label=DISPLAY[algo])
        # criterion markers on respective algorithm curve
        for cr in ["C1", "C2", "C3", "C4"]:
            match = [s for s in sel["selections"] if s["criterion"] == cr and s.get("selected_algorithm")]
            if not match: continue
            srow = match[0]; algo = srow["selected_algorithm"]; ep = int(srow["selected_episode"])
            sub = [r for r in dev if r["algorithm"] == algo and int(r["checkpoint_episode"]) == ep]
            if not sub: continue
            val = fv(sub[0][key])
            if val is None: continue
            mk, ms = crit_markers[cr]
            ax.scatter([ep], [val * scale], marker=mk, s=ms * 9, facecolors="none", edgecolors="black", linewidths=1.2, zorder=5)
            ax.annotate(cr, (ep, val * scale), textcoords="offset points", xytext=(4, 5), fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Checkpoint Episode"); ax.set_xticks([1000,2000,3000,4000,5000])
        no_axes(ax)
        if key == "avg_reward": ax.set_ylim(0.58, 0.75)
        if key == "sr": ax.set_ylim(30, 62)
        if key == "lcsr_120": ax.set_ylim(15, 45)
    axes[0,0].legend(fontsize=8, frameon=False, loc="lower right")
    # Val-Seen selected criteria comparison panels (e, f)
    ax_sr = axes[1,1]; ax_lat = axes[1,2]
    crits = [r for r in crit_rows if r.get("criterion")]
    labels = [f"{r['criterion']}\n{r['algorithm'].upper()} ep{r['episode']}" for r in crits]
    x = np.arange(len(crits))
    vals_sr = [fv(r.get("val_seen_sr")) for r in crits]
    vals_lat = [fv(r.get("val_seen_success_avg_single_step_latency_ms")) for r in crits]
    vals_sr_plot = [(v * 100.0 if v is not None else np.nan) for v in vals_sr]
    ax_sr.bar(x, vals_sr_plot, color=[COLORS.get(r["algorithm"], "#888888") for r in crits], edgecolor="black", linewidth=0.5)
    for xi, v in zip(x, vals_sr_plot):
        if not np.isnan(v):
            ax_sr.text(xi, v + 0.4, f"{v:.2f}%", ha="center", fontsize=8)
    ax_sr.set_xticks(x); ax_sr.set_xticklabels(labels, fontsize=8)
    ax_sr.set_title("Val-Seen SR of Dev-300 Selected Checkpoints", fontsize=11)
    ax_sr.set_ylabel("SR (%)"); no_axes(ax_sr)
    # reference weighted05 line
    w5 = [r for r in metrics if r["group"] == "k10a_fixed_val_seen" and r["strategy"] == "weighted05_sr"]
    if w5:
        y = fv(w5[0]["sr"]) * 100.0
        ax_sr.axhline(y, color=HEUR_COLORS["weighted05_sr"], linestyle="--", linewidth=1.2, label=f"Weighted05-SR {y:.2f}%")
        ax_sr.legend(fontsize=7, frameon=False, loc="lower right")
    ax_lat.bar(x, vals_lat, color=[COLORS.get(r["algorithm"], "#888888") for r in crits], edgecolor="black", linewidth=0.5)
    for xi, v in zip(x, vals_lat):
        if v is not None and not np.isnan(v):
            ax_lat.text(xi, v + 1.5, f"{v:.1f}", ha="center", fontsize=8)
    if w5:
        yl = fv(w5[0]["success_avg_single_step_latency_ms"])
        ax_lat.axhline(yl, color=HEUR_COLORS["weighted05_sr"], linestyle="--", linewidth=1.2, label=f"Weighted05-SR {yl:.1f}ms")
        ax_lat.legend(fontsize=7, frameon=False, loc="upper right")
    ax_lat.set_xticks(x); ax_lat.set_xticklabels(labels, fontsize=8)
    ax_lat.set_title("Val-Seen Successful Avg Single-step Latency of Selected Checkpoints", fontsize=11)
    ax_lat.set_ylabel("Latency (ms)"); no_axes(ax_lat)
    fig.suptitle("Figure 3. K10-A Checkpoint Selection Sensitivity (Dev-300) and Val-Seen Selected-Criterion Performance", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    savefig(fig, "fig3_k10a_checkpoint_selection_sensitivity")


def fig4(metrics, curves, ws, tstats, pareto, sel):
    # 2x2 weight sensitivity Dev-300 vs Val-Seen
    src = []
    for r in ws:
        src.append({"split": r["split"], "alpha": r["alpha"], "avg_reward": r["avg_reward"], "sr": r["sr"],
                    "success_avg_single_step_latency_ms": r["success_avg_single_step_latency_ms"],
                    "success_avg_cumulative_latency_ms": r["success_avg_cumulative_latency_ms"],
                    "lcsr_120": r["lcsr_120"], "reuse_status": r["reuse_status"]})
    write_csv(PLOTS / "data" / "fig4_source.csv", src)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    panels = [("avg_reward", "Mean K10-A Reward (all tasks)", 1.0),
              ("sr", "Navigation Success Rate (%)", 100.0),
              ("success_avg_single_step_latency_ms", "Successful-task Avg Single-step Latency (ms)", 1.0),
              ("success_avg_cumulative_latency_ms", "Successful-task Avg Cumulative Latency (ms)", 1.0)]
    colors = {"dev300": "#1f77b4", "val_seen": "#d62728"}
    markers = {"dev300": "o", "val_seen": "s"}
    for ax, (key, title, scale) in zip(axes.flatten(), panels):
        for split in ["dev300", "val_seen"]:
            sub = sorted([r for r in ws if r["split"] == split], key=lambda r: float(r["alpha"]))
            xs = [float(r["alpha"]) for r in sub]
            ys = [(fv(r[key]) * scale if fv(r[key]) is not None else np.nan) for r in sub]
            ax.plot(xs, ys, marker=markers[split], markersize=5, linewidth=1.8, color=colors[split],
                    label=("Dev-300" if split == "dev300" else "Val-Seen"))
        ax.axvline(0.5, color="#999999", linestyle="--", linewidth=1.1)
        ax.text(0.5, ax.get_ylim()[1], " alpha=0.5\n (Weighted05-SR)", fontsize=7, va="top", ha="left", color="#555555")
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("SR (%)" if key == "sr" else ("Reward" if key == "avg_reward" else ("Latency (ms)")))
        ax.set_xlim(0, 1.0); ax.set_xticks([0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0])
        no_axes(ax)
        if key == "avg_reward":
            ax.legend(fontsize=8, frameon=False, loc="lower center")
    for ax in axes[1]:
        ax.set_xlabel("Expert Quality Weight alpha (1-alpha = latency weight)")
    fig.suptitle("Figure 4. Weighted Greedy Weight Sensitivity: Dev-300 vs Val-Seen (11 alpha values)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    savefig(fig, "fig4_weight_sensitivity_2x2")


def fig5(metrics, curves, ws, tstats, pareto, sel):
    pts = pareto["points"]
    src = [{"point_id": p["point_id"], "label": p["label"], "category": p["category"], "strategy": p["strategy"],
            "algorithm": p["algorithm"], "checkpoint_episode": p["checkpoint_episode"], "alpha": p["alpha"],
            "sr": p["sr"], "success_avg_single_step_latency_ms": p["success_avg_single_step_latency_ms"],
            "avg_reward": p["avg_reward"], "pareto_nondominated": p["pareto_nondominated"], "key_mark": p["key_mark"]}
           for p in pts]
    # include Max-Quality-SR historical reference
    mq = [r for r in metrics if r["group"] == "k10a_fixed_val_seen" and r["strategy"] == "max_quality_sr"]
    if mq:
        m = mq[0]
        src.append({"point_id": "historical_max_quality_sr", "label": "Max-Quality-SR (historical random tie)",
                    "category": "heuristic_reference", "strategy": "max_quality_sr", "algorithm": "",
                    "checkpoint_episode": "", "alpha": "", "sr": m["sr"],
                    "success_avg_single_step_latency_ms": m["success_avg_success_avg_single_step_latency_ms"] if False else m["success_avg_single_step_latency_ms"],
                    "avg_reward": m["avg_reward"], "pareto_nondominated": "", "key_mark": "Max-Quality-SR"})
    write_csv(PLOTS / "data" / "fig5_source.csv", src)
    fig, ax = plt.subplots(figsize=(11.5, 8.5))
    # weighted points: color along alpha gradient blue->red, marked with alpha labels
    wp = sorted([p for p in pts if p["category"] == "weighted"], key=lambda p: float(p["alpha"]))
    cmap = plt.get_cmap("coolwarm")
    for p in wp:
        c = cmap(float(p["alpha"]))
        edge = "black" if p["pareto_nondominated"] else "none"
        lw = 1.8 if p["pareto_nondominated"] else 0.4
        ax.scatter([p["success_avg_single_step_latency_ms"]], [p["sr"] * 100.0], s=85, marker="o",
                   facecolor=c, edgecolor=edge, linewidth=lw, zorder=4)
        ax.annotate(f"{float(p['alpha']):.1f}", (p["success_avg_single_step_latency_ms"], p["sr"] * 100.0),
                    textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    # DRL groups: K10-A circle, K11-A triangle, K11-B square; color by algorithm
    shapes = {"K10-A": "o", "K11-A": "^", "K11-B": "s"}
    for cat in ["K10-A", "K11-A", "K11-B"]:
        for p in [q for q in pts if q["category"] == cat]:
            c = COLORS.get(p["algorithm"], "#333333")
            edge = "black" if p["pareto_nondominated"] else c
            ax.scatter([p["success_avg_single_step_latency_ms"]], [p["sr"] * 100.0], s=125, marker=shapes[cat],
                       facecolor=c, edgecolor=edge, linewidth=1.6 if p["pareto_nondominated"] else 0.8,
                       zorder=5, alpha=0.95)
    # historical Max-Quality-SR reference
    if mq:
        m = mq[0]
        mq_lat = fv(m["success_avg_single_step_latency_ms"]); mq_sr = fv(m["sr"]) * 100.0
        ax.scatter([mq_lat], [mq_sr], s=150, marker="D",
                   facecolor="none", edgecolor="#111111", linewidth=1.6, linestyle="--", zorder=6)
        ax.annotate("Max-Quality-SR\n(historical, random tie)", (mq_lat, mq_sr),
                    textcoords="offset points", xytext=(-95, -30), fontsize=8)
    # mark key weighted alpha 0, 0.5, 1.0
    for p in wp:
        a = float(p["alpha"])
        if a == 0.0:
            ax.annotate("Min-Latency (alpha=0.0)", (p["success_avg_single_step_latency_ms"], p["sr"] * 100.0),
                        textcoords="offset points", xytext=(8, -16), fontsize=8, fontweight="bold")
        if abs(a - 0.5) < 1e-9:
            ax.annotate("Weighted05-SR (alpha=0.5)", (p["success_avg_single_step_latency_ms"], p["sr"] * 100.0),
                        textcoords="offset points", xytext=(-70, 12), fontsize=8, fontweight="bold")
        if abs(a - 1.0) < 1e-9:
            ax.annotate("alpha=1.0 (deterministic tie)", (p["success_avg_single_step_latency_ms"], p["sr"] * 100.0),
                        textcoords="offset points", xytext=(-110, 12), fontsize=8, fontweight="bold")
    # best DRL annotate
    b = pareto.get("best_drl_by_sr_then_latency")
    if b:
        ax.annotate(f"Best DRL: {b['label']}", (b["success_avg_single_step_latency_ms"], b["sr"] * 100.0),
                    textcoords="offset points", xytext=(-120, 16), fontsize=8, fontweight="bold")
    # nondominated legend entries
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="gray", markeredgecolor="black", markersize=9, label="Weighted alpha (black edge = non-dominated)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#999999", markeredgecolor="#999999", markersize=9, label="K10-A DRL (circle)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#999999", markeredgecolor="#999999", markersize=9, label="K11-A DRL (triangle)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#999999", markeredgecolor="#999999", markersize=9, label="K11-B DRL (square)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="none", markeredgecolor="#111111", markersize=9, label="Max-Quality-SR reference"),
    ]
    # add algorithm color legend
    for algo in ALGOS:
        legend_handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS[algo], markeredgecolor=COLORS[algo], markersize=8, label=DISPLAY[algo]))
    ax.legend(handles=legend_handles, fontsize=7.5, frameon=False, loc="lower right", ncol=2)
    ax.set_xlabel("Successful-task Average Single-step Latency (ms)  [lower is better →]", fontsize=11)
    ax.set_ylabel("Navigation Success Rate (%)  [higher is better ↑]", fontsize=11)
    ax.set_title("Figure 5. SR-Latency Pareto Comparison (Val-Seen 2498): 11 Weighted alpha, K10-A/K11-A/K11-B DRL, Reference", fontsize=12)
    no_axes(ax)
    fig.tight_layout()
    savefig(fig, "fig5_sr_latency_pareto_scatter")


def _curve_for(curves, split, group, strategy, ep="", alpha=""):
    out = []
    for r in curves:
        if r["split"] == split and r["group"] == group and r["strategy"] == strategy:
            if ep not in ("", None) and str(r["checkpoint_episode"]) != str(ep):
                continue
            if alpha not in ("", None) and str(r["alpha"]) != str(alpha):
                continue
            out.append((int(r["tau_ms"]), float(r["lcsr"]) * 100.0 if r["lcsr"] not in ("", None) else np.nan))
    out.sort()
    return out


def fig6(metrics, curves, ws, tstats, pareto, sel):
    # LCSR curves Val-Seen: panels K10-A, K11-A, K11-B, combined representative
    src = []
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    def get_val_rows(group, strategy):
        return [r for r in metrics if r["group"] == group and r["strategy"] == strategy and r["split"] == "val_seen"]
    # Panel A K10-A
    ax = axes[0,0]
    for algo in ALGOS:
        rr = get_val_rows("k10a_val_seen_formal", algo)
        if not rr: continue
        ep = rr[0]["checkpoint_episode"]
        cur = _curve_for(curves, "val_seen", "k10a_val_seen_formal", algo, ep=ep)
        if cur:
            ax.plot([x[0] for x in cur], [x[1] for x in cur], color=COLORS[algo], linewidth=1.8, label=DISPLAY[algo])
            for x, y in cur: src.append({"panel": "K10-A", "strategy": DISPLAY[algo], "checkpoint_episode": ep, "tau_ms": x, "lcsr_pct": y})
    for fk in ["min_latency", "max_quality_sr", "weighted05_sr"]:
        cur = _curve_for(curves, "val_seen", "k10a_fixed_val_seen", fk)
        if cur:
            ax.plot([x[0] for x in cur], [x[1] for x in cur], color=HEUR_COLORS[fk], linestyle=HEUR_LS[fk], linewidth=1.6, label=HEUR_NAMES[fk])
            for x, y in cur: src.append({"panel": "K10-A", "strategy": HEUR_NAMES[fk], "checkpoint_episode": "", "tau_ms": x, "lcsr_pct": y})
    ax.set_title("K10-A (5 DRL + 3 Heuristics)", fontsize=11)
    # Panel B K11-A
    ax = axes[0,1]
    for algo in ALGOS_AB:
        rr = get_val_rows("k11a_sr_replace_val_seen", algo)
        if not rr: continue
        ep = rr[0]["checkpoint_episode"]
        cur = _curve_for(curves, "val_seen", "k11a_sr_replace_val_seen", algo, ep=ep)
        if cur:
            ax.plot([x[0] for x in cur], [x[1] for x in cur], color=COLORS[algo], linewidth=1.8, label=DISPLAY[algo])
            for x, y in cur: src.append({"panel": "K11-A", "strategy": DISPLAY[algo], "checkpoint_episode": ep, "tau_ms": x, "lcsr_pct": y})
    for fk in ["min_latency", "max_quality_sr", "weighted05_sr"]:
        cur = _curve_for(curves, "val_seen", "k10a_fixed_val_seen", fk)
        if cur:
            ax.plot([x[0] for x in cur], [x[1] for x in cur], color=HEUR_COLORS[fk], linestyle=HEUR_LS[fk], linewidth=1.6, label=HEUR_NAMES[fk])
            for x, y in cur: src.append({"panel": "K11-A", "strategy": HEUR_NAMES[fk], "checkpoint_episode": "", "tau_ms": x, "lcsr_pct": y})
    ax.set_title("K11-A (3 DRL + 3 Heuristics)", fontsize=11)
    # Panel C K11-B
    ax = axes[1,0]
    for algo in ALGOS_AB:
        rr = get_val_rows("k11b_sr_append_val_seen", algo)
        if not rr: continue
        ep = rr[0]["checkpoint_episode"]
        cur = _curve_for(curves, "val_seen", "k11b_sr_append_val_seen", algo, ep=ep)
        if cur:
            ax.plot([x[0] for x in cur], [x[1] for x in cur], color=COLORS[algo], linewidth=1.8, label=DISPLAY[algo])
            for x, y in cur: src.append({"panel": "K11-B", "strategy": DISPLAY[algo], "checkpoint_episode": ep, "tau_ms": x, "lcsr_pct": y})
    for fk in ["min_latency", "max_quality_sr", "weighted05_sr"]:
        cur = _curve_for(curves, "val_seen", "k10a_fixed_val_seen", fk)
        if cur:
            ax.plot([x[0] for x in cur], [x[1] for x in cur], color=HEUR_COLORS[fk], linestyle=HEUR_LS[fk], linewidth=1.6, label=HEUR_NAMES[fk])
            for x, y in cur: src.append({"panel": "K11-B", "strategy": HEUR_NAMES[fk], "checkpoint_episode": "", "tau_ms": x, "lcsr_pct": y})
    ax.set_title("K11-B (3 DRL + 3 Heuristics)", fontsize=11)
    # Panel D combined representative: highest SR DRL per group + 3 heuristics
    ax = axes[1,1]
    rep_groups = [("K10-A", "k10a_val_seen_formal", ALGOS), ("K11-A", "k11a_sr_replace_val_seen", ALGOS_AB),
                  ("K11-B", "k11b_sr_append_val_seen", ALGOS_AB)]
    reps = []
    for label, group, algos in rep_groups:
        cand = []
        for algo in algos:
            rr = get_val_rows(group, algo)
            if rr: cand.append((fv(rr[0]["sr"]) or 0.0, - (fv(rr[0]["success_avg_single_step_latency_ms"]) or 999), algo, rr[0]))
        if cand:
            cand.sort(reverse=True)
            _, _, algo, rr = cand[0]
            reps.append((label, group, algo, rr))
    ls_rep = {"K10-A": "-", "K11-A": "--", "K11-B": ":"}
    for label, group, algo, rr in reps:
        cur = _curve_for(curves, "val_seen", group, algo, ep=rr["checkpoint_episode"])
        if cur:
            ax.plot([x[0] for x in cur], [x[1] for x in cur], color=COLORS[algo], linestyle=ls_rep[label], linewidth=1.8,
                    label=f"{label} {DISPLAY[algo]} ep{rr['checkpoint_episode']}")
            for x, y in cur: src.append({"panel": "combined_representative", "strategy": f"{label} {DISPLAY[algo]} ep{rr['checkpoint_episode']}", "checkpoint_episode": rr["checkpoint_episode"], "tau_ms": x, "lcsr_pct": y})
    for fk in ["min_latency", "max_quality_sr", "weighted05_sr"]:
        cur = _curve_for(curves, "val_seen", "k10a_fixed_val_seen", fk)
        if cur:
            ax.plot([x[0] for x in cur], [x[1] for x in cur], color=HEUR_COLORS[fk], linestyle=HEUR_LS[fk], linewidth=1.6, label=HEUR_NAMES[fk])
            for x, y in cur: src.append({"panel": "combined_representative", "strategy": HEUR_NAMES[fk], "checkpoint_episode": "", "tau_ms": x, "lcsr_pct": y})
    ax.set_title("Combined Representative (highest-SR DRL per group + Heuristics)", fontsize=11)
    ymax = max([s["lcsr_pct"] for s in src if s["lcsr_pct"] is not None] + [1.0])
    for ax in axes.flatten():
        for t in [100, 120, 150, 200]:
            ax.axvline(t, color="#999999", linestyle=":", linewidth=0.9)
            ax.text(t, 1.0, str(t), fontsize=6.5, color="#555555", ha="center", va="bottom", transform=ax.get_xaxis_transform())
        ax.set_xlim(0, 400); ax.set_ylim(0, max(60.0, math.ceil(ymax / 10) * 10))
        ax.set_xlabel("Average Single-step Latency Budget tau (ms)", fontsize=9)
        ax.set_ylabel("LCSR(tau) (%)", fontsize=9)
        no_axes(ax)
        ax.legend(fontsize=7, frameon=False, loc="lower right", ncol=1)
    write_csv(PLOTS / "data" / "fig6_source.csv", src)
    fig.suptitle("Figure 6. Latency-Constrained Success Rate (LCSR) Curves on Val-Seen (0-400ms; markers 100/120/150/200ms)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    savefig(fig, "fig6_lcsr_curves")


def fig7(metrics, curves, ws, tstats, pareto, sel):
    # Val-Seen final 4-metric comparison: K10-A 5, K11-A 3, K11-B 3, 3 heuristics
    rows = []
    for r in metrics:
        if r["split"] != "val_seen":
            continue
        if r["group"] in ("k10a_val_seen_formal", "k11a_sr_replace_val_seen", "k11b_sr_append_val_seen"):
            rows.append({"strategy_label": f"{r['experiment']} {r['algorithm'].upper()}", "group": r["experiment"],
                         "algorithm": r["algorithm"], "kind": "DRL", "checkpoint_episode": r["checkpoint_episode"],
                         "avg_reward": r["avg_reward"], "sr": r["sr"],
                         "success_avg_single_step_latency_ms": r["success_avg_single_step_latency_ms"],
                         "success_avg_cumulative_latency_ms": r["success_avg_cumulative_latency_ms"],
                         "success_avg_cumulative_latency_s": r["success_avg_cumulative_latency_s"],
                         "lcsr_120": r["lcsr_120"], "reuse_status": r["reuse_status"]})
        elif r["group"] == "k10a_fixed_val_seen":
            rows.append({"strategy_label": HEUR_NAMES.get(r["strategy"], r["strategy"]), "group": "Heuristics",
                         "algorithm": r["strategy"], "kind": "Heuristic", "checkpoint_episode": "",
                         "avg_reward": r["avg_reward"], "sr": r["sr"],
                         "success_avg_single_step_latency_ms": r["success_avg_single_step_latency_ms"],
                         "success_avg_cumulative_latency_ms": r["success_avg_cumulative_latency_ms"],
                         "success_avg_cumulative_latency_s": r["success_avg_cumulative_latency_s"],
                         "lcsr_120": r["lcsr_120"], "reuse_status": r["reuse_status"]})
    # order groups K10-A DRL, K11-A, K11-B, heuristics
    def order_key(x):
        gorder = {"K10-A": 0, "K11-A": 1, "K11-B": 2, "Heuristics": 3}
        aorder = {"dqn": 0, "ddpg": 1, "ppo": 2, "td3": 3, "sac": 4,
                  "min_latency": 0, "weighted05_sr": 1, "max_quality_sr": 2}
        return (gorder.get(x["group"], 9), aorder.get(x["algorithm"], 9))
    rows.sort(key=order_key)
    write_csv(PLOTS / "data" / "fig7_source.csv", rows)
    fig, axes = plt.subplots(2, 2, figsize=(17, 10))
    panels = [("avg_reward", "Val-Seen Mean K10-A Reward", 1.0, "Reward"),
              ("sr", "Val-Seen Navigation Success Rate (%)", 100.0, "SR (%)"),
              ("success_avg_single_step_latency_ms", "Val-Seen Successful-task Avg Single-step Latency (ms)", 1.0, "Latency (ms)"),
              ("success_avg_cumulative_latency_s", "Val-Seen Successful-task Avg Cumulative Latency (s)", 1.0, "Cumulative Latency (s)")]
    labels = [r["strategy_label"] for r in rows]
    x = np.arange(len(rows))
    colors = []
    for r in rows:
        if r["group"] == "Heuristics":
            colors.append(HEUR_COLORS.get(r["algorithm"], "#888888"))
        else:
            colors.append(COLORS.get(r["algorithm"], "#888888"))
    for ax, (key, title, scale, ylab) in zip(axes.flatten(), panels):
        vals = [(fv(r[key]) * scale if fv(r[key]) is not None else np.nan) for r in rows]
        ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.4, width=0.78)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylab, fontsize=10)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=7.5)
        # group separators / labels
        ymax = np.nanmax(vals) if np.any(~np.isnan(vals)) else 1.0
        ax.set_ylim(0, ymax * 1.18 if key not in ("avg_reward",) else 1.0)
        prev = None
        for xi, r in zip(x, rows):
            if prev is not None and r["group"] != prev:
                ax.axvline(xi - 0.5, color="#888888", linewidth=0.8, linestyle="--")
            prev = r["group"]
        if key in ("avg_reward", "sr"):
            for xi, v in zip(x, vals):
                if not np.isnan(v):
                    ax.text(xi, v + (0.012 if key == "avg_reward" else 0.8), f"{v:.3f}" if key == "avg_reward" else f"{v:.1f}",
                            ha="center", va="bottom", fontsize=6, rotation=90)
        no_axes(ax)
    legend_handles = [Line2D([0], [0], marker="s", color="none", markerfacecolor=COLORS[a], markersize=8, label=DISPLAY[a]) for a in ALGOS]
    legend_handles += [Line2D([0], [0], marker="s", color="none", markerfacecolor=HEUR_COLORS[k], markersize=8, label=HEUR_NAMES[k]) for k in ["min_latency","max_quality_sr","weighted05_sr"]]
    axes[0,0].legend(handles=legend_handles, fontsize=7.5, frameon=False, loc="upper left", ncol=2)
    fig.suptitle("Figure 7. Val-Seen Final 4-Metric Comparison: K10-A, K11-A, K11-B DRL and Three Heuristics (2498 tasks)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    savefig(fig, "fig7_val_seen_final_4metric_comparison")


def main():
    metrics, curves, ws, tstats, pareto, sel = load_all()
    fig1(metrics, curves, ws, tstats, pareto, sel); print("fig1 done")
    fig2(metrics, curves, ws, tstats, pareto, sel); print("fig2 done")
    fig3(metrics, curves, ws, tstats, pareto, sel); print("fig3 done")
    fig4(metrics, curves, ws, tstats, pareto, sel); print("fig4 done")
    fig5(metrics, curves, ws, tstats, pareto, sel); print("fig5 done")
    fig6(metrics, curves, ws, tstats, pareto, sel); print("fig6 done")
    fig7(metrics, curves, ws, tstats, pareto, sel); print("fig7 done")


if __name__ == "__main__":
    main()
