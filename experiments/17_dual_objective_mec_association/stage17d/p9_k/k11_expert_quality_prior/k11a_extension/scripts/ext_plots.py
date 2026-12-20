#!/usr/bin/env python3
"""K11-A Extension required figures 1-8 (PNG 300dpi + PDF + source CSV).
English labels; fixed DQN blue, DDPG brown, PPO green, SAC orange, TD3 purple."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ext_common as ec
EXT = ec.EXT_ROOT
DATA = EXT / "data"
PLOTS = EXT / "plots"
(PLOTS / "data").mkdir(parents=True, exist_ok=True)
COLORS = {"dqn": "#1f77b4", "ddpg": "#8c564b", "ppo": "#2ca02c", "sac": "#ff7f0e", "td3": "#9467bd"}
ALGOS5 = ["dqn", "ddpg", "td3", "sac", "ppo"]
ALGOS_ORDER_FIG = ["dqn", "ddpg", "ppo", "sac", "td3"]
DISPLAY = {"dqn": "DQN", "ddpg": "DDPG", "td3": "TD3", "sac": "SAC", "ppo": "PPO"}
HEUR_NAMES = {"min_latency": "Min-Latency", "max_quality_sr": "Max-Quality-SR", "weighted01_sr": "Weighted01-SR",
              "weighted03_sr": "Weighted03-SR", "weighted05_sr": "Weighted05-SR", "raga": "RAGA"}
HEUR_COLORS = {"min_latency": "#7f7f7f", "max_quality_sr": "#111111", "weighted01_sr": "#bcbd22",
               "weighted03_sr": "#17becf", "weighted05_sr": "#8c8c00", "raga": "#d62728"}
HEUR_ORDER = ["min_latency", "max_quality_sr", "weighted01_sr", "weighted03_sr", "weighted05_sr", "raga"]
HEUR_LS = {"min_latency": "-", "max_quality_sr": "--", "weighted01_sr": "-.", "weighted03_sr": ":", "weighted05_sr": (0, (5, 1)), "raga": "-"}
EXPERT_COLORS = {"small": "#4c78a8", "medium": "#f58518", "ts": "#54a24b", "tm": "#e45756", "large": "#b279a2"}
EXPERT_DISPLAY = {"small": "Small", "medium": "Medium", "ts": "Transformer-S", "tm": "Transformer-M", "large": "Large"}


def read_csv(p):
    with open(p, newline="") as f: return list(csv.DictReader(f))


def write_csv(p, rows, fields=None):
    if not rows:
        Path(p).write_text(""); return
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields: fields.append(k)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def fv(x):
    if x is None or x == "" or x == "None": return None
    try: return float(x)
    except Exception: return None


def no_axes(ax):
    ax.grid(True, alpha=0.25, linewidth=0.6)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)


def savefig(fig, name):
    fig.savefig(PLOTS / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(PLOTS / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def load():
    metrics = read_csv(EXT / "K11A_EXTENSION_ALL_METRICS.csv")
    tstats = json.loads((DATA / "k11a_training_stats.json").read_text())
    curves = read_csv(EXT / "K11A_EXTENSION_LCSR_CURVES.csv")
    pareto = json.loads((DATA / "k11a_pareto.json").read_text())
    expert = read_csv(EXT / "K11A_EXPERT_SELECTION_RATIOS.csv")
    return metrics, tstats, curves, pareto, expert


def fig1(metrics, tstats, curves, pareto, expert):
    rows = [r for r in tstats["m100_curves"] if r["variant"] in ("K10-A", "K11-A") and r["algorithm"] in ALGOS5]
    write_csv(PLOTS / "data/fig1_source.csv", rows)
    latmax = max([fv(r["latency_m100_ms"]) or 0 for r in rows] + [1.0])
    lat_upper = max(50.0, math.ceil(latmax * 1.12 / 50.0) * 50.0)
    cols = [("reward_m100", "Episode Reward M100", 0.0, 1.0, 1.0),
            ("sr_m100", "Success Rate M100 (%)", 0.0, 100.0, 100.0),
            ("latency_m100_ms", "Successful-task Average Single-step Latency M100 (ms)", 0.0, lat_upper, 1.0)]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9), sharex=True)
    for ri, variant in enumerate(["K10-A", "K11-A"]):
        for ci, (key, title, ymin, ymax, scale) in enumerate(cols):
            ax = axes[ri, ci]
            for algo in ALGOS_ORDER_FIG:
                sub = sorted([r for r in rows if r["variant"] == variant and r["algorithm"] == algo], key=lambda r: int(r["episode"]))
                xs = [int(r["episode"]) for r in sub]
                ys = [(fv(r[key]) * scale if fv(r[key]) is not None else np.nan) for r in sub]
                ax.plot(xs, ys, color=COLORS[algo], label=DISPLAY[algo], linewidth=1.7)
            ax.set_xlim(0, 5000); ax.set_ylim(ymin, ymax)
            if ri == 0: ax.set_title(title, fontsize=11)
            if ci == 0: ax.set_ylabel(f"{variant}\nM100", fontsize=10)
            if ri == 1: ax.set_xlabel("Training Episode", fontsize=10)
            no_axes(ax)
            if ri == 0 and ci == 0: ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle("Figure 1. K10-A vs K11-A Five-Algorithm Training Curves (M100)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); savefig(fig, "fig1_k10a_k11a_five_drl_training_curves_2x3")


def fig2(metrics, tstats, curves, pareto, expert):
    rows = [r for r in tstats["m100_curves"] if r["variant"] == "K11-A" and r["algorithm"] in ALGOS5]
    write_csv(PLOTS / "data/fig2_source.csv", rows)
    latmax = max([fv(r["latency_m100_ms"]) or 0 for r in rows] + [1.0])
    lat_upper = max(50.0, math.ceil(latmax * 1.12 / 50.0) * 50.0)
    cols = [("reward_m100", "Episode Reward M100", 0.0, 1.0, 1.0),
            ("sr_m100", "Success Rate M100 (%)", 0.0, 100.0, 100.0),
            ("latency_m100_ms", "Successful-task Average Single-step Latency M100 (ms)", 0.0, lat_upper, 1.0)]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    for ax, (key, title, ymin, ymax, scale) in zip(axes, cols):
        for algo in ALGOS_ORDER_FIG:
            sub = sorted([r for r in rows if r["algorithm"] == algo], key=lambda r: int(r["episode"]))
            xs = [int(r["episode"]) for r in sub]
            ys = [(fv(r[key]) * scale if fv(r[key]) is not None else np.nan) for r in sub]
            ax.plot(xs, ys, color=COLORS[algo], label=DISPLAY[algo], linewidth=1.7)
        ax.set_xlim(0, 5000); ax.set_ylim(ymin, ymax); ax.set_title(title, fontsize=11)
        ax.set_xlabel("Training Episode", fontsize=10); no_axes(ax)
    axes[0].set_ylabel("Reward / SR(%) / Latency(ms)", fontsize=9)
    axes[0].legend(loc="lower right", fontsize=8, frameon=False, ncol=2)
    fig.suptitle("Figure 2. K11-A Five-Algorithm Training Curves (M100; unified y-axis)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); savefig(fig, "fig2_k11a_five_algorithm_training_curves_1x3")
    # zoomed reward version
    rewards = [fv(r["reward_m100"]) for r in rows if fv(r["reward_m100"]) is not None]
    rmin = max(0.0, math.floor((min(rewards) - 0.03) * 50) / 50.0)
    rmax = min(1.0, math.ceil((max(rewards) + 0.03) * 50) / 50.0)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for algo in ALGOS_ORDER_FIG:
        sub = sorted([r for r in rows if r["algorithm"] == algo], key=lambda r: int(r["episode"]))
        xs = [int(r["episode"]) for r in sub]; ys = [fv(r["reward_m100"]) for r in sub]
        ax.plot(xs, ys, color=COLORS[algo], label=DISPLAY[algo], linewidth=1.7)
    ax.set_xlim(0, 5000); ax.set_ylim(rmin, rmax); ax.set_xlabel("Training Episode"); ax.set_ylabel("Episode Reward M100")
    ax.set_title(f"Figure 2b. K11-A Five-Algorithm Reward M100 (zoomed y-axis {rmin:.2f}-{rmax:.2f})", fontsize=12)
    ax.legend(loc="lower right", fontsize=8, frameon=False, ncol=2); no_axes(ax)
    fig.tight_layout(); savefig(fig, "fig2b_k11a_five_algorithm_reward_zoom")


def fig3(metrics, tstats, curves, pareto, expert):
    rows = [r for r in tstats["m100_curves"] if r["variant"] in ("K10-A", "K11-A") and r["algorithm"] in ALGOS5]
    write_csv(PLOTS / "data/fig3_source.csv", rows)
    latmax = max([fv(r["latency_m100_ms"]) or 0 for r in rows] + [1.0])
    lat_upper = max(50.0, math.ceil(latmax * 1.12 / 50.0) * 50.0)
    cols = [("reward_m100", "Episode Reward M100", 0.0, 1.0, 1.0),
            ("sr_m100", "Success Rate M100 (%)", 0.0, 100.0, 100.0),
            ("latency_m100_ms", "Successful-task Avg Single-step Latency M100 (ms)", 0.0, lat_upper, 1.0)]
    fig, axes = plt.subplots(5, 3, figsize=(15, 18), sharex=True)
    for ri, algo in enumerate(["dqn", "ddpg", "td3", "sac", "ppo"]):
        for ci, (key, title, ymin, ymax, scale) in enumerate(cols):
            ax = axes[ri, ci]
            for variant, ls in [("K10-A", "-"), ("K11-A", "--")]:
                sub = sorted([r for r in rows if r["variant"] == variant and r["algorithm"] == algo], key=lambda r: int(r["episode"]))
                xs = [int(r["episode"]) for r in sub]
                ys = [(fv(r[key]) * scale if fv(r[key]) is not None else np.nan) for r in sub]
                ax.plot(xs, ys, color=COLORS[algo], linestyle=ls, linewidth=1.6, label=variant)
            ax.set_xlim(0, 5000); ax.set_ylim(ymin, ymax)
            if ri == 0: ax.set_title(title, fontsize=10)
            if ci == 0: ax.set_ylabel(f"{DISPLAY[algo]}\nM100", fontsize=10)
            if ri == 4: ax.set_xlabel("Training Episode", fontsize=9)
            no_axes(ax)
            if ri == 0 and ci == 0: ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Figure 3. Per-Algorithm Training Comparison: K10-A vs K11-A (5 algorithms x 3 metrics)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97]); savefig(fig, "fig3_per_algorithm_k10a_vs_k11a_5x3")


def fig4(metrics, tstats, curves, pareto, expert):
    def get(group, strategy):
        m = [r for r in metrics if r["group"] == group and r["strategy"] == strategy]
        return m[0] if m else None
    entries = []
    for a in ALGOS5:
        r = get("k11a_five_val_seen", a); entries.append(("DRL", a, DISPLAY[a], r))
    for h in HEUR_ORDER:
        r = get("ext_heuristic_val_seen", h); entries.append(("HEUR", h, HEUR_NAMES[h], r))
    labels = [e[2] for e in entries]; x = np.arange(len(entries))
    colors = [COLORS[e[1]] if e[0] == "DRL" else HEUR_COLORS[e[1]] for e in entries]
    src = []
    for e in entries:
        r = e[3]
        src.append({"strategy_key": e[1], "label": e[2], "kind": e[0], "avg_reward": r["avg_reward"], "sr": r["sr"],
                    "success_avg_single_step_latency_ms": r["success_avg_single_step_latency_ms"],
                    "success_avg_cumulative_latency_ms": r["success_avg_cumulative_latency_ms"], "lcsr_120": r["lcsr_120"]})
    write_csv(PLOTS / "data/fig4_source.csv", src)
    fig, axes = plt.subplots(2, 2, figsize=(17, 11))
    panels = [("avg_reward", "Val-Seen Mean K10-A Reward", 1.0, "Reward"),
              ("sr", "Val-Seen Navigation Success Rate (%)", 100.0, "SR (%)"),
              ("success_avg_single_step_latency_ms", "Val-Seen Successful-task Avg Single-step Latency (ms)", 1.0, "Latency (ms)"),
              ("success_avg_cumulative_latency_ms", "Val-Seen Successful-task Avg Cumulative Latency (ms)", 1.0, "Cumulative Latency (ms)")]
    for ax, (key, title, scale, ylab) in zip(axes.flatten(), panels):
        vals = [(fv(e[3][key]) * scale if fv(e[3][key]) is not None else np.nan) for e in entries]
        ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.5, width=0.76)
        ymax = np.nanmax(vals) if np.any(~np.isnan(vals)) else 1.0
        ax.set_ylim(0, ymax * 1.18)
        for xi, v in zip(x, vals):
            if not np.isnan(v):
                txt = f"{v:.3f}" if key == "avg_reward" else (f"{v:.1f}%" if key == "sr" else f"{v:.1f}")
                ax.text(xi, v + ymax * 0.012, txt, ha="center", va="bottom", fontsize=6.6)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_title(title, fontsize=11); ax.set_ylabel(ylab, fontsize=9); no_axes(ax)
        if key in ("avg_reward", "sr"): ax.axvline(4.5, color="#888888", linestyle="--", linewidth=0.8)
    handles = [Patch(facecolor=COLORS[a], edgecolor="black", label=f"K11-A {DISPLAY[a]}") for a in ALGOS5] + \
              [Patch(facecolor=HEUR_COLORS[h], edgecolor="black", label=HEUR_NAMES[h]) for h in HEUR_ORDER]
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.975))
    fig.suptitle("Figure 4. K11-A Five DRL Algorithms vs Heuristic Baselines (Val-Seen 2498)", fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); savefig(fig, "fig4_k11a_five_drl_vs_heuristics_val_seen")


def fig5(metrics, tstats, curves, pareto, expert):
    def get(group, a):
        m = [r for r in metrics if r["group"] == group and r["strategy"] == a]
        return m[0] if m else None
    K10 = {a: get("k10a_five_val_seen", a) for a in ALGOS5}; K11 = {a: get("k11a_five_val_seen", a) for a in ALGOS5}
    src = []
    for a in ALGOS5:
        src.append({"algorithm": a, "k10a_avg_reward": K10[a]["avg_reward"], "k11a_avg_reward": K11[a]["avg_reward"],
                    "k10a_sr": K10[a]["sr"], "k11a_sr": K11[a]["sr"],
                    "k10a_latency_ms": K10[a]["success_avg_single_step_latency_ms"], "k11a_latency_ms": K11[a]["success_avg_single_step_latency_ms"],
                    "k10a_cumulative_latency_s": K10[a]["success_avg_cumulative_latency_s"], "k11a_cumulative_latency_s": K11[a]["success_avg_cumulative_latency_s"],
                    "k10a_lcsr_120": K10[a]["lcsr_120"], "k11a_lcsr_120": K11[a]["lcsr_120"]})
    write_csv(PLOTS / "data/fig5_source.csv", src)
    panels = [("avg_reward", "Val-Seen Mean K10-A Reward", 1.0, "Reward"),
              ("sr", "Val-Seen Navigation Success Rate (%)", 100.0, "SR (%)"),
              ("success_avg_single_step_latency_ms", "Val-Seen Successful-task Avg Single-step Latency (ms)", 1.0, "Latency (ms)"),
              ("success_avg_cumulative_latency_s", "Val-Seen Successful-task Avg Cumulative Latency (s)", 1.0, "Cumulative Latency (s)")]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    x = np.arange(len(ALGOS5)); w = 0.36
    for ax, (key, title, scale, ylab) in zip(axes.flatten(), panels):
        v10 = [fv(K10[a][key]) * scale for a in ALGOS5]
        v11 = [fv(K11[a][key]) * scale for a in ALGOS5]
        cols = [COLORS[a] for a in ALGOS5]
        b1 = ax.bar(x - w / 2, v10, width=w, color=cols, alpha=0.42, edgecolor="black", linewidth=0.6, hatch="//")
        b2 = ax.bar(x + w / 2, v11, width=w, color=cols, alpha=1.0, edgecolor="black", linewidth=0.6)
        ymax = max(max(v10), max(v11)); ax.set_ylim(0, ymax * 1.20)
        for bars, vals in [(b1, v10), (b2, v11)]:
            for rect, v in zip(bars, vals):
                txt = f"{v:.3f}" if key == "avg_reward" else (f"{v:.1f}%" if key == "sr" else f"{v:.1f}")
                ax.text(rect.get_x() + rect.get_width() / 2, v + ymax * 0.015, txt, ha="center", va="bottom", fontsize=6.5, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels([DISPLAY[a] for a in ALGOS5], fontsize=9)
        ax.set_title(title, fontsize=11); ax.set_ylabel(ylab, fontsize=9); no_axes(ax)
    handles = [Patch(facecolor="#b0b0b0", edgecolor="black", hatch="//", label="K10-A"),
               Patch(facecolor="#555555", edgecolor="black", label="K11-A"),
               Patch(facecolor=COLORS["dqn"], label="DQN"), Patch(facecolor=COLORS["ddpg"], label="DDPG"),
               Patch(facecolor=COLORS["ppo"], label="PPO"), Patch(facecolor=COLORS["sac"], label="SAC"), Patch(facecolor=COLORS["td3"], label="TD3")]
    fig.legend(handles=handles, loc="upper center", ncol=7, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.975))
    fig.suptitle("Figure 5. K10-A vs K11-A Same-Algorithm Closed-Loop Comparison (Val-Seen 2498)", fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); savefig(fig, "fig5_k10a_vs_k11a_same_algorithm_2x2")


def fig6(metrics, tstats, curves, pareto, expert):
    pts = pareto["points"]
    src = [{k: p.get(k) for k in ["point_id", "label", "category", "strategy", "algorithm", "checkpoint_episode", "alpha", "sr",
                                  "success_avg_single_step_latency_ms", "avg_reward", "lcsr_120", "pareto_nondominated", "key_mark"]} for p in pts]
    write_csv(PLOTS / "data/fig6_source.csv", src)
    fig, ax = plt.subplots(figsize=(12.5, 8.8))
    wp = sorted([p for p in pts if p["category"] == "weighted"], key=lambda p: float(p["alpha"]))
    cmap = plt.get_cmap("coolwarm")
    nd = sorted([p for p in pts if p["pareto_nondominated"]], key=lambda p: (p["success_avg_single_step_latency_ms"], p["sr"]))
    if len(nd) > 1:
        ax.plot([p["success_avg_single_step_latency_ms"] for p in nd], [p["sr"] * 100 for p in nd],
                color="#555555", linestyle="--", linewidth=1.0, alpha=0.7, zorder=2)
    for p in wp:
        c = cmap(float(p["alpha"])); edge = "black" if p["pareto_nondominated"] else "none"; lw = 1.8 if p["pareto_nondominated"] else 0.4
        ax.scatter([p["success_avg_single_step_latency_ms"]], [p["sr"] * 100.0], s=95, marker="o", facecolor=c, edgecolor=edge, linewidth=lw, zorder=4)
        ax.annotate(f"{float(p['alpha']):.1f}", (p["success_avg_single_step_latency_ms"], p["sr"] * 100.0), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    shapes = {"K10-A": "o", "K11-A": "^"}
    for cat in ["K10-A", "K11-A"]:
        for p in [q for q in pts if q["category"] == cat]:
            c = COLORS[p["algorithm"]]
            edge = "black" if p["pareto_nondominated"] else c
            ax.scatter([p["success_avg_single_step_latency_ms"]], [p["sr"] * 100.0], s=125, marker=shapes[cat], facecolor=c,
                       edgecolor=edge, linewidth=1.5 if p["pareto_nondominated"] else 0.7, zorder=5, alpha=0.95)
    for p in pts:
        if p["point_id"] == "RAGA":
            ax.scatter([p["success_avg_single_step_latency_ms"]], [p["sr"] * 100.0], s=230, marker="*", facecolor=HEUR_COLORS["raga"], edgecolor="black", linewidth=1.2, zorder=7)
            ax.annotate("RAGA", (p["success_avg_single_step_latency_ms"], p["sr"] * 100.0), textcoords="offset points", xytext=(-42, -26), fontsize=9, fontweight="bold")
        if p["point_id"] == "MaxQualitySR":
            ax.scatter([p["success_avg_single_step_latency_ms"]], [p["sr"] * 100.0], s=160, marker="D", facecolor="none", edgecolor="#111111", linewidth=1.5, zorder=6)
            ax.annotate("Max-Quality-SR\n(historical random tie)", (p["success_avg_single_step_latency_ms"], p["sr"] * 100.0), textcoords="offset points", xytext=(-105, -30), fontsize=7.5)
        if p["point_id"] in ("weighted_a0.1", "weighted_a0.5"):
            ax.annotate("Weighted01-SR" if p["point_id"] == "weighted_a0.1" else "Weighted05-SR",
                        (p["success_avg_single_step_latency_ms"], p["sr"] * 100.0), textcoords="offset points",
                        xytext=(10, 12) if p["point_id"] == "weighted_a0.1" else (-75, 12), fontsize=7.5, fontweight="bold")
    # label best DRL
    b = pareto.get("best_drl_by_sr_then_latency")
    if b:
        ax.annotate("Best DRL: " + b["label"], (b["success_avg_single_step_latency_ms"], b["sr"] * 100.0), textcoords="offset points", xytext=(-135, 16), fontsize=8, fontweight="bold")
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor="gray", markeredgecolor="black", markersize=9, label="Weighted alpha (black edge = non-dominated)"),
               Line2D([0], [0], marker="o", color="none", markerfacecolor="#999999", markersize=9, label="K10-A DRL (circle)"),
               Line2D([0], [0], marker="^", color="none", markerfacecolor="#999999", markersize=9, label="K11-A DRL (triangle)"),
               Line2D([0], [0], marker="*", color="none", markerfacecolor=HEUR_COLORS["raga"], markeredgecolor="black", markersize=13, label="RAGA"),
               Line2D([0], [0], marker="D", color="none", markerfacecolor="none", markeredgecolor="#111111", markersize=9, label="Max-Quality-SR reference")]
    for a in ALGOS_ORDER_FIG: handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS[a], markeredgecolor=COLORS[a], markersize=8, label=DISPLAY[a]))
    ax.legend(handles=handles, fontsize=7.5, frameon=False, loc="lower right", ncol=2)
    ax.set_xlabel("Successful-task Average Single-step Latency (ms)  [lower is better ->]", fontsize=11)
    ax.set_ylabel("Navigation Success Rate (%)  [higher is better ^]", fontsize=11)
    ax.set_title("Figure 6. SR-Latency Pareto Comparison (Val-Seen 2498): K10-A/K11-A DRL, 11 Weighted alphas, RAGA, Max-Quality-SR", fontsize=11.5)
    no_axes(ax); fig.tight_layout(); savefig(fig, "fig6_sr_latency_pareto_front")


def fig7(metrics, tstats, curves, pareto, expert):
    src = []
    fig, ax = plt.subplots(figsize=(12.5, 7.5))
    def curve(group, strategy):
        rows = [r for r in curves if r["split"] == "val_seen" and r["group"] == group and r["strategy"] == strategy]
        rows = sorted(rows, key=lambda r: int(r["tau_ms"]))
        return [(int(r["tau_ms"]), fv(r["lcsr"]) * 100.0 if fv(r["lcsr"]) is not None else np.nan) for r in rows]
    for a in ALGOS5:
        cur = curve("k11a_five_val_seen", a)
        if cur:
            ax.plot([x for x, y in cur], [y for x, y in cur], color=COLORS[a], linewidth=1.8, label=f"K11-A {DISPLAY[a]}")
            for x, y in cur: src.append({"strategy": f"K11-A {DISPLAY[a]}", "tau_ms": x, "lcsr_pct": y})
    for h in HEUR_ORDER:
        cur = curve("ext_heuristic_val_seen", h)
        if cur:
            ax.plot([x for x, y in cur], [y for x, y in cur], color=HEUR_COLORS[h], linestyle=HEUR_LS[h], linewidth=1.6, label=HEUR_NAMES[h])
            for x, y in cur: src.append({"strategy": HEUR_NAMES[h], "tau_ms": x, "lcsr_pct": y})
    for t in [100, 120, 150, 200]:
        ax.axvline(t, color="#999999", linestyle=":", linewidth=0.9)
        ax.text(t, 1.005, str(t), transform=ax.get_xaxis_transform(), fontsize=6.5, color="#555555", ha="center", va="bottom")
    ax.set_xlim(0, 400); ax.set_ylim(0, 65); ax.set_xlabel("Average Single-step Latency Budget tau (ms)", fontsize=10)
    ax.set_ylabel("Latency-Constrained Success Rate LCSR(tau) (%)", fontsize=10)
    ax.set_title("Figure 7. LCSR Curves on Val-Seen 2498: K11-A Five DRL vs Heuristics and RAGA", fontsize=12)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right", ncol=2); no_axes(ax)
    write_csv(PLOTS / "data/fig7_source.csv", src)
    fig.tight_layout(); savefig(fig, "fig7_lcsr_curves")


def fig8(metrics, tstats, curves, pareto, expert):
    order = [("k11a_five_val_seen", a, f"K11-A {DISPLAY[a]}") for a in ALGOS_ORDER_FIG] + \
            [("ext_heuristic_val_seen", h, HEUR_NAMES[h]) for h in HEUR_ORDER]
    entries = []
    for grp, st, lab in order:
        r = [x for x in expert if x["group"] == grp and x["strategy"] == st]
        if r: entries.append((lab, st, grp, r[0]))
    src = []
    for lab, st, grp, r in entries:
        src.append({"strategy": lab, "strategy_key": st, "group": grp,
                    **{f"ratio_{k}": r[f"ratio_{k}"] for k in ["small", "medium", "ts", "tm", "large"]},
                    **{f"count_{k}": r[f"count_{k}"] for k in ["small", "medium", "ts", "tm", "large"]},
                    "total_expert_selections": r["total_expert_selections"],
                    "avg_valid_service_per_task": r["avg_valid_service_per_task"],
                    "success_avg_valid_service": r["success_avg_valid_service"],
                    "failure_avg_valid_service": r["failure_avg_valid_service"],
                    "total_no_feasible_mec_events": r["total_no_feasible_mec_events"],
                    "zero_service_tasks": r["zero_service_tasks"]})
    write_csv(PLOTS / "data/fig8_source.csv", src)
    fig, ax = plt.subplots(figsize=(14.5, 7.2))
    labels = [e[0] for e in entries]; x = np.arange(len(entries)); bottom = np.zeros(len(entries))
    for k in ["small", "medium", "ts", "tm", "large"]:
        vals = np.asarray([fv(e[3][f"ratio_{k}"]) * 100.0 for e in entries])
        ax.bar(x, vals, bottom=bottom, color=EXPERT_COLORS[k], edgecolor="white", linewidth=0.6, width=0.74, label=EXPERT_DISPLAY[k])
        for xi, (b, v) in enumerate(zip(bottom, vals)):
            if v >= 5.0:
                ax.text(xi, b + v / 2.0, f"{v:.0f}%", ha="center", va="center", fontsize=6.5, color="white")
        bottom += vals
    ax.axvline(4.5, color="#888888", linestyle="--", linewidth=0.9)
    ax.set_ylim(0, 100); ax.set_xticks(x); ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Expert Selection Share (%)", fontsize=10)
    ax.set_title("Figure 8. Expert Selection Ratios on Val-Seen 2498 (K11-A Five DRL vs Heuristics and RAGA)", fontsize=12)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=5)
    no_axes(ax); fig.tight_layout(); savefig(fig, "fig8_expert_selection_ratios")
    print("expert rows plotted", len(entries))


def main():
    metrics, tstats, curves, pareto, expert = load()
    fig1(metrics, tstats, curves, pareto, expert); print("fig1 done")
    fig2(metrics, tstats, curves, pareto, expert); print("fig2 done")
    fig3(metrics, tstats, curves, pareto, expert); print("fig3 done")
    fig4(metrics, tstats, curves, pareto, expert); print("fig4 done")
    fig5(metrics, tstats, curves, pareto, expert); print("fig5 done")
    fig6(metrics, tstats, curves, pareto, expert); print("fig6 done")
    fig7(metrics, tstats, curves, pareto, expert); print("fig7 done")
    fig8(metrics, tstats, curves, pareto, expert); print("fig8 done")


if __name__ == "__main__":
    main()
