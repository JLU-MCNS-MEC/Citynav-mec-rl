#!/usr/bin/env python3
"""Six final figures for K11-A-PPO-ABC-ClosedLoop (7 strategies only).

Fig1 training M100 curves (4 PPO, 1x3); Fig2 Dev-300 C1 curves (4 PPO, 1x2);
Fig3 Val-Seen 7-strategy 2x2 bars; Fig4 SLE bars with highlights; Fig5 SR vs
L_success Pareto scatter with Original->A/B/C arrows; Fig6 PPO-B prior correction
behavior (association only, no causal claim). Each figure: PNG >=300dpi + PDF +
source CSV; writes plots/plots_manifest.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import abc_common as ic

ROOT = ic.ROOT
PLOTS = ROOT / "plots"
SRC = PLOTS / "source"
PLOTS.mkdir(parents=True, exist_ok=True)
SRC.mkdir(parents=True, exist_ok=True)
DPI = 320
COLORS = {
    "orig_ppo": "#1f77b4",     # blue
    "A": "#ff7f0e",            # orange
    "B": "#2ca02c",            # green
    "C": "#9467bd",            # purple
    "min_latency": "#9ecae1",  # light gray-blue
    "max_quality_sr": "#6baed6",  # medium gray-blue
    "raga_sr": "#2171b5",      # dark gray-blue
}
LINESTYLES = {"orig_ppo": "-", "A": "--", "B": "-.", "C": ":"}
MARKERS = {"orig_ppo": "o", "A": "s", "B": "^", "C": "D", "min_latency": "v",
           "max_quality_sr": "P", "raga_sr": "X"}
LABELS = {"orig_ppo": "Original PPO", "A": "PPO-A", "B": "PPO-B", "C": "PPO-C",
          "min_latency": "Min-Latency", "max_quality_sr": "Max-Quality-SR", "raga_sr": "RAGA-SR"}
ORDER7 = ["orig_ppo", "A", "B", "C", "min_latency", "max_quality_sr", "raga_sr"]
GROUP = {"orig_ppo": "DRL", "A": "DRL", "B": "DRL", "C": "DRL",
         "min_latency": "Fixed", "max_quality_sr": "Fixed", "raga_sr": "Fixed"}


def read_csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def fnum(x):
    try:
        if x is None or str(x).strip() in ("", "None", "nan"):
            return None
        return float(x)
    except Exception:
        return None


def write_rows(path, rows, cols=None):
    rows = list(rows)
    if cols is None:
        cols = list(rows[0].keys()) if rows else []
    ic.write_csv(path, [{c: r.get(c) for c in cols} for r in rows], cols)


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#666666")
    ax.spines["bottom"].set_color("#666666")
    ax.tick_params(colors="#333333", labelsize=9)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#dddddd", linewidth=0.6, alpha=0.8)
        ax.set_axisbelow(True)


def save_fig(fig, stem):
    png = PLOTS / f"{stem}.png"
    pdf = PLOTS / f"{stem}.pdf"
    fig.savefig(png, dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(png), str(pdf)


def fig1_training_curves():
    src = Path(ic.REPO) / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/data/training_m100_curves.csv"
    rows = read_csv(src)
    need = {"BASE", "A", "B", "C"}
    if sorted(set(r["variant_key"] for r in rows)) != sorted(need):
        raise RuntimeError("training M100 source must contain exactly BASE,A,B,C")
    dst = SRC / "fig1_training_m100_curves.csv"
    shutil.copyfile(src, dst)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), sharex=True)
    panels = [
        ("reward_m100", "Reward (M100 window)", "Reward (M100)"),
        ("sr_pct_m100", "SR (M100 window, %)", "Success Rate (M100, %)"),
        ("success_single_step_latency_m100", "Successful avg single-step latency (M100, ms)", "L_success (M100, ms)"),
    ]
    for ax, (col, title, ylab) in zip(axes, panels):
        for key, vk in [("orig_ppo", "BASE"), ("A", "A"), ("B", "B"), ("C", "C")]:
            sub = sorted([r for r in rows if r["variant_key"] == vk], key=lambda r: int(float(r["episode"])))
            xs = [int(float(r["episode"])) for r in sub]
            ys = [fnum(r.get(col)) for r in sub]
            pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts],
                    color=COLORS[key], linestyle=LINESTYLES[key], linewidth=1.55,
                    label=LABELS[key] if key != "orig_ppo" else "Original PPO (ep6000)", alpha=0.95)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Training episode", fontsize=9.5)
        ax.set_ylabel(ylab, fontsize=9.5)
        ax.set_xlim(1, 6000)
        if col == "reward_m100":
            # zoomed reward axis; do NOT force 0-1
            vals = [fnum(r.get(col)) for r in rows if fnum(r.get(col)) is not None]
            lo, hi = min(vals), max(vals)
            pad = max(0.02, (hi - lo) * 0.08)
            ax.set_ylim(lo - pad, hi + pad)
        style_ax(ax, "y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Fig. 1  Training-only M100 curves (4 PPO methods, 6000 episodes, no extra smoothing)",
                 fontsize=12.5, fontweight="bold", y=1.085)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    png, pdf = save_fig(fig, "fig1_four_ppo_training_m100_curves")
    return {"figure": "Fig1", "title": "Training-only M100 curves (4 PPO, 1x3)",
            "png": str(png), "pdf": str(pdf), "source_csv": str(dst),
            "source_original": str(src), "dpi": DPI, "n_rows": len(rows),
            "notes": "Training data only; Reward M100 y-axis zoomed and not forced 0-1; no extra smoothing; distinct line styles."}


def fig2_dev300_c1():
    p = ROOT / "dev300" / "dev300_all_checkpoints.csv"
    rows = read_csv(p)
    rows = [r for r in rows if r["variant_key"] in ("orig_ppo", "A", "B", "C")]
    dst = SRC / "fig2_dev300_c1.csv"
    keys = ["algorithm", "variant_key", "episode", "avg_reward", "SR", "L_success_ms", "C_success_ms",
            "SLE", "selected_by_C1", "result_source", "checkpoint_sha256"]
    write_rows(dst, [{k: r.get(k) for k in keys} for r in rows], keys)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), sharex=True)
    for ax, (col, title, ylab, pct) in zip(axes, [
        ("avg_reward", "Dev-300 Avg Reward (K10-A G_i)", "Avg Reward", False),
        ("SR", "Dev-300 Success Rate", "SR (%)", True),
    ]):
        for key in ["orig_ppo", "A", "B", "C"]:
            sub = sorted([r for r in rows if r["variant_key"] == key], key=lambda r: int(r["episode"]))
            xs = [int(r["episode"]) for r in sub]
            ys = [fnum(r[col]) * (100.0 if pct else 1.0) for r in sub]
            ax.plot(xs, ys, color=COLORS[key], linestyle=LINESTYLES[key], linewidth=1.8,
                    marker=MARKERS[key], markersize=6.0, markerfacecolor="white" if key != "orig_ppo" else COLORS[key],
                    markeredgewidth=1.5, label=LABELS[key], zorder=3)
            sel = [r for r in sub if str(r["selected_by_C1"]).strip().lower() in ("true", "1", "yes")]
            if sel:
                sx = int(sel[0]["episode"]); sy = fnum(sel[0][col]) * (100.0 if pct else 1.0)
                ax.scatter([sx], [sy], s=170, facecolors="none", edgecolors="black", linewidths=2.2, zorder=5)
                ax.annotate(f"C1: ep{sx}", xy=(sx, sy), xytext=(0, 13), textcoords="offset points",
                            ha="center", fontsize=8.8, fontweight="bold", color="#111111",
                            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#888888", lw=0.6, alpha=0.9))
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Checkpoint episode", fontsize=9.5)
        ax.set_ylabel(ylab, fontsize=9.5)
        ax.set_xticks([1000, 2000, 3000, 4000, 5000, 6000])
        ax.set_xlim(850, 6150)
        style_ax(ax, "y")
    handles = [Line2D([0], [0], color=COLORS[k], linestyle=LINESTYLES[k], marker=MARKERS[k],
                      markersize=6, linewidth=1.8, label=LABELS[k] + (" (historical reuse)" if k == "orig_ppo" else ""))
               for k in ["orig_ppo", "A", "B", "C"]]
    handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor="black",
                          markersize=10, markeredgewidth=2.0, label="C1 selected"))
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=9.0,
               bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Fig. 2  Dev-300 C1 screening across candidate checkpoints (4 PPO methods; Original PPO historical reuse)",
                 fontsize=12.5, fontweight="bold", y=1.085)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    png, pdf = save_fig(fig, "fig2_dev300_c1_curves")
    return {"figure": "Fig2", "title": "Dev-300 C1 curves (4 PPO, 1x2)",
            "png": str(png), "pdf": str(pdf), "source_csv": str(dst), "dpi": DPI, "n_rows": len(rows),
            "notes": "C1 selected markers; Original PPO 11 candidates historical reuse after baseline audit."}


def fig3_val_bars(metrics_by):
    n = 2498
    rows = []
    for k in ORDER7:
        m = metrics_by[k]
        rows.append({
            "strategy_key": k, "strategy_label": LABELS[k], "group": GROUP[k],
            "avg_reward": fnum(m["avg_reward"]), "SR_pct": fnum(m["sr"]) * 100.0,
            "L_success_ms": fnum(m["success_avg_single_step_latency_ms"]),
            "C_success_ms": fnum(m["success_avg_cumulative_latency_ms"]),
            "SLE": fnum(m["swse"]), "n_success": int(m["n_success"]), "n_tasks": n,
        })
    dst = SRC / "fig3_val_seen_7strategies_bars.csv"
    write_rows(dst, rows)
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.2))
    panels = [
        ("avg_reward", "Average Reward (all 2498 tasks)", "Average Reward", "{:.4f}"),
        ("SR_pct", "Success Rate (2498 tasks)", "SR (%)", "{:.2f}%"),
        ("L_success_ms", "Successful avg single-step latency", "L_success (ms)", "{:.2f}"),
        ("C_success_ms", "Successful avg cumulative latency", "C_success (ms)", "{:.2f}"),
    ]
    x = np.arange(len(ORDER7))
    for ax, (col, title, ylab, fmt) in zip(axes.ravel(), panels):
        vals = [float(r[col]) for r in rows]
        colors = [COLORS[k] for k in ORDER7]
        hatches = ["" if GROUP[k] == "DRL" else "//" for k in ORDER7]
        bars = ax.bar(x, vals, width=0.68, color=colors, edgecolor="#333333", linewidth=0.8, zorder=3)
        for b, h in zip(bars, hatches):
            b.set_hatch(h)
        ymax = max(vals) * 1.16 if max(vals) > 0 else 1.0
        ax.set_ylim(0, ymax)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_ylabel(ylab, fontsize=9.8)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[k] for k in ORDER7], rotation=22, ha="right", fontsize=8.9)
        for b, v, col_name in zip(bars, vals, [col] * len(vals)):
            ax.text(b.get_x() + b.get_width() / 2.0, v + ymax * 0.012, fmt.format(v),
                    ha="center", va="bottom", fontsize=8.2, color="#222222")
        # visual grouping DRL vs Fixed
        ax.axvline(3.5, color="#777777", linestyle="--", linewidth=0.9, alpha=0.8)
        ax.text(1.5, ymax * 0.96, "DRL policies", ha="center", va="top", fontsize=8.8, color="#444444")
        ax.text(5.0, ymax * 0.96, "Fixed / heuristic policies", ha="center", va="top", fontsize=8.8, color="#444444")
        style_ax(ax, "y")
    handles = [Patch(facecolor=COLORS[k], edgecolor="#333333", label=LABELS[k],
                     hatch="" if GROUP[k] == "DRL" else "//") for k in ORDER7]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=9.0,
               bbox_to_anchor=(0.5, 1.005))
    fig.suptitle("Fig. 3  Val-Seen full closed-loop comparison (7 strategies; bars start at 0; fixed policies hatched)",
                 fontsize=12.8, fontweight="bold", y=1.035)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    png, pdf = save_fig(fig, "fig3_val_seen_7strategies_2x2_bars")
    return {"figure": "Fig3", "title": "Val-Seen 7-strategy 2x2 bars",
            "png": str(png), "pdf": str(pdf), "source_csv": str(dst), "dpi": DPI, "n_rows": len(rows)}


def fig4_sle(metrics_by):
    rows = []
    for k in ORDER7:
        m = metrics_by[k]
        rows.append({"strategy_key": k, "strategy_label": LABELS[k], "group": GROUP[k],
                     "SLE": fnum(m["swse"]), "SR": fnum(m["sr"]) * 100.0,
                     "L_success_ms": fnum(m["success_avg_single_step_latency_ms"]),
                     "n_success": int(m["n_success"]), "n_tasks": int(m["n"])})
    dst = SRC / "fig4_val_seen_sle.csv"
    write_rows(dst, rows)
    ppo_best = max([r for r in rows if r["group"] == "DRL"], key=lambda r: r["SLE"])
    fixed_best = max([r for r in rows if r["group"] == "Fixed"], key=lambda r: r["SLE"])
    overall_best = max(rows, key=lambda r: r["SLE"])
    fig, ax = plt.subplots(figsize=(11.4, 5.5))
    x = np.arange(len(rows))
    vals = [r["SLE"] for r in rows]
    bars = ax.bar(x, vals, width=0.66, color=[COLORS[r["strategy_key"]] for r in rows],
                  edgecolor="#333333", linewidth=0.9, zorder=3)
    for b, r in zip(bars, rows):
        if GROUP[r["strategy_key"]] == "Fixed":
            b.set_hatch("//")
        if r["strategy_key"] == overall_best["strategy_key"]:
            b.set_edgecolor("black"); b.set_linewidth(2.8)
        elif r["strategy_key"] == ppo_best["strategy_key"] or r["strategy_key"] == fixed_best["strategy_key"]:
            b.set_edgecolor("#111111"); b.set_linewidth(2.0)
    ymax = max(vals) * 1.22
    ax.set_ylim(0, ymax)
    for b, r, v in zip(bars, rows, vals):
        tags = []
        if r["strategy_key"] == overall_best["strategy_key"]:
            tags.append("overall highest")
        if r["strategy_key"] == ppo_best["strategy_key"]:
            tags.append("SLE-highest PPO")
        if r["strategy_key"] == fixed_best["strategy_key"]:
            tags.append("SLE-highest fixed")
        label_txt = f"{v:.4f}"
        ax.text(b.get_x() + b.get_width() / 2.0, v + ymax * 0.012, label_txt,
                ha="center", va="bottom", fontsize=9.3, fontweight="bold", color="#111111")
        if tags:
            ax.text(b.get_x() + b.get_width() / 2.0, v + ymax * 0.052, " / ".join(tags),
                    ha="center", va="bottom", fontsize=7.8, color="#111111", rotation=0,
                    bbox=dict(boxstyle="round,pad=0.18", fc="#fffbe6", ec="#aa9944", lw=0.7))
    ax.axvline(3.5, color="#777777", linestyle="--", linewidth=0.9, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['strategy_label']}\n({'DRL' if r['group']=='DRL' else 'Fixed'})" for r in rows],
                       fontsize=8.8)
    ax.set_ylabel("SLE = (1/2498) Σ S_i(1-0.9 L_i/400)", fontsize=10)
    ax.set_title("Fig. 4  Val-Seen SLE comparison (7 strategies; bars start at 0; fixed policies hatched)",
                 fontsize=12.0, fontweight="bold")
    style_ax(ax, "y")
    note = (f"Overall highest: {LABELS[overall_best['strategy_key']]} ({overall_best['SLE']:.4f}); "
            f"SLE-highest PPO: {LABELS[ppo_best['strategy_key']]} ({ppo_best['SLE']:.4f}); "
            f"SLE-highest fixed: {LABELS[fixed_best['strategy_key']]} ({fixed_best['SLE']:.4f})")
    ax.text(0.5, -0.19, note, transform=ax.transAxes, ha="center", va="top", fontsize=8.8, color="#333333")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    png, pdf = save_fig(fig, "fig4_val_seen_sle")
    return {"figure": "Fig4", "title": "Val-Seen SLE bars with highlights",
            "png": str(png), "pdf": str(pdf), "source_csv": str(dst), "dpi": DPI,
            "highlights": {"overall_highest": overall_best["strategy_key"], "sle_highest_ppo": ppo_best["strategy_key"],
                           "sle_highest_fixed": fixed_best["strategy_key"]}}


def fig5_pareto(metrics_by, pareto_rows):
    pmap = {r["strategy_key"]: r for r in pareto_rows}
    rows = []
    for k in ORDER7:
        m = metrics_by[k]
        pr = pmap[k]
        rows.append({"strategy_key": k, "strategy_label": LABELS[k], "group": GROUP[k],
                     "SR_pct": fnum(m["sr"]) * 100.0, "L_success_ms": fnum(m["success_avg_single_step_latency_ms"]),
                     "on_pareto_front_7": bool(pr.get("on_pareto_front_7")),
                     "on_pareto_front_4ppo": bool(pr.get("on_pareto_front_4ppo")),
                     "dominated_by_7": pr.get("dominated_by_7"), "dominated_by_4ppo": pr.get("dominated_by_4ppo")})
    dst = SRC / "fig5_val_seen_pareto_sr_latency.csv"
    write_rows(dst, rows)
    fig, ax = plt.subplots(figsize=(10.4, 6.6))
    front = sorted([r for r in rows if r["on_pareto_front_7"]], key=lambda r: r["L_success_ms"])
    if len(front) >= 2:
        fx = [r["L_success_ms"] for r in front]; fy = [r["SR_pct"] for r in front]
        # step-style non-dominated frontier for minimization x / maximization y
        sx = [fx[0]]; sy = [fy[0]]
        for i in range(1, len(fx)):
            sx.append(fx[i]); sy.append(fy[i - 1])
            sx.append(fx[i]); sy.append(fy[i])
        ax.plot(sx, sy, color="#555555", linestyle="--", linewidth=1.3, label="Non-dominated frontier (all 7)", zorder=2)
    for r in rows:
        k = r["strategy_key"]
        marker = MARKERS[k]
        face = COLORS[k]
        edge = "black" if r["on_pareto_front_7"] else "#333333"
        lw = 2.2 if r["on_pareto_front_7"] else 1.0
        size = 150 if r["on_pareto_front_7"] else 110
        ax.scatter([r["L_success_ms"]], [r["SR_pct"]], s=size, marker=marker, facecolor=face,
                   edgecolor=edge, linewidth=lw, zorder=5,
                   label=f"{LABELS[k]} ({r['L_success_ms']:.2f} ms, {r['SR_pct']:.2f}%)")
    # arrows Original -> A/B/C
    base = next(r for r in rows if r["strategy_key"] == "orig_ppo")
    for k in ("A", "B", "C"):
        tgt = next(r for r in rows if r["strategy_key"] == k)
        ax.annotate("", xy=(tgt["L_success_ms"], tgt["SR_pct"]),
                    xytext=(base["L_success_ms"], base["SR_pct"]),
                    arrowprops=dict(arrowstyle="->", color=COLORS[k], lw=1.5, alpha=0.85,
                                    shrinkA=7, shrinkB=7, connectionstyle="arc3,rad=0.08"), zorder=4)
    # direct labels with offsets to reduce collision
    offsets = {
        "orig_ppo": (-12, 12), "A": (10, 12), "B": (-10, -18), "C": (10, -16),
        "min_latency": (-12, 14), "max_quality_sr": (-12, -20), "raga_sr": (10, 10),
    }
    for r in rows:
        k = r["strategy_key"]
        dx, dy = offsets.get(k, (8, 8))
        txt = f"{LABELS[k]}\n({r['L_success_ms']:.2f} ms, {r['SR_pct']:.2f}%)"
        if r["on_pareto_front_7"]:
            txt += " [Pareto]"
        ax.annotate(txt, xy=(r["L_success_ms"], r["SR_pct"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.0, ha="left" if dx >= 0 else "right", va="bottom" if dy >= 0 else "top",
                    color="#111111", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#cccccc", lw=0.5, alpha=0.86), zorder=6)
    ax.set_xlabel("L_success: task-equal mean single-step latency over successful tasks (ms)  ← lower is better", fontsize=10)
    ax.set_ylabel("SR: success rate (%)  ↑ higher is better", fontsize=10)
    ax.set_title("Fig. 5  Val-Seen SR vs L_success Pareto analysis (7 strategies); arrows: Original PPO → PPO-A/B/C",
                 fontsize=11.6, fontweight="bold")
    # legend with marker/color identity; direct labels also carry coordinates
    handles = [Line2D([0], [0], marker=MARKERS[k], color="none", markerfacecolor=COLORS[k],
                      markeredgecolor="#333333", markersize=8, label=LABELS[k]) for k in ORDER7]
    handles.append(Line2D([0], [0], color="#555555", linestyle="--", linewidth=1.3, label="Non-dominated frontier"))
    ax.legend(handles=handles, loc="best", fontsize=8.3, frameon=True, framealpha=0.92)
    style_ax(ax, "both")
    fig.tight_layout()
    png, pdf = save_fig(fig, "fig5_val_seen_pareto_sr_vs_latency")
    return {"figure": "Fig5", "title": "Val-Seen SR vs L_success Pareto scatter",
            "png": str(png), "pdf": str(pdf), "source_csv": str(dst), "dpi": DPI,
            "pareto_front": [r["strategy_key"] for r in front]}


def fig6_ppo_b_prior(rows_b):
    by = {r["group"]: r for r in rows_b}
    groups = ["overall", "success", "failure"]
    gcols = {"overall": "#4c72b0", "success": "#55a868", "failure": "#c44e52"}
    src_rows = []
    for g in groups:
        r = by.get(g, {})
        src_rows.append({"group": g, "n_tasks": r.get("n_tasks"), "total_steps": r.get("total_steps"),
                         "mec_action_agreement": r.get("mec_action_agreement"),
                         "expert_type_agreement": r.get("expert_type_agreement"),
                         "correction_rate": r.get("correction_rate"),
                         "lower_latency_rate_given_correction": r.get("lower_latency_rate_given_correction"),
                         "higher_quality_rate_given_correction": r.get("higher_quality_rate_given_correction"),
                         "correction_latency_diff_ms_mean_given_correction": r.get("correction_latency_diff_ms_mean_given_correction"),
                         "correction_quality_diff_mean_given_correction": r.get("correction_quality_diff_mean_given_correction"),
                         "all_latency_diff_vs_prior_ms_mean": r.get("all_latency_diff_vs_prior_ms_mean"),
                         "all_quality_diff_vs_prior_mean": r.get("all_quality_diff_vs_prior_mean")})
    dst = SRC / "fig6_ppo_b_prior_correction.csv"
    write_rows(dst, src_rows)
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8))
    x = np.arange(len(groups))
    width = 0.34
    # (a) agreement & correction rate
    ax = axes[0, 0]
    v1 = [by[g].get("mec_action_agreement") or 0 for g in groups]
    v2 = [by[g].get("expert_type_agreement") or 0 for g in groups]
    v3 = [by[g].get("correction_rate") or 0 for g in groups]
    b1 = ax.bar(x - width, v1, width, color="#4c72b0", edgecolor="#333333", label="MEC action agreement")
    b2 = ax.bar(x, v2, width, color="#55a868", edgecolor="#333333", label="Expert-type agreement")
    b3 = ax.bar(x + width, v3, width, color="#dd8452", edgecolor="#333333", label="Correction rate")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_ylim(0, 1.08); ax.set_xticks(x); ax.set_xticklabels(["Overall", "Success tasks", "Failure tasks"], fontsize=8.8)
    ax.set_ylabel("Rate / fraction of decision steps")
    ax.set_title("(a) Same-state agreement with pure RAGA-SR and correction rate", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True)
    # (b) corrected-decision outcomes
    ax = axes[0, 1]
    low = [by[g].get("lower_latency_rate_given_correction") or 0 for g in groups]
    high = [by[g].get("higher_quality_rate_given_correction") or 0 for g in groups]
    b1 = ax.bar(x - width / 2, low, width, color="#8172b2", edgecolor="#333333", label="Lower-latency correction rate")
    b2 = ax.bar(x + width / 2, high, width, color="#64b5cd", edgecolor="#333333", label="Higher-quality correction rate")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height(); ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_ylim(0, 1.08); ax.set_xticks(x); ax.set_xticklabels(["Overall", "Success tasks", "Failure tasks"], fontsize=8.8)
    ax.set_ylabel("Fraction given correction")
    ax.set_title("(b) Correction outcome vs RAGA-SR action", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True)
    # (c) latency diff
    ax = axes[1, 0]
    lat_c = [by[g].get("correction_latency_diff_ms_mean_given_correction") or 0 for g in groups]
    lat_a = [by[g].get("all_latency_diff_vs_prior_ms_mean") or 0 for g in groups]
    b1 = ax.bar(x - width / 2, lat_c, width, color="#4c72b0", edgecolor="#333333", label="Given correction (mean diff)")
    b2 = ax.bar(x + width / 2, lat_a, width, color="#9ecae1", edgecolor="#333333", label="All visited steps")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + (3 if h >= 0 else -3), f"{h:+.1f}", ha="center",
                    va="bottom" if h >= 0 else "top", fontsize=7.8)
    ax.axhline(0, color="#333333", linewidth=0.8)
    lim = max(max([abs(v) for v in lat_c + lat_a] or [1.0]) * 1.2, 5.0)
    ax.set_ylim(min(-lim * 0.6, min(lat_c + lat_a) - 10), max(lim, max(lat_c + lat_a) + 15))
    ax.set_xticks(x); ax.set_xticklabels(["Overall", "Success tasks", "Failure tasks"], fontsize=8.8)
    ax.set_ylabel("Selected minus prior latency (ms)")
    ax.set_title("(c) Latency difference vs pure RAGA-SR (positive = higher latency)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True)
    # (d) quality diff
    ax = axes[1, 1]
    q_c = [by[g].get("correction_quality_diff_mean_given_correction") or 0 for g in groups]
    q_a = [by[g].get("all_quality_diff_vs_prior_mean") or 0 for g in groups]
    b1 = ax.bar(x - width / 2, q_c, width, color="#2ca02c", edgecolor="#333333", label="Given correction (mean diff)")
    b2 = ax.bar(x + width / 2, q_a, width, color="#98df8a", edgecolor="#333333", label="All visited steps")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + (0.006 if h >= 0 else -0.006), f"{h:+.3f}", ha="center",
                    va="bottom" if h >= 0 else "top", fontsize=7.8)
    ax.axhline(0, color="#333333", linewidth=0.8)
    limq = max(max([abs(v) for v in q_c + q_a] or [0.1]) * 1.25, 0.1)
    ax.set_ylim(-limq, limq)
    ax.set_xticks(x); ax.set_xticklabels(["Overall", "Success tasks", "Failure tasks"], fontsize=8.8)
    ax.set_ylabel("Selected minus prior static expert closed-loop quality")
    ax.set_title("(d) Static expert closed-loop quality difference vs pure RAGA-SR", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True)
    for ax in axes.ravel():
        style_ax(ax, "y")
    fig.suptitle("Fig. 6  PPO-B prior correction behavior on Val-Seen visited states (descriptive association only; correction ≠ improvement)",
                 fontsize=12.2, fontweight="bold", y=1.01)
    fig.text(0.5, 0.005, "Correction means fused-policy deterministic action differs from pure RAGA-SR argmax at the same visited state. "
                         "This is descriptive, not causal; see full Val-Seen metrics and paired bootstrap for performance.",
             ha="center", fontsize=8.4, color="#444444")
    fig.tight_layout(rect=[0, 0.02, 1, 0.985])
    png, pdf = save_fig(fig, "fig6_ppo_b_prior_correction_behavior")
    return {"figure": "Fig6", "title": "PPO-B prior correction behavior",
            "png": str(png), "pdf": str(pdf), "source_csv": str(dst), "dpi": DPI,
            "notes": "Descriptive association; no causal interpretation; no excluded algorithms."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    summary = read_json(ROOT / "data" / "analysis_summary.json", None)
    if summary is None:
        raise SystemExit("analysis_summary.json missing; run abc_analysis.py first")
    metrics_by = summary["val_seen_metrics_by_key"]
    pareto_rows = summary["pareto_7"]
    b_stats = summary["ppo_b_prior_correction_stats"]
    out = {}
    out["fig1"] = fig1_training_curves()
    out["fig2"] = fig2_dev300_c1()
    out["fig3"] = fig3_val_bars(metrics_by)
    out["fig4"] = fig4_sle(metrics_by)
    out["fig5"] = fig5_pareto(metrics_by, pareto_rows)
    out["fig6"] = fig6_ppo_b_prior(b_stats)
    manifest = {
        "schema": "k11a_ppo_abc_closed_loop_plots_manifest_v1", "generated_at": ic.now_bjt(),
        "dpi": DPI, "format": ["png>=300dpi", "pdf", "source_csv"],
        "colors": COLORS, "figures": out,
        "script": str(ROOT / "scripts" / "abc_plot.py"),
        "scope_note": "Only 7 strategies (Original PPO, PPO-A, PPO-B, PPO-C, Min-Latency, Max-Quality-SR, RAGA-SR); no excluded algorithms.",
    }
    ic.write_json_atomic(PLOTS / "plots_manifest.json", manifest)
    ic.write_json_atomic(ROOT / "data" / "plots_done.json", {"time": ic.now_bjt(), "ok": True, "n_figures": 6})
    print(json.dumps({"ok": True, "figures": {k: v["png"] for k, v in out.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
