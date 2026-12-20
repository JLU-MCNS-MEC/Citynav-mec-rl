#!/usr/bin/env python3
"""K12-A all 12 figures: PNG 300dpi + PDF + source CSV (plots/ and plots/data/)."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import k12a_common as k12
ROOT = k12.K12A_ROOT; DATA = ROOT / "data"; PLOTS = ROOT / "plots"; PDATA = PLOTS / "data"
PLOTS.mkdir(parents=True, exist_ok=True); PDATA.mkdir(parents=True, exist_ok=True)
ALGOS = k12.ALGOS; DISPLAY = k12.ALGO_DISPLAY
COLORS = {"dqn": "#1f77b4", "ddpg": "#8c564b", "td3": "#9467bd", "sac": "#ff7f0e", "ppo": "#2ca02c"}
HEUR_COLORS = {"min_latency": "#636363", "max_quality_sr": "#17becf", "weighted01_sr": "#969696",
               "weighted03_sr": "#bdbdbd", "weighted05_sr": "#d9d9d9", "raga": "#e7ba52",
               "weighted_alpha_0.0": "#636363", "weighted_alpha_0.1": "#8c8c8c", "weighted_alpha_0.2": "#a6a6a6",
               "weighted_alpha_0.3": "#bdbdbd", "weighted_alpha_0.4": "#cfcfcf", "weighted_alpha_0.5": "#d9d9d9"}
GREY_OLD = "#b0b0b0"; GREY_SEML = "#7fa1c0"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.grid": True, "grid.alpha": 0.25,
                     "grid.linewidth": 0.5, "figure.dpi": 150, "savefig.dpi": 300, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 1.4})


def read_csv(p):
    with open(p, newline="") as f: return list(csv.DictReader(f))


def write_source(fig_name, rows, fieldnames=None):
    if not rows: return
    fn = fieldnames or list(rows[0].keys())
    with open(PDATA / f"{fig_name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fn); w.writeheader()
        for r in rows:
            w.writerow({k: ("{:.10g}".format(v) if isinstance(v, float) else ("" if v is None else v)) for k, v in r.items() if k in fn})


def save(fig, name, source_rows, fieldnames=None):
    write_source(f"{name}_source", source_rows, fieldnames)
    fig.savefig(PLOTS / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(PLOTS / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def load_curves():
    p = DATA / "k12a_training_m100_curves.csv"
    if not p.exists(): raise SystemExit(f"missing final training curves {p}; run k12a_training_analysis.py first")
    rows = read_csv(p)
    d = {}
    for r in rows:
        key = (r["experiment"], r["algorithm"])
        d.setdefault(key, []).append((int(r["episode"]), float(r["reward_m100"]), float(r["sr_m100"]),
                                      float(r["latency_m100_ms"]) if r["latency_m100_ms"] not in ("", "None", "nan") else np.nan))
    return {k: sorted(v) for k, v in d.items()}


def latency_limits(curves, experiments=None, algos=None):
    vals = []
    for (e, a), arr in curves.items():
        if experiments and e not in experiments: continue
        if algos and a not in algos: continue
        vals.extend([x[3] for x in arr if not math.isnan(x[3])])
    if not vals: return (0, 250)
    lo = min(vals); hi = max(vals)
    return (max(0.0, math.floor((lo - 10) / 10) * 10), math.ceil((hi + 10) / 10) * 10)


def plot_curve(ax, arr, algo, ls="-", alpha=1.0, lw=1.4, label=None):
    ep = [x[0] for x in arr]; rew = [x[1] for x in arr]; sr = [x[2] * 100.0 for x in arr]; lat = [x[3] for x in arr]
    return {"ep": ep, "rew": rew, "sr": sr, "lat": lat, "ls": ls, "alpha": alpha, "lw": lw}


def draw_training_grid(ax, curves, exp, algo_map, col, ls_map=None, lw_map=None, alpha_map=None):
    for a in ALGOS:
        arr = curves.get((exp, a))
        if not arr: continue
        c = COLORS[a]; ls = (ls_map or {}).get(a, "-"); lw = (lw_map or {}).get(a, 1.4); al = (alpha_map or {}).get(a, 1.0)
        x = [p[0] for p in arr]
        if col == "reward": y = [p[1] for p in arr]; ax.set_ylim(-0.02, 1.0); ax.set_ylabel("Episode Reward M100")
        elif col == "sr": y = [p[2] * 100.0 for p in arr]; ax.set_ylim(0, 100); ax.set_ylabel("Success Rate M100 (%)")
        else: y = [np.nan if math.isnan(p[3]) else p[3] for p in arr]; ax.set_ylabel("Successful Avg Single-step Latency M100 (ms)")
        ax.plot(x, y, color=c, linestyle=ls, linewidth=lw, alpha=al, label=algo_map.get(a, a.upper()))
    ax.set_xlim(0, 5000); ax.set_xlabel("Episode")


def fig1(curves):
    src = []; fig, axes = plt.subplots(2, 3, figsize=(13, 6.2), sharex=True)
    latlim = latency_limits(curves, ["K11-A", "K12-A"])
    for ri, exp in enumerate(["K11-A", "K12-A"]):
        for ci, col in enumerate(["reward", "sr", "latency"]):
            ax = axes[ri, ci]; draw_training_grid(ax, curves, exp, DISPLAY, col)
            if col == "latency": ax.set_ylim(*latlim)
            ax.set_title(f"{exp} — " + {"reward": "Reward M100", "sr": "SR M100 (%)", "latency": "Successful Single-step Latency M100"}[col])
            if ri == 0 and ci == 0: ax.legend(loc="lower right", ncol=2, frameon=False)
            for a in ALGOS:
                for p in curves.get((exp, a), []):
                    if p[0] >= 4900 or p[0] == 1 or p[0] % 100 == 0:
                        src.append({"experiment": exp, "algorithm": a, "episode": p[0], "reward_m100": p[1], "sr_m100": p[2],
                                    "latency_m100_ms": (None if math.isnan(p[3]) else p[3])})
    fig.suptitle("K11-A vs K12-A Five-Algorithm Training Curves (M100, 0–5000 episodes)", y=1.00)
    fig.tight_layout(); save(fig, "fig1_k11a_k12a_five_algorithm_training_comparison", src)


def fig2(curves):
    src = []; fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    latlim = latency_limits(curves, ["K12-A"])
    for ci, col in enumerate(["reward", "sr", "latency"]):
        ax = axes[ci]; draw_training_grid(ax, curves, "K12-A", DISPLAY, col)
        if col == "latency": ax.set_ylim(*latlim)
        ax.set_title({"reward": "Reward M100", "sr": "SR M100 (%)", "latency": "Successful Single-step Latency M100"}[col])
        if ci == 0: ax.legend(loc="lower right", ncol=2, frameon=False)
        for a in ALGOS:
            for p in curves.get(("K12-A", a), []):
                if p[0] == 1 or p[0] % 100 == 0 or p[0] == 5000:
                    src.append({"experiment": "K12-A", "algorithm": a, "episode": p[0], "reward_m100": p[1], "sr_m100": p[2],
                                "latency_m100_ms": (None if math.isnan(p[3]) else p[3])})
    fig.suptitle("K12-A Five-Algorithm Training Curves (Reward / SR / Successful Single-step Latency M100)", y=1.02)
    fig.tight_layout(); save(fig, "fig2_k12a_five_algorithm_training_curves", src)
    # zoom reward version
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    # all curves in source already; zoom figure only reward wider y
    src2 = []
    rewards = [p[1] for a in ALGOS for p in curves.get(("K12-A", a), [])]
    lo = math.floor((min(rewards) - 0.02) * 20) / 20 if rewards else 0.5
    hi = math.ceil((max(rewards) + 0.02) * 20) / 20 if rewards else 0.85
    for ci, col in enumerate(["reward", "sr", "latency"]):
        ax = axes[ci]; draw_training_grid(ax, curves, "K12-A", DISPLAY, col)
        if col == "reward": ax.set_ylim(lo, hi)
        if col == "latency": ax.set_ylim(*latlim)
        ax.set_title({"reward": "Reward M100 (zoomed y)", "sr": "SR M100 (%)", "latency": "Successful Single-step Latency M100"}[col])
        if ci == 0: ax.legend(loc="lower right", ncol=2, frameon=False)
        for a in ALGOS:
            for p in curves.get(("K12-A", a), []):
                if p[0] == 1 or p[0] % 100 == 0 or p[0] == 5000:
                    src2.append({"experiment": "K12-A", "algorithm": a, "episode": p[0], "reward_m100": p[1], "sr_m100": p[2],
                                 "latency_m100_ms": (None if math.isnan(p[3]) else p[3])})
    fig.suptitle("K12-A Five-Algorithm Training Curves (Reward Zoom)", y=1.02)
    fig.tight_layout(); save(fig, "fig2b_k12a_five_algorithm_reward_zoom", src2)


def fig3(curves):
    src = []; fig, axes = plt.subplots(3, 3, figsize=(13, 9), sharex=True)
    latlim = latency_limits(curves, ["K10-A", "K11-A", "K12-A"])
    for ri, exp in enumerate(["K10-A", "K11-A", "K12-A"]):
        for ci, col in enumerate(["reward", "sr", "latency"]):
            ax = axes[ri, ci]; draw_training_grid(ax, curves, exp, DISPLAY, col)
            if col == "latency": ax.set_ylim(*latlim)
            ax.set_title(f"{exp} — " + {"reward": "Reward M100", "sr": "SR M100 (%)", "latency": "Successful Single-step Latency M100"}[col])
            if ri == 0 and ci == 0: ax.legend(loc="lower right", ncol=2, frameon=False)
            for a in ALGOS:
                for p in curves.get((exp, a), []):
                    if p[0] == 1 or p[0] % 100 == 0 or p[0] == 5000:
                        src.append({"experiment": exp, "algorithm": a, "episode": p[0], "reward_m100": p[1], "sr_m100": p[2],
                                    "latency_m100_ms": (None if math.isnan(p[3]) else p[3])})
    fig.suptitle("Historical Evolution: K10-A → K11-A → K12-A (Unified Coordinates and Colors)", y=1.00)
    fig.tight_layout(); save(fig, "fig3_k10a_k11a_k12a_historical_evolution", src)


def fig4(curves):
    src = []; fig, axes = plt.subplots(5, 3, figsize=(13, 14), sharex=True)
    latlim = latency_limits(curves, ["K11-A", "K12-A"])
    for ri, a in enumerate(ALGOS):
        for ci, col in enumerate(["reward", "sr", "latency"]):
            ax = axes[ri, ci]
            for exp, ls, lw in [("K11-A", "--", 1.1), ("K12-A", "-", 1.6)]:
                arr = curves.get((exp, a))
                if not arr: continue
                x = [p[0] for p in arr]
                if col == "reward": y = [p[1] for p in arr]; ax.set_ylim(-0.02, 1.0); ylab = "Reward M100"
                elif col == "sr": y = [p[2] * 100 for p in arr]; ax.set_ylim(0, 100); ylab = "SR M100 (%)"
                else: y = [np.nan if math.isnan(p[3]) else p[3] for p in arr]; ax.set_ylim(*latlim); ylab = "Success Latency M100 (ms)"
                ax.plot(x, y, color=COLORS[a], linestyle=ls, linewidth=lw, label=f"{exp} {DISPLAY[a]}")
                for p in arr:
                    if p[0] == 1 or p[0] % 100 == 0 or p[0] == 5000:
                        src.append({"algorithm": a, "experiment": exp, "panel": col, "episode": p[0], "reward_m100": p[1],
                                    "sr_m100": p[2], "latency_m100_ms": (None if math.isnan(p[3]) else p[3])})
            if ci == 0: ax.set_ylabel(DISPLAY[a] + " Reward M100")
            if ci == 1: ax.set_ylabel("SR M100 (%)")
            if ci == 2: ax.set_ylabel("Latency M100 (ms)")
            if ri == 0: ax.set_title({"reward": "Reward M100", "sr": "SR M100 (%)", "latency": "Successful Single-step Latency M100"}[col])
            if ri == 0 and ci == 0:
                ax.legend([Line2D([0], [0], color=COLORS[a], ls="--", lw=1.1), Line2D([0], [0], color=COLORS[a], ls="-", lw=1.6)],
                          ["K11-A", "K12-A"], frameon=False, loc="lower right")
            if ri == 4: ax.set_xlabel("Episode")
            ax.set_xlim(0, 5000)
    fig.suptitle("Per-Algorithm Paired Training Curves: K11-A (dashed) vs K12-A (solid)", y=1.00)
    fig.tight_layout(); save(fig, "fig4_per_algorithm_k11a_vs_k12a_training_curves", src)


def load_all_metrics():
    rows = read_csv(ROOT / "K12A_ALL_METRICS.csv")
    return rows


def get_row(rows, group, strategy):
    for r in rows:
        if r["group"] == group and r["strategy"] == strategy: return r
    return None


def floatv(x):
    return None if x in ("", None, "None", "nan") else float(x)


def grouped_bars(ax, labels, series, colors, ylabel, title, value_fmt="{:.2f}", annotate=False, rotation=0):
    n = len(labels); m = len(series); x = np.arange(n); width = 0.8 / m
    for si, (name, vals) in enumerate(series):
        off = (si - (m - 1) / 2) * width
        vv = [floatv(v) if v is not None else np.nan for v in vals]
        bars = ax.bar(x + off, [0 if (v is None or math.isnan(v)) else v for v in vv], width=width, label=name, color=colors[si],
                      edgecolor="white", linewidth=0.5)
        if annotate:
            for bi, b in enumerate(bars):
                v = vv[bi]
                if v is not None and not math.isnan(v):
                    ax.annotate(value_fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 2),
                                textcoords="offset points", ha="center", va="bottom", fontsize=5.5, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=rotation, ha=("right" if rotation else "center"))
    ax.set_ylabel(ylabel); ax.set_title(title)


def fig5(metrics):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5)); src = []
    specs = [("avg_reward", "Average Reward", "Reward"), ("sr", "Navigation Success Rate (%)", "SR"),
             ("success_avg_single_step_latency_ms", "Success Avg Single-step Latency (ms)", "Step Latency"),
             ("success_avg_cumulative_latency_ms", "Success Avg Cumulative Latency (ms)", "Cumulative Latency")]
    k11 = {a: get_row(metrics, "k11a_five_val_seen", a) for a in ALGOS}
    k12 = {a: get_row(metrics, "k12a_val_seen", a) for a in ALGOS}
    for (key, ylabel, title), ax in zip(specs, axes.flat):
        s11 = [floatv(k11[a][key]) * (100 if key == "sr" else 1) for a in ALGOS]
        s12 = [floatv(k12[a][key]) * (100 if key == "sr" else 1) for a in ALGOS]
        ax.bar(np.arange(5) - 0.18, s11, width=0.36, color=GREY_OLD, label="K11-A", edgecolor="white")
        ax.bar(np.arange(5) + 0.18, s12, width=0.36, color=[COLORS[a] for a in ALGOS], label="K12-A", edgecolor="white")
        ax.set_xticks(range(5)); ax.set_xticklabels([DISPLAY[a] for a in ALGOS]); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.legend(frameon=False)
        for i, a in enumerate(ALGOS):
            src.append({"algorithm": a, "metric": key, "k11a_val_seen": s11[i], "k12a_val_seen": s12[i], "delta_k12a_minus_k11a": s12[i] - s11[i]})
    fig.suptitle("Val-Seen Closed-Loop Performance: K11-A vs K12-A (same 2498 tasks per algorithm)", y=1.01)
    fig.tight_layout(); save(fig, "fig5_k11a_vs_k12a_val_seen_performance", src)


def fig6(metrics):
    heur_order = [("Min-Latency", "min_latency"), ("Max-Quality-SR", "max_quality_sr"), ("Weighted01", "weighted01_sr"),
                  ("Weighted03", "weighted03_sr"), ("Weighted05", "weighted05_sr"), ("RAGA", "raga")]
    labels = [DISPLAY[a] for a in ALGOS] + [h[0] for h in heur_order]
    colors = [COLORS[a] for a in ALGOS] + [HEUR_COLORS[h[1]] for h in heur_order]
    rows_k12 = {a: get_row(metrics, "k12a_val_seen", a) for a in ALGOS}
    rows_h = {h[1]: get_row(metrics, "ext_heuristic_val_seen", h[1]) for h in heur_order}
    specs = [("avg_reward", "Average Reward", 1.0), ("sr", "Success Rate (%)", 100.0),
             ("success_avg_single_step_latency_ms", "Success Avg Single-step Latency (ms)", 1.0),
             ("success_avg_cumulative_latency_ms", "Success Avg Cumulative Latency (ms)", 1.0)]
    src = []; fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for (key, ylabel, scale), ax in zip(specs, axes.flat):
        vals = [floatv(rows_k12[a][key]) * scale for a in ALGOS] + [floatv(rows_h[h[1]][key]) * scale for h in heur_order]
        bars = ax.bar(range(len(labels)), vals, color=colors, edgecolor="white", linewidth=0.5)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_ylabel(ylabel); ax.set_title(ylabel)
        fmt = "{:.3f}" if key == "avg_reward" else ("{:.1f}%" if key == "sr" else "{:.1f}")
        for i, (b, v) in enumerate(zip(bars, vals)):
            ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=5.3, rotation=90)
            src.append({"strategy": labels[i], "metric": key, "value": v})
        ax.set_ylim(0, max(vals) * 1.18)
    fig.suptitle("K12-A Five DRL vs Heuristics — Val-Seen Closed-Loop Metrics", y=1.01)
    fig.tight_layout(); save(fig, "fig6_k12a_five_drl_vs_heuristics_val_seen", src)


def fig7(metrics):
    k11o = {a: get_row(metrics, "k11a_orig_dev300", a) for a in ALGOS}
    seml = {a: get_row(metrics, "seml_dev300", a) for a in ALGOS}
    k12o = {a: get_row(metrics, "k12a_dev300_c1", a) for a in ALGOS}
    specs = [("avg_reward", "Average Reward", 1.0), ("sr", "Success Rate (%)", 100.0),
             ("success_avg_single_step_latency_ms", "Success Avg Single-step Latency (ms)", 1.0),
             ("success_avg_cumulative_latency_ms", "Success Avg Cumulative Latency (ms)", 1.0)]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8)); src = []
    for (key, ylab, scale), ax in zip(specs, axes.flat):
        x = np.arange(5); w = 0.26
        v1 = [floatv(k11o[a][key]) * scale for a in ALGOS]; v2 = [floatv(seml[a][key]) * scale for a in ALGOS]; v3 = [floatv(k12o[a][key]) * scale for a in ALGOS]
        ax.bar(x - w, v1, width=w, color=GREY_OLD, label="K11-A Original", edgecolor="white")
        ax.bar(x, v2, width=w, color=GREY_SEML, label="K11-A SEML", edgecolor="white")
        ax.bar(x + w, v3, width=w, color=[COLORS[a] for a in ALGOS], label="K12-A Original", edgecolor="white")
        ax.set_xticks(x); ax.set_xticklabels([DISPLAY[a] for a in ALGOS]); ax.set_ylabel(ylab); ax.set_title(ylab)
        ax.legend(frameon=False, fontsize=6.5)
        for i, a in enumerate(ALGOS):
            src.append({"algorithm": a, "metric": key, "k11a_original": v1[i], "k11a_seml": v2[i], "k12a_original": v3[i]})
    fig.suptitle("Dev-300 Original vs SEML vs K12-A Unified-Latency Original", y=1.01)
    fig.tight_layout(); save(fig, "fig7_dev300_original_seml_k12a_comparison", src)


def fig8():
    se = read_csv(ROOT / "K12A_SAME_EXPERT_REGRET.csv")
    def get(ds, a):
        for r in se:
            if r["dataset"] == ds and r["algorithm"] == a: return r
        return {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0)); src = []
    specs = [("min_rate", "Min-Latency Selection Rate (%)", 100.0), ("regret_mean_ms", "Mean Same-Expert Regret (ms)", 1.0),
             ("regret_p95_ms", "P95 Same-Expert Regret (ms)", 1.0)]
    for (key, ylab, scale), ax in zip(specs, axes):
        v11 = [floatv(get("k11a_dev300_ref", a).get(key)) * scale for a in ALGOS]
        v12 = [floatv(get("k12a_dev300_c1", a).get(key)) * scale for a in ALGOS]
        ax.bar(np.arange(5) - 0.18, v11, width=0.36, color=GREY_OLD, label="K11-A")
        ax.bar(np.arange(5) + 0.18, v12, width=0.36, color=[COLORS[a] for a in ALGOS], label="K12-A")
        ax.set_xticks(range(5)); ax.set_xticklabels([DISPLAY[a] for a in ALGOS]); ax.set_ylabel(ylab); ax.set_title(ylab)
        ax.legend(frameon=False)
        for i, a in enumerate(ALGOS):
            src.append({"algorithm": a, "metric": key, "k11a": v11[i], "k12a": v12[i]})
    fig.suptitle("Same-Expert Node Selection Diagnostics (Dev-300): K11-A vs K12-A", y=1.02)
    fig.tight_layout(); save(fig, "fig8_same_expert_node_selection_diagnostics", src)


def fig9(metrics):
    ac = read_csv(ROOT / "K12A_ACTION_CONCENTRATION.csv")
    node = read_csv(ROOT / "K12A_NODE_SELECTION.csv")
    def ac_row(ds, a):
        for r in ac:
            if r["dataset"] == ds and r["algorithm"] == a: return r
        return {}
    def node_share_matrix(ds, colprefix="node", key="selection_share"):
        mat = np.zeros((5, 10))
        for ai, a in enumerate(ALGOS):
            for ni in range(10):
                if colprefix == "node":
                    # from node csv for exact k11a_ref / k12a
                    pass
        return mat
    # K11-A matrix from K12A_NODE_SELECTION.csv k11a_ref_selection_share (dev300 c1 rows)
    m11 = np.zeros((5, 10)); m12 = np.zeros((5, 10)); m12_all10 = np.zeros((5, 10)); m12_val = np.zeros((5, 10))
    for ai, a in enumerate(ALGOS):
        for ni in range(10):
            for r in node:
                if r["dataset"] == "k12a_dev300_c1" and r["algorithm"] == a and int(r["node_index"]) == ni:
                    m11[ai, ni] = floatv(r.get("k11a_ref_selection_share")) or 0.0
                    m12[ai, ni] = floatv(r.get("selection_share")) or 0.0
                    m12_all10[ai, ni] = floatv(r.get("all10_selection_share")) or 0.0
                if r["dataset"] == "k12a_val_seen" and r["algorithm"] == a and int(r["node_index"]) == ni:
                    m12_val[ai, ni] = floatv(r.get("selection_share")) or 0.0
    fig = plt.figure(figsize=(15, 8.5)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    src = []
    def heat(ax, mat, title):
        im = ax.imshow(mat * 100.0, aspect="auto", cmap="viridis", vmin=0, vmax=max(40.0, float(np.nanmax(mat * 100.0))))
        ax.set_yticks(range(5)); ax.set_yticklabels([DISPLAY[a] for a in ALGOS]); ax.set_xticks(range(10)); ax.set_xticklabels([f"G{i+1}" for i in range(10)])
        ax.set_title(title); ax.grid(False)
        for i in range(5):
            for j in range(10):
                ax.text(j, i, f"{mat[i,j]*100:.1f}", ha="center", va="center", fontsize=5.5, color="white" if mat[i,j]*100 > 0.55*np.nanmax(mat*100.0) else "black")
        return im
    im = heat(fig.add_subplot(gs[0, 0]), m11, "K11-A Dev-300 Node Selection Share (%)")
    fig.colorbar(im, ax=fig.axes[-1], fraction=0.046, pad=0.04)
    im = heat(fig.add_subplot(gs[0, 1]), m12, "K12-A Dev-300 Node Selection Share (%)")
    fig.colorbar(im, ax=fig.axes[-1], fraction=0.046, pad=0.04)
    im = heat(fig.add_subplot(gs[0, 2]), m12_all10, "K12-A Dev-300 All-10-Feasible Selection Share (%)")
    fig.colorbar(im, ax=fig.axes[-1], fraction=0.046, pad=0.04)
    for ai, a in enumerate(ALGOS):
        for ni in range(10):
            src.append({"panel": "heatmap_k11a_dev300", "algorithm": a, "node": f"G{ni+1}", "share": m11[ai, ni]})
            src.append({"panel": "heatmap_k12a_dev300", "algorithm": a, "node": f"G{ni+1}", "share": m12[ai, ni]})
            src.append({"panel": "heatmap_k12a_dev300_all10", "algorithm": a, "node": f"G{ni+1}", "share": m12_all10[ai, ni]})
    ax = fig.add_subplot(gs[1, 0])
    vals11 = [floatv(ac_row("k12a_dev300_c1", a).get("k11a_ref_top4_share")) or 0 for a in ALGOS]
    vals12 = [floatv(ac_row("k12a_dev300_c1", a).get("top4_share")) or 0 for a in ALGOS]
    vals12v = [floatv(ac_row("k12a_val_seen", a).get("top4_share")) or 0 for a in ALGOS]
    ax.bar(np.arange(5) - 0.26, [v * 100 for v in vals11], width=0.25, color=GREY_OLD, label="K11-A Dev300")
    ax.bar(np.arange(5), [v * 100 for v in vals12], width=0.25, color=[COLORS[a] for a in ALGOS], label="K12-A Dev300")
    ax.bar(np.arange(5) + 0.26, [v * 100 for v in vals12v], width=0.25, color=[COLORS[a] for a in ALGOS], alpha=0.5, hatch="//", label="K12-A Val-Seen")
    ax.set_xticks(range(5)); ax.set_xticklabels([DISPLAY[a] for a in ALGOS]); ax.set_ylim(0, 115)
    ax.set_ylabel("Top-4 Cumulative Share (%)"); ax.set_title("Top-4 Node Share"); ax.legend(frameon=False, fontsize=6)
    for i, a in enumerate(ALGOS):
        src += [{"panel": "top4_share", "algorithm": a, "series": "K11-A_D1600", "value": vals11[i]},
                {"panel": "top4_share", "algorithm": a, "series": "K12-A_Dev300", "value": vals12[i]},
                {"panel": "top4_share", "algorithm": a, "series": "K12-A_ValSeen", "value": vals12v[i]}]
    ax = fig.add_subplot(gs[1, 1])
    ne11 = [floatv(ac_row("k12a_dev300_c1", a).get("k11a_ref_effective_actions")) or 0 for a in ALGOS]
    ne12 = [floatv(ac_row("k12a_dev300_c1", a).get("effective_actions")) or 0 for a in ALGOS]
    ne12v = [floatv(ac_row("k12a_val_seen", a).get("effective_actions")) or 0 for a in ALGOS]
    ax.bar(np.arange(5) - 0.26, ne11, width=0.25, color=GREY_OLD, label="K11-A Dev300")
    ax.bar(np.arange(5), ne12, width=0.25, color=[COLORS[a] for a in ALGOS], label="K12-A Dev300")
    ax.bar(np.arange(5) + 0.26, ne12v, width=0.25, color=[COLORS[a] for a in ALGOS], alpha=0.5, hatch="//", label="K12-A Val-Seen")
    ax.set_xticks(range(5)); ax.set_xticklabels([DISPLAY[a] for a in ALGOS]); ax.set_ylim(0, 10.5)
    ax.set_ylabel("Effective Actions exp(H)"); ax.set_title("Effective Action Count"); ax.legend(frameon=False, fontsize=6)
    for i, a in enumerate(ALGOS):
        src += [{"panel": "effective_actions", "algorithm": a, "series": "K11-A_Dev300", "value": ne11[i]},
                {"panel": "effective_actions", "algorithm": a, "series": "K12-A_Dev300", "value": ne12[i]},
                {"panel": "effective_actions", "algorithm": a, "series": "K12-A_ValSeen", "value": ne12v[i]}]
    im = heat(fig.add_subplot(gs[1, 2]), m12_val, "K12-A Val-Seen Node Selection Share (%)")
    fig.colorbar(im, ax=fig.axes[-1], fraction=0.046, pad=0.04)
    for ai, a in enumerate(ALGOS):
        for ni in range(10):
            src.append({"panel": "heatmap_k12a_val_seen", "algorithm": a, "node": f"G{ni+1}", "share": m12_val[ai, ni]})
    fig.suptitle("Action Concentration and MEC Node Selection Heatmaps", y=1.00)
    fig.tight_layout(); save(fig, "fig9_action_concentration_mec_heatmaps", src)


def fig10(evalj):
    pts = evalj["pareto_points"]; front_labels = set(evalj["pareto_front_labels"])
    fig, ax = plt.subplots(figsize=(9.5, 6.5)); src = []
    # plot by category
    for p in pts:
        src.append({"label": p["label"], "source": p["source"], "strategy": p["strategy"], "algorithm": p["algorithm"],
                    "alpha": p["alpha"], "latency_ms": p["success_avg_single_step_latency_ms"], "sr": p["sr"],
                    "avg_reward": p["avg_reward"], "pareto_nondominated": p["pareto_nondominated"]})
    for p in pts:
        if p["source"] == "K12-A":
            ax.scatter(p["success_avg_single_step_latency_ms"], p["sr"] * 100, marker="s", s=60, color=COLORS.get(p["algorithm"], "k"),
                       edgecolor="black", linewidth=0.6, zorder=4)
        elif p["source"] == "K11-A":
            ax.scatter(p["success_avg_single_step_latency_ms"], p["sr"] * 100, marker="o", s=42, facecolor="none",
                       edgecolor=COLORS.get(p["algorithm"], "k"), linewidth=1.3, zorder=3)
        elif p["source"] == "K11-D":
            ax.scatter(p["success_avg_single_step_latency_ms"], p["sr"] * 100, marker="D", s=22, color="#9e9e9e", zorder=2)
        else:
            ax.scatter(p["success_avg_single_step_latency_ms"], p["sr"] * 100, marker="^", s=55,
                       color=HEUR_COLORS.get(p["strategy"], "#444444"), edgecolor="black", linewidth=0.4, zorder=3)
    # arrows K11->K12 per algo
    for a in ALGOS:
        p11 = next((p for p in pts if p["source"] == "K11-A" and p["algorithm"] == a), None)
        p12 = next((p for p in pts if p["source"] == "K12-A" and p["algorithm"] == a), None)
        if p11 and p12:
            ax.annotate("", xy=(p12["success_avg_single_step_latency_ms"], p12["sr"] * 100),
                        xytext=(p11["success_avg_single_step_latency_ms"], p11["sr"] * 100),
                        arrowprops=dict(arrowstyle="->", color=COLORS[a], lw=1.0, alpha=0.8))
            ax.annotate(DISPLAY[a], (p12["success_avg_single_step_latency_ms"], p12["sr"] * 100), xytext=(3, 3),
                        textcoords="offset points", fontsize=6.5, color=COLORS[a])
    # true non-dominated frontier step line (sorted x)
    fr = sorted([p for p in pts if p["label"] in front_labels], key=lambda p: p["success_avg_single_step_latency_ms"])
    if fr:
        xs = [p["success_avg_single_step_latency_ms"] for p in fr]; ys = [p["sr"] * 100 for p in fr]
        ax.plot(xs, ys, linestyle="--", color="black", linewidth=0.9, zorder=1, label="Non-dominated frontier (computed)")
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor="#444444", label="K11-A"),
               Line2D([0], [0], marker="s", color="none", markerfacecolor="#444444", markeredgecolor="black", label="K12-A"),
               Line2D([0], [0], marker="D", color="none", markerfacecolor="#9e9e9e", label="K11-D Weighted (11 alpha)"),
               Line2D([0], [0], marker="^", color="none", markerfacecolor="#636363", markeredgecolor="black", label="Heuristics (MinLat/MaxQ/RAGA)"),
               Line2D([0], [0], linestyle="--", color="black", label="Computed non-dominated frontier")]
    ax.legend(handles=handles, loc="best", frameon=False)
    ax.set_xlabel("Successful-task Average Single-step Latency (ms)")
    ax.set_ylabel("Navigation Success Rate (%)")
    ax.set_title("Val-Seen SR–Latency Pareto Analysis (K11-A, K12-A, K11-D 11 weights, RAGA, Max-Quality-SR)")
    fig.tight_layout(); save(fig, "fig10_sr_latency_pareto_front", src)


def fig11():
    rows = read_csv(ROOT / "K12A_LCSR_CURVES.csv")
    fig, ax = plt.subplots(figsize=(9.5, 6))
    src = []
    heur_map = {"min_latency": "Min-Latency", "weighted01_sr": "Weighted01", "weighted03_sr": "Weighted03",
                "weighted05_sr": "Weighted05", "raga": "RAGA", "max_quality_sr": "Max-Quality-SR"}
    by = {}
    for r in rows:
        if r["dataset"] == "k12a_val_seen": by.setdefault(("K12-A", r["strategy"]), []).append((int(r["tau_ms"]), float(r["lcsr"])))
        elif r["dataset"] == "heuristic_val_seen" and r["strategy"] in heur_map: by.setdefault(("Heuristic", r["strategy"]), []).append((int(r["tau_ms"]), float(r["lcsr"])))
    for a in ALGOS:
        arr = sorted(by.get(("K12-A", a), []))
        if arr:
            ax.plot([x[0] for x in arr], [x[1] * 100 for x in arr], color=COLORS[a], lw=1.6, label=f"K12-A {DISPLAY[a]}")
            for x, y in arr: src.append({"curve": f"K12-A {DISPLAY[a]}", "algorithm": a, "strategy": "", "tau_ms": x, "lcsr": y})
    for strat, disp in heur_map.items():
        arr = sorted(by.get(("Heuristic", strat), []))
        if arr:
            ax.plot([x[0] for x in arr], [x[1] * 100 for x in arr], color=HEUR_COLORS.get(strat, "#555555"),
                    linestyle="--" if strat != "raga" else "-.", lw=1.2, label=disp)
            for x, y in arr: src.append({"curve": disp, "algorithm": "", "strategy": strat, "tau_ms": x, "lcsr": y})
    for t in [100, 120, 150, 200]:
        ax.axvline(t, color="#888888", linestyle=":", linewidth=0.8)
        ax.text(t, ax.get_ylim()[1] * 0.98 if ax.get_ylim()[1] > 0 else 1, str(t), fontsize=6, ha="center", va="top", color="#555555")
    ax.set_xlim(0, 400); ax.set_xlabel("Average Single-step Latency Budget τ (ms)")
    ax.set_ylabel("Latency-Constrained Success Rate LCSR(τ) (%)")
    ax.set_title("Val-Seen LCSR Curves: K12-A Five DRL vs Heuristics")
    ax.legend(ncol=3, frameon=False, loc="lower right")
    fig.tight_layout(); save(fig, "fig11_lcsr_comparison", src)


def fig12():
    rows = read_csv(DATA / "k12a_latency_scatter_source.csv")
    meta = json.loads((DATA / "k12a_latency_scatter_meta.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True, sharey=True); src = []
    # subsample for clarity but keep source full? source CSV already complete; write plotted subsample to fig12_source
    for ax, eng, color, title in [(axes[0], "K11-A_historical", "#9467bd", "K11-A Historical State Latency"),
                                   (axes[1], "K12-A_unified", "#2ca02c", "K12-A Unified State Latency")]:
        rr = [r for r in rows if r["engine"] == eng]
        rr = rr[::4]  # ~4860 points
        x = np.asarray([float(r["actual_coll_ms"]) for r in rr]); y = np.asarray([float(r["feature_latency_ms"]) for r in rr])
        ax.scatter(x, y, s=4, alpha=0.25, color=color, edgecolors="none")
        lim = [min(x.min(), y.min()) - 10, max(x.max(), y.max()) + 10]
        ax.plot(lim, lim, color="black", linestyle="--", linewidth=1.0, label="y = x")
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("Actual Stage17 Candidate Service Latency d_coll (ms)")
        ax.set_ylabel("State Latency Feature (ms)"); ax.set_title(title)
        mae = meta["k11a_sample_mae_ms"] if eng == "K11-A_historical" else meta["k12a_sample_mae_ms"]
        agr = meta["k11a_full_min_node_agreement"] if eng == "K11-A_historical" else meta["k12a_full_min_node_agreement"]
        ax.text(0.04, 0.94, f"MAE = {mae:.2f} ms\nMin-node agreement = {agr*100:.2f}%", transform=ax.transAxes,
                va="top", fontsize=8, bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="none"))
        ax.legend(loc="lower right", frameon=False)
        for r in rr: src.append({"engine": eng, "feature_latency_ms": r["feature_latency_ms"], "actual_coll_ms": r["actual_coll_ms"],
                                 "mae_ms": mae, "min_node_agreement": agr})
    fig.suptitle("Latency State Consistency Before vs After K12-A Correction (candidate-level scatter, y=x reference)", y=1.02)
    fig.tight_layout(); save(fig, "fig12_latency_state_consistency_before_after", src)


def main():
    curves = load_curves()
    metrics = load_all_metrics()
    evalj = json.loads((DATA / "k12a_eval_analysis.json").read_text())
    fig1(curves); fig2(curves); fig3(curves); fig4(curves)
    fig5(metrics); fig6(metrics); fig7(metrics); fig8(); fig9(metrics); fig10(evalj); fig11(); fig12()
    names = sorted([p.name for p in PLOTS.glob("*.png")])
    print(json.dumps({"figures_png": names, "n_png": len(names), "n_pdf": len(list(PLOTS.glob("*.pdf"))),
                      "n_source_csv": len(list(PDATA.glob("*.csv")))}))


if __name__ == "__main__":
    main()
