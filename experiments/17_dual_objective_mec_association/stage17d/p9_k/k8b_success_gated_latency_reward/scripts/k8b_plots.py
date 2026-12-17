#!/usr/bin/env python3
"""K8-B figures 1-4 (300dpi PNG + PDF), consistent colors per algorithm and
line styles per reward configuration; saves source data CSVs."""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
K8B = HERE.parent
REP = K8B / "reports"; DATA = K8B / "data"; FIG = K8B / "figures"
for d in (REP, DATA, FIG): d.mkdir(parents=True, exist_ok=True)
ALGOS = ["DQN", "SAC", "TD3"]
EXPS = ["K6-B", "K7-D", "K8-A", "K8-B"]
COL = {"DQN": "#2a78d6", "SAC": "#eb6834", "TD3": "#8e44ad"}
LS = {"K6-B": ":", "K7-D": "--", "K8-A": "-.", "K8-B": "-"}
LW = {"K6-B": 1.3, "K7-D": 1.5, "K8-A": 1.6, "K8-B": 2.0}

plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 120, "savefig.dpi": 300,
    "savefig.bbox": "tight", "lines.linewidth": 1.8,
})

def load_csv(p):
    with open(p, newline="") as f: return list(csv.DictReader(f))
def num(v):
    if v is None or v == "": return np.nan
    try: return float(v)
    except Exception: return np.nan
def save(fig, stem):
    fig.savefig(FIG / f"{stem}.png", dpi=300); fig.savefig(FIG / f"{stem}.pdf"); plt.close(fig)
def series(rows, exp, algo, xkey="window_end"):
    sub = [r for r in rows if r["experiment"] == exp and r["algo"] == algo]
    sub.sort(key=lambda r: num(r[xkey]))
    return np.asarray([num(r[xkey]) for r in sub], float), sub

def plot_metric(ax, rows, exp, algo, key, scale=1.0, lbl=None):
    x, sub = series(rows, exp, algo)
    if not len(x): return
    y = np.asarray([num(r.get(key)) * scale for r in sub], float)
    ax.plot(x, y, color=COL[algo], ls=LS[exp], lw=LW[exp], label=lbl or f"{exp} {algo}")

def fig1(rows):
    panels = [
        ("K8-B average reward (M100)", "reward_k8b_mean", 1.0, "Reward"),
        ("Success rate SR (M100, %)", "sr", 100.0, "SR (%)"),
        ("Success avg cumulative E2E (M100, ms)", "d_success_avg_ms", 1.0, "ms"),
        ("Success avg single-step latency (M100, ms)", "success_single_step_ratio_ms", 1.0, "ms"),
        ("SR-weighted success avg cumulative E2E (M100, ms)", "sr_weighted_success_D_ms", 1.0, "ms"),
        ("All-task avg cumulative E2E (M100, ms)", "d_all_avg_ms", 1.0, "ms"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2))
    for ax, (title, key, sc, yl) in zip(axes.ravel(), panels):
        for a in ALGOS:
            plot_metric(ax, rows, "K8-B", a, key, sc, a)
        ax.set_title(title); ax.set_ylabel(yl); ax.set_xlabel("Episode (end of trailing 100-episode window)")
        ax.set_xlim(100, 5000)
        if key == "sr": ax.axhline(50.0, color="#555555", ls=":", lw=1.0, label="50% SR"); ax.set_ylim(bottom=0)
        elif key != "reward_k8b_mean": ax.set_ylim(bottom=0)
        ax.legend(loc="best", frameon=False, ncol=2)
    fig.suptitle("K8-B core training results (M100 trailing 100 episodes, DQN/SAC/TD3)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); save(fig, "K8B_FIG1_CORE_TRAINING_RESULTS")
    fields = ["experiment","algo","window_start","window_end","n_episodes","n_success","n_failure","reward_k8b_mean","ref_k7d_mean","ref_k8a_mean","sr","d_success_avg_ms","success_single_step_ratio_ms","sr_weighted_success_D_ms","joint_utility","d_all_avg_ms","d_failure_avg_ms","failure_single_step_ratio_ms","success_steps_mean","failure_steps_mean"]
    k8 = [r for r in rows if r["experiment"] == "K8-B"]
    with open(DATA / "K8B_FIG1_SOURCE_DATA.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(k8)

def fig2(rows):
    cols = [("Unified K8-B reference reward (M100)", "reward_k8b_mean", 1.0, "Reward"),
            ("Success rate SR (M100, %)", "sr", 100.0, "SR (%)"),
            ("Success avg cumulative E2E (M100, ms)", "d_success_avg_ms", 1.0, "ms")]
    fig, axes = plt.subplots(3, 3, figsize=(14.5, 10.2), sharex=True)
    for i, a in enumerate(ALGOS):
        for j, (title, key, sc, yl) in enumerate(cols):
            ax = axes[i, j]
            for exp in EXPS:
                plot_metric(ax, rows, exp, a, key, sc, exp)
            if i == 0: ax.set_title(title)
            if j == 0: ax.set_ylabel(f"{a}\n{yl}")
            if i == 2: ax.set_xlabel("Episode (end of trailing 100-episode window)")
            ax.set_xlim(100, 5000)
            if key == "sr": ax.axhline(50.0, color="#555555", ls=":", lw=0.9); ax.set_ylim(bottom=0)
            elif key == "d_success_avg_ms": ax.set_ylim(bottom=0)
            ax.legend(loc="best", frameon=False, fontsize=7.5)
    fig.suptitle("Four-stage reward design comparison: K6-B vs K7-D vs K8-A vs K8-B (unified M100 metrics)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); save(fig, "K8B_FIG2_FOUR_STAGE_REWARD_COMPARISON")
    fields = ["experiment","algo","window_start","window_end","reward_k8b_mean","sr","d_success_avg_ms","success_single_step_ratio_ms","sr_weighted_success_D_ms","d_all_avg_ms"]
    with open(DATA / "K8B_FIG2_SOURCE_DATA.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

def fig3(rows):
    panels = [
        ("Success avg cumulative E2E (M100, ms)", "d_success_avg_ms"),
        ("Failure avg cumulative E2E (M100, ms)", "d_failure_avg_ms"),
        ("Success avg navigation steps (M100)", "success_steps_mean"),
        ("Failure avg navigation steps (M100)", "failure_steps_mean"),
        ("Success avg single-step latency (M100, ms)", "success_single_step_ratio_ms"),
        ("Failure avg single-step latency (M100, ms)", "failure_single_step_ratio_ms"),
    ]
    # main Fig3: K8-B only (3 algos)
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 11.0), sharex=True)
    for ax, (title, key) in zip(axes.ravel(), panels):
        for a in ALGOS:
            plot_metric(ax, rows, "K8-B", a, key, 1.0, a)
        ax.set_title(title); ax.set_ylabel("Steps" if "steps" in key else "ms"); ax.set_ylim(bottom=0); ax.set_xlim(100, 5000)
        ax.legend(loc="best", frameon=False, ncol=3)
    for ax in axes[-1]: ax.set_xlabel("Episode (end of trailing 100-episode window)")
    fig.suptitle("K8-B fast-failure diagnostics (M100, DQN/SAC/TD3)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); save(fig, "K8B_FIG3_FAST_FAILURE_DIAGNOSTICS")
    # companion comparison Fig3B: rows algos x cols key metrics, styles exps K7-D/K8-A/K8-B
    comp_cols = [("Success avg cumulative E2E (M100, ms)", "d_success_avg_ms", "ms"),
                 ("Failure avg cumulative E2E (M100, ms)", "d_failure_avg_ms", "ms"),
                 ("Failure avg navigation steps (M100)", "failure_steps_mean", "Steps")]
    fig, axes = plt.subplots(3, 3, figsize=(15.0, 10.2), sharex=True)
    for i, a in enumerate(ALGOS):
        for j, (title, key, yl) in enumerate(comp_cols):
            ax = axes[i, j]
            for exp in ("K7-D", "K8-A", "K8-B"):
                plot_metric(ax, rows, exp, a, key, 1.0, exp)
            if i == 0: ax.set_title(title)
            if j == 0: ax.set_ylabel(f"{a}\n{yl}")
            if i == 2: ax.set_xlabel("Episode (end of trailing 100-episode window)")
            ax.set_xlim(100, 5000); ax.set_ylim(bottom=0)
            ax.legend(loc="best", frameon=False, fontsize=8)
    fig.suptitle("K8-B vs K7-D / K8-A fast-failure comparison (M100, same algorithm per row)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); save(fig, "K8B_FIG3B_FAST_FAILURE_CONTROLS_K7D_K8A")
    fields = ["experiment","algo","window_start","window_end","d_success_avg_ms","d_failure_avg_ms","d_all_avg_ms","success_steps_mean","failure_steps_mean","success_single_step_ratio_ms","failure_single_step_ratio_ms"]
    sel = [r for r in rows if r["experiment"] in ("K7-D", "K8-A", "K8-B")]
    with open(DATA / "K8B_FIG3_SOURCE_DATA.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(sel)

def grouped_bars(ax, labels, data_by_exp, colors_exp):
    n = len(labels); m = len(data_by_exp); w = 0.8 / max(m, 1); x = np.arange(n)
    for k, (exp, vals) in enumerate(data_by_exp.items()):
        ax.bar(x + (k - (m - 1) / 2) * w, vals, width=w, label=exp, color=colors_exp[exp], edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.axhline(0.0, color="#333333", lw=0.8)

def fig4(dec, ft_rows):
    ECOL = {"K7-D": "#7f7f7f", "K8-A": "#c9a7dd", "K8-B": "#2a78d6"}
    dec_idx = {(r["experiment"], r["algo"]): r for r in dec}
    fig, axes = plt.subplots(3, 4, figsize=(19.0, 12.0))
    for i, a in enumerate(ALGOS):
        # col0 outer 3-factor
        ax = axes[i, 0]
        keys = [("SR", "contrib_3f_SR_ms"), ("Success latency", "contrib_3f_success_latency_ms"), ("Failure latency", "contrib_3f_failure_latency_ms")]
        data = {}
        for exp in ("K7-D", "K8-A", "K8-B"):
            r = dec_idx.get((exp, a))
            if r: data[exp] = [num(r[k]) for _, k in keys]
        grouped_bars(ax, [x[0] for x in keys], data, ECOL)
        ax.set_title(f"{a}: 3-factor Shapley contribution to ΔD_all")
        ax.set_ylabel("Contribution (ms; negative = reduction)"); ax.legend(frameon=False, fontsize=8)
        # col1 within success/failure N/L
        ax = axes[i, 1]
        keys2 = [("Succ N", "contrib_within_success_N_ms"), ("Succ L", "contrib_within_success_L_ms"),
                 ("Fail N", "contrib_within_failure_N_ms"), ("Fail L", "contrib_within_failure_L_ms")]
        data = {}
        for exp in ("K7-D", "K8-A", "K8-B"):
            r = dec_idx.get((exp, a))
            if r: data[exp] = [num(r[k]) for _, k in keys2]
        grouped_bars(ax, [x[0] for x in keys2], data, ECOL)
        ax.set_title(f"{a}: within-category exact decomposition (N × L)")
        ax.set_ylabel("Contribution (ms)"); ax.legend(frameon=False, fontsize=8)
        # col2 ΔD success/failure + ΔSR text
        ax = axes[i, 2]
        keys3 = [("ΔSuccess D", "delta_D_success_ms"), ("ΔFailure D", "delta_D_failure_ms"), ("ΔD_all", "delta_D_all_ms")]
        data = {}
        for exp in ("K7-D", "K8-A", "K8-B"):
            r = dec_idx.get((exp, a))
            if r: data[exp] = [num(r[k]) for _, k in keys3]
        grouped_bars(ax, [x[0] for x in keys3], data, ECOL)
        ax.set_title(f"{a}: delay changes (ms) and SR change")
        bars = []
        for exp in ("K7-D", "K8-A", "K8-B"):
            r = dec_idx.get((exp, a))
            if r: bars.append(f"{exp}: ΔSR={num(r['delta_SR'])*100:+.1f}pp, ΔD_all={num(r['delta_D_all_ms']):+.0f}ms")
        ax.text(0.02, 0.02, "\n".join(bars), transform=ax.transAxes, fontsize=7.2, va="bottom")
        ax.set_ylabel("ms")
        # col3 failure steps first vs last500 per exp; annotate OOB share last500
        ax = axes[i, 3]
        labels = ["first500", "last500"]
        data = {}
        for exp in ("K7-D", "K8-A", "K8-B"):
            vals = []
            for per in ("first_500", "last_500"):
                r = next((x for x in ft_rows if x["experiment"] == exp and x["algo"] == a and x["period"] == per and x["failure_type"] == "ALL_FAILURES"), None)
                vals.append(num(r["mean_steps"]) if r else np.nan)
            data[exp] = vals
        grouped_bars(ax, labels, data, ECOL)
        ax.set_title(f"{a}: failure mean steps first500 vs last500")
        ax.set_ylabel("Steps")
        notes = []
        for exp in ("K7-D", "K8-A", "K8-B"):
            r = next((x for x in ft_rows if x["experiment"] == exp and x["algo"] == a and x["period"] == "last_500" and x["failure_type"] == "out_of_bounds"), None)
            if r: notes.append(f"{exp} last OOB share={num(r['share_of_failures'])*100:.0f}%")
        ax.text(0.02, 0.95, "\n".join(notes), transform=ax.transAxes, fontsize=7.2, va="top")
        ax.legend(frameon=False, fontsize=8)
    for j in range(4): axes[-1, j].set_xlabel("")
    fig.suptitle("Fast-failure contribution analysis (first 500 -> last 500): K7-D vs K8-A vs K8-B", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); save(fig, "K8B_FIG4_FAST_FAILURE_CONTRIBUTION_ANALYSIS")
    fields = ["experiment", "algo", "delta_D_all_ms", "delta_SR", "delta_D_success_ms", "delta_D_failure_ms",
              "delta_success_N", "delta_failure_N", "contrib_3f_SR_ms", "contrib_3f_success_latency_ms",
              "contrib_3f_failure_latency_ms", "contrib_within_success_N_ms", "contrib_within_success_L_ms",
              "contrib_within_failure_N_ms", "contrib_within_failure_L_ms", "contrib5_failure_service_count_ms",
              "identity_diff_3f_ms", "identity_diff_5f_ms"]
    with open(DATA / "K8B_FIG4_SOURCE_DATA.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(dec)

def main():
    rows = load_csv(DATA / "K8B_M100_SOURCE_DATA.csv")
    dec = load_csv(REP / "K8B_LATENCY_DECOMPOSITION.csv") if (REP / "K8B_LATENCY_DECOMPOSITION.csv").exists() else []
    ft = load_csv(REP / "K8B_FAILURE_TYPE_ANALYSIS.csv") if (REP / "K8B_FAILURE_TYPE_ANALYSIS.csv").exists() else []
    fig1(rows); fig2(rows); fig3(rows); fig4(dec, ft)
    print("K8B_PLOTS_DONE")

if __name__ == "__main__":
    main()
