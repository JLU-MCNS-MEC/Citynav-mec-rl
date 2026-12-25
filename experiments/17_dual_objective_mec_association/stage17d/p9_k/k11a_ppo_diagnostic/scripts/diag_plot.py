#!/usr/bin/env python3
"""Reproducible scientific figures (7 figures; 320 dpi PNG + PDF + source CSV).
Reads only diagnostic result files; no model/environment changes."""
from __future__ import annotations

import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_common as dc

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

OUT = dc.PLOTS; SRC = OUT / "source"; SRC.mkdir(parents=True, exist_ok=True)
C = {
    "success": "#1f77b4", "latency": "#ff7f0e", "ppo": "#1f4e79", "seml": "#2ca02c",
    "conflict": "#d62728", "neutral": "#9e9e9e", "light": "#c7c7c7", "dark": "#263238",
    "blue2": "#6baed6", "orange2": "#f2a65a", "gray2": "#7f8c8d", "purple": "#7b5aa6",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.8,
    "axes.labelsize": 9.8, "xtick.labelsize": 8.6, "ytick.labelsize": 8.6,
    "legend.fontsize": 8.2, "axes.spines.top": False, "axes.spines.right": False,
    "grid.linestyle": ":", "grid.linewidth": 0.5, "grid.alpha": 0.55,
})


def read_csv_rows(p):
    import csv
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x, default=None):
    if x is None or x == "" or x == "None": return default
    try:
        v = float(x); return v if math.isfinite(v) else default
    except Exception:
        return default


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_source(name, rows, fieldnames=None):
    dc.write_csv(SRC / name, rows, fieldnames=fieldnames)


def annot(v, fmt="{:.4f}"):
    return fmt.format(v) if v is not None and math.isfinite(float(v)) else "N/A"


def fig1():
    statsd = dc.load_json(dc.DATA / "dual_objective_statistics.json")
    returns = read_csv_rows(dc.DATA / "dual_objective_returns.csv")
    fig, axes = plt.subplots(2, 3, figsize=(19.0, 10.8))
    fig.suptitle("Figure 1. Dual-objective reward and return characteristics (K11-A PPO Episode 6000, Dev-300)", fontsize=14.5, y=0.99)
    # (a) success subobjective single-step reward distribution
    ax = axes[0, 0]
    rs = np.asarray([fnum(r["r_S_unweighted"], 0.0) for r in returns], float)
    vals = [0.0, 1.0]
    counts = [int(np.sum(np.isclose(rs, 0.0, atol=1e-12))), int(np.sum(np.isclose(rs, 1.0, atol=1e-12)))]
    bars = ax.bar(["0", "1"], counts, color=[C["light"], C["success"]], edgecolor=C["dark"], linewidth=0.7, width=0.55)
    ax.set_yscale("log"); ax.set_xlabel("Single-step success reward r_S"); ax.set_ylabel("Step count (log scale)")
    ax.set_title("(a) Success-subobjective single-step reward")
    for b, v in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v} ({100*v/len(rs):.4f}%)", ha="center", va="bottom", fontsize=8.2)
    ax.grid(axis="y")
    write_source("fig1a_success_reward_distribution.csv", [{"r_S": v, "count": c, "share": c / len(rs)} for v, c in zip(vals, counts)])
    # (b) latency subobjective single-step reward distribution
    ax = axes[0, 1]
    rl = np.asarray([fnum(r["r_L_unweighted"], 0.0) for r in returns], float)
    bins = np.linspace(float(np.percentile(rl, 0.5)), float(np.percentile(rl, 99.5)), 45)
    cnt, edges, _ = ax.hist(rl, bins=bins, color=C["latency"], edgecolor="white", linewidth=0.4, alpha=0.9)
    ax.axvline(0, color=C["dark"], lw=0.8, ls="--")
    ax.set_xlabel("Single-step latency reward r_L"); ax.set_ylabel("Step count")
    ax.set_title("(b) Latency-subobjective single-step reward")
    ax.text(0.02, 0.97, f"mean={rl.mean():.4f}\nstd={rl.std():.4f}\nP5={np.percentile(rl,5):.4f}, P95={np.percentile(rl,95):.4f}\nzero={100*np.mean(np.abs(rl)<1e-12):.2f}%",
            transform=ax.transAxes, va="top", fontsize=8.0, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))
    ax.grid(axis="y")
    write_source("fig1b_latency_reward_hist.csv", [{"bin_low": float(edges[i]), "bin_high": float(edges[i + 1]), "count": int(cnt[i])} for i in range(len(cnt))])
    # (c) weighted return contributions
    ax = axes[0, 2]
    det = statsd["ep6000_deterministic"]
    mgs = det["remaining_return_G_S_unweighted"]["mean"]; mgl = det["remaining_return_G_L_unweighted"]["mean"]
    labels = ["mean G_S\n(unweighted)", "mean G_L\n(unweighted)", "0.1*mean G_S\n(weighted contrib.)", "0.9*mean G_L\n(weighted contrib.)"]
    vals_c = [mgs, mgl, 0.1 * mgs, 0.9 * mgl]
    cols = [C["blue2"], C["orange2"], C["success"], C["latency"]]
    bars = ax.bar(labels, vals_c, color=cols, edgecolor=C["dark"], linewidth=0.6, width=0.62)
    for b, v in zip(bars, vals_c):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_ylabel("Return / contribution"); ax.set_title("(c) Weighted contributions of two objectives")
    ax.tick_params(axis="x", labelsize=7.4); ax.grid(axis="y"); ax.set_ylim(0, max(vals_c) * 1.22)
    write_source("fig1c_weighted_contributions.csv", [{"series": l.replace("\n", " "), "value": v} for l, v in zip(labels, vals_c)])
    # (d) reward magnitude by progress
    ax = axes[1, 0]
    pb = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]
    bst = statsd["by_progress_bin"]["ep6000_det"]
    mean_rl = [bst[b]["latency_reward_mean"] for b in pb]
    abs_rl = [bst[b]["latency_reward_abs_mean"] for b in pb]
    x = np.arange(len(pb)); w = 0.36
    b1 = ax.bar(x - w / 2, mean_rl, w, label="mean r_L (signed)", color=C["latency"], edgecolor=C["dark"], lw=0.6)
    b2 = ax.bar(x + w / 2, abs_rl, w, label="mean |r_L|", color=C["orange2"], edgecolor=C["dark"], lw=0.6)
    spanD = max(max(abs_rl), abs(min(mean_rl)), 1e-6)
    for bi, bars in enumerate((b1, b2)):
        for b in bars:
            v = b.get_height()
            if v >= 0:
                ha = "right" if bi == 0 else "left"
                dx = -0.015 if bi == 0 else 0.015
                ax.text(b.get_x() + b.get_width() / 2 + dx, v + 0.025 * spanD, f"{v:.4f}", ha=ha, va="bottom", fontsize=6.4)
            else:
                ax.text(b.get_x() + b.get_width() / 2, v - 0.02 * spanD, f"{v:.4f}", ha="center", va="top", fontsize=6.4)
    ax.axhline(0, color=C["dark"], lw=0.6)
    ax.set_ylim(min(min(mean_rl), 0.0) - 0.16 * spanD, max(max(abs_rl), max(mean_rl)) + 0.16 * spanD)
    ax.set_xticks(x); ax.set_xticklabels(pb); ax.set_xlabel("Navigation progress t/T_i"); ax.set_ylabel("Reward magnitude")
    ax.set_title("(d) Reward magnitude across navigation progress"); ax.legend(frameon=False, loc="upper left", fontsize=7.2); ax.grid(axis="y")
    write_source("fig1d_progress_reward_magnitude.csv", [{"progress_bin": b, "mean_r_L": m, "mean_abs_r_L": a, "success_reward_nonzero_ratio": bst[b]["success_reward_nonzero_ratio"]} for b, m, a in zip(pb, mean_rl, abs_rl)])
    # (e) remaining return variance by progress
    ax = axes[1, 1]
    vS = [bst[b]["G_S_remaining_var"] for b in pb]; vL = [bst[b]["G_L_remaining_var"] for b in pb]; vT = [bst[b]["G_total_remaining_var"] for b in pb]
    w3 = 0.25
    bS = ax.bar(x - w3, vS, w3, label="Var(G_S)", color=C["success"], edgecolor=C["dark"], lw=0.5)
    bL = ax.bar(x, vL, w3, label="Var(G_L)", color=C["latency"], edgecolor=C["dark"], lw=0.5)
    bT = ax.bar(x + w3, vT, w3, label="Var(G_total)", color=C["neutral"], edgecolor=C["dark"], lw=0.5)
    for bars in (bS, bL, bT):
        for b in bars:
            v = b.get_height(); ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.4f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(pb); ax.set_xlabel("Navigation progress t/T_i"); ax.set_ylabel("Return variance")
    ax.set_title("(e) Remaining-return variance by progress"); ax.legend(frameon=False, ncol=3, fontsize=7.4); ax.grid(axis="y")
    ax.set_ylim(0, max(vT + vL + vS) * 1.25)
    write_source("fig1e_progress_return_variance.csv", [{"progress_bin": b, "var_G_S": vs, "var_G_L": vl, "var_G_total": vt} for b, vs, vl, vt in zip(pb, vS, vL, vT)])
    # (f) relationship G_S vs G_L remaining returns
    ax = axes[1, 2]
    GS = np.asarray([fnum(r["G_S_remaining"], 0.0) for r in returns], float)
    GL = np.asarray([fnum(r["G_L_remaining"], 0.0) for r in returns], float)
    # deterministic jitter on binary G_S for visibility
    rng = np.random.default_rng(42)
    jitter = (rng.random(len(GS)) - 0.5) * 0.12
    sc = ax.scatter(GS + jitter, GL, s=5, alpha=0.25, color=C["success"], edgecolors="none")
    ax.set_xlabel("Remaining success return G_S (0/1, x jittered)"); ax.set_ylabel("Remaining latency return G_L")
    cp = float(np.corrcoef(GS, GL)[0, 1]) if np.std(GS) > 0 and np.std(GL) > 0 else None
    cs = float(stats.spearmanr(GS, GL).correlation) if np.std(GS) > 0 and np.std(GL) > 0 else None
    ax.set_title("(f) Relationship between remaining G_S and G_L")
    ax.text(0.02, 0.97, f"Pearson={annot(cp, '{:.4f}')}\nSpearman={annot(cs, '{:.4f}')}\nN={len(GS)}", transform=ax.transAxes, va="top", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))
    ax.grid(True)
    write_source("fig1f_scatter_source.csv", [{"task_id": r["task_id"], "step_id": r["step_id"], "G_S_remaining": gs, "G_L_remaining": gl} for r, gs, gl in zip(returns, GS, GL)])
    fig.subplots_adjust(left=0.055, right=0.985, top=0.91, bottom=0.075, hspace=0.36, wspace=0.24)
    save(fig, "fig1_dual_objective_reward_return")
    return {"figure": 1, "file_stem": "fig1_dual_objective_reward_return"}


def fig2():
    adv = read_csv_rows(dc.DATA / "dual_objective_advantage_estimates.csv")
    props = read_csv_rows(dc.DATA / "dual_objective_advantage_class_proportions.csv")
    grad = read_csv_rows(dc.DATA / "objective_gradient_conflict.csv")
    gprog = read_csv_rows(dc.DATA / "objective_gradient_conflict_by_progress.csv")
    bs = dc.load_json(dc.DATA / "branch_analysis_summary.json")
    fig, axes = plt.subplots(2, 3, figsize=(19.0, 10.8))
    fig.suptitle("Figure 2. Dual-objective Monte Carlo counterfactual advantages and policy-gradient conflict (100 common states, 3 repeats/action, CRN)", fontsize=14.0, y=0.99)
    # (a) scatter A_S vs A_L
    ax = axes[0, 0]
    AS = np.asarray([fnum(r["A_S_hat"], 0.0) for r in adv]); AL = np.asarray([fnum(r["A_L_hat"], 0.0) for r in adv])
    cls = [r["classification"] for r in adv]
    cmap = {"I_both_improve": C["success"], "II_success_gain_latency_cost": C["latency"],
            "III_latency_gain_success_loss": C["conflict"], "IV_both_worse": C["gray2"],
            "near_zero_or_uncertain": C["light"], "repeat_uncertain": "#b0a0c0"}
    for c, col in cmap.items():
        m = np.asarray([x == c for x in cls])
        if m.any(): ax.scatter(AS[m], AL[m], s=32, alpha=0.75, color=col, edgecolor="white", linewidth=0.3, label=f"{c} ({int(m.sum())})")
    ax.axhline(0, color=C["dark"], lw=0.7); ax.axvline(0, color=C["dark"], lw=0.7)
    ax.axhline(0.01, color=C["neutral"], lw=0.5, ls=":"); ax.axhline(-0.01, color=C["neutral"], lw=0.5, ls=":")
    ax.axvline(0.05, color=C["neutral"], lw=0.5, ls=":"); ax.axvline(-0.05, color=C["neutral"], lw=0.5, ls=":")
    ax.set_xlabel("Monte Carlo counterfactual A_S_hat"); ax.set_ylabel("Monte Carlo counterfactual A_L_hat")
    ax.set_title("(a) A_S vs A_L (four quadrants; MC estimate)")
    ax.legend(frameon=False, fontsize=6.4, loc="best"); ax.grid(True)
    write_source("fig2a_advantage_scatter_source.csv", [{"state_id": r["state_id"], "action": r["action"], "A_S_hat": a, "A_L_hat": b, "classification": c} for r, a, b, c in zip(adv, AS, AL, cls)])
    # (b) all feasible action shares
    ax = axes[0, 1]
    labels = [r["class"] for r in props]
    short = {"I_both_improve": "I\nboth improve", "II_success_gain_latency_cost": "II\nSR+ cost+",
             "III_latency_gain_success_loss": "III\ncost- SR-", "IV_both_worse": "IV\nboth worse",
             "near_zero_or_uncertain": "near-zero", "repeat_uncertain": "repeat-uncertain"}
    vals = [fnum(r["all_feasible_action_share"], 0.0) * 100 for r in props]
    cols = [cmap.get(l, C["light"]) for l in labels]
    bars = ax.bar([short.get(l, l) for l in labels], vals, color=cols, edgecolor=C["dark"], lw=0.6, width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.015, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.6)
    ax.set_ylabel("Share of all feasible actions (%)"); ax.set_title("(b) All feasible actions: four-class shares")
    ax.grid(axis="y"); ax.set_ylim(0, max(vals) * 1.22)
    write_source("fig2b_class_shares_all_actions.csv", props)
    # (c) selected actions
    ax = axes[0, 2]
    vals2 = [fnum(r["deterministic_selected_state_share"], 0.0) * 100 for r in props]
    bars = ax.bar([short.get(l, l) for l in labels], vals2, color=cols, edgecolor=C["dark"], lw=0.6, width=0.62)
    for b, v in zip(bars, vals2):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals2) * 0.015, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.6)
    ax.set_ylabel("Share of 100 states (%)"); ax.set_title("(c) PPO deterministic selected action classes")
    ax.grid(axis="y"); ax.set_ylim(0, max(vals2) * 1.22)
    write_source("fig2c_class_shares_selected.csv", props)
    # (d) gradient cosine distribution
    ax = axes[1, 0]
    cos = np.asarray([fnum(r["cos_gS_gL"]) for r in grad if fnum(r["cos_gS_gL"]) is not None], float)
    ax.hist(cos, bins=24, color=C["ppo"], edgecolor="white", lw=0.5, alpha=0.9)
    ax.axvline(0, color=C["conflict"], lw=1.0, ls="--")
    ax.axvline(float(np.mean(cos)), color=C["latency"], lw=1.2, ls="-", label=f"mean={np.mean(cos):.4f}")
    ax.axvline(float(np.median(cos)), color=C["seml"], lw=1.0, ls="-.", label=f"median={np.median(cos):.4f}")
    ax.set_xlabel("cos(g_S, g_L) per state"); ax.set_ylabel("State count")
    ax.set_title("(d) Dual-objective gradient cosine similarity (frozen policy proxy)")
    ax.text(0.02, 0.97, f"conflict (cos<0) rate={np.mean(cos<0)*100:.2f}%\nN defined={len(cos)}, zero-norm={sum(1 for r in grad if r.get('zero_norm_flag') in ('1','True','true'))}",
            transform=ax.transAxes, va="top", fontsize=7.8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))
    ax.legend(frameon=False, fontsize=8); ax.grid(axis="y")
    write_source("fig2d_gradient_cosine_source.csv", [{"state_id": r["state_id"], "progress_bin": r["progress_bin"], "cos_gS_gL": r["cos_gS_gL"], "norm_gS": r["norm_gS"], "norm_gL": r["norm_gL"], "norm_combined": r["norm_combined_0.1gS_plus_0.9gL"]} for r in grad])
    # (e) weighted gradient norms by progress
    ax = axes[1, 1]
    pbs = [r["progress_bin"] for r in gprog]
    wS = [0.1 * fnum(r["norm_gS_mean"], 0.0) for r in gprog]
    wL = [0.9 * fnum(r["norm_gL_mean"], 0.0) for r in gprog]
    wT = [fnum(r["norm_combined_mean"], 0.0) for r in gprog]
    x = np.arange(len(pbs)); w = 0.26
    bS = ax.bar(x - w, wS, w, label="||0.1 g_S||", color=C["success"], edgecolor=C["dark"], lw=0.5)
    bL = ax.bar(x, wL, w, label="||0.9 g_L||", color=C["latency"], edgecolor=C["dark"], lw=0.5)
    bT = ax.bar(x + w, wT, w, label="||0.1g_S+0.9g_L||", color=C["ppo"], edgecolor=C["dark"], lw=0.5)
    for bars in (bS, bL, bT):
        for b in bars:
            v = b.get_height(); ax.text(b.get_x() + b.get_width() / 2, v + max(wT + wL + wS) * 0.012, f"{v:.4f}", ha="center", va="bottom", fontsize=6.4, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(pbs); ax.set_xlabel("Navigation progress"); ax.set_ylabel("Mean gradient norm")
    ax.set_title("(e) Weighted dual-objective gradient norms"); ax.legend(frameon=False, fontsize=7.4); ax.grid(axis="y")
    ax.set_ylim(0, max(wT + wL + wS) * 1.25)
    write_source("fig2e_gradient_norms_by_progress.csv", [{"progress_bin": p, "norm_0.1gS": a, "norm_0.9gL": b, "norm_combined": c} for p, a, b, c in zip(pbs, wS, wL, wT)])
    # (f) conflict proportion by progress
    ax = axes[1, 2]
    cr = [fnum(r["conflict_cos_negative_rate_among_defined"], 0.0) * 100 for r in gprog]
    bars = ax.bar(pbs, cr, color=C["conflict"], edgecolor=C["dark"], lw=0.6, width=0.58)
    for b, v, r in zip(bars, cr, gprog):
        ax.text(b.get_x() + b.get_width() / 2, v + max(cr) * 0.015, f"{v:.2f}%\n(n={r['n_defined']})", ha="center", va="bottom", fontsize=7.2)
    ax.set_ylabel("Conflict rate cos(g_S,g_L)<0 (%)"); ax.set_xlabel("Navigation progress")
    ax.set_title("(f) Gradient conflict rate by navigation stage"); ax.grid(axis="y"); ax.set_ylim(0, max(cr) * 1.28 if max(cr) > 0 else 1)
    write_source("fig2f_gradient_conflict_by_progress.csv", gprog)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.91, bottom=0.075, hspace=0.36, wspace=0.25)
    save(fig, "fig2_advantage_gradient_conflict")
    return {"figure": 2, "file_stem": "fig2_advantage_gradient_conflict"}


def fig3():
    ck = read_csv_rows(dc.DATA / "critic_error_by_checkpoint.csv")
    pr = read_csv_rows(dc.DATA / "critic_error_by_progress.csv")
    cal = read_csv_rows(dc.DATA / "critic_calibration.csv")
    grp = read_csv_rows(dc.DATA / "critic_error_by_groups.csv")
    csum = dc.load_json(dc.DATA / "critic_analysis_summary.json")
    # load compact stochastic step summary
    V = []; G = []; succ = []
    with gzip.open(dc.DATA / "critic_ep6000_stochastic_steps_summary.csv.gz", "rt", encoding="utf-8") as f:
        hdr = f.readline().strip().split(",")
        idx = {k: i for i, k in enumerate(hdr)}
        for ln in f:
            parts = ln.rstrip("\n").split(",")
            V.append(float(parts[idx["V"]])); G.append(float(parts[idx["G"]]))
            succ.append(parts[idx["task_success"]] == "True")
    V = np.asarray(V); G = np.asarray(G); succ = np.asarray(succ)
    fig, axes = plt.subplots(2, 3, figsize=(19.0, 10.8))
    fig.suptitle("Figure 3. Single scalar Critic value-estimation diagnostics (K11-A PPO, Dev-300 frozen evaluation)", fontsize=14.0, y=0.99)
    # (a) scatter
    ax = axes[0, 0]
    step = max(1, len(V) // 8000)
    ax.scatter(V[::step], G[::step], s=6, alpha=0.22, color=C["ppo"], edgecolors="none")
    lim = [min(V.min(), G.min()), max(V.max(), G.max())]
    ax.plot(lim, lim, color=C["conflict"], lw=1.0, ls="--", label="y = x")
    m = next((r for r in ck if r["job_id"] == "stoch_ep6000_all3seeds" and r["outcome"] == "all"), {})
    ax.set_xlabel("Predicted value V(s_t)"); ax.set_ylabel("Monte Carlo return G_t")
    ax.set_title("(a) Predicted value vs actual return (ep6000 stochastic, 3 seeds)")
    ax.text(0.02, 0.97, f"n={m.get('n')}  EV={annot(fnum(m.get('ev')), '{:.4f}')}\nMAE={annot(fnum(m.get('mae')), '{:.4f}')}  RMSE={annot(fnum(m.get('rmse')), '{:.4f}')}\nbias(V-G)={annot(fnum(m.get('bias_v_minus_g')), '{:.4f}')}",
            transform=ax.transAxes, va="top", fontsize=7.8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))
    ax.legend(frameon=False, loc="lower right"); ax.grid(True)
    write_source("fig3a_pred_vs_return_source.csv", [{"V": float(V[i]), "G": float(G[i]), "task_success": bool(succ[i])} for i in range(0, len(V), step)])
    # (b) calibration
    ax = axes[0, 1]
    cx = [fnum(r["mean_V"]) for r in cal]; cy = [fnum(r["mean_actual_return"]) for r in cal]
    eb = [fnum(r["std_actual_return"], 0.0) / math.sqrt(max(int(r["n"]), 1)) for r in cal]
    ax.errorbar(cx, cy, yerr=eb, fmt="o-", color=C["ppo"], ecolor=C["neutral"], capsize=3, lw=1.3, ms=5)
    ax.plot([min(cx), max(cx)], [min(cx), max(cx)], color=C["conflict"], ls="--", lw=1.0)
    for r, x, y in zip(cal, cx, cy):
        ax.text(x, y + 0.012, f"{y:.3f}", fontsize=6.8, ha="center")
    ax.set_xlabel("Mean predicted value in V-decile"); ax.set_ylabel("Mean actual return")
    ax.set_title("(b) Value calibration curve (ep6000 stochastic, V-deciles)"); ax.grid(True)
    write_source("fig3b_calibration_source.csv", cal)
    # (c) MAE/RMSE by checkpoint
    ax = axes[0, 2]
    det_rows = [r for r in ck if r["mode"] == "deterministic" and r["outcome"] == "all"]
    det_rows = sorted(det_rows, key=lambda r: int(r["checkpoint_episode"]))
    labels = [f"ep{r['checkpoint_episode']}" for r in det_rows] + ["ep6000\nstoch×3"]
    mae = [fnum(r["mae"], 0.0) for r in det_rows] + [fnum(m.get("mae"), 0.0)]
    rmse = [fnum(r["rmse"], 0.0) for r in det_rows] + [fnum(m.get("rmse"), 0.0)]
    x = np.arange(len(labels)); w = 0.36
    b1 = ax.bar(x - w / 2, mae, w, label="MAE", color=C["ppo"], edgecolor=C["dark"], lw=0.5)
    b2 = ax.bar(x + w / 2, rmse, w, label="RMSE", color=C["blue2"], edgecolor=C["dark"], lw=0.5)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height(); ax.text(b.get_x() + b.get_width() / 2, v + max(rmse + mae) * 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=6.7, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.4); ax.set_ylabel("Critic error (return units)")
    ax.set_title("(c) Critic MAE and RMSE by checkpoint"); ax.legend(frameon=False, fontsize=8); ax.grid(axis="y")
    ax.set_ylim(0, max(rmse + mae) * 1.25)
    write_source("fig3c_checkpoint_error_source.csv", [{"label": l, "mae": a, "rmse": b} for l, a, b in zip(labels, mae, rmse)])
    # (d) success/failure conditional error distribution
    ax = axes[1, 0]
    err = V - G
    bins = np.linspace(float(np.percentile(err, 0.5)), float(np.percentile(err, 99.5)), 45)
    ax.hist(err[succ], bins=bins, density=True, alpha=0.55, color=C["success"], label=f"success (n={int(succ.sum())})", edgecolor="white", lw=0.3)
    ax.hist(err[~succ], bins=bins, density=True, alpha=0.50, color=C["latency"], label=f"failure (n={int((~succ).sum())})", edgecolor="white", lw=0.3)
    ax.axvline(0, color=C["dark"], ls="--", lw=0.8)
    ax.set_xlabel("Error V(s_t) - G_t"); ax.set_ylabel("Density")
    ax.set_title("(d) Conditional critic error distribution (success vs failure)")
    ax.text(0.02, 0.97, f"success bias={np.mean(err[succ]):.4f}, MAE={np.mean(np.abs(err[succ])):.4f}\nfailure bias={np.mean(err[~succ]):.4f}, MAE={np.mean(np.abs(err[~succ])):.4f}",
            transform=ax.transAxes, va="top", fontsize=7.5, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))
    ax.legend(frameon=False, fontsize=8, loc="lower right"); ax.grid(axis="y")
    cnt_s, ed = np.histogram(err[succ], bins=bins); cnt_f, _ = np.histogram(err[~succ], bins=bins)
    write_source("fig3d_error_distribution_source.csv", [{"bin_low": float(ed[i]), "bin_high": float(ed[i + 1]), "count_success": int(cnt_s[i]), "count_failure": int(cnt_f[i])} for i in range(len(cnt_s))])
    # (e) error by progress
    ax = axes[1, 1]
    rows_p = [r for r in pr if r["job_id"] == "stoch_ep6000_all3seeds"]
    order = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]
    rows_p = sorted(rows_p, key=lambda r: order.index(r["progress_bin"]) if r["progress_bin"] in order else 99)
    labels = [r["progress_bin"] for r in rows_p]
    mae_p = [fnum(r["mae"], 0.0) for r in rows_p]; rmse_p = [fnum(r["rmse"], 0.0) for r in rows_p]
    x = np.arange(len(labels)); w = 0.36
    b1 = ax.bar(x - w / 2, mae_p, w, label="MAE", color=C["ppo"], edgecolor=C["dark"], lw=0.5)
    b2 = ax.bar(x + w / 2, rmse_p, w, label="RMSE", color=C["blue2"], edgecolor=C["dark"], lw=0.5)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height(); ax.text(b.get_x() + b.get_width() / 2, v + max(rmse_p + mae_p) * 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_xlabel("Navigation progress t/T_i"); ax.set_ylabel("Critic error")
    ax.set_title("(e) Value-estimation error by navigation progress"); ax.legend(frameon=False, fontsize=8); ax.grid(axis="y")
    ax.set_ylim(0, max(rmse_p + mae_p) * 1.22)
    write_source("fig3e_progress_error_source.csv", rows_p)
    # (f) EV by task length quartile
    ax = axes[1, 2]
    rows_g = [r for r in grp if r["job_id"] == "stoch_ep6000_all3seeds" and r["group_type"] == "task_length_quartile"]
    order_l = ["Q1_short", "Q2", "Q3", "Q4_long"]
    rows_g = sorted(rows_g, key=lambda r: order_l.index(r["group_value"]) if r["group_value"] in order_l else 99)
    labels = [r["group_value"] for r in rows_g]
    evs = [fnum(r["ev"], 0.0) for r in rows_g]
    bars = ax.bar(labels, evs, color=C["success"], edgecolor=C["dark"], lw=0.6, width=0.58)
    for b, v, r in zip(bars, evs, rows_g):
        ax.text(b.get_x() + b.get_width() / 2, v + (max(evs) * 0.02 if v >= 0 else -max(evs) * 0.12), f"{v:.4f}\n(n={r['n']})", ha="center", va="bottom", fontsize=7.2)
    ax.set_xlabel("Task decision length quartile"); ax.set_ylabel("Explained Variance (EV)")
    ax.set_title("(f) Explained Variance by task length quartile"); ax.grid(axis="y")
    write_source("fig3f_ev_length_source.csv", rows_g)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.91, bottom=0.075, hspace=0.36, wspace=0.24)
    save(fig, "fig3_critic_value_error")
    return {"figure": 3, "file_stem": "fig3_critic_value_error"}


def fig4():
    rows = read_csv_rows(dc.DATA / "gae_lambda_sensitivity.csv")
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8))
    fig.suptitle("Figure 4. Offline GAE lambda sensitivity (frozen ep6000 trajectories, gamma=1.0, MC advantage reference G_t - V_t)", fontsize=13.0, y=1.01)
    scopes = [("stoch_ep6000", "ep6000 stochastic 3 seeds", C["ppo"], "o-"),
              ("det_ep6000", "ep6000 deterministic", C["latency"], "s--")]
    for ax, field, ylabel, title in [
        (axes[0], "gae_std", "Advantage standard deviation", "(a) Advantage standard deviation"),
        (axes[1], "sign_consistency_vs_099", "Sign consistency vs lambda=0.99", "(b) Advantage sign consistency"),
        (axes[2], "mc_reference_mae", "MAE vs Monte Carlo advantage", "(c) Monte Carlo reference error")]:
        src_rows = []
        for scope, label, col, style in scopes:
            rs = [r for r in rows if r["scope"] == scope and r["progress_bin"] == "all"]
            rs = sorted(rs, key=lambda r: fnum(r["lambda"], 0.0))
            xs = [fnum(r["lambda"], 0.0) for r in rs]
            ys = [fnum(r[field], 0.0) for r in rs]
            ax.plot(xs, ys, style, color=col, lw=1.6, ms=6, label=label)
            yspan = max(ys) - min(ys) + 1e-9
            for x, y in zip(xs, ys):
                if scope == "stoch_ep6000":
                    ax.text(x - 0.004, y + 0.025 * yspan, f"{y:.4f}", fontsize=6.6, ha="right", va="bottom")
                else:
                    ax.text(x + 0.004, y + 0.025 * yspan, f"{y:.4f}", fontsize=6.6, ha="left", va="bottom")
            for r in rs:
                src_rows.append({"scope": scope, "lambda": r["lambda"], field: r[field], "n": r["n"]})
        ax.set_xlabel("GAE lambda"); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.grid(True); ax.legend(frameon=False, fontsize=7.6); ax.set_xticks([0.90, 0.95, 0.97, 0.99, 1.00])
        ax.set_xticklabels(["0.90", "0.95", "0.97", "0.99", "1.00"], rotation=30, ha="right", fontsize=8.0)
        ax.set_xlim(0.868, 1.042)
        write_source(f"fig4_{field}_source.csv", src_rows)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.15, wspace=0.28)
    save(fig, "fig4_gae_lambda_sensitivity")
    return {"figure": 4, "file_stem": "fig4_gae_lambda_sensitivity"}


def fig5():
    regrets = read_csv_rows(dc.DATA / "same_expert_latency_regret.csv")
    rgrp = read_csv_rows(dc.DATA / "same_expert_regret_by_group.csv")
    rsum = read_csv_rows(dc.DATA / "same_expert_regret_summary.csv")
    dom = read_csv_rows(dc.DATA / "physical_dominance_violation.csv")
    fig, axes = plt.subplots(2, 3, figsize=(19.0, 10.8))
    fig.suptitle("Figure 5. Utilization of known same-expert MEC latency structure (K11-A PPO, frozen Dev-300)", fontsize=14.0, y=0.99)
    # (a) hit rate by expert
    ax = axes[0, 0]
    order = ["small", "medium", "ts", "tm", "large"]
    rows_e = [r for r in rgrp if r["job_kind"] == "det_ep6000" and r["stratum"] == "expert"]
    rows_e = sorted(rows_e, key=lambda r: order.index(r["stratum_value"]) if r["stratum_value"] in order else 99)
    if not rows_e:
        rows_e = [r for r in rgrp if r["job_kind"] == "det_ep6000" and r["stratum"] == "all"][:1]
    labels = [r["stratum_value"] for r in rows_e]
    vals = [fnum(r["min_hit_rate"], 0.0) * 100 for r in rows_e]
    bars = ax.bar(labels, vals, color=C["success"], edgecolor=C["dark"], lw=0.6, width=0.56)
    for b, v, r in zip(bars, vals, rows_e):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.015, f"{v:.2f}%\n(n={int(float(r['n_comparable_steps']))})", ha="center", va="bottom", fontsize=7.2)
    ov = next((r for r in rsum if r["job_kind"] == "det_ep6000" and r["stratum"] == "all"), None)
    if ov: ax.set_title(f"(a) Same-expert min-latency hit rate (overall {fnum(ov['min_hit_rate'])*100:.2f}%)")
    else: ax.set_title("(a) Same-expert min-latency hit rate")
    ax.set_ylabel("Hit rate (%)"); ax.set_xlabel("Selected expert"); ax.grid(axis="y"); ax.set_ylim(0, max(vals + [1]) * 1.25)
    write_source("fig5a_hit_rate_by_expert.csv", rows_e)
    # (b) regret distribution
    ax = axes[0, 1]
    reg = np.asarray([fnum(r["same_expert_regret_ms"], 0.0) for r in regrets], float)
    bins = np.linspace(0, float(np.percentile(reg, 99)), 40) if len(reg) else np.linspace(0, 1, 10)
    cnt, edges, _ = ax.hist(reg, bins=bins, color=C["latency"], edgecolor="white", lw=0.4, alpha=0.9)
    ax.set_xlabel("Same-expert latency regret d_selected - d_min (ms)"); ax.set_ylabel("Step count")
    ax.set_title("(b) Same-expert latency regret distribution")
    ax.text(0.97, 0.97, f"mean={reg.mean():.3f}ms\nP50={np.percentile(reg,50):.3f}ms\nP90={np.percentile(reg,90):.3f}ms\nP95={np.percentile(reg,95):.3f}ms\nP99={np.percentile(reg,99):.3f}ms",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))
    ax.grid(axis="y")
    write_source("fig5b_regret_hist_source.csv", [{"bin_low": float(edges[i]), "bin_high": float(edges[i + 1]), "count": int(cnt[i])} for i in range(len(cnt))])
    # (c) regret by expert mean & p95
    ax = axes[0, 2]
    rows_e2 = [r for r in rgrp if r["job_kind"] == "det_ep6000" and r["stratum"] == "expert"]
    rows_e2 = sorted(rows_e2, key=lambda r: order.index(r["stratum_value"]) if r["stratum_value"] in order else 99)
    labels = [r["stratum_value"] for r in rows_e2]
    mreg = [fnum(r["mean_regret_ms"], 0.0) for r in rows_e2]; p95 = [fnum(r["p95_regret_ms"], 0.0) for r in rows_e2]
    x = np.arange(len(labels)); w = 0.36
    b1 = ax.bar(x - w / 2, mreg, w, label="mean regret", color=C["latency"], edgecolor=C["dark"], lw=0.5)
    b2 = ax.bar(x + w / 2, p95, w, label="P95 regret", color=C["orange2"], edgecolor=C["dark"], lw=0.5)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height(); ax.text(b.get_x() + b.get_width() / 2, v + max(p95 + mreg) * 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_xlabel("Expert"); ax.set_ylabel("Latency regret (ms)")
    ax.set_title("(c) Same-expert latency regret by expert"); ax.legend(frameon=False, fontsize=8); ax.grid(axis="y")
    ax.set_ylim(0, max(p95 + mreg + [1e-6]) * 1.25)
    write_source("fig5c_regret_by_expert.csv", rows_e2)
    # (d) dominance violation rate by expert
    ax = axes[1, 0]
    rows_d = [r for r in dom if r["job_kind"] == "det_ep6000" and r["stratum"] == "expert"]
    rows_d = sorted(rows_d, key=lambda r: order.index(r["stratum_value"]) if r["stratum_value"] in order else 99)
    labels = [r["stratum_value"] for r in rows_d]
    vals = [fnum(r["selected_dominated_rate"], 0.0) * 100 for r in rows_d]
    bars = ax.bar(labels, vals, color=C["conflict"], edgecolor=C["dark"], lw=0.6, width=0.56)
    for b, v, r in zip(bars, vals, rows_d):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals + [1]) * 0.015, f"{v:.2f}%\n(n={int(float(r['n_steps']))})", ha="center", va="bottom", fontsize=7.0)
    od = next((r for r in dom if r["job_kind"] == "det_ep6000" and r["stratum"] == "all"), None)
    if od: ax.set_title(f"(d) Dominated-node selection rate (overall {fnum(od['selected_dominated_rate'])*100:.2f}%)")
    else: ax.set_title("(d) Dominated-node selection rate")
    ax.set_ylabel("Selected dominated-node rate (%)"); ax.set_xlabel("Expert"); ax.grid(axis="y"); ax.set_ylim(0, max(vals + [1]) * 1.25)
    write_source("fig5d_dominance_by_expert.csv", rows_d)
    # (e) latency gap vs probability gap
    ax = axes[1, 1]
    xg = np.asarray([fnum(r["same_expert_regret_ms"], 0.0) for r in regrets], float)
    yg = np.asarray([fnum(r["prob_gap_selected_minus_min"], 0.0) for r in regrets], float)
    ax.scatter(xg, yg, s=7, alpha=0.22, color=C["latency"], edgecolors="none")
    # binned mean trend
    if len(xg) > 50:
        qs = np.unique(np.percentile(xg, np.linspace(0, 95, 12)))
        bx, by = [], []
        for i in range(len(qs) - 1):
            m = (xg >= qs[i]) & (xg <= qs[i + 1])
            if m.sum() > 5: bx.append(float(np.mean(xg[m]))); by.append(float(np.mean(yg[m])))
        ax.plot(bx, by, color=C["ppo"], lw=1.4, marker="o", ms=3, label="binned mean")
    ax.axhline(0, color=C["dark"], lw=0.6); ax.axvline(0, color=C["dark"], lw=0.6)
    ax.set_xlabel("Same-expert delay gap d_sel - d_min (ms)"); ax.set_ylabel("Probability gap pi(sel) - pi(min)\n(deterministic argmax => gap >= 0)")
    ax.set_title("(e) Delay gap vs PPO probability gap")
    cp = float(stats.pearsonr(xg, yg).correlation) if len(xg) > 2 and np.std(xg) > 0 and np.std(yg) > 0 else None
    cs = float(stats.spearmanr(xg, yg).correlation) if len(xg) > 2 and np.std(xg) > 0 and np.std(yg) > 0 else None
    ax.text(0.02, 0.97, f"Pearson={annot(cp, '{:.4f}')}\nSpearman={annot(cs, '{:.4f}')}\nN={len(xg)}\n(selected = argmax pi, so y >= 0)", transform=ax.transAxes, va="top", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))
    ax.legend(frameon=False, fontsize=7.6, loc="lower right"); ax.grid(True)
    write_source("fig5e_delay_vs_prob_source.csv", [{"task_id": r["task_id"], "step_id": r["step_id"], "delay_gap_ms": a, "prob_gap": b} for r, a, b in zip(regrets, xg, yg)])
    # (f) checkpoint trend hit rate and mean regret label
    ax = axes[1, 2]
    ck_rows = []
    for ep in [1000, 2000, 3000, 4000, 5000, 6000]:
        r = next((x for x in rsum if x["job_kind"] == f"det_ep{ep}" and x["stratum"] == "all"), None)
        if r: ck_rows.append(r)
    eps = [int(r["job_kind"].replace("det_ep", "")) for r in ck_rows]
    hit = [fnum(r["min_hit_rate"], 0.0) * 100 for r in ck_rows]
    regm = [fnum(r["mean_regret_ms"], 0.0) for r in ck_rows]
    ax.plot(eps, hit, "o-", color=C["success"], lw=1.6, ms=6)
    for e, h, rg in zip(eps, hit, regm):
        ax.text(e, h + 1.5, f"{h:.2f}%\nregret={rg:.2f}ms", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(eps); ax.set_xlabel("Checkpoint episode"); ax.set_ylabel("Same-expert min-latency hit rate (%)")
    ax.set_title("(f) Checkpoint trend: same-expert hit rate (annotated regret)")
    ax.grid(True); ax.set_ylim(max(0, min(hit) - 8), min(100, max(hit) + 14))
    write_source("fig5f_checkpoint_trend_source.csv", ck_rows)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.91, bottom=0.075, hspace=0.36, wspace=0.24)
    save(fig, "fig5_latency_prior_utilization")
    return {"figure": 5, "file_stem": "fig5_latency_prior_utilization"}


def fig6():
    comp = read_csv_rows(dc.DATA / "ppo_seml_dev300_comparison.csv")
    summ = dc.load_json(dc.DATA / "seml_analysis_summary.json")
    by = {r["metric"]: r for r in comp}
    metrics = [("avg_reward", "(a) Average reward", "Average original reward", False),
               ("sr", "(b) Success rate", "Success rate (%)", True),
               ("success_single_step_latency_ms", "(c) Successful mean step latency", "Latency (ms)", False),
               ("sle", "(d) SLE", "SLE", False)]
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 5.4))
    fig.suptitle("Figure 6. Episode 6000 PPO vs PPO-SEML paired Dev-300 closed-loop comparison (N=300)", fontsize=13.5, y=1.01)
    src = []
    for ax, (mkey, title, ylabel, pct) in zip(axes, metrics):
        r = by[mkey]
        bv = fnum(r["baseline_value"], 0.0); sv = fnum(r["seml_value"], 0.0); dv = fnum(r["delta_seml_minus_baseline"], 0.0)
        if pct:
            bv *= 100.0; sv *= 100.0; dv *= 100.0
        bars = ax.bar(["PPO", "PPO-SEML"], [bv, sv], color=[C["ppo"], C["seml"]], edgecolor=C["dark"], lw=0.7, width=0.55)
        for b, v in zip(bars, [bv, sv]):
            ax.text(b.get_x() + b.get_width() / 2, v + max(abs(bv), abs(sv), 1e-9) * 0.025, f"{v:.4f}" if not pct else f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5)
        ax.set_title(title); ax.set_ylabel(ylabel); ax.grid(axis="y")
        ax.set_ylim(0, max(abs(bv), abs(sv)) * 1.28 if max(abs(bv), abs(sv)) > 0 else 1)
        unit = "pp" if pct else ""
        ci = f"\n95%CI [{fnum(r['ci95_low'])*100:.2f}, {fnum(r['ci95_high'])*100:.2f}]pp" if pct and fnum(r["ci95_low"]) is not None else (f"\n95%CI [{fnum(r['ci95_low']):.4f}, {fnum(r['ci95_high']):.4f}]" if fnum(r["ci95_low"]) is not None else "")
        ax.text(0.5, 0.965, f"Δ(SEML-PPO)={dv:+.4f}{unit}{ci}", transform=ax.transAxes, ha="center", va="top", fontsize=7.4,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", alpha=0.9))
        src.append({"metric": mkey, "baseline": bv, "seml": sv, "delta": dv, "ci95_low": fnum(r["ci95_low"]), "ci95_high": fnum(r["ci95_high"])})
    write_source("fig6_seml_comparison_source.csv", src)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.85, bottom=0.16, wspace=0.28)
    save(fig, "fig6_ppo_seml_dev300_comparison")
    return {"figure": 6, "file_stem": "fig6_ppo_seml_dev300_comparison"}


def fig7():
    prior = read_csv_rows(dc.DATA / "prior_policy_agreement.csv")
    pc = read_csv_rows(dc.DATA / "prior_counterfactual_comparison.csv")
    bs = dc.load_json(dc.DATA / "branch_analysis_summary.json")
    ps = bs["prior_counterfactual"]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.4))
    fig.suptitle("Figure 7. System-prior utilization and residual-policy motivation (frozen ep6000 PPO vs priors A/B, Dev-300 + MC counterfactual)", fontsize=13.5, y=0.985)
    # (a) agreement rates
    ax = axes[0, 0]
    pa = next((r for r in prior if r["job_kind"] == "det_ep6000" and r["stratum"] == "all" and r["stratum_value"] == "all"), None)
    # prior_policy_agreement rows may have job_kind='ep6000_det'
    if pa is None:
        pa = next((r for r in prior if r["job_kind"] == "det_ep6000" and r["stratum"] == "all"), prior[0])
    labels = ["Prior A\naction agree", "Prior B\naction agree", "Prior A\nexpert agree", "Prior B\nexpert agree"]
    vals = [fnum(pa["action_agreement_prior_A"], 0.0) * 100, fnum(pa["action_agreement_prior_B"], 0.0) * 100,
            fnum(pa["expert_agreement_prior_A"], 0.0) * 100, fnum(pa["expert_agreement_prior_B"], 0.0) * 100]
    bars = ax.bar(labels, vals, color=[C["latency"], C["orange2"], C["blue2"], C["success"]], edgecolor=C["dark"], lw=0.6, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.2f}%", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Agreement rate (%)"); ax.set_title("(a) PPO agreement with priors (ep6000 deterministic Dev-300)")
    ax.grid(axis="y"); ax.set_ylim(0, 110)
    write_source("fig7a_prior_agreement_source.csv", [{"label": l.replace("\n", " "), "value_pct": v} for l, v in zip(labels, vals)])
    # (b) latency change when PPO deviates
    ax = axes[0, 1]
    devA = [r for r in pc if r["prior_kind"] == "A" and r["deviated"] in ("1", "True", "true")]
    devB = [r for r in pc if r["prior_kind"] == "B" and r["deviated"] in ("1", "True", "true")]
    means, errs, ns = [], [], []
    for dev in (devA, devB):
        arr = np.asarray([fnum(r["delta_branch_final_avg_single_step_latency_ms_ppo_minus_prior"], 0.0) for r in dev], float)
        means.append(float(arr.mean()) if len(arr) else 0.0)
        errs.append(float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0); ns.append(len(arr))
    bars = ax.bar(["PPO vs prior A\n(deviated states)", "PPO vs prior B\n(deviated states)"], means, yerr=errs, capsize=4,
                  color=[C["latency"], C["orange2"]], edgecolor=C["dark"], lw=0.6, width=0.5)
    for b, v, n in zip(bars, means, ns):
        ax.text(b.get_x() + b.get_width() / 2, v + (max(abs(x) for x in means + [1]) * 0.05) * (1 if v >= 0 else -1), f"{v:+.2f}ms\n(n={n})", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8)
    ax.axhline(0, color=C["dark"], lw=0.7)
    ax.set_ylabel("MC Δ final mean step latency PPO - prior (ms)\n(positive = higher service latency)")
    ax.set_title("(b) Service-latency change on prior deviations"); ax.grid(axis="y")
    write_source("fig7b_prior_latency_delta_source.csv", [{"prior": k, "mean_delta_final_avg_step_latency_ms": m, "se": e, "n": n} for k, m, e, n in zip(["A", "B"], means, errs, ns)])
    # (c) long-term success-return change on deviations
    ax = axes[1, 0]
    means_s, errs_s, ns_s = [], [], []
    for dev in (devA, devB):
        arr = np.asarray([fnum(r["delta_Q_S_ppo_minus_prior"], 0.0) for r in dev], float)
        means_s.append(float(arr.mean()) if len(arr) else 0.0)
        errs_s.append(float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0); ns_s.append(len(arr))
    bars = ax.bar(["PPO vs prior A\n(deviated states)", "PPO vs prior B\n(deviated states)"], means_s, yerr=errs_s, capsize=4,
                  color=[C["success"], C["blue2"]], edgecolor=C["dark"], lw=0.6, width=0.5)
    for b, v, n in zip(bars, means_s, ns_s):
        ax.text(b.get_x() + b.get_width() / 2, v + (max(abs(x) for x in means_s + [1e-6]) * 0.08) * (1 if v >= 0 else -1), f"{v:+.4f}\n(n={n})", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8)
    ax.axhline(0, color=C["dark"], lw=0.7)
    ax.set_ylabel("MC Δ success return PPO - prior (Q_S units)")
    ax.set_title("(c) Long-term success-return change on prior deviations"); ax.grid(axis="y")
    write_source("fig7c_prior_success_delta_source.csv", [{"prior": k, "mean_delta_Q_S": m, "se": e, "n": n} for k, m, e, n in zip(["A", "B"], means_s, errs_s, ns_s)])
    # (d) effective vs ineffective correction proportions on prior deviations
    ax = axes[1, 1]
    cats = ["net_total_beneficial", "net_total_harmful", "effective_strict_A", "ineffective_D"]
    short = ["Net beneficial\n(ΔQ_total>0)", "Net harmful\n(ΔQ_total<0)", "Strict A\n(both improve)", "Strict D\n(both worse)"]
    x = np.arange(len(cats)); w = 0.36
    src7d = []
    for ki, (kind, col, key_rate) in enumerate([("A", C["ppo"], "net_total_beneficial"), ("B", C["orange2"], "net_total_harmful")]):
        s = ps[kind]
        vals = [100.0 * (s.get("net_total_beneficial_share_of_deviations") or 0.0),
                100.0 * (s.get("net_total_harmful_share_of_deviations") or 0.0),
                100.0 * (s.get("effective_strict_share_of_all_deviations") or 0.0),
                100.0 * (s.get("ineffective_share_of_all_deviations") or 0.0)]
        bars = ax.bar(x + (ki - 0.5) * w, vals, w, label=f"PPO deviates vs prior {kind} (n_dev={s['n_deviated']})", color=col if ki == 0 else C["gray2"], edgecolor=C["dark"], lw=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2)
        src7d.append({"prior_kind": kind, "net_beneficial": vals[0], "net_harmful": vals[1], "strict_A": vals[2], "strict_D": vals[3],
                      "strict_uncertain_share": 100.0 * (s.get("deviation_share_uncertain_or_near_zero") or 0.0)})
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=7.6); ax.set_ylabel("Share of deviated states (%)")
    ax.set_title("(d) Effective vs ineffective prior deviations (MC counterfactual; near-zero strict classification)"); ax.legend(frameon=False, fontsize=7.4); ax.grid(axis="y")
    ax.set_ylim(0, 115)
    ax.text(0.02, 0.97, "Strict near-zero thresholds: ΔQ_S≤0.05 or ΔQ_L≤0.01 → " +
            f"A:{100*(ps['A'].get('deviation_share_uncertain_or_near_zero') or 0):.0f}% / B:{100*(ps['B'].get('deviation_share_uncertain_or_near_zero') or 0):.0f}% uncertain; net sign reported separately",
            transform=ax.transAxes, va="top", fontsize=6.8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))
    write_source("fig7d_correction_cases_source.csv", src7d)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.90, bottom=0.08, hspace=0.34, wspace=0.25)
    save(fig, "fig7_prior_utilization_residual_motivation")
    return {"figure": 7, "file_stem": "fig7_prior_utilization_residual_motivation"}


def main():
    manifest = []
    for fn in (fig1, fig2, fig3, fig4, fig5, fig6, fig7):
        info = fn(); stem = info["file_stem"]
        png = OUT / f"{stem}.png"; pdf = OUT / f"{stem}.pdf"
        info.update({"png": str(png.relative_to(dc.ROOT)), "pdf": str(pdf.relative_to(dc.ROOT)),
                     "png_bytes": png.stat().st_size, "pdf_bytes": pdf.stat().st_size,
                     "png_sha256": dc.sha256_file(png), "pdf_sha256": dc.sha256_file(pdf)})
        manifest.append(info)
    dc.write_json_atomic(OUT / "plots_manifest.json", {
        "schema": "k11a_ppo_diagnostic_plots_v1", "generated_at": dc.now_bjt(), "dpi": 320,
        "figures": manifest, "source_csv_count": len(list(SRC.glob("*.csv"))),
    })
    dc.write_json_atomic(dc.DATA / "plots_done.json", {"time": dc.now_bjt(), "ok": True, "n_figures": len(manifest)})
    print(json.dumps({"ok": True, "figures": [m["file_stem"] for m in manifest]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
