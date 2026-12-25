#!/usr/bin/env python3
"""Reproducible 8-figure plotting script for K11-A PPO improvement A/B/C.

All plotted numbers read from repo data/*.csv or data/analysis_summary.json;
each figure saves PNG (320 dpi), PDF, source CSV under plots/source/, and
plots/plots_manifest.json. English axis labels/titles; unified colors:
Original PPO dark blue, PPO-A orange, PPO-B green, PPO-C purple.
"""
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
import imp_common as ic

ROOT = ic.ROOT
DATA = ROOT / "data"
PLOTS = ROOT / "plots"
SRC = PLOTS / "source"
PLOTS.mkdir(parents=True, exist_ok=True)
SRC.mkdir(parents=True, exist_ok=True)

COL = {
    "orig_ppo": "#1f3b73", "A": "#e08214", "B": "#2e7d32", "C": "#6a3d9a",
    "other_drl": "#9aa7b1", "fixed": "#7f7f7f",
    "success": "#2b6cb0", "latency": "#dd6b20", "conflict": "#c53030", "neutral": "#8a8a8a",
}
DARK = "#222222"
GRID = "#d9d9d9"
LAB4 = {"orig_ppo": "Original PPO", "A": "PPO-A", "B": "PPO-B", "C": "PPO-C"}
DPI = 320

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 11,
    "axes.labelsize": 10, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "grid.alpha": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def fnum(x, default=np.nan):
    try:
        if x is None or x == "" or str(x).lower() in ("none", "nan"):
            return default
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_source(name, rows, fieldnames=None):
    p = SRC / name
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def annot(x, fmt="{:.4f}"):
    v = fnum(x)
    return "N/A" if not math.isfinite(v) else fmt.format(v)


def save(fig, stem):
    png = PLOTS / f"{stem}.png"; pdf = PLOTS / f"{stem}.pdf"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return {"file_stem": stem, "png": str(png.relative_to(ROOT)), "pdf": str(pdf.relative_to(ROOT)),
            "png_bytes": png.stat().st_size, "pdf_bytes": pdf.stat().st_size,
            "png_sha256": ic.sha256_file(png), "pdf_sha256": ic.sha256_file(pdf)}


def fig1():
    rows = read_csv(DATA / "training_m100_curves.csv")
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
    fig.suptitle("Figure 1. Four PPO variants: core training curves (M100 window, 0-6000 episodes)", fontsize=13.5, y=1.02)
    panels = [("reward_m100", "(a) Episode Reward (M100)", "Episode reward (mean over last 100 episodes)"),
              ("sr_pct_m100", "(b) Success Rate (M100, %)", "Success rate (%)"),
              ("success_single_step_latency_m100", "(c) Successful Mean Step Latency (M100, ms)", "Successful mean step latency (ms)")]
    src_rows = []
    for ax, (field, title, ylab) in zip(axes, panels):
        for key in ("orig_ppo", "A", "B", "C"):
            rs = sorted([r for r in rows if r["variant_key"] == key], key=lambda r: int(r["episode"]))
            xs = [int(r["episode"]) for r in rs]
            ys = np.asarray([fnum(r.get(field)) for r in rs], float)
            ax.plot(xs, ys, color=COL[key], lw=1.6, label=LAB4[key])
            valid = np.where(np.isfinite(ys))[0]
            if len(valid):
                ax.annotate(f"{ys[valid[-1]]:.3f}", xy=(xs[valid[-1]], ys[valid[-1]]),
                            xytext=(3, 0), textcoords="offset points", color=COL[key], fontsize=7.4,
                            va="center")
        ax.set_title(title); ax.set_xlabel("Episode"); ax.set_ylabel(ylab)
        ax.set_xlim(0, 6000); ax.grid(True)
        ax.legend(frameon=False, loc="best")
        if field == "success_single_step_latency_m100":
            ax.set_ylim(bottom=0)
    for r in rows:
        src_rows.append({k: r.get(k) for k in ("variant_key", "variant", "episode", "reward_m100", "sr_pct_m100",
                                               "success_single_step_latency_m100", "n_window")})
    fig.tight_layout()
    m = save(fig, "fig1_four_ppo_training_curves")
    write_source("fig1_four_ppo_training_curves_source.csv", src_rows)
    return m


def fig2():
    m100 = read_csv(DATA / "training_m100_curves.csv")
    m10 = read_csv(DATA / "training_m10_curves.csv")
    fig, axes = plt.subplots(3, 4, figsize=(18.5, 11.5), sharex=True)
    fig.suptitle("Figure 2. Four PPO variants: grouped training curves (3x4; M10 reward/SR, M100 successful latency)",
                 fontsize=14, y=1.01)
    cols = ["orig_ppo", "A", "B", "C"]
    rows_spec = [("reward", "Episode Reward (M10)", "(a)-(d) Reward M10"),
                 ("sr", "Success Rate (M10, %)", "(e)-(h) SR M10"),
                 ("lat", "Successful Step Latency (M100, ms)", "(i)-(l) Successful latency M100")]
    src = []
    for ri, (kind, ylab, rowtitle) in enumerate(rows_spec):
        yvals_all = []
        for ci, key in enumerate(cols):
            ax = axes[ri, ci]
            if kind in ("reward", "sr"):
                rs = sorted([r for r in m10 if r["variant_key"] == key], key=lambda r: int(r["episode"]))
                field = "reward_m10" if kind == "reward" else "sr_pct_m10"
            else:
                rs = sorted([r for r in m100 if r["variant_key"] == key], key=lambda r: int(r["episode"]))
                field = "success_single_step_latency_m100"
            xs = [int(r["episode"]) for r in rs]
            ys = np.asarray([fnum(r.get(field)) for r in rs], float)
            ax.plot(xs, ys, color=COL[key], lw=1.25)
            finite = ys[np.isfinite(ys)]
            if len(finite):
                yvals_all.append((float(np.nanmin(finite)), float(np.nanmax(finite))))
            ax.set_title(f"{['(a)','(e)','(i)'][ri] if ci == 0 else ''} {LAB4[key]}", fontsize=9.8)
            if ci == 0:
                ax.set_ylabel(ylab)
            if ri == 2:
                ax.set_xlabel("Episode")
            ax.set_xlim(0, 6000)
            ax.grid(True)
            for r in rs:
                src.append({"row": kind, "variant_key": key, "episode": r["episode"],
                            "value": r.get(field), "field": field})
        if yvals_all:
            lo = min(v[0] for v in yvals_all); hi = max(v[1] for v in yvals_all)
            pad = max(0.04 * (hi - lo), 1e-4)
            for ci in range(4):
                axes[ri, ci].set_ylim(lo - pad, hi + pad)
        if kind == "sr":
            for ci in range(4):
                axes[ri, ci].set_ylim(0, max(100.0, axes[ri, ci].get_ylim()[1]))
    fig.tight_layout()
    m = save(fig, "fig2_four_ppo_grouped_training_curves")
    write_source("fig2_four_ppo_grouped_training_curves_source.csv", src)
    return m


def _bar4(ax, metric, title, ylab, fmt="{:.4f}", pct=False, pct_scale=False):
    rows = read_csv(DATA / "val_seen_all_metrics.csv")
    by = {r["strategy_key"]: r for r in rows}
    keys = ["orig_ppo", "A", "B", "C"]
    vals = []
    for k in keys:
        v = fnum(by[k].get(metric))
        if pct_scale and math.isfinite(v):
            v *= 100.0
        vals.append(v)
    bars = ax.bar([LAB4[k] for k in keys], vals, color=[COL[k] for k in keys], edgecolor=DARK, lw=0.6, width=0.65)
    for b, v in zip(bars, vals):
        if math.isfinite(v):
            txt = fmt.format(v) + ("%" if pct else "")
            ax.text(b.get_x() + b.get_width() / 2, v, txt, ha="center", va="bottom", fontsize=8.0)
    ax.set_title(title); ax.set_ylabel(ylab)
    ax.set_ylim(0, max([v for v in vals if math.isfinite(v)] + [1e-9]) * 1.2)
    ax.grid(axis="y")
    return {k: v for k, v in zip(keys, vals)}


def fig3():
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.2))
    fig.suptitle("Figure 3. Four PPO variants: Val-Seen 2498-task closed-loop comparison", fontsize=14, y=1.01)
    specs = [("avg_reward", "(a) Average Original Reward", "Average original reward", "{:.4f}", False, False),
             ("sr_pct", "(b) Success Rate (%)", "Success rate (%)", "{:.2f}", True, False),
             ("success_avg_single_step_latency_ms", "(c) Successful Mean Step Latency (ms)", "Latency (ms)", "{:.2f}", False, False),
             ("success_avg_cumulative_latency_ms", "(d) Successful Cumulative Latency (ms)", "Cumulative latency (ms)", "{:.1f}", False, False),
             ("sle_swse_x100", "(e) SLE x 100 (%)", "SLE x 100 (%)", "{:.2f}", True, False),
             ("lcsr_120_pct", "(f) LCSR@120ms (%)", "LCSR@120ms (%)", "{:.2f}", True, False)]
    src = []
    rows = read_csv(DATA / "val_seen_all_metrics.csv")
    by = {r["strategy_key"]: r for r in rows}
    for ax, (metric, title, ylab, fmt, pct, scale) in zip(axes.flat, specs):
        _bar4(ax, metric, title, ylab, fmt=fmt, pct=pct, pct_scale=scale)
        for k in ("orig_ppo", "A", "B", "C"):
            src.append({"metric": metric, "strategy_key": k, "strategy": LAB4[k],
                        "value": by[k].get(metric)})
    fig.tight_layout()
    m = save(fig, "fig3_four_ppo_val_seen_core_metrics")
    write_source("fig3_four_ppo_val_seen_core_metrics_source.csv", src)
    return m


def fig4():
    rows = read_csv(DATA / "val_seen_all_metrics.csv")
    order = ["orig_ppo", "A", "B", "C", "dqn", "ddqn", "dueling_dqn", "sac", "td3", "ddpg",
             "min_latency", "max_quality_sr", "raga_sr"]
    by = {r["strategy_key"]: r for r in rows}
    specs = [("avg_reward", "(a) Average Original Reward", "{:.4f}", False),
             ("sr_pct", "(b) Success Rate (%)", "{:.2f}", True),
             ("success_avg_single_step_latency_ms", "(c) Successful Mean Step Latency (ms)", "{:.2f}", False),
             ("success_avg_cumulative_latency_ms", "(d) Successful Cumulative Latency (ms)", "{:.1f}", False),
             ("sle_swse_x100", "(e) SLE x 100 (%)", "{:.2f}", True),
             ("lcsr_120_pct", "(f) LCSR@120ms (%)", "{:.2f}", True)]
    fig, axes = plt.subplots(2, 3, figsize=(20, 15.5))
    fig.suptitle("Figure 4. All 13 K11-A strategies: Val-Seen 2498-task closed-loop comparison", fontsize=15, y=1.005)
    src = []
    colors = []
    labels = []
    for k in order:
        r = by[k]
        labels.append(r["display_name"])
        colors.append(
            COL["orig_ppo"] if k == "orig_ppo" else COL[k] if k in ("A", "B", "C") else
            COL["fixed"] if r["category"] == "fixed" else COL["other_drl"])
    for ax, (metric, title, fmt, pct) in zip(axes.flat, specs):
        vals = [fnum(by[k].get(metric)) for k in order]
        # sort descending for readability
        idx = sorted(range(len(order)), key=lambda i: (-1e18 if not math.isfinite(vals[i]) else vals[i]), reverse=True)
        ys = [labels[i] for i in idx]
        vs = [vals[i] for i in idx]
        cs = [colors[i] for i in idx]
        bars = ax.barh(range(len(idx)), vs, color=cs, edgecolor=DARK, lw=0.45, height=0.72)
        for b, v in zip(bars, vs):
            if math.isfinite(v):
                ax.text(v, b.get_y() + b.get_height() / 2, " " + fmt.format(v) + ("%" if pct else ""),
                        va="center", ha="left", fontsize=7.4)
        ax.set_yticks(range(len(idx))); ax.set_yticklabels(ys, fontsize=8.2)
        ax.invert_yaxis(); ax.set_title(title); ax.set_xlabel(metric)
        ax.set_xlim(0, max([v for v in vs if math.isfinite(v)] + [1e-9]) * 1.22)
        ax.grid(axis="x")
        for k in order:
            src.append({"metric": metric, "strategy_key": k, "display_name": by[k]["display_name"],
                        "category": by[k]["category"], "value": by[k].get(metric)})
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=COL["orig_ppo"], label="Original PPO"),
               Patch(facecolor=COL["A"], label="Improved PPO-A"),
               Patch(facecolor=COL["B"], label="Improved PPO-B"),
               Patch(facecolor=COL["C"], label="Improved PPO-C"),
               Patch(facecolor=COL["other_drl"], label="Other K11-A DRL"),
               Patch(facecolor=COL["fixed"], label="Fixed policy")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.012))
    fig.tight_layout(rect=[0, 0.025, 1, 0.99])
    m = save(fig, "fig4_all_13_strategies_val_seen")
    write_source("fig4_all_13_strategies_val_seen_source.csv", src)
    return m


def fig5():
    rows = read_csv(DATA / "mechanism_diagnostics_dev300_selected.csv")
    by = {r["variant_key"]: r for r in rows}
    keys = ["baseline", "A", "B", "C"]
    labs = ["Original PPO", "PPO-A", "PPO-B", "PPO-C"]
    cols = [COL["orig_ppo"], COL["A"], COL["B"], COL["C"]]
    specs = [("same_expert_min_latency_hit_rate", "(a) Same-expert min-latency hit rate", "Hit rate", 100.0, "{:.2f}%"),
             ("same_expert_latency_regret_ms", "(b) Same-expert latency regret", "Mean regret (ms)", 1.0, "{:.2f}"),
             ("dominance_violation_rate", "(c) Physical dominance violation", "Violation rate", 100.0, "{:.2f}%"),
             ("policy_entropy_mean", "(d) Policy entropy", "Entropy (nats)", 1.0, "{:.3f}"),
             ("critic_explained_variance", "(e) Critic explained variance", "EV", 1.0, "{:.3f}"),
             ("critic_value_mae", "(f) Critic value prediction MAE", "MAE (return units)", 1.0, "{:.4f}")]
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.2))
    fig.suptitle("Figure 5. Improvement mechanism diagnostics on selected checkpoints (Dev-300 deterministic, same-caliber)",
                 fontsize=13.5, y=1.01)
    src = []
    for ax, (metric, title, ylab, scale, fmt) in zip(axes.flat, specs):
        vals = []
        for k in keys:
            v = fnum(by[k].get(metric))
            vals.append(v * scale if math.isfinite(v) else np.nan)
        bars = ax.bar(labs, vals, color=cols, edgecolor=DARK, lw=0.6, width=0.64)
        for b, v in zip(bars, vals):
            if math.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=8.2)
        ax.set_title(title); ax.set_ylabel(ylab); ax.grid(axis="y")
        finite = [v for v in vals if math.isfinite(v)]
        if finite:
            lo = min(0.0, min(finite)) if metric == "critic_explained_variance" else 0.0
            hi = max(finite)
            span = max(hi - lo, 1e-6)
            ax.set_ylim(lo - (0.15 * span if lo < 0 else 0), hi + 0.18 * span)
            if lo < 0:
                ax.axhline(0, color=DARK, lw=0.7)
        for k in keys:
            src.append({"metric": metric, "variant_key": k, "value": by[k].get(metric)})
    fig.tight_layout()
    m = save(fig, "fig5_improvement_diagnostics")
    write_source("fig5_improvement_diagnostics_source.csv", src)
    return m


def _curve(rs, field):
    xs = [int(r["episode"]) for r in rs]
    ys = np.asarray([fnum(r.get(field)) for r in rs], float)
    return xs, ys


def fig6():
    rows = read_csv(DATA / "training_m100_curves.csv")
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 10.0))
    fig.suptitle("Figure 6. Method-specific training diagnostics (M100 window, 0-6000 episodes)", fontsize=14, y=1.01)
    src = []
    # (a) A physical losses
    ax = axes[0, 0]
    for key, field, lab, col, ls in [("A", "physical_ranking_loss_m100", "Physical ranking loss L_phy", COL["A"], "-"),
                                      ("A", "weighted_physical_loss_m100", "Weighted loss eta_phy*L_phy", "#8c510a", "--")]:
        rs = sorted([r for r in rows if r["variant_key"] == key], key=lambda r: int(r["episode"]))
        xs, ys = _curve(rs, field)
        ax.plot(xs, ys, color=col, lw=1.35, ls=ls, label=lab)
        for r in rs:
            src.append({"panel": "a", "variant_key": key, "episode": r["episode"], "series": field, "value": r.get(field)})
    ax.set_title("(a) PPO-A physical auxiliary losses"); ax.set_xlabel("Episode"); ax.set_ylabel("Loss value")
    ax.legend(frameon=False, fontsize=7.8); ax.set_xlim(0, 6000)
    # (b) A hit rate / dominance violation
    ax = axes[0, 1]
    for field, lab, col in [("same_expert_min_latency_hit_rate_m100", "Same-expert min-latency hit rate", COL["success"]),
                            ("dominance_violation_rate_m100", "Dominance violation rate", COL["conflict"])]:
        rs = sorted([r for r in rows if r["variant_key"] == "A"], key=lambda r: int(r["episode"]))
        xs, ys = _curve(rs, field)
        ax.plot(xs, ys * 100.0, color=col, lw=1.35, label=lab)
        for r in rs:
            src.append({"panel": "b", "variant_key": "A", "episode": r["episode"], "series": field, "value": r.get(field)})
    ax.set_title("(b) PPO-A same-expert hit & dominance violation"); ax.set_xlabel("Episode")
    ax.set_ylabel("Rate (%)"); ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=7.8); ax.set_xlim(0, 6000)
    # (c) B residual norms
    ax = axes[0, 2]
    for field, lab, col, ls in [("residual_logit_norm_m100", "Residual logit norm", COL["B"], "-"),
                                ("centered_residual_logit_norm_m100", "Centered residual logit norm", "#006d2c", "--")]:
        rs = sorted([r for r in rows if r["variant_key"] == "B"], key=lambda r: int(r["episode"]))
        xs, ys = _curve(rs, field)
        ax.plot(xs, ys, color=col, lw=1.35, ls=ls, label=lab)
        for r in rs:
            src.append({"panel": "c", "variant_key": "B", "episode": r["episode"], "series": field, "value": r.get(field)})
    ax.set_title("(c) PPO-B residual logit magnitude"); ax.set_xlabel("Episode"); ax.set_ylabel("L2 norm")
    ax.legend(frameon=False, fontsize=7.8); ax.set_xlim(0, 6000)
    # (d) B prior agreement/correction + KL annotation
    ax = axes[1, 0]
    for field, lab, col in [("ppo_raga_action_agreement_rate_m100", "Sampled action vs RAGA-SR agreement", "#006d2c"),
                            ("prior_correction_rate_m100", "Prior correction rate (1-agreement)", "#6a51a3")]:
        rs = sorted([r for r in rows if r["variant_key"] == "B"], key=lambda r: int(r["episode"]))
        xs, ys = _curve(rs, field)
        ax.plot(xs, ys * 100.0, color=col, lw=1.35, label=lab)
        for r in rs:
            src.append({"panel": "d", "variant_key": "B", "episode": r["episode"], "series": field, "value": r.get(field)})
    rs = sorted([r for r in rows if r["variant_key"] == "B"], key=lambda r: int(r["episode"]))
    xs, ys = _curve(rs, "prior_policy_entropy_m100")
    ax.plot(xs, ys, color=DARK, lw=1.0, ls=":", label="Prior policy entropy (nats)")
    for r in rs:
        src.append({"panel": "d", "variant_key": "B", "episode": r["episode"], "series": "prior_policy_entropy_m100", "value": r.get("prior_policy_entropy_m100")})
    ax.set_title("(d) PPO-B prior agreement / correction / entropy"); ax.set_xlabel("Episode")
    ax.set_ylabel("Percent or entropy (nats)"); ax.legend(frameon=False, fontsize=7.2); ax.set_xlim(0, 6000)
    # (e) C value losses
    ax = axes[1, 1]
    for field, lab, col, ls in [("success_value_loss_m100", "Success Critic MSE", COL["success"], "-"),
                                ("latency_value_loss_m100", "Latency Critic MSE", COL["latency"], "-"),
                                ("combined_value_loss_m100", "Combined value MSE = 0.5*(S+L)", COL["C"], "--")]:
        rs = sorted([r for r in rows if r["variant_key"] == "C"], key=lambda r: int(r["episode"]))
        xs, ys = _curve(rs, field)
        ax.plot(xs, ys, color=col, lw=1.35, ls=ls, label=lab)
        for r in rs:
            src.append({"panel": "e", "variant_key": "C", "episode": r["episode"], "series": field, "value": r.get(field)})
    ax.set_title("(e) PPO-C dual-critic value losses"); ax.set_xlabel("Episode"); ax.set_ylabel("MSE")
    ax.set_yscale("log"); ax.legend(frameon=False, fontsize=7.6); ax.set_xlim(0, 6000)
    # (f) C explained variance
    ax = axes[1, 2]
    for field, lab, col, ls in [("success_explained_variance_m100", "Success Critic EV", COL["success"], "-"),
                                ("latency_explained_variance_m100", "Latency Critic EV", COL["latency"], "-"),
                                ("combined_explained_variance_m100", "Combined Critic EV", COL["C"], "--")]:
        rs = sorted([r for r in rows if r["variant_key"] == "C"], key=lambda r: int(r["episode"]))
        xs, ys = _curve(rs, field)
        ax.plot(xs, ys, color=col, lw=1.35, ls=ls, label=lab)
        for r in rs:
            src.append({"panel": "f", "variant_key": "C", "episode": r["episode"], "series": field, "value": r.get(field)})
    ax.set_title("(f) PPO-C success/latency/combined value EV"); ax.set_xlabel("Episode"); ax.set_ylabel("Explained variance")
    ax.axhline(0, color=DARK, lw=0.6); ax.legend(frameon=False, fontsize=7.6); ax.set_xlim(0, 6000)
    fig.tight_layout()
    m = save(fig, "fig6_method_specific_diagnostics")
    write_source("fig6_method_specific_diagnostics_source.csv", src)
    return m


def fig7():
    rows = read_csv(DATA / "val_seen_all_metrics.csv")
    boundary = read_csv(DATA / "fixed_mixture_boundary.csv")
    fig, ax = plt.subplots(figsize=(12.5, 8.2))
    fig.suptitle("Figure 7. Val-Seen success rate vs successful single-step latency (all 13 strategies + 3-fixed mixture boundary)",
                 fontsize=12.5, y=1.01)
    # boundary
    bx = [fnum(r["l_succ_mix_ms"]) for r in boundary]
    by = [fnum(r["sr_mix"]) * 100.0 for r in boundary]
    ax.plot(bx, by, color=GRID, lw=2.0, ls="--", label="Fixed-policy mixture boundary (3 fixed, theoretical)", zorder=1)
    src = [{"kind": "mixture_boundary", "strategy_key": "mix", "display_name": "Mixture boundary",
            "l_succ_ms": fnum(r["l_succ_mix_ms"]), "sr_pct": fnum(r["sr_mix"]) * 100.0,
            "category": "fixed_mixture"} for r in boundary]
    for r in rows:
        key = r["strategy_key"]; x = fnum(r["success_avg_single_step_latency_ms"]); y = fnum(r["sr"]) * 100.0
        cat = r["category"]
        col = COL[key] if key in ("orig_ppo", "A", "B", "C") else (COL["fixed"] if cat == "fixed" else COL["other_drl"])
        mk = {"orig_ppo": "o", "A": "s", "B": "^", "C": "D"}.get(key, "P" if cat == "fixed" else "x")
        sz = 110 if key in ("orig_ppo", "A", "B", "C") else (70 if cat == "fixed" else 55)
        if mk == "x":
            ax.scatter([x], [y], s=sz, color=col, marker=mk, linewidth=0.8, zorder=4)
        else:
            ax.scatter([x], [y], s=sz, color=col, marker=mk, edgecolor=DARK if key in ("orig_ppo", "A", "B", "C") else "white",
                       linewidth=0.8, zorder=4)
        dx = 5 if key != "B" else -52
        dy = 5 if key not in ("C",) else -16
        ax.annotate(r["display_name"], xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.8 if key not in ("A", "B", "C", "orig_ppo") else 8.6,
                    color=col if key in ("orig_ppo", "A", "B", "C") else DARK,
                    fontweight="bold" if key in ("orig_ppo", "A", "B", "C") else "normal")
        src.append({"kind": "strategy", "strategy_key": key, "display_name": r["display_name"],
                    "l_succ_ms": x, "sr_pct": y, "category": cat})
    # arrows original -> improved
    byk = {r["strategy_key"]: r for r in rows}
    bx0 = fnum(byk["orig_ppo"]["success_avg_single_step_latency_ms"]); by0 = fnum(byk["orig_ppo"]["sr"]) * 100.0
    for key in ("A", "B", "C"):
        x1 = fnum(byk[key]["success_avg_single_step_latency_ms"]); y1 = fnum(byk[key]["sr"]) * 100.0
        ax.annotate("", xy=(x1, y1), xytext=(bx0, by0),
                    arrowprops=dict(arrowstyle="->", color=COL[key], lw=1.2, alpha=0.75, shrinkA=7, shrinkB=7))
    ax.set_xlabel("Successful mean step latency (ms) [lower is better]")
    ax.set_ylabel("Navigation success rate (%) [higher is better]")
    ax.grid(True)
    ax.legend(frameon=False, loc="lower right", fontsize=8.2)
    fig.tight_layout()
    m = save(fig, "fig7_sr_latency_tradeoff_13_strategies")
    write_source("fig7_sr_latency_tradeoff_source.csv", src)
    return m


def fig8():
    rows = read_csv(DATA / "dev300_all_candidates.csv")
    fig, ax = plt.subplots(figsize=(13.0, 6.8))
    fig.suptitle("Figure 8. Dev-300 C1 checkpoint screening: four PPO variants (11 candidates, 300 tasks each)", fontsize=12.5, y=1.01)
    src = []
    for key in ("orig_ppo", "A", "B", "C"):
        rs = sorted([r for r in rows if r["variant_key"] == key], key=lambda r: int(r["episode"]))
        xs = [int(r["episode"]) for r in rs]
        ys = [fnum(r.get("dev300_avg_reward")) for r in rs]
        col = COL[key]
        ax.plot(xs, ys, marker={"orig_ppo": "o", "A": "s", "B": "^", "C": "D"}[key], lw=1.7, ms=5.5,
                color=col, label=LAB4[key])
        sel = [r for r in rs if str(r.get("is_selected_c1")).lower() == "true"]
        if sel:
            s = sel[0]
            x = int(s["episode"]); y = fnum(s.get("dev300_avg_reward"))
            ax.scatter([x], [y], s=230, marker="*", color=col, edgecolor=DARK, linewidth=0.7, zorder=5)
            ax.annotate(f"C1 ep{x}\n{y:.5f}", xy=(x, y), xytext=(6, 8 if key != "C" else -26),
                        textcoords="offset points", fontsize=7.6, color=col)
        for r in rs:
            src.append({"variant_key": key, "variant_label": LAB4[key], "episode": r["episode"],
                        "dev300_avg_reward": r.get("dev300_avg_reward"), "dev300_sr": r.get("dev300_sr"),
                        "dev300_l_succ_ms": r.get("dev300_success_avg_single_step_latency_ms"),
                        "is_selected_c1": r.get("is_selected_c1")})
    ax.set_xlabel("Checkpoint episode"); ax.set_ylabel("Dev-300 mean original K10-A reward")
    ax.set_xticks([1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000])
    ax.grid(True); ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    m = save(fig, "fig8_dev300_checkpoint_screening")
    write_source("fig8_dev300_checkpoint_screening_source.csv", src)
    return m


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "training_only"], default="full")
    args = ap.parse_args()
    funcs = [fig1, fig2, fig6] if args.mode == "training_only" else [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8]
    manifest = {"schema": "k11a_ppo_improvement_plots_manifest_v1", "generated_at": ic.now_bjt(),
                "mode": args.mode, "dpi": DPI, "figures": []}
    for i, fn in enumerate(funcs, start=1):
        m = fn(); m["figure"] = i; manifest["figures"].append(m)
        print(f"figure {i} {m['file_stem']} ok", flush=True)
    manifest["source_csv_count"] = len(list(SRC.glob("*.csv")))
    ic.write_json_atomic(PLOTS / "plots_manifest.json", manifest)
    ic.write_json_atomic(DATA / "plots_done.json", {"time": ic.now_bjt(), "ok": True,
                                                    "mode": args.mode, "figures": len(manifest["figures"])})
    print(json.dumps({"ok": True, "mode": args.mode, "figures": [f["file_stem"] for f in manifest["figures"]],
                      "source_csv_count": manifest["source_csv_count"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
