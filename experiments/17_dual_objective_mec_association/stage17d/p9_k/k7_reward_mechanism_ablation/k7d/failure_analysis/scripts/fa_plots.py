#!/usr/bin/env python3
"""Generate Figures 1-6 (PNG >=300 dpi + PDF) for K7-D-Failure-Analysis."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fa_common as C  # noqa: E402

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
DPI = 300


def read_csv_dicts(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fval(s):
    if s is None or s == "":
        return None
    try:
        return float(s)
    except Exception:
        return None


def save_fig(fig, stem):
    C.PLOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.PLOTS / f"{stem}.png", dpi=DPI, bbox_inches="tight")
    fig.savefig(C.PLOTS / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("SAVED", stem, flush=True)


def fig1():
    rows = read_csv_dicts(C.DATA / "fig1_m100_source_data.csv")
    by = defaultdict(list)
    for r in rows:
        by[r["algo"]].append(r)
    panels = [
        ("mean_D_success_ms", "Success: Mean Cumulative Latency (ms)"),
        ("mean_D_failure_ms", "Failure: Mean Cumulative Latency (ms)"),
        ("mean_service_count_success", "Success: Mean Effective Service Count"),
        ("mean_service_count_failure", "Failure: Mean Effective Service Count"),
        ("single_step_latency_success_ratio_ms", "Success: Mean Single-step Latency (ms)"),
        ("single_step_latency_failure_ratio_ms", "Failure: Mean Single-step Latency (ms)"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
    for ax, (key, title) in zip(axes.ravel(), panels):
        for algo in C.DRL:
            rs = sorted(by[algo], key=lambda r: int(float(r["window_end"])))
            xs = [int(float(r["window_end"])) for r in rs]
            ys = [fval(r[key]) for r in rs]
            ax.plot(xs, ys, color=C.COL[algo], lw=1.4, label=algo)
        ax.set_title(title)
        ax.set_xlim(1, 5000)
        ax.set_xlabel("Episode (trailing 100-episode M100 window end)")
        ax.grid(True, alpha=0.25)
    axes[0, 0].set_ylabel("ms")
    axes[1, 0].set_ylabel("service count / task")
    axes[2, 0].set_ylabel("ms / service")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("K7-D Training: Success vs Failure Conditional Metrics (M100, 5 DRL algorithms)",
                 y=1.035, fontsize=12)
    fig.text(0.5, -0.005,
             "Each point: trailing window of 100 consecutive episodes; conditional means use only tasks of the indicated outcome in that window "
             "(not 100 tasks); per-window n_success/n_failure saved in source data.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.015, 1, 0.985])
    save_fig(fig, "K7D_FAILURE_FIG1_TRAIN_SUCCESS_FAILURE_M100")


def fig2():
    rows = read_csv_dicts(C.DATA / "fig2_source_data.csv")
    panels = ["overall_3factor", "within_success", "within_failure"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
    # overall
    ax = axes[0]
    d = [r for r in rows if r["panel"] == "overall_3factor"]
    factors = [("success_latency", "Success-task latency change", "#2a78d6"),
               ("failure_latency", "Failure-task latency change", "#eb6834"),
               ("SR_composition", "SR composition change (Shapley)", "#8e44ad")]
    x = np.arange(len(C.DRL))
    width = 0.24
    for i, (fac, lab, col) in enumerate(factors):
        vals = []
        for a in C.DRL:
            r = next(rr for rr in d if rr["algo"] == a and rr["factor"] == fac)
            vals.append(fval(r["contribution_ms"]))
        b = ax.bar(x + (i - 1) * width, vals, width, color=col, label=lab, edgecolor="white", linewidth=0.5)
        for rect, v in zip(b, vals):
            if v is not None:
                va = "bottom" if v >= 0 else "top"
                ax.text(rect.get_x() + rect.get_width() / 2, v, f"{v:+,.0f}",
                        ha="center", va=va, fontsize=6.5, rotation=90)
    totals = []
    for a in C.DRL:
        r = next(rr for rr in d if rr["algo"] == a and rr["factor"] == "success_latency")
        totals.append(fval(r["total_delta_ms"]))
    ax.scatter(x, totals, color="black", marker="D", s=34, zorder=5, label="Total ΔD_all")
    for xi, t in zip(x, totals):
        ax.annotate(f"{t:+.0f}", (xi, t), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=7, fontweight="bold")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(C.DRL)
    ax.set_title("(a) Overall ΔD_all symmetric 3-factor decomposition")
    ax.set_ylabel("Contribution to late − early D (ms)")
    ax.legend(fontsize=7, loc="best")
    # within success/failure
    for ax, panel, title in ((axes[1], "within_success", "(b) Within success: 2-factor"),
                             (axes[2], "within_failure", "(c) Within failure: 2-factor")):
        d = [r for r in rows if r["panel"] == panel]
        w = 0.32
        for i, (fac, lab, col) in enumerate((
                ("service_count", "Mean service-count change", "#54a24b"),
                ("per_service_latency", "Per-service-latency change", "#e45756"))):
            vals = []
            for a in C.DRL:
                r = next(rr for rr in d if rr["algo"] == a and rr["factor"] == fac)
                vals.append(fval(r["contribution_ms"]))
            b = ax.bar(x + (i - 0.5) * w, vals, w, color=col, label=lab, edgecolor="white", linewidth=0.5)
            for rect, v in zip(b, vals):
                if v is not None:
                    va = "bottom" if v >= 0 else "top"
                    ax.text(rect.get_x() + rect.get_width() / 2, v, f"{v:+,.0f}",
                            ha="center", va=va, fontsize=6.5, rotation=90)
        totals = []
        for a in C.DRL:
            r = next(rr for rr in d if rr["algo"] == a and rr["factor"] == "service_count")
            totals.append(fval(r["total_delta_ms"]))
        ax.scatter(x, totals, color="black", marker="D", s=34, zorder=5, label="Total ΔD_category")
        for xi, t in zip(x, totals):
            ax.annotate(f"{t:+.0f}", (xi, t), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=7, fontweight="bold")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(C.DRL)
        ax.set_title(title)
        ax.set_ylabel("Contribution (ms)")
        ax.legend(fontsize=7, loc="best")
    fig.suptitle("K7-D Latency Change Decomposition: Episodes 1–500 vs 4501–5000 (symmetric Shapley, exact additive)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, "K7D_FAILURE_FIG2_LATENCY_DECOMPOSITION")


def fig_val(split, fig_no):
    fn = "fig3_val_seen_source_data.csv" if split == "val_seen" else "fig4_val_unseen_source_data.csv"
    rows = read_csv_dicts(C.DATA / fn)
    by = {r["method"]: r for r in rows}
    metrics = [
        ("D", "Mean Cumulative Latency (ms)", "D_{0}_ms", "{:.0f}"),
        ("sc", "Mean Effective Service Count", "service_count_{0}_mean", "{:.1f}"),
        ("lat", "Mean Single-step Latency (ms/service)", "single_step_latency_{0}_ratio_ms", "{:.1f}"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(17, 8.6))
    x = np.arange(len(C.TEN))
    for row_i, outcome in enumerate(("success", "failure")):
        for col_i, (_, title, keytpl, vfmt) in enumerate(metrics):
            ax = axes[row_i, col_i]
            key = keytpl.format(outcome)
            vals = [fval(by[m][key]) for m in C.TEN]
            colors = [C.COL[m] for m in C.TEN]
            hatches = [C.HATCH.get("DRL" if m in C.DRL else m, "") for m in C.TEN]
            bars = ax.bar(x, vals, color=colors, edgecolor="#333333", linewidth=0.5)
            for rect, h in zip(bars, hatches):
                rect.set_hatch(h)
            for xi, v in zip(x, vals):
                if v is not None:
                    ax.text(xi, v, vfmt.format(v), ha="center", va="bottom", fontsize=6.6, rotation=90)
            ax.set_xticks(x); ax.set_xticklabels(C.TEN, rotation=35, ha="right")
            ax.set_title(f"{outcome.capitalize()} tasks: {title}")
            ax.margins(y=0.16)
            if col_i == 0:
                ax.set_ylabel("ms" if row_i == 0 else "ms")
            if col_i == 1:
                ax.set_ylabel("service count / task")
            if col_i == 2:
                ax.set_ylabel("ms / service")
    fig.suptitle(f"K7-D {'Val-Seen' if split=='val_seen' else 'Val-Unseen'} Formal Closed-loop: "
                 f"Success vs Failure Conditional Metrics (10 methods)", fontsize=12)
    fig.text(0.5, -0.01,
             "Single-step latency = sum(cumulative service latency) / sum(effective service count) within category; "
             "conditional means use only tasks of that outcome. Source data: data/" + fn,
             ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    save_fig(fig, f"K7D_FAILURE_FIG{fig_no}_{split.upper()}_SUCCESS_FAILURE")


def fig5():
    rows = read_csv_dicts(C.DATA / "fig5_source_data.csv")
    # index split, drl, fixed
    idx = {(r["split"], r["drl_method"], r["fixed_method"]): r for r in rows}
    pairs = [(d, f) for d in C.DRL for f in C.FIXED_PAIR]
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    metrics = [("D", "drl_mean_D_ms", "fixed_mean_D_ms", "avg_D_ms", "Mean Cumulative Latency (ms)", "{:.0f}"),
               ("lat", "drl_single_step_latency_ratio_ms", "fixed_single_step_latency_ratio_ms",
                "step_latency_ms", "Mean Single-step Latency (ms/service)", "{:.1f}")]
    for ri, split in enumerate(("val_seen", "val_unseen")):
        for ci, (_, dk, fk, _, ylab, vfmt) in enumerate(metrics):
            ax = axes[ri, ci]
            x = np.arange(len(pairs))
            w = 0.36
            drl_vals, fix_vals, drl_cols, fix_cols, hatches_f = [], [], [], [], []
            for d, f in pairs:
                r = idx[(split, d, f)]
                drl_vals.append(fval(r[dk])); fix_vals.append(fval(r[fk]))
                drl_cols.append(C.COL[d]); fix_cols.append(C.COL[f])
            b1 = ax.bar(x - w / 2, drl_vals, w, color=drl_cols, edgecolor="white", linewidth=0.5, label="DRL")
            fbars = ax.bar(x + w / 2, fix_vals, w, color=fix_cols, edgecolor="#333333", linewidth=0.5, label="Fixed")
            for rect, (d, f) in zip(fbars, pairs):
                rect.set_hatch(C.HATCH.get(f, ""))
            for xi, (v1, v2) in enumerate(zip(drl_vals, fix_vals)):
                if v1 is not None:
                    ax.text(xi - w / 2, v1, vfmt.format(v1), ha="center", va="bottom", fontsize=5.8, rotation=90)
                if v2 is not None:
                    ax.text(xi + w / 2, v2, vfmt.format(v2), ha="center", va="bottom", fontsize=5.8, rotation=90)
                r = idx[(split, pairs[xi][0], pairs[xi][1])]
                ax.text(xi, ax.get_ylim()[1] * 0.99, f"n={r['n_tasks']}", ha="center", va="top", fontsize=5.8)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{d}\nvs {('ML' if f=='Min-Latency' else 'W05-F1')}" for d, f in pairs],
                               fontsize=6.8)
            ax.set_title(f"{'Val-Seen' if split=='val_seen' else 'Val-Unseen'} both-success tasks: {ylab}")
            ax.set_ylabel(ylab)
            ax.margins(y=0.15)
    handles = [Patch(facecolor="white", edgecolor="#333333", label="DRL (left bar)"),
               Patch(facecolor="white", edgecolor="#333333", hatch="///", label="Fixed: Min-Latency"),
               Patch(facecolor="white", edgecolor="#333333", hatch="..", label="Fixed: Weighted05-F1")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("Paired Same-Success-Task Comparison: 5 DRL vs Min-Latency / Weighted05-F1 "
                 "(task IDs matched by unique task_id)", y=1.04, fontsize=12)
    fig.text(0.5, -0.01,
             "Only tasks where both strategies succeed are included; bars show category mean; n = paired successful tasks. "
             "Source: data/fig5_source_data.csv", ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    save_fig(fig, "K7D_FAILURE_FIG5_PAIRED_SUCCESS_LATENCY")


def fig6():
    raw = read_csv_dicts(C.DATA / "fig6_failure_task_rows.csv")
    datasets = ["train_early_E1_500", "train_late_E4501_5000", "val_seen", "val_unseen"]
    titles = ["Train E1–500", "Train E4501–5000", "Val-Seen (formal)", "Val-Unseen (formal)"]
    ftypes = [t for t in C.FAILURE_TYPES if any(r["failure_type"] == t for r in raw)]
    # include any unexpected types
    for t in sorted(set(r["failure_type"] for r in raw) - set(ftypes)):
        ftypes.append(t)
    fig, axes = plt.subplots(2, 4, figsize=(19, 9))
    for ci, (ds, ttl) in enumerate(zip(datasets, titles)):
        ax = axes[0, ci]
        # failure-type fractions per DRL
        frac = {m: [] for m in C.DRL}
        counts = {m: Counter() for m in C.DRL}
        for r in raw:
            if r["dataset"] == ds and r["method"] in C.DRL:
                counts[r["method"]][r["failure_type"]] += 1
        for m in C.DRL:
            tot = sum(counts[m].values()) or 1
            frac[m] = [counts[m].get(t, 0) / tot for t in ftypes]
        bottom = np.zeros(len(C.DRL))
        x = np.arange(len(C.DRL))
        for ti, t in enumerate(ftypes):
            vals = np.array([frac[m][ti] for m in C.DRL])
            ax.bar(x, vals, bottom=bottom, color=C.FAILURE_COL.get(t, "#7f7f7f"),
                   label=C.FAILURE_DISPLAY.get(t, t), edgecolor="white", linewidth=0.4)
            for xi, (b, v) in enumerate(zip(bottom, vals)):
                if v >= 0.08:
                    ax.text(xi, b + v / 2, f"{v*100:.0f}%", ha="center", va="center", fontsize=6.5, color="white")
            bottom += vals
        ax.set_xticks(x); ax.set_xticklabels(C.DRL, rotation=20)
        for lab in ax.get_xticklabels():
            if lab.get_text() in ("SAC", "TD3"):
                lab.set_fontweight("bold")
                lab.set_color(C.COL[lab.get_text()])
        ax.set_ylim(0, 1.0)
        ax.set_title(f"{ttl}: failure-type share")
        if ci == 0:
            ax.set_ylabel("Share among failed tasks")
        # bottom: failure termination steps boxplot
        axb = axes[1, ci]
        data = []
        for m in C.DRL:
            vals = [int(float(r["steps"])) for r in raw if r["dataset"] == ds and r["method"] == m]
            data.append(vals)
        bp = axb.boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                         medianprops=dict(color="black", lw=1.4))
        for patch, m in zip(bp["boxes"], C.DRL):
            patch.set_facecolor(C.COL[m])
            patch.set_alpha(0.65)
            if m in ("SAC", "TD3"):
                patch.set_edgecolor(C.COL[m])
                patch.set_linewidth(2.2)
        for i, m in enumerate(C.DRL):
            vals = data[i]
            if vals:
                med = float(np.median(vals))
                axb.text(i + 1, med, f"{med:.0f}", ha="center", va="bottom", fontsize=7)
        axb.set_xticks(range(1, len(C.DRL) + 1))
        axb.set_xticklabels(C.DRL, rotation=20)
        for lab in axb.get_xticklabels():
            if lab.get_text() in ("SAC", "TD3"):
                lab.set_fontweight("bold")
                lab.set_color(C.COL[lab.get_text()])
        axb.set_title(f"{ttl}: failure termination steps")
        axb.set_ylabel("Termination step")
        axb.set_ylim(0, 205)
    # legends
    handles = [Patch(facecolor=C.FAILURE_COL.get(t, "#7f7f7f"), label=C.FAILURE_DISPLAY.get(t, t))
               for t in ftypes]
    fig.legend(handles=handles, loc="upper center", ncol=len(ftypes), frameon=False,
               bbox_to_anchor=(0.5, 1.015))
    fig.suptitle("K7-D Failure Types and Failure Termination Steps: Training Early/Late and Formal Validation "
                 "(SAC/TD3 highlighted)", y=1.045, fontsize=12)
    fig.text(0.5, -0.005,
             "Top: failure-type fraction among failed tasks (DRL 5). Bottom: boxplots of termination step over failed tasks "
             "(median labeled; whiskers 1.5 IQR). Source: data/fig6_failure_task_rows.csv",
             ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.015, 1, 0.975])
    save_fig(fig, "K7D_FAILURE_FIG6_FAILURE_TYPE_TERMINATION")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "fig1", "fig2", "fig3", "fig4", "fig5", "fig6"], default="all")
    args = ap.parse_args()
    if args.stage in ("all", "fig1"):
        fig1()
    if args.stage in ("all", "fig2"):
        fig2()
    if args.stage in ("all", "fig3"):
        fig_val("val_seen", 3)
    if args.stage in ("all", "fig4"):
        fig_val("val_unseen", 4)
    if args.stage in ("all", "fig5"):
        fig5()
    if args.stage in ("all", "fig6"):
        fig6()
    print("PLOTS_DONE", args.stage, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
