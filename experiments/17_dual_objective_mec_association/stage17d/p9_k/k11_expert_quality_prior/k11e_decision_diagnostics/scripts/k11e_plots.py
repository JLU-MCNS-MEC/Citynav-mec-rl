#!/usr/bin/env python3
"""K11-E required figures 1-9: PNG 300dpi + PDF + source CSV, English labels."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11e_common as kd
ROOT = kd.ROOT; DATA = ROOT / "data"; PLOTS = ROOT / "plots"
(PLOTS / "data").mkdir(parents=True, exist_ok=True)
COLORS = {"dqn": "#1f77b4", "ddpg": "#8c564b", "td3": "#9467bd", "sac": "#ff7f0e", "ppo": "#2ca02c"}
DISPLAY = {"dqn": "DQN", "ddpg": "DDPG", "td3": "TD3", "sac": "SAC", "ppo": "PPO"}
ALGOS = ["dqn", "ddpg", "td3", "sac", "ppo"]
EXPERTS = ["small", "medium", "ts", "tm", "large"]
EXP_DISPLAY = {"small": "Small", "medium": "Medium", "ts": "Transformer-S", "tm": "Transformer-M", "large": "Large"}
PAIR_NODES = {"small": (0, 5), "medium": (1, 6), "ts": (2, 7), "tm": (3, 8), "large": (4, 9)}

def read_csv(p):
    with open(p, newline="") as f: return list(csv.DictReader(f))
def write_csv(p, rows):
    if not rows: Path(p).write_text(""); return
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
    fig.savefig(PLOTS / f"{name}.pdf", bbox_inches="tight"); plt.close(fig)


def load():
    summary = json.loads((DATA / "k11e_final_summary.json").read_text())
    node = read_csv(ROOT / "K11E_NODE_SELECTION.csv")
    conc = read_csv(ROOT / "K11E_ACTION_CONCENTRATION.csv")
    seml = read_csv(ROOT / "K11E_SEML_COMPARISON.csv")
    dual = read_csv(ROOT / "K11E_DUAL_LATENCY_ERRORS.csv")
    sens = read_csv(ROOT / "K11E_FEATURE_SENSITIVITY.csv")
    allm = read_csv(ROOT / "K11E_ALL_METRICS.csv")
    return summary, node, conc, seml, dual, sens, allm


def fig1(summary, node, conc, seml, dual, sens, allm):
    # build matrices [algo][node] for all / selection given feasible / all10 feasible
    mats = {}
    src = []
    for a in ALGOS:
        sel = [0.0]*10; sh_rate = [0.0]*10; all10 = [0.0]*10; feas_rate = [0.0]*10
        for r in node:
            if r["algorithm"] != a: continue
            i = int(r["node_index"]); st = r["stratum"]
            if st == "all":
                sel[i] = fv(r["selection_rate"]) or 0.0
                sh_rate[i] = fv(r["selected_over_feasible"]) or 0.0
                feas_rate[i] = fv(r["feasible_rate"]) or 0.0
            if st == "all10_feasible":
                all10[i] = fv(r["selection_rate"]) or 0.0
        mats[a] = {"actual_selection_share": sel, "selection_rate_given_feasible": sh_rate,
                   "selection_share_all10_feasible": all10, "feasible_rate": feas_rate}
    panels = [("actual_selection_share", "Actual Node Selection Share (all decision steps)", "Selection share (%)"),
              ("selection_rate_given_feasible", "Selection Rate Conditioned on Node Feasible", "Selected / feasible (%)"),
              ("selection_share_all10_feasible", "Node Selection Share when All 10 Nodes Feasible", "Selection share (%)")]
    fig, axes = plt.subplots(1, 3, figsize=(21, 5.2), constrained_layout=True)
    for ax, (key, title, cbl) in zip(axes, panels):
        M = np.asarray([mats[a][key] for a in ALGOS]) * 100.0
        vmax = max(1.0, float(np.nanmax(M)))
        im = ax.imshow(M, aspect="auto", cmap="Blues", vmin=0, vmax=vmax)
        ax.set_yticks(range(5)); ax.set_yticklabels([DISPLAY[a] for a in ALGOS], fontsize=9)
        ax.set_xticks(range(10)); ax.set_xticklabels([f"G{i+1}" for i in range(10)], fontsize=8.5)
        ax.set_title(title, fontsize=10.5)
        for i in range(5):
            for j in range(10):
                ax.text(j, i, f"{M[i,j]:.1f}%", ha="center", va="center", fontsize=7.3,
                        color=("white" if M[i,j] > 0.55 * vmax else "black"))
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label(cbl, fontsize=8)
        cb.ax.tick_params(labelsize=7)
        for i, a in enumerate(ALGOS):
            for j in range(10):
                row = {"panel": key, "algorithm": a, "node": f"G{j+1}", "value": mats[a][key][j]}
                if key == "actual_selection_share": row["feasible_rate"] = mats[a]["feasible_rate"][j]
                src.append(row)
    fig.suptitle("Figure 1. K11-A Five-DRL MEC Node Action Selection Heatmaps (Dev-300, baseline trajectories)", fontsize=13)
    savefig(fig, "fig1_mec_node_selection_heatmaps")
    write_csv(PLOTS / "data" / "fig1_source.csv", src)


def fig2(summary, node, conc, seml, dual, sens, allm):
    rows = []
    for a in ALGOS:
        se = summary["same_expert"][a]
        rows.append({"algorithm": a, "same_expert_min_selection_rate": se["same_expert_min_selection_rate"],
                     "mean_regret_ms": se["regret_comparable_stats_ms"]["mean"],
                     "p95_regret_ms": se["regret_comparable_stats_ms"]["p95"],
                     "comparable_steps": se["same_expert_comparable_steps"]})
    write_csv(PLOTS / "data" / "fig2_source.csv", rows)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    x = np.arange(5); cols = [COLORS[a] for a in ALGOS]; labels = [DISPLAY[a] for a in ALGOS]
    specs = [("same_expert_min_selection_rate", "Same-Expert Minimum-Latency Selection Rate", 100.0, "Rate (%)", "{:.1f}%"),
             ("mean_regret_ms", "Mean Same-Expert Latency Regret", 1.0, "Regret (ms)", "{:.2f}"),
             ("p95_regret_ms", "P95 Same-Expert Latency Regret", 1.0, "Regret (ms)", "{:.1f}")]
    for ax, (key, title, scale, ylab, fmt) in zip(axes, specs):
        vals = [fv(r[key]) * scale for r in rows]
        ax.bar(x, vals, color=cols, edgecolor="black", linewidth=0.5, width=0.68)
        ymax = max(vals) if max(vals) > 0 else 1.0; ax.set_ylim(0, ymax * 1.18)
        for xi, v in zip(x, vals): ax.text(xi, v + ymax * 0.015, fmt.format(v), ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9); ax.set_title(title, fontsize=10.5); ax.set_ylabel(ylab, fontsize=9); no_axes(ax)
    fig.suptitle("Figure 2. Same-Expert Node Selection Behavior (Dev-300 comparable decision steps)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); savefig(fig, "fig2_same_expert_node_selection_behavior")
    write_csv(PLOTS / "data" / "fig2_bonus_comparable_steps.csv", [{"algorithm": r["algorithm"], "comparable_steps": r["comparable_steps"]} for r in rows])


def fig3(summary, node, conc, seml, dual, sens, allm):
    # per expert x algo x node stats
    src = []
    # build node stats lookup
    ns = {}
    for r in node:
        if r["stratum"] != "all": continue
        ns[(r["algorithm"], int(r["node_index"]))] = r
    fig, axes = plt.subplots(5, 3, figsize=(18, 21))
    x = np.arange(5); w = 0.36
    for ri, e in enumerate(EXPERTS):
        i0, i1 = PAIR_NODES[e]
        # col0 selected counts, col1 faster ratio, col2 slower ratio
        for ci, (key, title, scale) in enumerate([
            ("selected_count", "Actual Selected Count", 1.0),
            ("selected_when_faster_ratio", "Selected when Faster than Same-Expert Peer", 100.0),
            ("selected_when_slower_ratio", "Selected when Slower than Same-Expert Peer", 100.0)]):
            ax = axes[ri, ci]
            v0 = [fv(ns[(a, i0)].get(key)) * scale if fv(ns[(a, i0)].get(key)) is not None else np.nan for a in ALGOS]
            v1 = [fv(ns[(a, i1)].get(key)) * scale if fv(ns[(a, i1)].get(key)) is not None else np.nan for a in ALGOS]
            ax.bar(x - w/2, v0, width=w, color=[COLORS[a] for a in ALGOS], alpha=1.0, edgecolor="black", linewidth=0.4, label=f"G{i0+1}")
            ax.bar(x + w/2, v1, width=w, color=[COLORS[a] for a in ALGOS], alpha=0.45, edgecolor="black", linewidth=0.4, hatch="//", label=f"G{i1+1}")
            ymax = np.nanmax([v0, v1]) if (not np.all(np.isnan(v0 + v1))) else 1.0
            if key == "selected_when_faster_ratio" or key == "selected_when_slower_ratio": ymax = 100.0
            ax.set_ylim(0, max(1.0, ymax * 1.18))
            for xi, v in zip(x, v0):
                if not np.isnan(v): ax.text(xi - w/2, v + (ymax * 1.18) * 0.01, f"{v:.0f}" if scale == 100 else f"{v:.0f}", ha="center", va="bottom", fontsize=6.2)
            for xi, v in zip(x, v1):
                if not np.isnan(v): ax.text(xi + w/2, v + (ymax * 1.18) * 0.01, f"{v:.0f}" if scale == 100 else f"{v:.0f}", ha="center", va="bottom", fontsize=6.2)
            ax.set_xticks(x); ax.set_xticklabels([DISPLAY[a] for a in ALGOS], fontsize=7.5, rotation=30,
                                                 color="black")
            ax.set_title(f"{EXP_DISPLAY[e]}: {title}" + (" (%)" if scale == 100 else ""), fontsize=9)
            no_axes(ax)
            if ci == 0 and ri == 0: ax.legend(fontsize=7, frameon=False, loc="upper right")
        # annotate comparable steps
        for ai, a in enumerate(ALGOS):
            se = summary["same_expert"][a]["by_expert"][e]
            src.append({"expert": e, "algorithm": a, "node_fast": f"G{i0+1}", "node_slow": f"G{i1+1}",
                        "comparable_steps_both_feasible": se["comparable_steps"],
                        "selected_count_node_fast": ns[(a, i0)]["selected_count"], "selected_count_node_slow": ns[(a, i1)]["selected_count"],
                        "faster_ratio_node_fast": ns[(a, i0)]["selected_when_faster_ratio"], "faster_ratio_node_slow": ns[(a, i1)]["selected_when_faster_ratio"],
                        "slower_ratio_node_fast": ns[(a, i0)]["selected_when_slower_ratio"], "slower_ratio_node_slow": ns[(a, i1)]["selected_when_slower_ratio"],
                        "selected_steps_expert": se["selected_steps"], "selected_min_rate_expert": se["selected_min_rate_when_comparable"]})
    fig.suptitle("Figure 3. Same-Expert Node Selection Preference by Expert Type (Dev-300; pairs G1-G6, G2-G7, G3-G8, G4-G9, G5-G10)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97]); savefig(fig, "fig3_same_expert_node_preference")
    write_csv(PLOTS / "data" / "fig3_source.csv", src)


def fig4(summary, node, conc, seml, dual, sens, allm):
    rows = []
    for a in ALGOS:
        c = summary["action_concentration"][a]
        rows.append({"algorithm": a, "top1_node_share": c["top1_node_share"], "top4_node_share": c["top4_node_share"],
                     "empirical_H_norm": c["empirical_H_norm"], "effective_actions_expH": c["effective_actions_expH"],
                     "top2_node_share": c["top2_node_share"], "HHI": c["HHI"]})
    write_csv(PLOTS / "data" / "fig4_source.csv", rows)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9)); x = np.arange(5)
    panels = [("top1_node_share", "Top-1 Node Selection Share", 100.0, "%", "{:.1f}%"),
              ("top4_node_share", "Top-4 Node Cumulative Selection Share", 100.0, "%", "{:.1f}%"),
              ("empirical_H_norm", "Normalized Empirical Action Entropy H/log(10)", 1.0, "H_norm", "{:.3f}"),
              ("effective_actions_expH", "Effective Number of Actions exp(H)", 1.0, "N_eff", "{:.2f}")]
    for ax, (key, title, scale, ylab, fmt) in zip(axes.flatten(), panels):
        vals = [fv(r[key]) * scale for r in rows]
        ax.bar(x, vals, color=[COLORS[a] for a in ALGOS], edgecolor="black", linewidth=0.5, width=0.66)
        ymax = max(vals) if max(vals) > 0 else 1.0
        if key == "empirical_H_norm": ymax = 1.0
        if key == "top4_node_share" or key == "top1_node_share": ymax = 100.0 if key == "top4_node_share" else max(vals) * 1.2
        ax.set_ylim(0, ymax * 1.16)
        for xi, v in zip(x, vals): ax.text(xi, v + ymax * 1.16 * 0.012, fmt.format(v), ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels([DISPLAY[a] for a in ALGOS], fontsize=9)
        ax.set_title(title, fontsize=10.5); ax.set_ylabel(ylab, fontsize=9); no_axes(ax)
    fig.suptitle("Figure 4. Action Concentration Metrics (Dev-300 baseline decisions)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); savefig(fig, "fig4_action_concentration")


def fig5(summary, node, conc, seml, dual, sens, allm):
    # scatter pooled sample; diff hist sample; error vs distance bins; min agreement bar
    scatter_rows = []
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax = axes[0, 0]
    for a in ALGOS:
        npz = np.load(DATA / f"partial_{a}_arrays.npz")
        ds = npz["dual_sample"]
        if len(ds):
            ax.scatter(ds[:, 0], ds[:, 1], s=4, alpha=0.22, color=COLORS[a], label=DISPLAY[a], rasterized=True)
            idx = np.linspace(0, len(ds) - 1, min(400, len(ds))).astype(int)
            for k in idx:
                scatter_rows.append({"algorithm": a, "old_e2e_latency_ms": ds[k, 0], "new_actual_coll_latency_ms": ds[k, 1],
                                     "old_comm_ms": ds[k, 2], "new_comm_ms": ds[k, 3], "distance_m": ds[k, 4]})
    lim_lo = min(fv(r["old_e2e_latency_ms"]) for r in scatter_rows); lim_hi = max(max(fv(r["old_e2e_latency_ms"]), fv(r["new_actual_coll_latency_ms"])) for r in scatter_rows)
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color="black", linestyle="--", linewidth=1.2, label="y = x")
    ax.set_xlabel("Legacy State16 E2E Latency (ms)"); ax.set_ylabel("Stage17 Actual Candidate Service Latency (ms)")
    ax.set_title("Historical vs Actual Latency (sampled candidates)", fontsize=10.5); ax.legend(fontsize=7, frameon=False, markerscale=2.5, loc="upper left"); no_axes(ax)
    write_csv(PLOTS / "data" / "fig5_scatter_source.csv", scatter_rows)
    # difference histogram
    ax = axes[0, 1]; hist_rows = []
    bins = np.linspace(-300, 300, 61)
    for a in ALGOS:
        npz = np.load(DATA / f"partial_{a}_arrays.npz"); e = npz["dual_err_e2e_sample"]
        if len(e):
            h, edges = np.histogram(e, bins=bins, density=True)
            centers = (edges[:-1] + edges[1:]) / 2.0
            ax.plot(centers, h, color=COLORS[a], linewidth=1.5, label=DISPLAY[a])
            for c, v in zip(centers, h): hist_rows.append({"algorithm": a, "bin_center_ms": float(c), "density": float(v)})
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Legacy E2E − Actual Service Latency (ms)"); ax.set_ylabel("Density")
    ax.set_title("Latency Difference Distribution (Old E2E − New Service)", fontsize=10.5); ax.legend(fontsize=8, frameon=False); no_axes(ax)
    write_csv(PLOTS / "data" / "fig5_diff_hist_source.csv", hist_rows)
    # error vs distance bins
    ax = axes[1, 0]; dist_rows = []
    for a in ALGOS:
        rows = [r for r in dual if r["algorithm"] == a and r["row_type"] == "grouped" and r["group_dim"] == "distance_bin_50m"]
        def bin_lo(r):
            try: return float(r["group_value"].split("-")[0].replace("m", ""))
            except Exception: return 0.0
        rows.sort(key=bin_lo)
        xs = [bin_lo(r) for r in rows]; ys = [fv(r["mae_old_e2e_new_coll"]) for r in rows]
        ax.plot(xs, ys, marker="o", markersize=5, color=COLORS[a], linewidth=1.6, label=DISPLAY[a])
        for r in rows: dist_rows.append({"algorithm": a, "distance_bin": r["group_value"], "distance_bin_lower_m": bin_lo(r),
                                         "mae_old_e2e_new_coll_ms": r["mae_old_e2e_new_coll"], "rmse_ms": fv(r["rmse_old_e2e_new_coll"])})
    ax.set_xlabel("Horizontal Distance Bin Lower Bound (m)"); ax.set_ylabel("MAE (ms)")
    ax.set_title("Old E2E vs New Service Latency MAE by Distance", fontsize=10.5); ax.legend(fontsize=8, frameon=False); no_axes(ax)
    write_csv(PLOTS / "data" / "fig5_distance_source.csv", dist_rows)
    # min node agreement bar
    ax = axes[1, 1]; agree_rows = []
    for a in ALGOS:
        d = summary["dual_latency"][a]
        agree_rows.append({"algorithm": a, "min_node_agreement_all10": d["min_latency_node_agreement_all10"],
                           "min_node_agreement_feasible": d["min_latency_node_agreement_feasible"],
                           "top3_overlap_mean_fraction": d["top3_lowest_latency_overlap_mean"] / 3.0,
                           "pairwise_reversal_fraction": d["pairwise_order_reversal_fraction"]})
    x = np.arange(5); w = 0.36
    ax.bar(x - w/2, [r["min_node_agreement_all10"] * 100 for r in agree_rows], width=w, color=[COLORS[a] for a in ALGOS], edgecolor="black", linewidth=0.4, label="Lowest-latency node agreement (all 10)")
    ax.bar(x + w/2, [r["top3_overlap_mean_fraction"] * 100 for r in agree_rows], width=w, color=[COLORS[a] for a in ALGOS], alpha=0.45, hatch="//", edgecolor="black", linewidth=0.4, label="Top-3 overlap (mean fraction of 3)")
    ax.set_ylim(0, 100); ax.set_xticks(x); ax.set_xticklabels([DISPLAY[a] for a in ALGOS])
    ax.set_ylabel("Agreement Rate (%)"); ax.set_title("Lowest-Latency Node Agreement: Old vs New Latency", fontsize=10.5)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right"); no_axes(ax)
    write_csv(PLOTS / "data" / "fig5_agreement_source.csv", agree_rows)
    fig.suptitle("Figure 5. Legacy State16 Latency vs Stage17 Actual Service Latency Consistency (Dev-300)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); savefig(fig, "fig5_dual_latency_consistency")


def fig6(summary, node, conc, seml, dual, sens, allm):
    rows = []
    for a in ALGOS:
        s = summary["seml"][a]; mb = s["baseline_metrics"]; ms = s["seml_metrics"]
        rows.append({"algorithm": a, "baseline_avg_reward": mb["avg_reward"], "seml_avg_reward": ms["avg_reward"],
                     "baseline_sr": mb["sr"], "seml_sr": ms["sr"],
                     "baseline_latency_ms": mb["success_avg_single_step_latency_ms"], "seml_latency_ms": ms["success_avg_single_step_latency_ms"],
                     "baseline_cum_latency_ms": mb["success_avg_cumulative_latency_ms"], "seml_cum_latency_ms": ms["success_avg_cumulative_latency_ms"]})
    write_csv(PLOTS / "data" / "fig6_source.csv", rows)
    panels = [("avg_reward", "Mean K10-A Reward", 1.0, "Reward", "{:.4f}", None),
              ("sr", "Navigation Success Rate", 100.0, "SR (%)", "{:.2f}%", 100.0),
              ("latency_ms", "Successful-task Avg Single-step Latency", 1.0, "Latency (ms)", "{:.2f}", None),
              ("cum_latency_ms", "Successful-task Avg Cumulative Latency", 1.0, "Latency (ms)", "{:.1f}", None)]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10)); x = np.arange(5); w = 0.36
    for ax, (key, title, scale, ylab, fmt, ylim_fixed) in zip(axes.flatten(), panels):
        vb = [fv(r[f"baseline_{key}"]) * scale for r in rows]; vs = [fv(r[f"seml_{key}"]) * scale for r in rows]
        ax.bar(x - w/2, vb, width=w, color=[COLORS[a] for a in ALGOS], alpha=0.42, hatch="//", edgecolor="black", linewidth=0.5, label="Original")
        ax.bar(x + w/2, vs, width=w, color=[COLORS[a] for a in ALGOS], alpha=1.0, edgecolor="black", linewidth=0.5, label="SEML")
        ymax = ylim_fixed if ylim_fixed else max(max(vb), max(vs)) * 1.18
        ax.set_ylim(0, ymax)
        for bars, vals in [(x - w/2, vb), (x + w/2, vs)]:
            for xi, v in zip(bars, vals): ax.text(xi, v + ymax * 0.012, fmt.format(v), ha="center", va="bottom", fontsize=6.5, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels([DISPLAY[a] for a in ALGOS], fontsize=9)
        ax.set_title(title, fontsize=11); ax.set_ylabel(ylab, fontsize=9); no_axes(ax)
    handles = [Patch(facecolor="#b0b0b0", edgecolor="black", hatch="//", label="Original"), Patch(facecolor="#555555", edgecolor="black", label="SEML correction")] + \
              [Patch(facecolor=COLORS[a], label=DISPLAY[a]) for a in ALGOS]
    fig.legend(handles=handles, loc="upper center", ncol=7, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.975))
    fig.suptitle("Figure 6. Same-Expert Minimum-Latency Correction (SEML) Closed-Loop Performance: Original vs SEML (Dev-300)", fontsize=12.5, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); savefig(fig, "fig6_seml_before_after_performance")


def fig7(summary, node, conc, seml, dual, sens, allm):
    src = []
    fig, ax = plt.subplots(figsize=(11.5, 8))
    base = {a: summary["seml"][a]["baseline_metrics"] for a in ALGOS}
    sm = {a: summary["seml"][a]["seml_metrics"] for a in ALGOS}
    for a in ALGOS:
        x0 = base[a]["success_avg_single_step_latency_ms"]; y0 = base[a]["sr"] * 100.0
        x1 = sm[a]["success_avg_single_step_latency_ms"]; y1 = sm[a]["sr"] * 100.0
        ax.scatter([x0], [y0], s=95, marker="o", facecolor=COLORS[a], edgecolor="black", linewidth=0.7, zorder=4)
        ax.scatter([x1], [y1], s=150, marker="*", facecolor=COLORS[a], edgecolor="black", linewidth=0.7, zorder=5)
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=COLORS[a], lw=1.6, alpha=0.9), zorder=3)
        ax.annotate(f"{DISPLAY[a]}", (x1, y1), textcoords="offset points", xytext=(7, 5), fontsize=9, fontweight="bold", color=COLORS[a])
        src.append({"algorithm": DISPLAY[a], "stage": "original", "single_step_latency_ms": x0, "sr": base[a]["sr"], "sr_pct": y0})
        src.append({"algorithm": DISPLAY[a], "stage": "seml", "single_step_latency_ms": x1, "sr": sm[a]["sr"], "sr_pct": y1})
    hcolors = {"min_latency_equiv": "#7f7f7f", "weighted01_sr": "#bcbd22", "weighted03_sr": "#17becf", "weighted05_sr": "#8c8c00", "raga": "#d62728"}
    hlabels = {"min_latency_equiv": "Min-Latency", "weighted01_sr": "Weighted01-SR", "weighted03_sr": "Weighted03-SR", "weighted05_sr": "Weighted05-SR", "raga": "RAGA"}
    for r in allm:
        if r["group"] != "heuristic_dev300": continue
        st = r["strategy"]; x = fv(r["success_avg_single_step_latency_ms"]); y = fv(r["sr"]) * 100.0
        col = hcolors.get(st, "#333333")
        ax.scatter([x], [y], s=130, marker="D", facecolor=col, edgecolor="black", linewidth=0.8, zorder=5)
        ax.annotate(hlabels.get(st, st), (x, y), textcoords="offset points", xytext=(7, -12), fontsize=8.5, fontweight="bold", color="black")
        src.append({"algorithm": hlabels.get(st, st), "stage": "heuristic_dev300", "single_step_latency_ms": x, "sr": fv(r["sr"]), "sr_pct": y})
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor="#999999", markeredgecolor="black", markersize=9, label="Original DRL"),
               Line2D([0], [0], marker="*", color="none", markerfacecolor="#999999", markeredgecolor="black", markersize=13, label="SEML-corrected DRL"),
               Line2D([0], [0], marker="D", color="none", markerfacecolor="#999999", markeredgecolor="black", markersize=9, label="Dev-300 heuristic"),
               Line2D([0], [0], color="#666666", linewidth=1.5, label="Original → SEML direction")]
    for a in ALGOS: handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS[a], markeredgecolor=COLORS[a], markersize=8, label=DISPLAY[a]))
    ax.legend(handles=handles, fontsize=7.5, frameon=False, loc="lower right", ncol=2)
    ax.set_xlabel("Successful-task Average Single-step Latency (ms) [lower is better ->]", fontsize=11)
    ax.set_ylabel("Navigation Success Rate (%) [higher is better ^]", fontsize=11)
    ax.set_title("Figure 7. SEML Before/After Pareto Position (Dev-300 300 tasks) with Heuristics", fontsize=12)
    no_axes(ax); fig.tight_layout(); savefig(fig, "fig7_seml_pareto_position")
    write_csv(PLOTS / "data" / "fig7_source.csv", src)


def fig8(summary, node, conc, seml, dual, sens, allm):
    # columns per spec: old comm (D1), old e2e (D2), actual candidate latency (D3), expert closed-loop SR (Q mean raise/lower), action probs (P1), agreement (P2a), disagreement (P2b), same-expert swap
    cols = ["D1 old comm replaced", "D2 old comm+e2e replaced", "D3 actual cand. latency +10ms", "Expert closed-loop SR perturb",
            "Predictor action probs -> mean", "Predictor agreement -> mean", "Predictor disagreement -> mean", "Same-expert node swap"]
    def pick(a, group, name):
        for r in sens:
            if r["algorithm"] == a and r["perturbation_group"] == group and r["perturbation_name"] == name: return r
        return None
    rows = []; src = []
    for a in ALGOS:
        vals = []
        maps = [
            ("latency_consistency_D", "D1_base_comm_replaced_new_comm"),
            ("latency_consistency_D", "D2_base_comm_e2e_replaced_new"),
            ("latency_consistency_D", "D3_actual_candidate_latency_plus10ms"),
        ]
        for g, n in maps:
            r = pick(a, g, n); vals.append(r)
        qrows = [r for r in sens if r["algorithm"] == a and r["perturbation_group"] == "expert_quality_Q" and (r["perturbation_name"].startswith("Q4_") or r["perturbation_name"].startswith("Q5_"))]
        def qmean(k):
            xs = [fv(r.get(k)) for r in qrows if fv(r.get(k)) is not None]
            return float(np.mean(xs)) if xs else None
        vals.append({"action_change_rate": qmean("action_change_rate"), "expert_type_change_rate": qmean("expert_type_change_rate"),
                     "score_change_mean_abs": qmean("score_change_mean_abs")})
        for g, n in [("predictor_P", "P1_action_probs_to_mean"), ("predictor_P", "P2a_agreement_only_to_mean"), ("predictor_P", "P2b_disagreement_only_to_mean")]:
            vals.append(pick(a, g, n))
        sw = pick(a, "node_swap", "same_expert_pair_full_attribute_swap")
        if sw is None:
            sw = next((r for r in sens if r["algorithm"] == a and r["perturbation_group"] == "node_swap"), None)
        vals.append(sw)
        for ci, (cname, r) in enumerate(zip(cols, vals)):
            row = {"algorithm": a, "column": cname,
                   "action_change_rate": fv(r.get("action_change_rate")) if r else None,
                   "expert_type_change_rate": fv(r.get("expert_type_change_rate")) if r else None,
                   "score_change_mean_abs": fv(r.get("score_change_mean_abs")) if r else None}
            rows.append(row)
            src.append({"algorithm": a, "condition": cname, **{k: row[k] for k in ["action_change_rate", "expert_type_change_rate", "score_change_mean_abs"]}})
    write_csv(PLOTS / "data" / "fig8_source.csv", src)
    mats = {}
    for metric in ["action_change_rate", "expert_type_change_rate", "score_change_mean_abs"]:
        M = np.zeros((5, len(cols)))
        for r in rows:
            if r[metric] is not None: M[ALGOS.index(r["algorithm"]), cols.index(r["column"])] = r[metric]
        mats[metric] = M
    titles = [("action_change_rate", "Action Change Rate", 100.0, "%"), ("expert_type_change_rate", "Expert Type Change Rate", 100.0, "%"),
              ("score_change_mean_abs", "Network Output Change (mean abs raw score)", 1.0, "raw")]
    fig, axes = plt.subplots(1, 3, figsize=(24, 5.8), constrained_layout=True)
    for ax, (metric, title, scale, unit) in zip(axes, titles):
        M = mats[metric] * scale
        vmax = max(1e-9, float(np.max(M)))
        im = ax.imshow(M, aspect="auto", cmap="Oranges", vmin=0, vmax=vmax)
        ax.set_yticks(range(5)); ax.set_yticklabels([DISPLAY[a] for a in ALGOS], fontsize=9)
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=35, ha="right", fontsize=7.5)
        ax.set_title(title, fontsize=10.5)
        for i in range(5):
            for j in range(len(cols)):
                v = M[i, j]
                txt = f"{v:.1f}%" if scale == 100.0 else f"{v:.3g}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.4, color=("white" if v > 0.55 * vmax else "black"))
        cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label(unit, fontsize=8); cb.ax.tick_params(labelsize=7)
    fig.suptitle("Figure 8. State Feature Sensitivity Heatmaps (frozen models, sampled baseline states; Type-1 predictor-fixed sensitivity)", fontsize=13)
    savefig(fig, "fig8_state_feature_sensitivity_heatmaps")


def fig9(summary, node, conc, seml, dual, sens, allm):
    grid = np.arange(0, 151, 1.0)
    rows = []; src = []
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for panel_idx, (arr_key, title) in enumerate([("regrets_comp", "All comparable decision steps"),
                                                   ("regrets_comp_success", "Comparable decision steps in successful tasks")]):
        ax = axes[panel_idx]
        for a in ALGOS:
            npz = np.load(DATA / f"partial_{a}_arrays.npz")
            arr = npz[arr_key] if arr_key in npz.files else np.asarray([])
            if len(arr) == 0: continue
            cdf = np.searchsorted(np.sort(arr), grid, side="right") / len(arr)
            ax.plot(grid, cdf, color=COLORS[a], linewidth=1.8, label=f"{DISPLAY[a]} (n={len(arr)})")
            for g, c in zip(grid[::5], cdf[::5]):
                src.append({"panel": arr_key, "algorithm": a, "regret_ms": float(g), "cdf": float(c)})
        ax.set_xlim(0, 150); ax.set_ylim(0, 1.02); ax.set_xlabel("Same-Expert Latency Regret (ms)")
        ax.set_title(title, fontsize=11); ax.legend(fontsize=8, frameon=False, loc="lower right"); no_axes(ax)
        if panel_idx == 0: ax.set_ylabel("CDF")
    fig.suptitle("Figure 9. Same-Expert Latency Regret CDF (Dev-300; x-axis capped at 150 ms)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); savefig(fig, "fig9_same_expert_regret_cdf")
    write_csv(PLOTS / "data" / "fig9_source.csv", src)


def main():
    data = load()
    for fn in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9]:
        fn(*data); print(fn.__name__, "done", flush=True)


if __name__ == "__main__":
    main()
