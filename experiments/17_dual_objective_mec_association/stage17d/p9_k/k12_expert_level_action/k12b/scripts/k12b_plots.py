#!/usr/bin/env python3
"""K12-B figures: scientific style, fixed algorithm colors, PNG 300dpi + PDF + source CSV.
Fig1 training curves (1x3 M100 Reward 0-1, SR, success latency) + zoomed reward;
Fig2 Val-Seen four metrics; Fig3 expert action heatmaps Dev/Val;
Fig4 MEC 10-node selection heatmaps; Fig5 action concentration + same-expert diagnostics;
Fig6 historical K11-A/K12-A/K12-B Val-Seen four-metric comparison (read-only).
Also stage3 per-algorithm training curve plot."""
from __future__ import annotations
import argparse, csv, json, math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import k12b_common as kb
ROOT = kb.K12B_ROOT; DATA = ROOT / "data"; PLOTS = ROOT / "plots"; PDATA = PLOTS / "data"
PLOTS.mkdir(parents=True, exist_ok=True); PDATA.mkdir(parents=True, exist_ok=True)
ALGOS = kb.ALGOS; DISPLAY = kb.ALGO_DISPLAY; EXPERT_ORDER = kb.EXPERT_ORDER
EXP_DISPLAY = ["Small", "Medium", "Transformer-S", "Transformer-M", "Large"]
COLORS = {"dqn": "#1f77b4", "ddpg": "#8c564b", "td3": "#9467bd", "sac": "#ff7f0e", "ppo": "#2ca02c"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.grid": True, "grid.alpha": 0.25,
                     "grid.linewidth": 0.5, "figure.dpi": 150, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4})


def read_csv(p):
    with open(p, newline="") as f: return list(csv.DictReader(f))


def write_source(name, rows, fieldnames=None):
    if not rows: return
    fn = fieldnames or list(rows[0].keys())
    outp = PDATA / f"{name}_source.csv"; outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fn, restval=""); w.writeheader()
        for r in rows:
            w.writerow({k: ("{:.10g}".format(v) if isinstance(v, (float, np.floating)) else ("" if v is None else v)) for k, v in r.items() if k in fn})


def save(fig, name, src_rows, fieldnames=None):
    write_source(name, src_rows, fieldnames)
    (PLOTS / name).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(PLOTS / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def load_curves():
    p = DATA / "k12b_training_m100_curves.csv"
    if not p.exists(): raise SystemExit("run k12b_training_analysis.py first")
    d = {}
    for r in read_csv(p):
        a = r["algorithm"]
        lat = r["latency_m100_ms"]
        d.setdefault(a, []).append((int(r["episode"]), float(r["reward_m100"]), float(r["sr_m100"]) * 100.0,
                                    float(lat) if lat not in ("", "None", "nan") else np.nan,
                                    int(r.get("window_len", 0)), int(r.get("window_success_count", 0))))
    return {a: sorted(v) for a, v in d.items()}


def plot_training_curves(curves, name="fig1_k12b_training_m100_curves", with_zoom=True, algos=None):
    algos = algos or ALGOS
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2)); src = []
    specs = [("reward_m100", "Reward M100 (K10-A)", "(a) Reward M100", (0.0, 1.0)),
             ("sr_m100", "Navigation Success Rate M100 (%)", "(b) Success Rate M100", (0.0, 100.0)),
             ("latency_m100_ms", "Success Avg Single-Step Latency M100 (ms)", "(c) Success Single-Step Latency M100", None)]
    for ax, (key, ylab, title, ylim) in zip(axes, specs):
        for a in algos:
            arr = curves.get(a, [])
            if not arr: continue
            ep = [x[0] for x in arr]
            if key == "reward_m100": y = [x[1] for x in arr]
            elif key == "sr_m100": y = [x[2] for x in arr]
            else: y = [x[3] for x in arr]
            ax.plot(ep, y, color=COLORS[a], label=DISPLAY[a], lw=1.35)
            for i, e in enumerate(ep):
                src.append({"algorithm": a, "algorithm_display": DISPLAY[a], "episode": e,
                            "reward_m100": arr[i][1], "sr_m100_pct": arr[i][2],
                            "latency_m100_ms": (None if math.isnan(arr[i][3]) else arr[i][3]),
                            "window_len": arr[i][4], "window_success_count": arr[i][5], "panel": key})
        ax.set_xlim(0, 5000); ax.set_xlabel("Training Episode"); ax.set_ylabel(ylab); ax.set_title(title)
        if ylim is not None: ax.set_ylim(*ylim)
        else:
            vals = [x[3] for a in algos for x in curves.get(a, []) if not math.isnan(x[3])]
            if vals: ax.set_ylim(max(0, math.floor((min(vals) - 10) / 10) * 10), math.ceil((max(vals) + 10) / 10) * 10)
    axes[0].legend(frameon=False, loc="lower right", ncol=1)
    if with_zoom and len(algos) == 5:
        # inset zoom on reward panel, auto y-range of episodes >=1000, annotated
        ax0 = axes[0]
        ins = ax0.inset_axes([0.38, 0.42, 0.58, 0.50])
        vals = [x[1] for a in algos for x in curves.get(a, []) if x[0] >= 1000]
        if vals:
            lo, hi = min(vals), max(vals); pad = max(0.005, (hi - lo) * 0.08)
            for a in algos:
                arr = [x for x in curves.get(a, []) if x[0] >= 1000]
                ins.plot([x[0] for x in arr], [x[1] for x in arr], color=COLORS[a], lw=1.0)
            ins.set_xlim(1000, 5000); ins.set_ylim(lo - pad, hi + pad)
            ins.tick_params(labelsize=5.5); ins.set_title(f"zoom ep>=1000: reward {lo-pad:.3f}–{hi+pad:.3f}", fontsize=5.8)
            ins.grid(True, alpha=0.2)
            ax0.annotate("zoomed reward inset", xy=(0.38, 0.92), xycoords="axes fraction", fontsize=6.5, color="#333333")
    fig.suptitle("K12-B Training Curves: M100 over Last 100 Episodes (window W_e=[max(1,e-99),e])", y=1.02)
    fig.tight_layout(); save(fig, name, src)
    if with_zoom and len(algos) == 5:
        # standalone zoomed reward figure
        fig, ax = plt.subplots(figsize=(7.2, 4.3)); src2 = []
        vals = [x[1] for a in algos for x in curves.get(a, []) if x[0] >= 1000]
        lo, hi = min(vals), max(vals); pad = max(0.005, (hi - lo) * 0.08)
        for a in algos:
            arr = [x for x in curves.get(a, []) if x[0] >= 1000]
            ax.plot([x[0] for x in arr], [x[1] for x in arr], color=COLORS[a], label=DISPLAY[a], lw=1.3)
            for x in arr:
                if x[0] % 10 == 0:
                    src2.append({"algorithm": a, "episode": x[0], "reward_m100": x[1], "zoom_ylim_min": lo - pad, "zoom_ylim_max": hi + pad})
        ax.set_xlim(1000, 5000); ax.set_ylim(lo - pad, hi + pad); ax.set_xlabel("Training Episode"); ax.set_ylabel("Reward M100")
        ax.set_title(f"K12-B Zoomed Reward M100 (episodes 1000–5000; y-range {lo-pad:.3f}–{hi+pad:.3f})")
        ax.legend(frameon=False, ncol=3)
        fig.tight_layout(); save(fig, "fig1b_k12b_training_reward_zoom", src2)


def load_eval():
    p = DATA / "k12b_eval_analysis.json"
    if not p.exists(): raise SystemExit("missing K12-B eval analysis; run k12b_eval_analysis.py after all evals finish")
    return json.loads(p.read_text())


def fv(x, default=np.nan):
    try:
        if x in ("", None): return default
        return float(x)
    except Exception: return default


def fig2_val_four(ev):
    metrics = ev["metrics_k12b_val_seen"]
    specs = [("avg_reward", "Average Reward", "Reward", 1.0, "{:.4f}"),
             ("sr", "Navigation Success Rate (%)", "Success Rate", 100.0, "{:.2f}%"),
             ("success_avg_single_step_latency_ms", "Success Avg Single-Step Latency (ms)", "Single-Step Latency", 1.0, "{:.2f} ms"),
             ("success_avg_cumulative_latency_ms", "Success Avg Cumulative Latency (ms)", "Cumulative Latency", 1.0, "{:.1f} ms")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5)); src = []
    for (key, ylab, title, scale, fmt), ax in zip(specs, axes.flat):
        vals = [fv(metrics[a].get(key)) * scale for a in ALGOS]
        bars = ax.bar(range(5), vals, color=[COLORS[a] for a in ALGOS], edgecolor="white", linewidth=0.5)
        ax.set_xticks(range(5)); ax.set_xticklabels([DISPLAY[a] for a in ALGOS]); ax.set_ylabel(ylab); ax.set_title(title)
        lo = min(vals); hi = max(vals)
        if key in ("success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms"):
            ax.set_ylim(0, hi * 1.18)
        else:
            ax.set_ylim(0, max(1.0, hi * 1.18) if key == "avg_reward" else min(100.0, hi * 1.18))
        for i, a in enumerate(ALGOS):
            b = bars[i]; v = vals[i]
            ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.3)
            src.append({"algorithm": a, "algorithm_display": DISPLAY[a], "metric": key, "value": v,
                        "episode": ev["c1_selection"][a]["selected_episode"]})
    fig.suptitle("K12-B Val-Seen Closed-Loop Performance (2498 tasks per algorithm, C1 checkpoint)", y=1.01)
    fig.tight_layout(); save(fig, "fig2_k12b_val_seen_four_metrics", src)


def heatmap(ax, mat, row_labels, col_labels, title, fmt="{:.1f}", vmax=None):
    im = ax.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=(vmax if vmax is not None else max(1e-9, float(np.nanmax(mat)))))
    ax.set_xticks(range(len(col_labels))); ax.set_xticklabels(col_labels, rotation=0)
    ax.set_yticks(range(len(row_labels))); ax.set_yticklabels(row_labels)
    ax.set_title(title)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.3,
                    color="white" if (vmax and v > (vmax * 0.6)) else "black")
    ax.grid(False)
    return im


def fig3_expert_heatmap(ev):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2)); src = []
    for ax, split, dk, title in [(axes[0], "dev300", "diagnostics_k12b_dev300_c1", "Dev-300 (C1) Expert Action Share (%)"),
                                  (axes[1], "val_seen", "diagnostics_k12b_val_seen", "Val-Seen Expert Action Share (%)")]:
        mat = np.zeros((5, 5))
        for i, a in enumerate(ALGOS):
            dg = ev[dk][a]; shares = dg.get("expert_selection_shares", {})
            for j, e in enumerate(EXPERT_ORDER):
                mat[i, j] = float(shares.get(e, 0.0)) * 100.0
                counts = dg.get("expert_selection_counts", {}).get(e)
                feas = dg.get("expert_feasible_step_counts", {}).get(e)
                src.append({"split": split, "algorithm": a, "algorithm_display": DISPLAY[a], "expert_id": j,
                            "expert": e, "expert_display": EXP_DISPLAY[j], "share_pct": mat[i, j],
                            "selection_count": counts, "feasible_step_count": feas,
                            "conditional_rate_given_feasible": (dg.get("expert_conditional_selection_rate_given_feasible") or {}).get(e)})
        heatmap(ax, mat, [DISPLAY[a] for a in ALGOS], EXP_DISPLAY, title, fmt="{:.1f}", vmax=100.0)
    fig.suptitle("K12-B Expert-Level Action Distribution: Dev-300 C1 vs Val-Seen (5 algorithms × 5 experts)", y=1.02)
    fig.tight_layout(); save(fig, "fig3_k12b_expert_action_heatmap", src)


def fig4_mec_heatmap(ev):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2)); src = []
    for ax, split, dk, title in [(axes[0], "dev300", "diagnostics_k12b_dev300_c1", "Dev-300 (C1) Actual Executed MEC Node Share (%)"),
                                  (axes[1], "val_seen", "diagnostics_k12b_val_seen", "Val-Seen Actual Executed MEC Node Share (%)")]:
        mat = np.zeros((5, 10))
        for i, a in enumerate(ALGOS):
            dg = ev[dk][a]; counts = dg.get("executed_mec_counts_list") or [0]*10
            tot = sum(counts) or 1
            feasc = dg.get("mec_feasible_step_counts_list") or [0]*10
            for j in range(10):
                mat[i, j] = 100.0 * counts[j] / tot
                src.append({"split": split, "algorithm": a, "node_index": j, "gbs_id": f"G{j+1}",
                            "model_type": EXPERT_ORDER[j % 5], "selection_count": int(counts[j]),
                            "feasible_step_count": int(feasc[j]), "share_pct": mat[i, j],
                            "conditional_rate_given_feasible": (float(counts[j] / feasc[j]) if feasc[j] else None)})
        heatmap(ax, mat, [DISPLAY[a] for a in ALGOS], [f"G{j+1}" for j in range(10)], title, fmt="{:.1f}", vmax=100.0)
    fig.suptitle("K12-B Actual Executed MEC Node Distribution (deterministic minimum-latency feasible node per selected expert)", y=1.02)
    fig.tight_layout(); save(fig, "fig4_k12b_mec_node_selection_heatmap", src)


def fig5_concentration(ev):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.8)); src = []
    panels = [
        ("top1_expert_share", "Top-1 Expert Share", 100.0, "{:.1f}%", True),
        ("expert_effective_actions_N_eff", "Effective Experts N_eff=exp(H)", 1.0, "{:.2f}", False),
        ("expert_action_entropy_norm", "Normalized Expert Entropy H/log(5)", 1.0, "{:.3f}", False),
        ("same_expert_min_selection_rate", "Same-Expert Minimum-Latency Selection Rate", 100.0, "{:.2f}%", True),
        ("same_expert_regret_mean_ms", "Same-Expert Regret Mean (ms)", 1.0, "{:.4f}", False),
        ("same_expert_regret_p95_ms", "Same-Expert Regret P95 (ms)", 1.0, "{:.4f}", False)]
    for ax, (key, ylab, scale, fmt, pct) in zip(axes.flat, panels):
        vals_dev = []; vals_val = []
        for a in ALGOS:
            dd = ev["diagnostics_k12b_dev300_c1"][a]; dv = ev["diagnostics_k12b_val_seen"][a]
            if key == "top1_expert_share": vd, vv = fv(dd.get("top1_expert_share")) * scale, fv(dv.get("top1_expert_share")) * scale
            elif key == "expert_effective_actions_N_eff": vd, vv = fv(dd.get("expert_effective_actions_N_eff")), fv(dv.get("expert_effective_actions_N_eff"))
            elif key == "expert_action_entropy_norm": vd, vv = fv(dd.get("expert_action_entropy_norm")), fv(dv.get("expert_action_entropy_norm"))
            elif key == "same_expert_min_selection_rate":
                vd = fv((dd.get("same_expert") or {}).get("min_selection_rate")) * scale
                vv = fv((dv.get("same_expert") or {}).get("min_selection_rate")) * scale
            elif key == "same_expert_regret_mean_ms":
                vd = fv((dd.get("same_expert") or {}).get("regret_mean_ms"), 0.0); vv = fv((dv.get("same_expert") or {}).get("regret_mean_ms"), 0.0)
            else:
                vd = fv((dd.get("same_expert") or {}).get("regret_p95_ms"), 0.0); vv = fv((dv.get("same_expert") or {}).get("regret_p95_ms"), 0.0)
            vals_dev.append(vd); vals_val.append(vv)
            src.append({"algorithm": a, "algorithm_display": DISPLAY[a], "metric": key, "dev300_value": vd, "val_seen_value": vv})
        x = np.arange(5); w = 0.36
        ax.bar(x - w/2, vals_dev, width=w, color=[COLORS[a] for a in ALGOS], alpha=0.55, edgecolor="white", label="Dev-300 C1")
        ax.bar(x + w/2, vals_val, width=w, color=[COLORS[a] for a in ALGOS], alpha=1.0, edgecolor="white", hatch="//", label="Val-Seen")
        ax.set_xticks(x); ax.set_xticklabels([DISPLAY[a] for a in ALGOS]); ax.set_ylabel(ylab); ax.set_title(ylab)
        if pct: ax.set_ylim(0, 105)
        elif key == "expert_effective_actions_N_eff": ax.set_ylim(0, 5.2)
        elif key == "expert_action_entropy_norm": ax.set_ylim(0, 1.05)
        else: ax.set_ylim(0, max(0.001, max(vals_dev + vals_val) * 1.25))
        for i, (vd, vv) in enumerate(zip(vals_dev, vals_val)):
            ax.annotate(fmt.format(vd), (x[i] - w/2, vd), xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom", fontsize=5.4)
            ax.annotate(fmt.format(vv), (x[i] + w/2, vv), xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom", fontsize=5.4)
    handles = [Patch(facecolor="#888888", alpha=0.55, label="Dev-300 C1"), Patch(facecolor="#888888", hatch="//", label="Val-Seen")]
    axes[0, 0].legend(handles=handles, frameon=False)
    fig.suptitle("K12-B Expert Action Concentration and Deterministic Minimum-Latency Selection Diagnostics", y=1.01)
    fig.tight_layout(); save(fig, "fig5_k12b_action_concentration_and_selection_diagnostics", src)


def fig6_historical(ev):
    hist = ev.get("historical_val_seen", {})
    k11 = hist.get("k11a", {}); k12a = hist.get("k12a", {}); k12b = ev["metrics_k12b_val_seen"]
    specs = [("avg_reward", "Average Reward", "Reward", 1.0, "{:.4f}"),
             ("sr", "Navigation Success Rate (%)", "Success Rate", 100.0, "{:.2f}%"),
             ("success_avg_single_step_latency_ms", "Success Avg Single-Step Latency (ms)", "Single-Step Latency", 1.0, "{:.2f}"),
             ("success_avg_cumulative_latency_ms", "Success Avg Cumulative Latency (ms)", "Cumulative Latency", 1.0, "{:.1f}")]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.8)); src = []
    for (key, ylab, title, scale, fmt), ax in zip(specs, axes.flat):
        x = np.arange(5); w = 0.26
        v11 = [fv((k11.get(a) or {}).get(key)) * scale for a in ALGOS]
        v12a = [fv((k12a.get(a) or {}).get(key)) * scale for a in ALGOS]
        v12b = [fv((k12b.get(a) or {}).get(key)) * scale for a in ALGOS]
        ax.bar(x - w, v11, width=w, color="#bdbdbd", label="K11-A", edgecolor="white")
        ax.bar(x, v12a, width=w, color="#7f7f7f", label="K12-A", edgecolor="white")
        ax.bar(x + w, v12b, width=w, color=[COLORS[a] for a in ALGOS], label="K12-B", edgecolor="white")
        ax.set_xticks(x); ax.set_xticklabels([DISPLAY[a] for a in ALGOS]); ax.set_ylabel(ylab); ax.set_title(title)
        maxv = max([v for v in v11 + v12a + v12b if np.isfinite(v)] + [1e-9])
        ax.set_ylim(0, maxv * 1.22 if key in ("avg_reward", "sr") else maxv * 1.18)
        for i, a in enumerate(ALGOS):
            for off, v, col in [(x[i]-w, v11[i], "#666666"), (x[i], v12a[i], "#333333"), (x[i]+w, v12b[i], COLORS[a])]:
                if np.isfinite(v):
                    ax.annotate(fmt.format(v), (off, v), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=4.9, rotation=90)
            src.append({"algorithm": a, "algorithm_display": DISPLAY[a], "metric": key,
                        "k11a_val_seen": None if not np.isfinite(v11[i]) else v11[i],
                        "k12a_val_seen": None if not np.isfinite(v12a[i]) else v12a[i],
                        "k12b_val_seen": None if not np.isfinite(v12b[i]) else v12b[i],
                        "delta_k12b_minus_k11a": (v12b[i] - v11[i]) if np.isfinite(v11[i]) and np.isfinite(v12b[i]) else None,
                        "delta_k12b_minus_k12a": (v12b[i] - v12a[i]) if np.isfinite(v12a[i]) and np.isfinite(v12b[i]) else None})
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Historical Val-Seen Comparison: K11-A vs K12-A vs K12-B (same 2498 tasks, read-only historical data)", y=1.01)
    fig.tight_layout(); save(fig, "fig6_k12b_historical_k11a_k12a_val_seen_comparison", src)


def stage3_plot(algo):
    curves = load_curves()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0)); src = []
    arr = curves[algo]
    specs = [("reward_m100", "Reward M100", 0.0, 1.0, lambda x: x[1]),
             ("sr_m100", "Success Rate M100 (%)", 0.0, 100.0, lambda x: x[2]),
             ("latency_m100_ms", "Success Single-Step Latency M100 (ms)", None, None, lambda x: x[3])]
    for ax, (key, ylab, lo, hi, f) in zip(axes, specs):
        y = [f(x) for x in arr]
        ax.plot([x[0] for x in arr], y, color=COLORS[algo], lw=1.4)
        ax.set_xlim(0, 5000); ax.set_xlabel("Episode"); ax.set_ylabel(ylab); ax.set_title(f"{DISPLAY[algo]} — {ylab}")
        if lo is not None: ax.set_ylim(lo, hi)
        else:
            vals = [v for v in y if np.isfinite(v)]
            if vals: ax.set_ylim(max(0, min(vals) - 5), max(vals) + 5)
        for x in arr:
            if int(x[0]) % 5 == 0:
                src.append({"algorithm": algo, "episode": x[0], "reward_m100": x[1], "sr_m100_pct": x[2],
                            "latency_m100_ms": None if math.isnan(x[3]) else x[3], "panel": key})
    fig.suptitle(f"K12-B {DISPLAY[algo]} Training Curves (5000 episodes, M100 window last 100 episodes)", y=1.02)
    fig.tight_layout(); save(fig, f"stage3/K12B_{algo.upper()}_training_m100", src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage3", choices=ALGOS, default=None)
    ap.add_argument("--training-only", action="store_true")
    args = ap.parse_args()
    if args.stage3:
        (PLOTS / "stage3").mkdir(parents=True, exist_ok=True); stage3_plot(args.stage3); print("stage3 plot", args.stage3); return 0
    curves = load_curves()
    (PLOTS / "stage3").mkdir(parents=True, exist_ok=True)
    for a in ALGOS: stage3_plot(a)
    plot_training_curves(curves)
    if args.training_only:
        print("training plots done"); return 0
    ev = load_eval()
    fig2_val_four(ev); fig3_expert_heatmap(ev); fig4_mec_heatmap(ev); fig5_concentration(ev); fig6_historical(ev)
    print(json.dumps({"done": True, "figures": ["fig1", "fig1b", "fig2", "fig3", "fig4", "fig5", "fig6", "stage3_5algo"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
