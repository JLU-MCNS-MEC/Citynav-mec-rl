#!/usr/bin/env python3
"""K10 required figures (8 figures; PNG >=300 dpi + PDF + plot source CSV).
All titles/axes/legends English; colors DQN blue / DDPG green / SAC orange.
M100 = real trailing 100 episodes by ending episode (no smoothing/outlier removal)."""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent; K10_ROOT = HERE.parent; P9K = K10_ROOT.parent
DATA = K10_ROOT / "data"; PLOTS = K10_ROOT / "plots"; REP = K10_ROOT / "reports"
PLOTS.mkdir(exist_ok=True)
COLORS = {"DQN": "#1f77b4", "DDPG": "#2ca02c", "SAC": "#ff7f0e", "TD3": "#9467bd", "PPO": "#17becf"}
ALGOS = ["DQN", "DDPG", "SAC", "TD3", "PPO"]
EXPS = ["K9-A", "K9-C", "K10-A", "K10-B"]
DPI = 300
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "lines.linewidth": 1.5,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": DPI, "savefig.dpi": DPI})
NOTE_COLOR = "#444444"

def read_rows(path):
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            for k, v in list(r.items()):
                if v == "": r[k] = None
                elif k in ("window_start", "window_end", "n_episodes", "n_success", "n_failure", "zero_service_count", "n"):
                    try: r[k] = int(float(v))
                    except Exception: pass
                elif k not in ("config_name", "experiment", "algorithm", "period", "rank_order", "cv_note", "pairwise_correlations_json"):
                    try: r[k] = float(v)
                    except Exception: pass
            rows.append(r)
    return rows

def write_source(name, rows, fields=None):
    if not rows: return
    fields = fields or list(rows[0].keys())
    with open(PLOTS / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow({k: r.get(k, "") for k in fields})

def save(fig, stem):
    fig.savefig(PLOTS / f"{stem}.png", dpi=DPI, bbox_inches="tight")
    fig.savefig(PLOTS / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)

def series_map(rows, key_alg="algorithm"):
    out = {}
    for r in rows:
        out.setdefault((r["experiment"], r[key_alg]), []).append(r)
    for k in out: out[k].sort(key=lambda z: z["window_end"])
    return out

def plot_series(ax, rows, key, label_prefix=""):
    for au in ALGOS:
        sub = [r for r in rows if r["algorithm"] == au]
        if not sub: continue
        x = [r["window_end"] for r in sub]; y = [r[key] for r in sub]
        ax.plot(x, y, color=COLORS[au], label=f"{label_prefix}{au}", linewidth=1.4)

def add_note(fig, text):
    fig.text(0.01, 0.005, text, ha="left", va="bottom", fontsize=6.4, color=NOTE_COLOR)

def finish_axes(ax, xlim=(0, 5000), xlabel="Episode"):
    ax.set_xlim(*xlim); ax.set_xlabel(xlabel); ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.margins(x=0)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--require-all", action="store_true"); args = ap.parse_args()
    k10 = read_rows(DATA / "K10_M100_SOURCE_DATA.csv")
    common = read_rows(DATA / "K9_K10_M100_SOURCE_DATA.csv")
    cm = read_rows(DATA / "K9_K10_COMMON_REFERENCE_METRICS.csv")
    k10b_sr = read_rows(DATA / "K10B_HISTORY_SR_METRICS.csv")
    smap = series_map(k10); cmap = series_map(common)
    expected = {f"{c}-{a}" for c in ("K10-A", "K10-B") for a in ALGOS}
    if args.require_all and len(smap) < 6:
        raise SystemExit(f"missing K10 series: {expected - set(k for k in smap if k[0] in ('K10-A','K10-B'))}")

    # ---------------- Figure 1: K10_AB_M100_2x3 ----------------
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.8), sharex=True)
    cfg_rows = {"K10-A": 0, "K10-B": 1}
    # shared success single-step y across both rows
    vals = [r["success_single_step_avg_ms"] for r in k10 if r.get("success_single_step_avg_ms") is not None]
    smin, smax = (min(vals), max(vals)) if vals else (0, 300)
    pad = 0.06 * (smax - smin if smax > smin else 1.0)
    sy = (max(0, smin - pad), smax + pad)
    panels = [("actual_reward_mean", "Actual training reward (M100)", (0, 1), None),
              ("sr", "Success rate (M100)", (0, 1), 0.5),
              ("success_single_step_avg_ms", "Success task single-step latency (ms) (M100)", sy, None)]
    out_of_range = any((r["actual_reward_mean"] < 0 or r["actual_reward_mean"] > 1) for r in k10)
    for cfg, ri in cfg_rows.items():
        sub = [r for r in k10 if r["experiment"] == cfg]
        for ci, (key, title, ylim, hline) in enumerate(panels):
            ax = axes[ri, ci]
            plot_series(ax, sub, key)
            ax.set_title(f"{cfg} — {title}")
            if ci == 0: ax.set_ylim(*ylim)
            elif ci == 1:
                ax.set_ylim(*ylim)
                if hline is not None: ax.axhline(hline, color="#777777", linestyle="--", linewidth=1.0, label="SR = 0.50")
            else: ax.set_ylim(*ylim)
            finish_axes(ax)
            if ri == 1: ax.set_xlabel("Episode")
            if ci == 0: ax.set_ylabel("Mean reward")
            elif ci == 1: ax.set_ylabel("SR")
            else: ax.set_ylabel("Latency (ms)")
            ax.legend(loc="best", frameon=False, ncol=2 if ci == 1 else 1)
    fig.suptitle("K10-A / K10-B: M100 actual reward, success rate, and success single-step latency (DQN/DDPG/SAC/TD3/PPO)", y=1.00, fontsize=11)
    add_note(fig, "M100 = real trailing 100 episodes by ending episode (no smoothing); x = ending episode 0-5000. Actual training reward per K10-A/K10-B formulas. "
                  + ("NOTE: values outside [0,1] exist; main reward panels use [0,1] and a FULL-range version is provided." if out_of_range else "Reward panel y-range [0,1] per specification."))
    fig.tight_layout(rect=[0, 0.025, 1, 0.97]); save(fig, "K10_AB_M100_2x3")
    write_source("K10_AB_M100_2x3_source.csv", k10, ["experiment","algorithm","window_start","window_end","actual_reward_mean","sr","success_single_step_avg_ms","n_success","n_failure"])
    if out_of_range:
        fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.8), sharex=True)
        vals = [r["actual_reward_mean"] for r in k10]
        rmin, rmax = min(vals), max(vals); rpad = 0.05 * (rmax - rmin if rmax > rmin else 1.0)
        for cfg, ri in cfg_rows.items():
            sub = [r for r in k10 if r["experiment"] == cfg]
            for ci, (key, title, ylim, hline) in enumerate(panels):
                ax = axes[ri, ci]
                if ci == 0:
                    plot_series(ax, sub, key); ax.set_title(f"{cfg} — Actual training reward (M100, full range)")
                    ax.set_ylim(rmin - rpad, rmax + rpad); ax.axhline(0.0, color="#777777", linestyle=":", linewidth=0.8)
                elif ci == 1:
                    plot_series(ax, sub, key); ax.set_title(f"{cfg} — Success rate (M100)")
                    ax.set_ylim(0, 1); ax.axhline(0.5, color="#777777", linestyle="--", linewidth=1.0)
                else:
                    plot_series(ax, sub, key); ax.set_title(f"{cfg} — Success task single-step latency (ms) (M100)")
                    ax.set_ylim(*sy)
                finish_axes(ax); ax.legend(loc="best", frameon=False, ncol=2 if ci == 1 else 1)
                if ci == 0: ax.set_ylabel("Mean reward")
                elif ci == 1: ax.set_ylabel("SR")
                else: ax.set_ylabel("Latency (ms)")
        fig.suptitle("K10-A / K10-B: M100 actual reward (full range), success rate, and success single-step latency", y=1.00, fontsize=11)
        add_note(fig, "FULL-range version generated because actual M100 reward falls outside [0,1]. M100 is real trailing 100 episodes; no smoothing.")
        fig.tight_layout(rect=[0, 0.025, 1, 0.97]); save(fig, "K10_AB_M100_2x3_FULL")
        (PLOTS / "K10_AB_M100_2x3_NOTE.txt").write_text("Actual M100 reward falls outside [0,1]; main K10_AB_M100_2x3 uses ylim [0,1] per spec and K10_AB_M100_2x3_FULL shows full range.\n")
        (DATA / "k10_m100_reward_outside_01.json").write_text(json.dumps({"outside_0_1": True, "min": rmin, "max": rmax}) + "\n")
    else:
        (DATA / "k10_m100_reward_outside_01.json").write_text(json.dumps({"outside_0_1": False, "min": min(r["actual_reward_mean"] for r in k10), "max": max(r["actual_reward_mean"] for r in k10)}) + "\n")

    # ---------------- Figure 2: K10_AB_REWARD_ZOOM_M100 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2), sharey=True, sharex=True)
    vals = [r["actual_reward_mean"] for r in k10]
    vmin, vmax = min(vals), max(vals); vpad = 0.06 * (vmax - vmin if vmax > vmin else 1.0)
    ylim = (vmin - vpad, vmax + vpad)
    for ci, cfg in enumerate(["K10-A", "K10-B"]):
        ax = axes[ci]; sub = [r for r in k10 if r["experiment"] == cfg]
        plot_series(ax, sub, "actual_reward_mean")
        ax.set_title(f"{cfg} — M100 actual training reward (common zoom range)")
        ax.set_ylim(*ylim); finish_axes(ax); ax.set_ylabel("Mean actual reward"); ax.legend(loc="best", frameon=False)
    fig.suptitle("K10-A / K10-B: M100 actual reward zoom (common y-range)", y=1.01, fontsize=11)
    add_note(fig, f"Common zoom y-range across all six series: [{ylim[0]:.4f}, {ylim[1]:.4f}]. Main 0-1 y panels remain in K10_AB_M100_2x3. Trailing-100 real M100.")
    fig.tight_layout(rect=[0, 0.035, 1, 0.97]); save(fig, "K10_AB_REWARD_ZOOM_M100")
    write_source("K10_AB_REWARD_ZOOM_M100_source.csv", k10, ["experiment","algorithm","window_start","window_end","actual_reward_mean"])

    # ---------------- Figure 3: K10_AB_LATENCY_DIAGNOSTICS_M100 ----------------
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.8), sharex=True)
    panels = [("all_task_single_step_avg_ms", "All-task avg single-step latency (ms)", "task-equal mean over T>0 tasks"),
              ("success_D_avg_ms", "Success avg cumulative latency D (ms)", "mean D_i over success tasks"),
              ("failure_D_avg_ms", "Failure avg cumulative latency D (ms)", "mean D_i over failure tasks")]
    for cfg, ri in cfg_rows.items():
        sub = [r for r in k10 if r["experiment"] == cfg]
        for ci, (key, title, _) in enumerate(panels):
            ax = axes[ri, ci]; plot_series(ax, sub, key)
            ax.set_title(f"{cfg} — {title}"); finish_axes(ax)
            ax.set_ylabel(title.split(" (")[0]); ax.legend(loc="best", frameon=False)
    fig.suptitle("K10-A / K10-B latency diagnostics (M100): all-task single-step, success/failure cumulative latency", y=1.00, fontsize=11)
    add_note(fig, "Task-equal averages: all-task single-step = mean of L_i=D_i/T_i over all tasks with T_i>0; cumulative D per successful/failed task. M100 trailing 100 episodes; no smoothing.")
    fig.tight_layout(rect=[0, 0.025, 1, 0.97]); save(fig, "K10_AB_LATENCY_DIAGNOSTICS_M100")
    write_source("K10_AB_LATENCY_DIAGNOSTICS_M100_source.csv", k10, ["experiment","algorithm","window_start","window_end","all_task_single_step_avg_ms","success_D_avg_ms","failure_D_avg_ms"])

    # ---------------- Figure 4: K10_SUCCESS_FAILURE_DIAGNOSTICS ----------------
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.8), sharex=True)
    panels = [("success_single_step_avg_ms", "failure_single_step_avg_ms", "Single-step latency (ms)"),
              ("success_reward_mean", "failure_reward_mean", "Episode reward"),
              ("success_steps_mean", "failure_steps_mean", "Navigation steps")]
    for cfg, ri in cfg_rows.items():
        sub = [r for r in k10 if r["experiment"] == cfg]
        for ci, (sk, fk, title) in enumerate(panels):
            ax = axes[ri, ci]
            for au in ALGOS:
                s2 = [r for r in sub if r["algorithm"] == au]
                x = [r["window_end"] for r in s2]
                ys = [r[sk] if r.get(sk) is not None else np.nan for r in s2]
                yf = [r[fk] if r.get(fk) is not None else np.nan for r in s2]
                ax.plot(x, ys, color=COLORS[au], linestyle="-", linewidth=1.4, label=f"{au} success")
                ax.plot(x, yf, color=COLORS[au], linestyle="--", linewidth=1.1, alpha=0.9, label=f"{au} failure")
            ax.set_title(f"{cfg} — {title}"); finish_axes(ax); ax.legend(loc="best", frameon=False, ncol=2, fontsize=6.4)
    fig.suptitle("K10 success vs failure diagnostics (M100): single-step latency, reward, and navigation steps", y=1.00, fontsize=11)
    add_note(fig, "Solid = success tasks; dashed = failure tasks. Task-equal averages within M100; failure single-step only over failed tasks with T_i>0. M100 real trailing 100 episodes.")
    fig.tight_layout(rect=[0, 0.025, 1, 0.97]); save(fig, "K10_SUCCESS_FAILURE_DIAGNOSTICS")
    write_source("K10_SUCCESS_FAILURE_DIAGNOSTICS_source.csv", k10, ["experiment","algorithm","window_start","window_end","success_single_step_avg_ms","failure_single_step_avg_ms","success_reward_mean","failure_reward_mean","success_steps_mean","failure_steps_mean"])

    # ---------------- Figure 5: K9_K10_COMPARISON_M100 (4x3) ----------------
    fig, axes = plt.subplots(4, 3, figsize=(13.2, 13.6), sharex=True)
    svals = [r["success_single_step_avg_ms"] for r in common if r.get("success_single_step_avg_ms") is not None]
    smin, smax = min(svals), max(svals); pad = 0.05 * (smax - smin if smax > smin else 1)
    shared_sy = (max(0, smin - pad), smax + pad)
    colspecs = [("actual_reward_mean", "Actual training reward (M100)", (0, 1)),
                ("sr", "Success rate (M100)", (0, 1)),
                ("success_single_step_avg_ms", "Success task single-step latency (ms) (M100)", shared_sy)]
    for ri, exp in enumerate(EXPS):
        sub = [r for r in common if r["experiment"] == exp]
        for ci, (key, title, ylim) in enumerate(colspecs):
            ax = axes[ri, ci]; plot_series(ax, sub, key)
            ax.set_title(f"{exp} — {title}")
            if ci == 0: ax.set_ylim(0, 1)
            elif ci == 1:
                ax.set_ylim(0, 1); ax.axhline(0.5, color="#777777", linestyle="--", linewidth=1.0)
            else: ax.set_ylim(*ylim)
            finish_axes(ax); ax.legend(loc="best", frameon=False, ncol=2 if ci == 1 else 1)
            if ci == 0: ax.set_ylabel("Actual reward")
            elif ci == 1: ax.set_ylabel("SR")
            else: ax.set_ylabel("Latency (ms)")
            if ri == 3: ax.set_xlabel("Episode")
    fig.suptitle("K9-A / K9-C / K10-A / K10-B comparison (M100): actual reward, SR, success single-step latency (K9: 3 algos; K10: 5 algos)", y=1.00, fontsize=12)
    add_note(fig, "Reward functions differ across experiments: K9-A S*(0.3+0.7*(1-L/400)); K9-C S*(1-L/400); K10-A 0.1S+0.9*(1-L/400); K10-B 0.1S+0.9*(1-L/B_i). "
                  "Actual training reward shown (not directly comparable across formulas); see K9_K10_COMMON_REFERENCE_REWARD_M100 for unified formulas. K9-A/K9-C are real historical runs (recomputed from raw per-task logs).")
    fig.tight_layout(rect=[0, 0.02, 1, 0.975]); save(fig, "K9_K10_COMPARISON_M100")
    write_source("K9_K10_COMPARISON_M100_source.csv", common, ["experiment","algorithm","window_start","window_end","actual_reward_mean","sr","success_single_step_avg_ms"])

    # ---------------- Figure 6: K9_K10_COMMON_REFERENCE_REWARD_M100 ----------------
    # 3 unified refs x 4 experiments; R_ref_9A and R_ref_9C prioritized in top two rows.
    refs = [("r_ref_9A_mean", "Unified reference R_ref_9A = S*(0.3+0.7*(1-L/400))"),
            ("r_ref_9C_mean", "Unified reference R_ref_9C = S*(1-L/400)"),
            ("r_ref_A_mean", "Unified reference R_ref_A = 0.1S+0.9*(1-L/400), T>0")]
    fig, axes = plt.subplots(3, 4, figsize=(15.5, 10.2), sharex=True)
    for ri, (rkey, rtitle) in enumerate(refs):
        for ci, exp in enumerate(EXPS):
            ax = axes[ri, ci]; sub = [r for r in common if r["experiment"] == exp]
            plot_series(ax, sub, rkey)
            ax.set_title(f"{exp} — {rtitle.split(' = ')[0]}")
            finish_axes(ax); ax.legend(loc="best", frameon=False, fontsize=6.5)
            if ci == 0: ax.set_ylabel("Unified reference reward")
            if ri == 2: ax.set_xlabel("Episode")
    fig.suptitle("K9-A / K9-C / K10-A / K10-B unified reference reward (M100, offline recomputation; not used for training)", y=1.00, fontsize=12)
    add_note(fig, "Unified references are offline only and never enter training/Replay. R_ref_9A and R_ref_9C (top two rows, prioritized) are success-gated; R_ref_A (bottom row) applies to both success and failure when T>0; T_i=0 -> 0 for all. "
                  "Horizontal rows share meaning; historical K9-A/K9-C recomputed from raw per-task logs. M100 trailing 100 real episodes.")
    fig.tight_layout(rect=[0, 0.02, 1, 0.975]); save(fig, "K9_K10_COMMON_REFERENCE_REWARD_M100")
    write_source("K9_K10_COMMON_REFERENCE_REWARD_M100_source.csv", common, ["experiment","algorithm","window_start","window_end","r_ref_A_mean","r_ref_9A_mean","r_ref_9C_mean"])

    # ---------------- Figure 7: K10B_HISTORICAL_SR_ANALYSIS ----------------
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.2), sharex=True)
    bmap = series_map(k10b_sr, key_alg="algorithm")
    ax = axes[0, 0]
    for au in ALGOS:
        sub = bmap.get(("K10-B", au), []); x = [r["window_end"] for r in sub]
        ax.plot(x, [r["history_sr_raw"] for r in sub], color=COLORS[au], linestyle=":", linewidth=1.0, label=f"{au} H_raw")
        ax.plot(x, [r["history_sr_clipped"] for r in sub], color=COLORS[au], linestyle="-", linewidth=1.2, label=f"{au} H_clipped")
        ax.plot(x, [r["history_sr_effective"] for r in sub], color=COLORS[au], linestyle="--", linewidth=1.1, label=f"{au} H_eff")
    ax.set_title("History SR (M100 mean): raw / clipped / effective"); ax.set_ylim(0.15, 1.0); finish_axes(ax); ax.set_ylabel("SR"); ax.legend(loc="best", frameon=False, ncol=2, fontsize=6.2)
    ax = axes[0, 1]
    for au in ALGOS:
        sub = bmap.get(("K10-B", au), []); x = [r["window_end"] for r in sub]
        ax.plot(x, [r["latency_denominator_ms"] for r in sub], color=COLORS[au], label=au)
    ax.set_title("Actual latency denominator B_i (ms) = 200*(1+H_clipped)"); ax.set_ylabel("B_i (ms)"); finish_axes(ax); ax.legend(loc="best", frameon=False)
    ax = axes[0, 2]
    for au in ALGOS:
        sub = bmap.get(("K10-B", au), []); x = [r["window_end"] for r in sub]
        ax.plot(x, [r["actual_reward_mean"] for r in sub], color=COLORS[au], label=au)
    ax.set_title("Actual training reward (K10-B, M100)"); ax.set_ylabel("Actual reward"); finish_axes(ax); ax.legend(loc="best", frameon=False)
    ax = axes[1, 0]
    for au in ALGOS:
        sub = bmap.get(("K10-B", au), []); x = [r["window_end"] for r in sub]
        ax.plot(x, [r["fixed_denominator_ref_reward"] for r in sub], color=COLORS[au], label=au)
    ax.set_title("Fixed-denominator reference reward R_ref_A (M100)"); ax.set_ylabel("R_ref_A"); finish_axes(ax); ax.set_xlabel("Episode"); ax.legend(loc="best", frameon=False)
    ax = axes[1, 1]
    for au in ALGOS:
        sub = bmap.get(("K10-B", au), []); x = [r["window_end"] for r in sub]
        ax.plot(x, [r["actual_minus_fixed"] for r in sub], color=COLORS[au], label=au)
    ax.axhline(0.0, color="#777777", linestyle="--", linewidth=0.9)
    ax.set_title("Actual reward minus fixed-denominator reference (M100)"); ax.set_ylabel("Difference"); finish_axes(ax); ax.set_xlabel("Episode"); ax.legend(loc="best", frameon=False)
    # 6th panel: feedback volatility summary table (last 1000 M100 windows)
    ax = axes[1, 2]; ax.axis("off")
    lines = ["Last-1000 M100 reward volatility (std / CV):", ""]
    for au in ALGOS:
        sub = [r for r in bmap.get(("K10-B", au), []) if r["window_end"] > 4000]
        if not sub: continue
        a = np.asarray([r["actual_reward_mean"] for r in sub], float); f = np.asarray([r["fixed_denominator_ref_reward"] for r in sub], float)
        d = np.asarray([r["actual_minus_fixed"] for r in sub], float); den = np.asarray([r["latency_denominator_ms"] for r in sub], float)
        cv_a = a.std() / abs(a.mean()) if abs(a.mean()) > 1e-9 else float("nan")
        cv_f = f.std() / abs(f.mean()) if abs(f.mean()) > 1e-9 else float("nan")
        corr = float(np.corrcoef(den, d)[0, 1]) if den.std() > 0 and d.std() > 0 else float("nan")
        lines += [f"{au}: actual std={a.std():.4f}, cv={cv_a:.3f}; fixed std={f.std():.4f}, cv={cv_f:.3f}",
                  f"    diff mean={d.mean():.4f}, std={d.std():.4f}; corr(B, diff)={corr:.3f}", ""]
    lines += ["History SR fixed at episode start; updated only after", "reward settlement. Denominator feedback volatility", "measured by actual-minus-fixed and corr(B, diff)."]
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=7.2, family="monospace", transform=ax.transAxes)
    fig.suptitle("K10-B historical SR moderation analysis (M100): history SR, denominator B_i, actual vs fixed-denominator reward", y=1.00, fontsize=11.5)
    add_note(fig, "M100 real trailing 100 episodes; H_i = clip(H_raw,0.2,1.0), H_raw=(sum last<=100 +10)/(n+20); H_eff=0.5+0.5*H_i; B_i=200*(1+H_i); actual reward uses B_i, R_ref_A uses fixed 400 ms. Diff = actual - R_ref_A = denominator effect only (offline identity).")
    fig.tight_layout(rect=[0, 0.025, 1, 0.97]); save(fig, "K10B_HISTORICAL_SR_ANALYSIS")
    write_source("K10B_HISTORICAL_SR_ANALYSIS_source.csv", k10b_sr, list(k10b_sr[0].keys()) if k10b_sr else [])

    # ---------------- Figure 8: K9_K10_LAST500_COMPARISON ----------------
    # bars: 4 experiments x 3 algos; 6 panels
    by = {}
    for r in cm:
        by[(r["experiment"], r["algorithm"], r["period"])] = r
    panels8 = [
        ("sr", "Success rate (last 500)", "SR"),
        ("success_single_step_avg_ms", "Success task single-step latency (ms)", "Latency (ms)"),
        ("success_D_avg_ms", "Success task cumulative latency D (ms)", "D (ms)"),
        ("r_ref_9A_mean", "Unified reference reward R_ref_9A (last 500)", "R_ref_9A"),
        ("delta_actual_reward", "Reward improvement magnitude (last500 - first500 actual)", "Delta actual reward"),
        ("actual_reward_std", "Within-last500 actual reward std", "Reward std"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 7.6))
    x = np.arange(len(EXPS)); width = 0.8 / len(ALGOS)
    bar_rows = []
    for pi, (key, title, ylabel) in enumerate(panels8):
        ax = axes[pi // 3, pi % 3]
        for ai, au in enumerate(ALGOS):
            vals = []
            for exp in EXPS:
                if key == "delta_actual_reward":
                    f = by.get((exp, au, "first500")); l = by.get((exp, au, "last500"))
                    v = ((l["actual_reward_mean"] - f["actual_reward_mean"]) if (f and l and f.get("actual_reward_mean") is not None and l.get("actual_reward_mean") is not None) else np.nan)
                else:
                    v = by.get((exp, au, "last500"), {}).get(key, np.nan)
                vals.append(np.nan if v is None else v)
            bars = ax.bar(x + (ai - (len(ALGOS) - 1) / 2) * width, vals, width=width, color=COLORS[au], label=au, edgecolor="white", linewidth=0.4)
            for xi, v, b in zip(x, vals, bars):
                if v is None or (isinstance(v, float) and not np.isfinite(v)): continue
                ax.text(b.get_x() + b.get_width() / 2, v + (0.01 * (abs(v) + 1e-9)), f"{v:.3g}" if abs(v) >= 100 else f"{v:.3f}",
                        ha="center", va="bottom", fontsize=5.8, rotation=90)
            bar_rows.append({"metric": key, "algorithm": au, "values_json": json.dumps({e: (None if v is None or not np.isfinite(v) else v) for e, v in zip(EXPS, vals)})})
        ax.set_xticks(x); ax.set_xticklabels(EXPS); ax.set_title(title); ax.set_ylabel(ylabel)
        ax.legend(loc="best", frameon=False, ncol=3, fontsize=6.4); ax.grid(axis="y", alpha=0.25)
    fig.suptitle("K9-A / K9-C / K10-A / K10-B last-500 comparison by algorithm (K9: 3 algos; K10: 5 algos; bars annotated with values)", y=1.00, fontsize=11.5)
    add_note(fig, "Actual training rewards differ by reward function; reward-improvement magnitudes and std are per-run actual rewards (not directly comparable across formulas); R_ref_9A is unified offline reference (T=0 ->0; success-gated). K9-A/K9-C have historical 3 algorithms (DQN/DDPG/SAC); K10-A/K10-B have 5 algorithms (DQN/DDPG/SAC/TD3/PPO). K9-A/K9-C recomputed from raw historical per-task logs. Last 500 episodes = 4501-5000.")
    fig.tight_layout(rect=[0, 0.03, 1, 0.97]); save(fig, "K9_K10_LAST500_COMPARISON")
    write_source("K9_K10_LAST500_COMPARISON_source.csv",
                 [{"experiment": exp, "algorithm": au,
                   **{k: (by.get((exp, au, "last500"), {}).get(k) if k != "delta_actual_reward" else ((by.get((exp, au, "last500"), {}).get("actual_reward_mean") or 0) - (by.get((exp, au, "first500"), {}).get("actual_reward_mean") or 0))) for k in
                      ["sr", "success_single_step_avg_ms", "success_D_avg_ms", "r_ref_A_mean", "r_ref_9A_mean", "r_ref_9C_mean", "actual_reward_mean", "actual_reward_std", "delta_actual_reward"]}}
                  for exp in EXPS for au in ALGOS],
                 ["experiment","algorithm","sr","success_single_step_avg_ms","success_D_avg_ms","r_ref_A_mean","r_ref_9A_mean","r_ref_9C_mean","actual_reward_mean","actual_reward_std","delta_actual_reward"])
    # verify all expected files
    stems = ["K10_AB_M100_2x3", "K10_AB_REWARD_ZOOM_M100", "K10_AB_LATENCY_DIAGNOSTICS_M100", "K10_SUCCESS_FAILURE_DIAGNOSTICS",
             "K9_K10_COMPARISON_M100", "K9_K10_COMMON_REFERENCE_REWARD_M100", "K10B_HISTORICAL_SR_ANALYSIS", "K9_K10_LAST500_COMPARISON"]
    missing = [s for s in stems for ext in (".png", ".pdf") if not (PLOTS / f"{s}{ext}").exists()]
    print("K10_PLOTS_DONE", "stems", len(stems), "missing", missing, flush=True)
    return 0 if not missing else 4

if __name__ == "__main__":
    raise SystemExit(main())
