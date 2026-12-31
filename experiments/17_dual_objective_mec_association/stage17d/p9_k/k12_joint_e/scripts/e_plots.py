#!/usr/bin/env python3
"""K12-Joint-E Figures 1-10: raw training records, complete sliding windows M100/M150/M200, no extra smoothing.

Each figure saves PNG>=300dpi, PDF, source CSV and a per-figure plotting script snapshot under plots/.
Reads only actual E training histories/offline diagnostics and read-only K12-B/C baseline histories.
"""
from __future__ import annotations
import argparse, copy, csv, gzip, json, math, shutil, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE)); import j_common as jc

PRIORITY = ["sac_hybrid", "ddqn_branch", "ddpg_a", "ddpg_b"]
LABEL = {"sac_hybrid": "SAC-Hybrid", "ddqn_branch": "DDQN-Branch", "ddpg_a": "DDPG-A", "ddpg_b": "DDPG-B",
         "sac_original": "SAC-Original", "ddqn_original": "DDQN-Original", "dqdn_original": "DQN-Original",
         "ppo_2x256": "PPO-2x256", "ddpg_2x256": "DDPG-2x256", "td3_2x256": "TD3-2x256"}
RUN = {a: Path(jc.CONFIG["algorithms"][a]["run_dir"]) for a in PRIORITY}
BASES = {"sac_original": Path("/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-SAC-Original/history.jsonl"),
         "ddqn_original": Path("/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-DDQN-Original/history.jsonl"),
         "dqdn_original": Path("/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-DQN-Original/history.jsonl"),
         "ppo_2x256": Path("/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-PPO-Continue6000/history.jsonl"),
         "ddpg_2x256": Path("/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-DDPG-2x256/history.jsonl"),
         "td3_2x256": Path("/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-TD3-2x256/history.jsonl")}
COLORS = {"sac_hybrid": "#0072B2", "sac_original": "#D55E00", "ddqn_branch": "#0072B2", "ddqn_original": "#D55E00",
          "ddpg_2x256": "#009E73", "ddpg_a": "#0072B2", "ddpg_b": "#D55E00", "ppo_2x256": "#CC79A7",
          "td3_2x256": "#E69F00", "dqdn_original": "#56B4E9"}
FIGS = ROOT / "plots" / "figures"; SRC = ROOT / "plots" / "source"
MANIFEST = []


def load_hist(path, limit=None):
    rows = []
    p = Path(path)
    if not p.exists(): return rows
    with open(p, encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            try: rows.append(json.loads(ln))
            except Exception: continue
            if limit and len(rows) >= limit: break
    return rows


def reward_of(r): return float(r.get("episode_reward", r.get("actual_episode_reward")))
def lat_of(r):
    if r.get("success"):
        v = r.get("avg_single_step_latency_ms")
        if v is None and r.get("T_i"): v = float(r.get("cumulative_latency_ms")) / float(r.get("T_i"))
        return float(v) if v is not None and math.isfinite(float(v)) else None
    return None


def rolling(rows, window, metric):
    out = []; buf = []
    for r in rows:
        if metric == "reward": v = reward_of(r)
        elif metric == "sr": v = 1.0 if r.get("success") else 0.0
        elif metric == "latency": v = lat_of(r)
        else: v = r.get(metric)
        buf.append(v)
        if len(buf) > window: buf.pop(0)
        if len(buf) < window: out.append(None); continue
        if metric == "latency":
            vv = [x for x in buf if x is not None]; out.append(float(np.mean(vv)) if vv else None)
        else:
            vv = [float(x) for x in buf if x is not None and math.isfinite(float(x))]
            out.append(float(np.mean(vv)) if vv else None)
    return out


def save_fig(fig, num, name, source_rows, source_fields=None):
    FIGS.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
    png = FIGS / f"fig{num}_{name}.png"; pdf = FIGS / f"fig{num}_{name}.pdf"
    fig.savefig(png, dpi=320, bbox_inches="tight"); fig.savefig(pdf, bbox_inches="tight"); plt.close(fig)
    csvp = SRC / f"fig{num}_{name}_source.csv"
    if source_rows:
        fields = source_fields or list(source_rows[0].keys())
        jc.write_csv(csvp, [{k: (round(v, 8) if isinstance(v, float) and math.isfinite(v) else v) for k, v in row.items()} for row in source_rows], fieldnames=fields)
    # per-figure plotting script wrapper
    wrapper = SRC / f"plot_fig{num}.py"
    wrapper.write_text(f'''#!/usr/bin/env python3
"""Plotting script snapshot for K12-Joint-E Figure {num} ({name}).
Run: /home/zhangty/envs/citynav-mec/bin/python {HERE / "e_plots.py"} --fig {num}
Source CSV: {csvp}
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path({str(HERE)!r})))
import e_plots
if __name__ == "__main__":
    e_plots.main(["--fig", "{num}"])
''', encoding="utf-8")
    MANIFEST.append({"figure": int(num), "name": name, "png": str(png), "pdf": str(pdf), "source_csv": str(csvp),
                     "script": str(wrapper), "png_bytes": png.stat().st_size, "pdf_bytes": pdf.stat().st_size,
                     "source_rows": len(source_rows), "dpi": 320})
    print("SAVED", png.name, "rows", len(source_rows), flush=True)


def style_axis(ax, title, xlabel, ylabel, ylim=None):
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=9); ax.set_ylabel(ylabel, fontsize=9)
    if ylim is not None: ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)


def get_series(rows, window, metric):
    vals = rolling(rows, window, metric)
    eps = [int(r.get("episode", i + 1)) for i, r in enumerate(rows)]
    return eps, vals


def plot_fig1(ctx):
    algos = [("sac_hybrid", "SAC-Hybrid"), ("sac_original", "SAC-Original"), ("ddqn_branch", "DDQN-Branch"), ("ddqn_original", "DDQN-Original")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), sharex=True)
    src = []
    for row, (a, b, title) in enumerate([("sac_hybrid", "sac_original", "SAC"), ("ddqn_branch", "ddqn_original", "DDQN")]):
        for col, met in enumerate(["reward", "sr", "latency"]):
            ax = axes[row, col]
            for key in (a, b):
                rows = ctx["hist"][key]
                eps, vals = get_series(rows, 200, met)
                y = [(v * 100.0 if met == "sr" and v is not None else v) for v in vals]
                ax.plot(eps, y, color=COLORS[key], lw=1.8, label=LABEL[key])
                for e, v in zip(eps, y):
                    if len(src) < 500000: src.append({"panel": f"{title}_{met}_M200", "algorithm": LABEL[key], "episode": e, "metric": met, "window": 200, "value": v})
            yl = (0.4, 0.85) if met == "reward" else ((0, 100) if met == "sr" else None)
            ylab = "M200 reward" if met == "reward" else ("M200 success rate (%)" if met == "sr" else "M200 success single-step latency (ms)")
            style_axis(ax, f"{title} — {met.upper()} (M200)", "Episode", ylab, yl)
            if col == 0: ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Figure 1. SAC / DDQN before-after training curves (M200, 4000 episodes)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, 1, "sac_ddqn_before_after", src)


def plot_fig2(ctx):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), sharex=True)
    src = []
    for row, (a, b, title) in enumerate([("sac_hybrid", "sac_original", "SAC"), ("ddqn_branch", "ddqn_original", "DDQN")]):
        for col, win in enumerate([100, 150, 200]):
            ax = axes[row, col]
            for key in (a, b):
                rows = ctx["hist"][key]
                eps, vals = get_series(rows, win, "reward")
                ax.plot(eps, vals, color=COLORS[key], lw=1.8, label=LABEL[key])
                for e, v in zip(eps, vals): src.append({"panel": f"{title}_reward_M{win}", "algorithm": LABEL[key], "episode": e, "metric": "reward", "window": win, "value": v})
            style_axis(ax, f"{title} — Reward (M{win})", "Episode", f"M{win} reward", (0.4, 0.85))
            if col == 0: ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Figure 2. SAC / DDQN reward with M100 / M150 / M200 windows", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, 2, "sac_ddqn_reward_windows", src)


def plot_fig3(ctx):
    algos = [("ddpg_2x256", "DDPG-Original"), ("ddpg_a", "DDPG-A"), ("ddpg_b", "DDPG-B")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), sharex=True)
    src = []
    for row, win in enumerate([100, 200]):
        for col, met in enumerate(["reward", "sr", "latency"]):
            ax = axes[row, col]
            for key, lab in algos:
                rows = ctx["hist"][key]
                eps, vals = get_series(rows, win, met)
                y = [(v * 100.0 if met == "sr" and v is not None else v) for v in vals]
                ax.plot(eps, y, color=COLORS[key], lw=1.8, label=lab)
                for e, v in zip(eps, y): src.append({"panel": f"{met}_M{win}", "algorithm": lab, "episode": e, "metric": met, "window": win, "value": v})
            yl = (0.5, 0.85) if met == "reward" else ((0, 100) if met == "sr" else None)
            ylab = "Reward" if met == "reward" else ("Success rate (%)" if met == "sr" else "Success single-step latency (ms)")
            style_axis(ax, f"{met.upper()} — M{win} (6000 ep)", "Episode", ylab, yl)
            if col == 0: ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Figure 3. DDPG-Original / DDPG-A / DDPG-B training curves (M100 & M200)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, 3, "ddpg3_curves", src)


def plot_fig4(ctx):
    algos = [("ddpg_2x256", "DDPG-Original"), ("ddpg_a", "DDPG-A"), ("ddpg_b", "DDPG-B")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
    src = []
    for col, win in enumerate([100, 150, 200]):
        ax = axes[col]; allv = []
        for key, lab in algos:
            rows = ctx["hist"][key]; eps, vals = get_series(rows, win, "reward")
            ax.plot(eps, vals, color=COLORS[key], lw=1.8, label=lab)
            allv += [v for v in vals if v is not None]
            for e, v in zip(eps, vals): src.append({"panel": f"reward_M{win}", "algorithm": lab, "episode": e, "metric": "reward", "window": win, "value": v})
        lo, hi = (min(allv), max(allv)) if allv else (0.5, 0.85)
        pad = max((hi - lo) * 0.05, 0.005)
        style_axis(ax, f"DDPG-3 reward zoom — M{win}", "Episode", f"M{win} reward", (max(0.0, lo - pad), min(1.0, hi + pad)))
        if col == 0: ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Figure 4. DDPG-3 reward zoom with M100 / M150 / M200 (no truncation)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, 4, "ddpg3_reward_zoom", src)


def plot_fig5(ctx):
    algos = [("ppo_2x256", "PPO-2x256"), ("ddpg_2x256", "DDPG-Original"), ("td3_2x256", "TD3-2x256"), ("ddpg_a", "DDPG-A"), ("ddpg_b", "DDPG-B")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    src = []
    for col, met in enumerate(["reward", "sr", "latency"]):
        ax = axes[col]
        for key, lab in algos:
            rows = ctx["hist"][key]; eps, vals = get_series(rows, 200, met)
            y = [(v * 100.0 if met == "sr" and v is not None else v) for v in vals]
            ax.plot(eps, y, color=COLORS[key], lw=1.8, label=lab)
            for e, v in zip(eps, y): src.append({"panel": f"{met}_M200", "algorithm": lab, "episode": e, "metric": met, "window": 200, "value": v})
        ylab = "M200 reward" if met == "reward" else ("M200 success rate (%)" if met == "sr" else "M200 success single-step latency (ms)")
        style_axis(ax, f"{met.upper()} — M200", "Episode", ylab, ((0.5, 0.85) if met == "reward" else ((0, 100) if met == "sr" else None)))
        if col == 0: ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Figure 5. PPO / DDPG / TD3 / DDPG-A / DDPG-B (M200, 6000 episodes)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, 5, "five_ddpg_ppo_td3", src)


def plot_fig6(ctx):
    algos = [("ppo_2x256", "PPO-2x256"), ("ddpg_2x256", "DDPG-Original"), ("td3_2x256", "TD3-2x256"),
             ("dqdn_original", "DQN-Original"), ("ddqn_branch", "DDQN-Branch"), ("sac_hybrid", "SAC-Hybrid"),
             ("ddpg_a", "DDPG-A"), ("ddpg_b", "DDPG-B")]
    colors = ["#CC79A7", "#009E73", "#E69F00", "#56B4E9", "#0072B2", "#D55E00", "#008080", "#8B4513"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    src = []
    for col, met in enumerate(["reward", "sr", "latency"]):
        ax = axes[col]
        for ci, (key, lab) in enumerate(algos):
            rows = ctx["hist"][key][:4000]; eps, vals = get_series(rows, 200, met)
            y = [(v * 100.0 if met == "sr" and v is not None else v) for v in vals]
            ax.plot(eps, y, color=colors[ci], lw=1.6, label=lab)
            for e, v in zip(eps, y): src.append({"panel": f"{met}_M200_first4000", "algorithm": lab, "episode": e, "metric": met, "window": 200, "value": v})
        ylab = "M200 reward" if met == "reward" else ("M200 success rate (%)" if met == "sr" else "M200 success single-step latency (ms)")
        style_axis(ax, f"{met.upper()} — M200 (first 4000)", "Episode", ylab, ((0.4, 0.85) if met == "reward" else ((0, 100) if met == "sr" else None)))
        if col == 0: ax.legend(fontsize=6.5, frameon=False, ncol=2)
    fig.suptitle("Figure 6. All current DRL unified first 4000 episodes (M200)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, 6, "all_drl_first4000", src)


def plot_fig7(ctx):
    dpath = jc.DATA / "diagnostics_sac.json"
    if not dpath.exists(): return
    d = json.loads(dpath.read_text())
    panels = [("sac_alpha", "Alpha"), ("entropy", "Entropy (reported)"), ("entropy_gap", "Entropy gap H - H_target"),
              ("mean_power_w", "Mean power (W)"), ("mean_bandwidth_hz", "Mean bandwidth (MHz)"), ("td_error", "TD error")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6))
    src = []
    for ax, (key, title) in zip(axes.flatten(), panels):
        for series, lab, col in [("candidate", "SAC-Hybrid", COLORS["sac_hybrid"]), ("baseline", "SAC-Original", COLORS["sac_original"])]:
            bl = d[series].get("blocks", [])
            xs = [(b["start"] + b["end"]) / 2.0 for b in bl if b.get(key) is not None]
            ys = []
            for b in bl:
                if b.get(key) is None: continue
                v = b[key]
                if key == "mean_bandwidth_hz": v = v / 1e6
                ys.append(v)
            if xs: ax.plot(xs, ys, marker="o", ms=4, lw=1.8, color=col, label=lab)
            for x, y in zip(xs, ys): src.append({"panel": key, "algorithm": lab, "episode_center": x, "value": y})
        style_axis(ax, title, "Episode (500-ep block center)", title)
        if key in ("sac_alpha", "entropy_gap"): ax.axhline(0, color="gray", lw=0.7, ls="--")
        if key == "entropy": ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Figure 7. SAC before/after: alpha, entropy, entropy gap, power, bandwidth, TD error", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, 7, "sac_diagnostics", src)


def plot_fig8(ctx):
    dpath = jc.DATA / "diagnostics_ddqn.json"
    if not dpath.exists(): return
    d = json.loads(dpath.read_text())
    eps = [1000, 2000, 3000, 4000]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8))
    src = []
    def get(series, ep, path):
        v = d.get(series, {}).get(str(ep), {})
        for k in path: v = (v or {}).get(k) if isinstance(v, dict) else None
        return v
    panels = [
        ("BW Q ranking accuracy", lambda s, e: get(s, e, ["bandwidth_ranking_accuracy", "ranking_accuracy"])),
        ("Power Q ranking accuracy", lambda s, e: get(s, e, ["power_ranking_accuracy", "ranking_accuracy"])),
        ("TD error (training, 200-ep mean)", lambda s, e: get(s, e, ["train_td_error_mean_200ep"])),
        ("Spearman(Q, -latency)", lambda s, e: get(s, e, ["spearman_Q_vs_neg_service_latency", "mean"])),
        ("Same-MEC latency regret (ms)", lambda s, e: get(s, e, ["same_mec_latency_regret_ms", "mean"])),
    ]
    for ax, (title, fn) in zip(axes.flatten()[:5], panels):
        for series, lab, col in [("candidate", "DDQN-Branch", COLORS["ddqn_branch"]), ("baseline", "DDQN-Original", COLORS["ddqn_original"])]:
            ys = [fn(series, e) for e in eps]
            xs = [e for e, y in zip(eps, ys) if y is not None]; yv = [y for y in ys if y is not None]
            if xs: ax.plot(xs, yv, marker="o", ms=5, lw=1.8, color=col, label=lab)
            for e, y in zip(eps, ys):
                if y is not None: src.append({"panel": title, "algorithm": lab, "episode": e, "value": y})
        style_axis(ax, title, "Checkpoint episode", title)
        if title.startswith("BW") or title.startswith("Power"): ax.set_ylim(0, 1.02); ax.legend(fontsize=8, frameon=False)
        if title.startswith("Spearman"): ax.set_ylim(-1.02, 1.02)
    # resource slots at Ep4000
    ax = axes.flatten()[5]
    slot_rows = []
    sp = jc.SRC / "fig8_ddqn_slot_distributions_source.csv"
    if sp.exists():
        with open(sp) as f:
            for r in csv.DictReader(f):
                if int(r["episode"]) == 4000: slot_rows.append(r)
    labels = [f"P{p}" for p in range(4)] + [f"B{b}" for b in range(6)]
    def vals_for(series, kind, n):
        return [float(next((r["fraction"] for r in slot_rows if r["series"] == series and r["kind"] == kind and r["slot"] == str(i)), 0.0)) for i in range(n)]
    x = np.arange(10); w = 0.38
    bvals = vals_for("DDQN-Branch", "power", 4) + vals_for("DDQN-Branch", "bandwidth", 6)
    ovals = vals_for("DDQN-Original", "power", 4) + vals_for("DDQN-Original", "bandwidth", 6)
    ax.bar(x - w / 2, bvals, w, color=COLORS["ddqn_branch"], label="DDQN-Branch")
    ax.bar(x + w / 2, ovals, w, color=COLORS["ddqn_original"], label="DDQN-Original")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8); style_axis(ax, "Resource slot distribution (Ep4000)", "Slot", "Fraction")
    ax.legend(fontsize=8, frameon=False)
    for i, (b, o) in enumerate(zip(bvals, ovals)):
        src.append({"panel": "resource_slot_fraction_ep4000", "algorithm": "DDQN-Branch", "episode": 4000, "slot": labels[i], "value": b})
        src.append({"panel": "resource_slot_fraction_ep4000", "algorithm": "DDQN-Original", "episode": 4000, "slot": labels[i], "value": o})
    fig.suptitle("Figure 8. DDQN before/after: Q ranking, latency regret, TD error, resource slots", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, 8, "ddqn_diagnostics", src)


def plot_fig9(ctx):
    keys = [("ddpg_2x256", "DDPG-Original"), ("ddpg_a", "DDPG-A"), ("ddpg_b", "DDPG-B")]
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8))
    src = []
    panels = [("mean_power_w", "Mean power (W)"), ("mean_bandwidth_hz", "Mean bandwidth (MHz)"),
              ("joint_sat95", "Joint saturation >=95%"), ("node_power_range_mean", "Node resource output difference (W)"),
              ("max_node_share", "MEC concentration (max share)")]
    for col, (key, title) in enumerate(panels):
        ax = axes[col]
        for akey, lab in keys:
            rows = ctx["hist"][akey]
            if key == "node_power_range_mean":
                if akey != "ddpg_a": continue
                eps, vals = get_series(rows, 200, key)
                ax.plot(eps, vals, color=COLORS[akey], lw=1.8, label=lab + " (per-node range)")
                for e, v in zip(eps, vals): src.append({"panel": key, "algorithm": lab, "episode": e, "value": v})
            else:
                if key == "mean_bandwidth_hz":
                    eps, vals = get_series(rows, 200, key); vals = [v / 1e6 if v is not None else None for v in vals]
                else:
                    eps, vals = get_series(rows, 200, key)
                ax.plot(eps, vals, color=COLORS[akey] if akey != "ddpg_2x256" else "#009E73", lw=1.8, label=lab)
                for e, v in zip(eps, vals): src.append({"panel": key, "algorithm": lab, "episode": e, "value": v})
        style_axis(ax, title, "Episode", title)
        if key == "node_power_range_mean":
            ax.text(0.03, 0.95, "Original/B have no per-node\nconditional resource heads (diff=0)", transform=ax.transAxes, fontsize=7, va="top")
        if col == 0: ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Figure 9. DDPG-3 resource decisions (M200): power, bandwidth, saturation, output differences, MEC concentration", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_fig(fig, 9, "ddpg3_resource_decisions", src)


def plot_fig10(ctx):
    dpath = jc.DATA / "diagnostics_ddpg_b.json"
    if not dpath.exists(): return
    d = json.loads(dpath.read_text())
    bl = d.get("blocks500", [])
    diag = d.get("diag_every100_updates", [])
    fig, axes = plt.subplots(2, 4, figsize=(17, 6.8))
    src = []
    panels = [("mean_q_nav", "Q_nav (mean)"), ("mean_q_lat", "Q_lat (mean)"), ("mean_q_joint", "Q_joint = 0.1 Q_nav + 0.9 Q_lat"),
              ("td_error_nav", "TD error nav"), ("td_error_lat", "TD error lat"), ("diag_nav_lat_grad_cosine", "Actor gradient cosine (nav vs lat)"),
              ("diag_nav_lat_grad_conflict_element_fraction", "Gradient conflict fraction"), ("diag_weighted_over_0.1nav_plus_0.9lat", "Weighted/unweighted gradient ratio")]
    for ax, (key, title) in zip(axes.flatten(), panels):
        if key.startswith("diag_"):
            xs = [r.get("episode") for r in diag if r.get(key) is not None]
            ys = [r.get(key) for r in diag if r.get(key) is not None]
            if xs: ax.plot(xs, ys, color=COLORS["ddpg_b"], lw=1.4)
            for x, y in zip(xs, ys): src.append({"panel": key, "algorithm": "DDPG-B", "episode": x, "value": y})
        else:
            xs = [(b["start"] + b["end"]) / 2.0 for b in bl if b.get(key) is not None]
            ys = [b[key] for b in bl if b.get(key) is not None]
            if xs: ax.plot(xs, ys, marker="o", ms=4, lw=1.8, color=COLORS["ddpg_b"])
            for x, y in zip(xs, ys): src.append({"panel": key, "algorithm": "DDPG-B", "episode": x, "value": y})
        style_axis(ax, title, "Episode (block center / diag update episode)", title)
    fig.suptitle("Figure 10. DDPG-B: Q_nav / Q_lat / Q_joint, value estimation errors, gradient conflict", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, 10, "ddpg_b_dual_value", src)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--fig", type=int, default=0); args = ap.parse_args(argv)
    FIGS.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
    # source data ctx
    hist = {}
    for a in PRIORITY: hist[a] = load_hist(RUN[a] / "history.jsonl")
    for k, p in BASES.items():
        rows = load_hist(p)
        if k == "ppo_2x256" and len(rows) > 6000: rows = rows[:6000]
        if k in ("ddpg_2x256", "td3_2x256") and len(rows) > 6000: rows = rows[:6000]
        if k in ("sac_original", "ddqn_original", "dqdn_original") and len(rows) > 4000: rows = rows[:4000]
        hist[k] = rows
    ctx = {"hist": hist}
    funcs = {1: plot_fig1, 2: plot_fig2, 3: plot_fig3, 4: plot_fig4, 5: plot_fig5, 6: plot_fig6, 7: plot_fig7, 8: plot_fig8, 9: plot_fig9, 10: plot_fig10}
    todo = [args.fig] if args.fig else list(range(1, 11))
    for n in todo:
        if n not in funcs: raise SystemExit(f"unknown figure {n}")
        funcs[n](ctx)
    # script snapshot and manifest
    shutil.copyfile(HERE / "e_plots.py", SRC / "plot_all_figures_e_plots.py")
    if args.fig == 0:
        jc.write_json_atomic(SRC / "figures_manifest.json", {"time": jc.now_bjt(), "experiment": jc.EXP, "figures": MANIFEST,
            "note": "raw training records; complete sliding windows M100/M150/M200; no extra smoothing; PNG>=300dpi + PDF + source CSV + plotting script"})
    print(json.dumps({"ok": True, "figures_done": todo, "manifest": str(SRC / "figures_manifest.json")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
