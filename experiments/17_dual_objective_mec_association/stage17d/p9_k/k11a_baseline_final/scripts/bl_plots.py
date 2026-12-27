#!/usr/bin/env python3
"""Reproducible Figures 1-8 for K11-A-Baseline-Final.

All figures: PNG >=300 dpi + vector PDF + source CSV; unified colors; solid
lines only; exact full backward moving windows (M100/M150/M200) with no extra
smoothing or fabricated data. Reads only derived CSVs (reproducible from real
training/evaluation logs).
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bl_common as bl

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np

CFG = bl.CONFIG
DATA = bl.DATA
PLOTS = bl.PLOTS
SRC = bl.SRC
DPI = int(CFG["figures"].get("dpi", 320))
COLORS = CFG["figures"]["colors"]
ALGOS = ["ddqn", "ddpg", "td3", "sac"]
LABEL = {"ddqn": "DDQN", "ddpg": "DDPG", "td3": "TD3", "sac": "SAC"}
NEW_KEY = "new_3layer_fixed1e-4"
ORIG_KEY = "orig_2layer_decay"
PPO_KEY = "orig_original_ppo"
STRAT_COLORS = {
    "ddqn_new": COLORS["ddqn"], "ddpg_new": COLORS["ddpg"], "td3_new": COLORS["td3"], "sac_new": COLORS["sac"],
    "hist_ppo": COLORS["original_ppo"], "hist_min_latency": COLORS["min_latency"],
    "hist_max_quality_sr": COLORS["max_quality_sr"], "hist_raga_sr": COLORS["raga_sr"],
}
STRAT_ORDER = ["ddqn_new", "ddpg_new", "td3_new", "sac_new", "hist_ppo", "hist_min_latency",
               "hist_max_quality_sr", "hist_raga_sr"]
STRAT_SHORT = {"ddqn_new": "DDQN-New", "ddpg_new": "DDPG-New", "td3_new": "TD3-New", "sac_new": "SAC-New",
               "hist_ppo": "Original PPO", "hist_min_latency": "Min-Latency",
               "hist_max_quality_sr": "Max-Quality-SR", "hist_raga_sr": "RAGA-SR"}


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.color": "#D9D9D9", "grid.linewidth": 0.6, "grid.alpha": 0.8,
        "axes.edgecolor": "#555555", "axes.linewidth": 0.8,
        "lines.linewidth": 1.45, "lines.linestyle": "-", "legend.frameon": True,
        "legend.framealpha": 0.95, "legend.edgecolor": "#CCCCCC",
    })


def read_csv(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        if x is None or str(x).strip() in ("", "None", "nan", "NaN"):
            return None
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def save_fig(fig, base):
    png = PLOTS / f"{base}.png"; pdf = PLOTS / f"{base}.pdf"
    fig.savefig(png, dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf), "png_bytes": png.stat().st_size,
            "pdf_bytes": pdf.stat().st_size, "dpi": DPI}


def load_reward_curves():
    rows = read_csv(DATA / "training_reward_m100_m150_m200.csv")
    curves = {}
    for r in rows:
        key = (r["config_key"], r["algorithm"])
        curves.setdefault(key, []).append({
            "episode": int(r["episode"]),
            "m100": fnum(r.get("reward_m100")),
            "m150": fnum(r.get("reward_m150")),
            "m200": fnum(r.get("reward_m200"))})
    for k in curves:
        curves[k].sort(key=lambda x: x["episode"])
    return curves


def load_sr_lat_curves():
    rows = read_csv(DATA / "training_sr_latency_m100_m200.csv")
    out = {}
    for r in rows:
        key = (r["config_key"], r["algorithm"])
        out.setdefault(key, []).append({
            "episode": int(r["episode"]),
            "sr100": fnum(r.get("sr_m100_pct")), "sr200": fnum(r.get("sr_m200_pct")),
            "lat100": fnum(r.get("success_latency_m100_ms")), "lat200": fnum(r.get("success_latency_m200_ms"))})
    for k in out:
        out[k].sort(key=lambda x: x["episode"])
    return out


def plot_xy(ax, xs, ys, color, label=None, lw=1.45):
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=lw, linestyle="-", label=label)


def yrange(vals, pad_frac=0.06, lo_cap=None, hi_cap=None):
    v = [x for x in vals if x is not None and math.isfinite(float(x))]
    if not v:
        return (0.0, 1.0)
    lo = min(v); hi = max(v)
    if hi - lo < 1e-9:
        lo -= 0.01; hi += 0.01
    span = hi - lo
    lo = lo - pad_frac * span; hi = hi + pad_frac * span
    if lo_cap is not None:
        lo = max(lo_cap, lo)
    if hi_cap is not None:
        hi = min(hi_cap, hi)
    return (lo, hi)


def fig1_fig2_common(fig_no, series_algos, base_name, config_label, title_prefix):
    rc = load_reward_curves(); sc = load_sr_lat_curves()
    # reward unified zoom across all six subplots data
    all_rew = []
    for algo in series_algos:
        for c in rc.get((NEW_KEY if algo != "ppo" else PPO_KEY, algo), []):
            all_rew += [c["m100"], c["m200"]]
    y_zoom = yrange(all_rew, 0.05, hi_cap=1.0)
    # latency unified limit
    all_lat = []
    for algo in series_algos:
        for c in sc.get((NEW_KEY if algo != "ppo" else PPO_KEY, algo), []):
            all_lat += [c["lat100"], c["lat200"]]
    lat_hi = max(all_lat) if all_lat else 300.0
    lat_hi = math.ceil(lat_hi / 25.0) * 25.0
    def draw(ylim_reward, suffix, reward_mode):
        fig, axes = plt.subplots(2, 3, figsize=(15.8, 8.4), sharex=True)
        src = []
        for ri, (win, rkey, srkey, latkey, wname) in enumerate([
                ("m100", "m100", "sr100", "lat100", "M100"), ("m200", "m200", "sr200", "lat200", "M200")]):
            for ci, (metric, title) in enumerate([("reward", f"Avg Reward {wname}"), ("sr", f"SR {wname} (%)"),
                                                   ("lat", f"Successful Avg Single-Step Latency {wname} (ms)")]):
                ax = axes[ri, ci]
                for algo in series_algos:
                    ckkey = NEW_KEY if algo != "ppo" else PPO_KEY
                    label = "Original K11-A PPO" if algo == "ppo" else LABEL[algo]
                    color = COLORS["original_ppo"] if algo == "ppo" else COLORS[algo]
                    c = rc.get((ckkey, algo), []) if metric == "reward" else sc.get((ckkey, algo), [])
                    xs = [x["episode"] for x in c]
                    if metric == "reward":
                        ys = [x[rkey] for x in c]
                    elif metric == "sr":
                        ys = [x[srkey] for x in c]
                    else:
                        ys = [x[latkey] for x in c]
                    plot_xy(ax, xs, ys, color, label)
                if metric == "reward":
                    ax.set_ylabel("Reward"); ax.set_title(f"({chr(97 + ri * 3 + ci)}) {title}")
                    ax.set_ylim(*ylim_reward)
                elif metric == "sr":
                    ax.set_ylabel("Success Rate (%)"); ax.set_title(f"({chr(97 + ri * 3 + ci)}) {title}")
                    ax.set_ylim(0, 100)
                else:
                    ax.set_ylabel("Latency (ms)"); ax.set_title(f"({chr(97 + ri * 3 + ci)}) {title}")
                    ax.set_ylim(0, lat_hi)
                ax.set_xlim(0, 6000); ax.set_xlabel("Episode")
        axes[0, 0].legend(loc="lower right", fontsize=7.5)
        fig.suptitle(f"{title_prefix} — {config_label} (Episodes 1–6000; reward y={reward_mode})", y=0.995)
        fig.tight_layout()
        res = save_fig(fig, base_name + suffix)
        return res
    # source CSV: all plotted points
    for algo in series_algos:
        ckkey = NEW_KEY if algo != "ppo" else PPO_KEY
        rmap = {x["episode"]: x for x in rc.get((ckkey, algo), [])}
        smap = {x["episode"]: x for x in sc.get((ckkey, algo), [])}
        for ep in range(100, 6001):
            rr = rmap.get(ep, {}); ss = smap.get(ep, {})
            src_row = {"figure": f"fig{fig_no}", "config_key": ckkey, "algorithm": algo,
                       "algorithm_label": "Original PPO" if algo == "ppo" else LABEL[algo], "episode": ep,
                       "reward_m100": rr.get("m100"), "reward_m200": rr.get("m200"),
                       "sr_m100_pct": ss.get("sr100"), "sr_m200_pct": ss.get("sr200"),
                       "success_latency_m100_ms": ss.get("lat100"), "success_latency_m200_ms": ss.get("lat200")}
            # collect in outer list
            if "src_all" not in locals():
                pass
    return y_zoom, lat_hi


def main():
    style()
    bl.ensure_dirs()
    manifest = {"time": bl.now_bjt(), "experiment": bl.EXP,
                "dpi": DPI, "styles": "white background; solid lines only; exact full backward moving windows; no extra smoothing",
                "palette": COLORS, "figures": {}}
    rc = load_reward_curves(); sc = load_sr_lat_curves()
    # ---------- Fig1 + Fig2 (with complete source CSV) ----------
    def make_fig12(fig_no, series_algos, base_name, config_label, title_prefix):
        all_rew = []
        for algo in series_algos:
            key = PPO_KEY if algo == "ppo" else NEW_KEY
            all_rew += [x["m100"] for x in rc.get((key, algo), [])] + [x["m200"] for x in rc.get((key, algo), [])]
        y_zoom = yrange(all_rew, 0.05, hi_cap=1.0)
        lat_vals = []
        for algo in series_algos:
            key = PPO_KEY if algo == "ppo" else NEW_KEY
            lat_vals += [x["lat100"] for x in sc.get((key, algo), []) if x["lat100"] is not None]
            lat_vals += [x["lat200"] for x in sc.get((key, algo), []) if x["lat200"] is not None]
        lat_hi = math.ceil((max(lat_vals) if lat_vals else 300.0) / 25.0) * 25.0
        src_rows = []
        for algo in series_algos:
            key = PPO_KEY if algo == "ppo" else NEW_KEY
            rmap = {x["episode"]: x for x in rc.get((key, algo), [])}
            smap = {x["episode"]: x for x in sc.get((key, algo), [])}
            for ep in range(100, 6001):
                rr = rmap.get(ep, {}); ss = smap.get(ep, {})
                src_rows.append({"config_key": key, "algorithm": algo,
                                 "algorithm_label": "Original PPO" if algo == "ppo" else LABEL[algo],
                                 "episode": ep, "reward_m100": rr.get("m100"), "reward_m200": rr.get("m200"),
                                 "sr_m100_pct": ss.get("sr100"), "sr_m200_pct": ss.get("sr200"),
                                 "success_latency_m100_ms": ss.get("lat100"), "success_latency_m200_ms": ss.get("lat200")})
        bl.write_csv(SRC / f"fig{fig_no}_source.csv", src_rows)
        def draw(ylim_rew, suffix, mode_txt):
            fig, axes = plt.subplots(2, 3, figsize=(15.8, 8.4), sharex=True)
            for ri, (rkey, srkey, latkey, wname) in enumerate([("m100", "sr100", "lat100", "M100"),
                                                               ("m200", "sr200", "lat200", "M200")]):
                for ci, metric in enumerate(["reward", "sr", "lat"]):
                    ax = axes[ri, ci]
                    for algo in series_algos:
                        key = PPO_KEY if algo == "ppo" else NEW_KEY
                        color = COLORS["original_ppo"] if algo == "ppo" else COLORS[algo]
                        label = "Original K11-A PPO" if algo == "ppo" else LABEL[algo]
                        if metric == "reward":
                            c = rc.get((key, algo), []); xs = [x["episode"] for x in c]; ys = [x[rkey] for x in c]
                        elif metric == "sr":
                            c = sc.get((key, algo), []); xs = [x["episode"] for x in c]; ys = [x[srkey] for x in c]
                        else:
                            c = sc.get((key, algo), []); xs = [x["episode"] for x in c]; ys = [x[latkey] for x in c]
                        plot_xy(ax, xs, ys, color, label)
                    if metric == "reward":
                        ax.set_title(f"({chr(97 + ri * 3 + ci)}) Avg Reward {wname}"); ax.set_ylabel("Reward")
                        ax.set_ylim(*ylim_rew)
                    elif metric == "sr":
                        ax.set_title(f"({chr(97 + ri * 3 + ci)}) Success Rate {wname}"); ax.set_ylabel("Success Rate (%)")
                        ax.set_ylim(0, 100)
                    else:
                        ax.set_title(f"({chr(97 + ri * 3 + ci)}) Successful Avg Single-Step Latency {wname}")
                        ax.set_ylabel("Latency (ms)"); ax.set_ylim(0, lat_hi)
                    ax.set_xlim(0, 6000); ax.set_xlabel("Episode")
            axes[0, 0].legend(loc="lower right", fontsize=7.5)
            fig.suptitle(f"{title_prefix} — {config_label} (Episodes 1–6000; reward y-axis: {mode_txt})", y=0.995)
            fig.tight_layout()
            return save_fig(fig, base_name + suffix)
        manifest["figures"][f"fig{fig_no}"] = draw(y_zoom, "", f"unified zoom {y_zoom[0]:.3f}–{y_zoom[1]:.3f}")
        manifest["figures"][f"fig{fig_no}_reward_0.5_1.0"] = draw((0.5, 1.0), "_reward_ylim_0.5_1.0", "0.5–1.0")
    make_fig12(1, ALGOS, "fig1_four_baselines_training_curves", "four non-PPO DRL baselines",
               "K11-A-Baseline-Final Training Curves (M100/M200)")
    make_fig12(2, ALGOS + ["ppo"], "fig2_five_drl_training_curves",
               "five DRL algorithms incl. Original K11-A PPO", "K11-A Training Curves: Five DRL Algorithms (M100/M200)")

    # ---------- Fig3 1x3 reward M100/M150/M200 (five algos) ----------
    five = ALGOS + ["ppo"]
    all_vals = []
    for algo in five:
        key = PPO_KEY if algo == "ppo" else NEW_KEY
        for c in rc.get((key, algo), []):
            all_vals += [c["m100"], c["m150"], c["m200"]]
    y3 = yrange(all_vals, 0.05, hi_cap=1.0)
    src3 = []
    for algo in five:
        key = PPO_KEY if algo == "ppo" else NEW_KEY
        col = COLORS["original_ppo"] if algo == "ppo" else COLORS[algo]
        lab = "Original K11-A PPO" if algo == "ppo" else LABEL[algo]
        for c in rc.get((key, algo), []):
            src3.append({"algorithm": algo, "algorithm_label": lab, "episode": c["episode"],
                         "reward_m100": c["m100"], "reward_m150": c["m150"], "reward_m200": c["m200"]})
    bl.write_csv(SRC / "fig3_source.csv", src3)
    def draw_fig3(ylim, suffix, mode):
        fig, axes = plt.subplots(1, 3, figsize=(21.0, 6.4), sharey=True)
        for ci, w in enumerate(("m100", "m150", "m200")):
            ax = axes[ci]
            for algo in five:
                key = PPO_KEY if algo == "ppo" else NEW_KEY
                col = COLORS["original_ppo"] if algo == "ppo" else COLORS[algo]
                lab = "Original K11-A PPO" if algo == "ppo" else LABEL[algo]
                c = rc.get((key, algo), [])
                plot_xy(ax, [x["episode"] for x in c], [x[w] for x in c], col, lab, lw=1.6)
            ax.set_title(f"({chr(97 + ci)}) Reward {w.upper()}")
            ax.set_xlim(0, 6000); ax.set_ylim(*ylim); ax.set_xlabel("Episode")
            ax.set_ylabel("Reward" if ci == 0 else "")
        axes[0].legend(loc="lower right", fontsize=8)
        fig.suptitle(f"K11-A-Baseline-Final: Five DRL Algorithms Reward M100/M150/M200 (Episodes 1–6000; y={mode})", y=1.01)
        fig.tight_layout()
        return save_fig(fig, "fig3_five_algos_reward_m100_m150_m200" + suffix)
    manifest["figures"]["fig3"] = draw_fig3(y3, "", f"unified zoom {y3[0]:.3f}–{y3[1]:.3f}")
    manifest["figures"]["fig3_ylim_0.5_1.0"] = draw_fig3((0.5, 1.0), "_reward_ylim_0.5_1.0", "0.5–1.0")

    # ---------- Fig4 2x4 original 2-layer vs new 3-layer M150/M200 ----------
    vals4 = []
    for a in ALGOS:
        for k in (ORIG_KEY, NEW_KEY):
            for c in rc.get((k, a), []):
                vals4 += [c["m150"], c["m200"]]
    y4 = yrange(vals4, 0.05, hi_cap=1.0)
    src4 = []
    fig, axes = plt.subplots(2, 4, figsize=(20.5, 8.6), sharex=True, sharey=True)
    for ci, a in enumerate(ALGOS):
        for ri, w in enumerate(("m150", "m200")):
            ax = axes[ri, ci]
            for key, color, lab in ((ORIG_KEY, COLORS["original_two_layer"], "Original 2-layer [256,256] + decayed LR"),
                                    (NEW_KEY, COLORS[a], "New 3-layer [256,256,256] + fixed LR 1e-4")):
                c = rc.get((key, a), [])
                plot_xy(ax, [x["episode"] for x in c], [x[w] for x in c], color, lab, lw=1.45)
                for x in c:
                    src4.append({"algorithm": a, "algorithm_label": LABEL[a], "config_key": key,
                                 "config_label": "original_2layer_decay" if key == ORIG_KEY else "new_3layer_fixed1e-4",
                                 "episode": x["episode"], "window": "M150" if w == "m150" else "M200",
                                 "reward": x[w]})
            ax.set_ylim(*y4); ax.set_xlim(0, 6000)
            ax.set_title(f"{LABEL[a]} — Reward {'M150' if w == 'm150' else 'M200'}")
            if ri == 1:
                ax.set_xlabel("Episode")
            if ci == 0:
                ax.set_ylabel("Reward")
            if ri == 0 and ci == 0:
                ax.legend(loc="lower right", fontsize=7)
    fig.suptitle(f"Original K11-A 2-layer Decayed-LR vs New 3-layer Fixed-LR-1e-4 (Reward M150/M200, unified y={y4[0]:.3f}–{y4[1]:.3f})", y=0.995)
    fig.tight_layout()
    manifest["figures"]["fig4"] = save_fig(fig, "fig4_original_vs_netdepth_reward_m150_m200")
    bl.write_csv(SRC / "fig4_source.csv", src4)

    # ---------- Fig5 2x2 Dev-300 C1 candidates ----------
    cand = read_csv(bl.ROOT / "dev300_c1_all_candidates.csv")
    src5 = []
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6))
    for bi, a in enumerate(ALGOS):
        ax = axes[bi // 2, bi % 2]
        rs = sorted([r for r in cand if r["algorithm_key"] == a], key=lambda r: int(r["episode"]))
        xs = [int(r["episode"]) for r in rs]
        ys = [fnum(r["dev300_avg_reward"]) for r in rs]
        ax.plot(xs, ys, color=COLORS[a], lw=1.7, linestyle="-", marker="o", markersize=6, markerfacecolor="white",
                markeredgecolor=COLORS[a], markeredgewidth=1.5, label=f"{LABEL[a]} Dev-300 J_C1")
        sel = next((r for r in rs if str(r.get("selected_flag")).lower() in ("true", "1")), None)
        if sel:
            sx = int(sel["episode"]); sy = fnum(sel["dev300_avg_reward"])
            ax.scatter([sx], [sy], s=110, color=COLORS[a], edgecolor="black", zorder=5)
            ax.annotate(f"C1 selected: Ep{sx}\nAvgReward={sy:.4f}", xy=(sx, sy), xytext=(12, 14),
                        textcoords="offset points", fontsize=8.5,
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#777777", lw=0.6),
                        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9))
        for r in rs:
            src5.append({"algorithm": a, "algorithm_label": LABEL[a], "episode": int(r["episode"]),
                         "dev300_avg_reward": fnum(r["dev300_avg_reward"]),
                         "dev300_sr_pct": fnum(r["dev300_sr_pct"]),
                         "dev300_success_avg_single_step_latency_ms": fnum(r["dev300_success_avg_single_step_latency_ms"]),
                         "selected_flag": r.get("selected_flag"),
                         "checkpoint_path": r.get("checkpoint_path"), "checkpoint_sha256": r.get("checkpoint_sha256")})
        ax.set_title(f"({chr(97 + bi)}) {LABEL[a]} — Dev-300 C1 Candidate Curve")
        ax.set_xlabel("Candidate Checkpoint Episode"); ax.set_ylabel("Dev-300 Avg Reward (J_C1)")
        ax.set_xticks(xs); ax.tick_params(axis="x", labelrotation=30)
        ax.legend(loc="best", fontsize=8)
    fig.suptitle("K11-A-Baseline-Final: Dev-300 C1 Screening — All 11 Candidates per Algorithm (all 44 × 300 tasks)", y=0.995)
    fig.tight_layout()
    manifest["figures"]["fig5"] = save_fig(fig, "fig5_dev300_c1_candidates")
    bl.write_csv(SRC / "fig5_source.csv", src5)

    # ---------- Fig6 8 strategies 2x3 ----------
    eight = {r["strategy_key"]: r for r in read_csv(bl.ROOT / "val_seen_8strategies_metrics.csv")}
    pareto = {r["strategy_key"]: r for r in read_csv(bl.ROOT / "val_seen_pareto_front.csv")}
    src6 = []
    fig, axes = plt.subplots(2, 3, figsize=(20.5, 10.2))
    panels = [("avg_reward", "(a) Avg Reward (Val-Seen, N=2498)", "reward4"),
              ("sr_pct", "(b) Success Rate (%)", "sr2"),
              ("L_success_ms", "(c) Successful Avg Single-Step Latency (ms)", "lat2"),
              ("C_success_ms", "(d) Successful Avg Cumulative Latency (ms)", "cum2"),
              ("sle_primary", "(e) SLE (SR × (1−0.9·L_success/400))", "sle4")]
    xs = np.arange(len(STRAT_ORDER))
    for pi, (metric, title, fmt) in enumerate(panels):
        ax = axes[pi // 3, pi % 3]
        vals = [fnum(eight[k].get(metric)) for k in STRAT_ORDER]
        cols = [STRAT_COLORS[k] for k in STRAT_ORDER]
        bars = ax.bar(xs, [0 if v is None else v for v in vals], color=cols, edgecolor=["#000000" if k == "hist_ppo" else "#333333" for k in STRAT_ORDER],
                      linewidth=0.9, width=0.72)
        for xi, v, k in zip(xs, vals, STRAT_ORDER):
            if v is None:
                txt = "NA"
            elif fmt == "reward4":
                txt = f"{v:.4f}"
            elif fmt == "sr2":
                txt = f"{v:.2f}%"
            elif fmt == "lat2":
                txt = f"{v:.2f}"
            elif fmt == "cum2":
                txt = f"{v:.2f}"
            else:
                txt = f"{v:.4f}"
            ax.text(xi, (0 if v is None else v), txt, ha="center", va="bottom", rotation=90, fontsize=6.8)
        ax.set_xticks(xs); ax.set_xticklabels([STRAT_SHORT[k] for k in STRAT_ORDER], rotation=35, ha="right", fontsize=7.5)
        ax.set_title(title)
        if metric == "avg_reward":
            ax.set_ylabel("Avg Reward")
        elif metric == "sr_pct":
            ax.set_ylabel("SR (%)")
        elif metric in ("L_success_ms", "C_success_ms"):
            ax.set_ylabel("ms")
        else:
            ax.set_ylabel("SLE")
        vmax = max([v for v in vals if v is not None] or [1.0])
        ax.set_ylim(0, vmax * 1.23 if vmax > 0 else 1.0)
        if pi == 0:
            # group distinction legend
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(facecolor="#BBBBBB", edgecolor="#333333", label="New DRL (3-layer, fixed LR 1e-4)"),
                               Patch(facecolor="#FFFFFF", edgecolor="#000000", label="Original PPO (historical 2-layer)"),
                               Patch(facecolor="#88AA88", edgecolor="#333333", label="Fixed strategies (historical)")],
                      loc="upper right", fontsize=6.5)
        for k in STRAT_ORDER:
            src6.append({"panel": f"({chr(97 + pi)})", "metric": metric, "strategy_key": k,
                         "strategy_label": eight[k].get("strategy_label"),
                         "value": fnum(eight[k].get(metric))})
    # panel (f): SR-Latency scatter + Pareto frontier
    ax = axes[1, 2]
    offsets6 = {"ddqn_new": (-78, 12), "ddpg_new": (8, 16), "td3_new": (10, -20),
                "sac_new": (-78, -16), "hist_ppo": (10, -18), "hist_min_latency": (-12, -26),
                "hist_max_quality_sr": (-84, 10), "hist_raga_sr": (12, 8)}
    for k in STRAT_ORDER:
        sr = fnum(eight[k].get("sr_pct")); ls = fnum(eight[k].get("L_success_ms"))
        if sr is None or ls is None:
            continue
        is_fixed = k.startswith("hist_") and k != "hist_ppo"
        marker = "o" if k.endswith("_new") else ("^" if k == "hist_ppo" else "s")
        edge = "#000000"
        ax.scatter([ls], [sr], s=145 if not is_fixed else 120, color=STRAT_COLORS[k], marker=marker,
                   edgecolor=edge, linewidth=1.2, zorder=4)
        ax.annotate(f"{STRAT_SHORT[k]} ({sr:.2f}%, {ls:.2f} ms)", (ls, sr),
                    xytext=offsets6.get(k, (6, 6)), textcoords="offset points", fontsize=7.0,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.72),
                    arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6))
        src6.append({"panel": "(f) SR-Latency Pareto", "metric": "scatter", "strategy_key": k,
                     "strategy_label": eight[k].get("strategy_label"), "sr_pct": sr, "L_success_ms": ls,
                     "avg_reward": fnum(eight[k].get("avg_reward")), "sle": fnum(eight[k].get("sle_primary")),
                     "non_dominated": pareto.get(k, {}).get("non_dominated")})
    front = [k for k in STRAT_ORDER if str(pareto.get(k, {}).get("non_dominated")).lower() in ("true", "1")]
    front_pts = sorted([(fnum(eight[k]["L_success_ms"]), fnum(eight[k]["sr_pct"]), k) for k in front])
    if len(front_pts) > 1:
        ax.plot([p[0] for p in front_pts], [p[1] for p in front_pts], color="#000000", lw=1.3, linestyle="-", label="Pareto frontier (non-dominated)")
    for p in front_pts:
        ax.scatter([p[0]], [p[1]], s=230, facecolors="none", edgecolors="#000000", linewidth=1.2, zorder=5)
    ax.set_xlabel("Successful Avg Single-Step Latency (ms)"); ax.set_ylabel("Success Rate (%)")
    ax.set_title("(f) SR–Latency Scatter & Pareto Frontier (non-dominated circled)")
    ax.legend(loc="lower left", fontsize=7)
    fig.suptitle("K11-A-Baseline-Final: Val-Seen Closed-Loop Eight-Strategy Comparison (4 new DRL + Original PPO + 3 fixed policies; N=2498)", y=0.995)
    fig.tight_layout()
    manifest["figures"]["fig6"] = save_fig(fig, "fig6_eight_strategies_val_seen")
    bl.write_csv(SRC / "fig6_source.csv", src6)
    bl.write_csv(SRC / "fig6_pareto_source.csv", [dict(r) for r in read_csv(bl.ROOT / "val_seen_pareto_front.csv")])

    # ---------- Fig7 original vs new grouped bars (4 metrics+SLE) ----------
    cmp_rows = {r["algorithm"]: r for r in read_csv(bl.ROOT / "val_seen_original_vs_netdepth.csv")}
    fig, axes = plt.subplots(1, 5, figsize=(22.0, 5.0))
    mets = [("avg_reward", "Avg Reward", "reward"), ("sr_pct", "Success Rate (%)", "sr"),
            ("L_success_ms", "Succ. Avg Single-Step Latency (ms)", "lat"),
            ("C_success_ms", "Succ. Avg Cumulative Latency (ms)", "cum"),
            ("sle_primary", "SLE", "sle")]
    src7 = []
    x7 = np.arange(len(ALGOS))
    for mi, (metric, title, fmt) in enumerate(mets):
        ax = axes[mi]
        new_vals = [fnum(cmp_rows[a].get("new_" + metric)) for a in ALGOS]
        old_vals = [fnum(cmp_rows[a].get("orig_" + metric)) for a in ALGOS]
        w = 0.36
        b1 = ax.bar(x7 - w / 2, [0 if v is None else v for v in old_vals], width=w,
                    color=COLORS["original_two_layer"], edgecolor="#333333", linewidth=0.8,
                    label="Original 2-layer [256,256], decayed LR")
        b2 = ax.bar(x7 + w / 2, [0 if v is None else v for v in new_vals], width=w,
                    color=[COLORS[a] for a in ALGOS], edgecolor="#222222", linewidth=0.8,
                    label="New 3-layer [256,256,256], fixed LR 1e-4")
        def txt(v):
            if v is None: return "NA"
            return f"{v:.4f}" if fmt in ("reward", "sle") else (f"{v:.2f}%" if fmt == "sr" else f"{v:.2f}")
        for xi, v in zip(x7 - w / 2, old_vals):
            if v is not None:
                ax.text(xi, v, txt(v), ha="center", va="bottom", rotation=90, fontsize=6.5)
        for xi, v in zip(x7 + w / 2, new_vals):
            if v is not None:
                ax.text(xi, v, txt(v), ha="center", va="bottom", rotation=90, fontsize=6.5)
        ax.set_xticks(x7); ax.set_xticklabels([LABEL[a] for a in ALGOS], fontsize=8)
        ax.set_title(title)
        vmax = max([v for v in (new_vals + old_vals) if v is not None] or [1.0])
        ax.set_ylim(0, vmax * 1.28 if vmax > 0 else 1.0)
        for a in ALGOS:
            src7.append({"algorithm": a, "algorithm_label": LABEL[a], "metric": metric,
                         "orig_2layer_decay": fnum(cmp_rows[a].get("orig_" + metric)),
                         "new_3layer_fixed1e-4": fnum(cmp_rows[a].get("new_" + metric))})
    axes[0].legend(loc="upper left", fontsize=6.8)
    fig.suptitle("Val-Seen: Original K11-A 2-layer Decayed-LR vs New 3-layer Fixed-LR-1e-4 (C1-selected checkpoints, N=2498)", y=1.01)
    fig.tight_layout()
    manifest["figures"]["fig7"] = save_fig(fig, "fig7_original_vs_netdepth_val_seen_bars")
    bl.write_csv(SRC / "fig7_source.csv", src7)

    # ---------- Fig8 heatmaps ----------
    tr_heat = read_csv(DATA / "training_action_heatmap.csv")
    vs_act = {r["strategy_key"]: r for r in read_csv(bl.ROOT / "val_seen_action_distribution.csv")}
    tr_mat = np.zeros((10, 4)); vs_mat = np.zeros((10, 4)); ex_mat = np.zeros((5, 4))
    src8 = []
    for ci, a in enumerate(ALGOS):
        for node in range(10):
            r = next((x for x in tr_heat if x["algorithm"] == a and x["config_key"] == NEW_KEY
                      and x["window"] == "1-6000" and int(x["node"]) == node), None)
            f = fnum(r["frequency"]) if r else None
            tr_mat[node, ci] = f if f is not None else 0.0
            src8.append({"panel": "(a) Training 10-node", "algorithm": a, "row": f"node_{node}", "node": node,
                         "count": fnum(r["count"]) if r else None, "frequency": f})
        rk = f"{a}_new"
        rr = vs_act.get(rk, {})
        for node in range(10):
            f = fnum(rr.get(f"mec_freq_node_{node}"))
            vs_mat[node, ci] = f if f is not None else 0.0
            src8.append({"panel": "(b) Val-Seen 10-node", "algorithm": a, "row": f"node_{node}", "node": node,
                         "count": fnum(rr.get(f"mec_count_node_{node}")), "frequency": f})
        for ei, ex in enumerate(["small", "medium", "ts", "tm", "large"]):
            f = fnum(rr.get(f"expert_freq_{ex}"))
            ex_mat[ei, ci] = f if f is not None else 0.0
            src8.append({"panel": "(c) Val-Seen 5-expert", "algorithm": a, "row": ex, "expert": ex,
                         "count": fnum(rr.get(f"expert_count_{ex}")), "frequency": f})
    vmax_all = max(float(tr_mat.max()), float(vs_mat.max()), float(ex_mat.max()))
    norm = Normalize(vmin=0.0, vmax=vmax_all if vmax_all > 0 else 1.0)
    fig, axes = plt.subplots(1, 3, figsize=(20.5, 7.6), gridspec_kw={"width_ratios": [1.0, 1.0, 0.8]})
    mats = [(tr_mat, [str(i) for i in range(10)], "MEC node", "(a) Training (1–6000) 10-node action frequency"),
            (vs_mat, [str(i) for i in range(10)], "MEC node", "(b) Val-Seen closed-loop 10-node MEC frequency"),
            (ex_mat, ["small", "medium", "ts", "tm", "large"], "Expert", "(c) Val-Seen closed-loop five-expert frequency")]
    for ai, (mat, ylabels, ylab, title) in enumerate(mats):
        ax = axes[ai]
        im = ax.imshow(mat, aspect="auto", cmap="Blues", norm=norm, origin="lower" if len(ylabels) == 10 else "upper")
        ax.set_xticks(range(4)); ax.set_xticklabels([LABEL[a] for a in ALGOS])
        ax.set_yticks(range(len(ylabels))); ax.set_yticklabels(ylabels)
        ax.set_ylabel(ylab); ax.set_title(title)
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                v = mat[r, c]
                ax.text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=7.2,
                        color="white" if v > 0.55 * norm.vmax else "black")
        # highlight TD3 column (index 2) for concentration
        if "Val-Seen" in title or "Training" in title:
            ax.add_patch(Rectangle((1.5, -0.5), 1.0, mat.shape[0], fill=False, edgecolor="#D55E00", linewidth=2.4, zorder=6))
            if len(ax.get_xticklabels()) > 2:
                ax.get_xticklabels()[2].set_color("#D55E00")
                ax.get_xticklabels()[2].set_fontweight("bold")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.86, pad=0.015)
    cbar.set_label("Frequency (unified color scale across panels)")
    fig.suptitle("K11-A-Baseline-Final: Action / Expert Selection Heatmaps (new 4 algorithms; unified node order & color range; TD3 concentration highlighted)", y=1.01)
    manifest["figures"]["fig8"] = save_fig(fig, "fig8_action_expert_heatmaps")
    bl.write_csv(SRC / "fig8_source.csv", src8)
    manifest["figure_sources"] = {f"fig{i}": [f"fig{i}_source.csv"] for i in range(1, 9)}
    bl.write_json_atomic(PLOTS / "plot_manifest.json", manifest)
    bl.write_json_atomic(DATA / "plots_done.json", {"time": bl.now_bjt(), "figures": list(manifest["figures"].keys()),
                                                    "dpi": DPI})
    print(json.dumps({"figures": {k: {"png": v["png"], "pdf": v["pdf"]} for k, v in manifest["figures"].items()}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
