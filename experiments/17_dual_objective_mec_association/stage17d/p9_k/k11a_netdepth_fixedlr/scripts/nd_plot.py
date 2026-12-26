#!/usr/bin/env python3
"""Reproducible plotting for K11-A-NetDepth-FixedLR (Figures 1-6 + zooms).

All curves use exact full-100-episode sliding windows from real logs; no extra
smoothing, no dashed lines, no deleting outliers. PNG >=300dpi + PDF + source CSV.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import nd_common as nd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

TASKS = nd.TASKS
ALGOS = ["ddqn", "ddpg", "td3", "sac"]
E_EP = int(nd.CONFIG.get("episodes", 5000))
CMP_EP = 4000
ALGO_LABEL = {"ddqn": "DDQN", "ddpg": "DDPG", "td3": "TD3", "sac": "SAC"}
ALGO_COLOR = {"ddqn": "#0072B2", "ddpg": "#D55E00", "td3": "#009E73", "sac": "#CC79A7"}
CONFIG_ORDER = ["A_256_256_decay", "B_128_128_decay", "C_256_128_decay", "D_256_256_fixed", "E_256_256_256_fixed"]
CONFIG_LABEL = {
    "A_256_256_decay": "256-256 + decayed LR",
    "B_128_128_decay": "128-128 + decayed LR",
    "C_256_128_decay": "256-128 + decayed LR",
    "D_256_256_fixed": "256-256 + fixed LR",
    "E_256_256_256_fixed": "256-256-256 + fixed LR",
}
CONFIG_COLOR = {
    "A_256_256_decay": "#0072B2",
    "B_128_128_decay": "#E69F00",
    "C_256_128_decay": "#009E73",
    "D_256_256_fixed": "#CC79A7",
    "E_256_256_256_fixed": "#D55E00",
}
PPO_ORDER = ["Original_PPO", "PPO-A", "PPO-B", "PPO-C"]
PPO_COLOR = {"Original_PPO": "#000000", "PPO-A": "#0072B2", "PPO-B": "#E69F00", "PPO-C": "#009E73"}
SERIES8_COLOR = {
    "Original PPO": "#000000", "PPO-A": "#56B4E9", "PPO-B": "#E69F00", "PPO-C": "#009E73",
    "DDQN-256-256-256-FixedLR": "#0072B2", "DDPG-256-256-256-FixedLR": "#D55E00",
    "TD3-256-256-256-FixedLR": "#CC79A7", "SAC-256-256-256-FixedLR": "#8C564B",
}

PLOTS = nd.PLOTS
SRC = PLOTS / "source"
PLOTS.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)

FONT = "DejaVu Sans"


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": FONT, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.color": "#D9D9D9", "grid.linewidth": 0.6, "grid.alpha": 0.8,
        "axes.edgecolor": "#555555", "axes.linewidth": 0.8,
        "lines.linewidth": 1.4, "lines.linestyle": "-", "legend.frameon": True,
        "legend.framealpha": 0.95, "legend.edgecolor": "#CCCCCC",
    })


def read_csv(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fieldnames=None):
    nd.write_csv(path, rows, fieldnames)


def fnum(x):
    try:
        if x is None or str(x).strip() in ("", "None", "nan"):
            return None
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def save_fig(fig, base):
    png = PLOTS / f"{base}.png"; pdf = PLOTS / f"{base}.pdf"
    fig.savefig(png, dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf), "png_bytes": png.stat().st_size, "pdf_bytes": pdf.stat().st_size}


def load_curves():
    rows = read_csv(nd.DATA / "m100_curves_all_configs.csv")
    curves = {}
    for r in rows:
        key = (r["config"], r["algorithm"])
        curves.setdefault(key, []).append({"episode": int(r["episode"]),
                                           "reward_m100": fnum(r["reward_m100"]),
                                           "sr_m100": fnum(r["sr_m100"]),
                                           "latency_m100_ms": fnum(r["latency_m100_ms"])})
    for k in curves:
        curves[k].sort(key=lambda x: x["episode"])
    ppo = {}
    for r in read_csv(nd.DATA / "m100_curves_ppo_reference.csv"):
        ppo.setdefault(r["series"], []).append({"episode": int(r["episode"]),
                                                "reward_m100": fnum(r["reward_m100"]),
                                                "sr_m100": fnum(r["sr_m100"]),
                                                "latency_m100_ms": fnum(r["latency_m100_ms"])})
    for k in ppo:
        ppo[k].sort(key=lambda x: x["episode"])
    return curves, ppo


def plot_line(ax, xs, ys, color, label=None, lw=1.4):
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
    if not pts:
        return
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=lw, linestyle="-", label=label)


def zoom_limits(series_list, lo_default=None, pad_frac=0.06):
    vals = [v for arr in series_list for v in arr if v is not None]
    if not vals:
        return (lo_default, 1.0) if lo_default is not None else None, None
    lo = min(vals); hi = max(vals)
    if hi - lo < 1e-6:
        lo -= 0.01; hi += 0.01
    span = hi - lo
    return lo - pad_frac * span, hi + pad_frac * span


def main():
    style()
    nd.ensure_dirs()
    curves, ppo = load_curves()
    E = "E_256_256_256_fixed"
    def fair_curves(cfg, a):
        c = curves.get((cfg, a), [])
        return [x for x in c if x["episode"] <= CMP_EP] if cfg == E else c
    manifest = {"time": nd.now_bjt(), "experiment": nd.EXP, "figures": {}, "dpi": 320,
                "styles": "white background; solid lines only; exact M100 full-100-episode sliding windows; no extra smoothing",
                "palette": {"algorithms": ALGO_COLOR, "configs": CONFIG_COLOR, "ppo": PPO_COLOR, "ppo_vs_baseline": SERIES8_COLOR}}
    # Source data checks
    for a in ALGOS:
        if not curves.get((E, a)):
            raise SystemExit(f"Missing current E curves for {a}; run nd_analysis after training completes")

    # ---------------- Fig1: current four algorithms 1x3 ----------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2))
    fig1_src = []
    for a in ALGOS:
        c = curves[(E, a)]; xs = [x["episode"] for x in c]
        plot_line(axes[0], xs, [x["reward_m100"] for x in c], ALGO_COLOR[a], ALGO_LABEL[a])
        plot_line(axes[1], xs, [x["sr_m100"] for x in c], ALGO_COLOR[a], ALGO_LABEL[a])
        plot_line(axes[2], xs, [x["latency_m100_ms"] for x in c], ALGO_COLOR[a], ALGO_LABEL[a])
        for x in c:
            fig1_src.append({"algorithm": ALGO_LABEL[a], **x})
    axes[0].set_title("(a) Reward M100"); axes[0].set_xlabel("Episode"); axes[0].set_ylabel("Reward M100")
    axes[0].set_xlim(0, E_EP); axes[0].set_ylim(0.5, 1.0)
    axes[1].set_title("(b) Success Rate M100"); axes[1].set_xlabel("Episode"); axes[1].set_ylabel("Success Rate M100 (%)")
    axes[1].set_xlim(0, E_EP); axes[1].set_ylim(0, 100)
    axes[2].set_title("(c) Successful Avg Single-step Latency M100"); axes[2].set_xlabel("Episode"); axes[2].set_ylabel("Latency (ms)")
    axes[2].set_xlim(0, E_EP)
    axes[0].legend(loc="lower right")
    fig.suptitle("K11-A-NetDepth-FixedLR: Current Four Algorithms (3-hidden-layer 256-256-256, Fixed LR 1e-4, 5000 episodes)", y=1.02)
    fig.tight_layout()
    manifest["figures"]["fig1_current_four_algorithms_training_curves"] = save_fig(fig, "fig1_current_four_algorithms_training_curves")
    write_csv(SRC / "fig1_source.csv", fig1_src)
    # Fig1 zoom reward
    zlo, zhi = zoom_limits([[x["reward_m100"] for x in curves[(E, a)]] for a in ALGOS], lo_default=0.5)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for a in ALGOS:
        c = curves[(E, a)]
        plot_line(ax, [x["episode"] for x in c], [x["reward_m100"] for x in c], ALGO_COLOR[a], ALGO_LABEL[a], 1.6)
    ax.set_xlim(0, E_EP); ax.set_ylim(max(0.0, zlo), min(1.0, zhi))
    ax.set_title("K11-A-NetDepth-FixedLR: Reward M100 Zoom (unified y-range, 0-5000 episodes)")
    ax.set_xlabel("Episode"); ax.set_ylabel("Reward M100"); ax.legend()
    fig.tight_layout()
    manifest["figures"]["fig1b_current_four_algorithms_reward_zoom"] = save_fig(fig, "fig1b_current_four_algorithms_reward_zoom")
    manifest["figures"]["fig1b_current_four_algorithms_reward_zoom"]["zoom_ylim"] = [max(0.0, zlo), min(1.0, zhi)]

    # ---------------- Fig2: reward dedicated big + zoom ----------------
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    for a in ALGOS:
        c = curves[(E, a)]
        plot_line(ax, [x["episode"] for x in c], [x["reward_m100"] for x in c], ALGO_COLOR[a], ALGO_LABEL[a], 1.8)
    ax.set_xlim(0, E_EP); ax.set_ylim(0.5, 1.0); ax.set_xlabel("Episode"); ax.set_ylabel("Reward M100")
    ax.set_title("K11-A-NetDepth-FixedLR: Reward M100 Comparison (Four Baselines, 5000 episodes)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    manifest["figures"]["fig2_current_four_algorithms_reward_m100"] = save_fig(fig, "fig2_current_four_algorithms_reward_m100")
    write_csv(SRC / "fig2_source.csv", [{"algorithm": ALGO_LABEL[a], **x} for a in ALGOS for x in curves[(E, a)]])
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    for a in ALGOS:
        c = curves[(E, a)]
        plot_line(ax, [x["episode"] for x in c], [x["reward_m100"] for x in c], ALGO_COLOR[a], ALGO_LABEL[a], 1.8)
    ax.set_xlim(0, E_EP); ax.set_ylim(max(0.0, zlo), min(1.0, zhi)); ax.set_xlabel("Episode"); ax.set_ylabel("Reward M100")
    ax.set_title("K11-A-NetDepth-FixedLR: Reward M100 Zoom (unified y-range, 0-5000 episodes)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    manifest["figures"]["fig2b_current_four_algorithms_reward_zoom"] = save_fig(fig, "fig2b_current_four_algorithms_reward_zoom")
    manifest["figures"]["fig2b_current_four_algorithms_reward_zoom"]["zoom_ylim"] = [max(0.0, zlo), min(1.0, zhi)]

    # ---------------- Fig3: 5 configs x 3 metrics ----------------
    fig, axes = plt.subplots(5, 3, figsize=(15.5, 17.0), sharex=True)
    fig3_src = []
    # unified latency y limit across all available configs
    all_lat = []
    for cfg in CONFIG_ORDER:
        for a in ALGOS:
            all_lat += [x["latency_m100_ms"] for x in fair_curves(cfg, a) if x["latency_m100_ms"] is not None]
    lat_hi = max(all_lat) if all_lat else 300
    lat_hi = math.ceil(lat_hi / 50.0) * 50.0
    for ri, cfg in enumerate(CONFIG_ORDER):
        for ci, metric in enumerate(["reward_m100", "sr_m100", "latency_m100_ms"]):
            ax = axes[ri, ci]
            any_curve = False
            for a in ALGOS:
                c = fair_curves(cfg, a)
                if c:
                    any_curve = True
                    xs = [x["episode"] for x in c]; ys = [x[metric] for x in c]
                    plot_line(ax, xs, ys, ALGO_COLOR[a], ALGO_LABEL[a], 1.25)
                    for x in c:
                        fig3_src.append({"config": cfg, "config_label": CONFIG_LABEL[cfg], "algorithm": ALGO_LABEL[a], **x})
            if cfg == "D_256_256_fixed" and not curves.get((cfg, "ddqn")):
                ax.text(0.5, 0.5, "DDQN N/A\n(no FixedLR DDQN history)", transform=ax.transAxes,
                        ha="center", va="center", fontsize=8, color="#666666")
            if cfg == "D_256_256_fixed" and ci == 0:
                ax.text(0.02, 0.04, "Note: historical FixedLR SAC alpha-opt LR=3e-4\n(E SAC alpha-opt LR=1e-4)",
                        transform=ax.transAxes, fontsize=6.5, color="#555555")
            ax.set_xlim(0, CMP_EP)
            if metric == "reward_m100":
                ax.set_ylim(0.5, 1.0)
            elif metric == "sr_m100":
                ax.set_ylim(0, 100)
            else:
                ax.set_ylim(0, lat_hi)
            if ri == 0:
                ax.set_title({"reward_m100": "Reward M100", "sr_m100": "Success Rate M100 (%)", "latency_m100_ms": "Successful Latency M100 (ms)"}[metric])
            if ci == 0:
                ax.set_ylabel(CONFIG_LABEL[cfg], fontsize=8.5)
            if ri == 4:
                ax.set_xlabel("Episode")
            if ri == 0 and ci == 0:
                ax.legend(loc="lower right", ncol=4, fontsize=7)
    fig.suptitle("K11-A: Five Network/LR Configurations Comparison (fair window 0-4000: A-D real logs cut to 4000; E first 4000 of its 5000-episode run; full E 5000 in Fig1/2)", y=0.995)
    fig.tight_layout()
    manifest["figures"]["fig3_five_configs_5x3_training_curves"] = save_fig(fig, "fig3_five_configs_5x3_training_curves")
    write_csv(SRC / "fig3_source.csv", fig3_src)

    # ---------------- Fig4: per-algorithm config sensitivity 2x2 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    fig4_src = []
    zoom_ranges = {}
    for idx, a in enumerate(ALGOS):
        ax = axes[idx // 2, idx % 2]
        series_vals = []
        for cfg in CONFIG_ORDER:
            c = fair_curves(cfg, a)
            if c:
                xs = [x["episode"] for x in c]; ys = [x["reward_m100"] for x in c]
                plot_line(ax, xs, ys, CONFIG_COLOR[cfg], CONFIG_LABEL[cfg], 1.35)
                series_vals.append(ys)
                for x in c:
                    fig4_src.append({"algorithm": ALGO_LABEL[a], "config": cfg, "config_label": CONFIG_LABEL[cfg], **x})
        ax.set_title(f"({chr(97+idx)}) {ALGO_LABEL[a]}")
        ax.set_xlim(0, CMP_EP); ax.set_ylim(0.5, 1.0)
        ax.set_xlabel("Episode"); ax.set_ylabel("Reward M100")
        ax.legend(loc="lower right", fontsize=7)
        zl, zh = zoom_limits(series_vals, lo_default=0.5)
        zoom_ranges[ALGO_LABEL[a]] = [zl, zh]
    fig.suptitle("K11-A: Per-Algorithm Network/LR Sensitivity — Reward M100 (fair window 0-4000; E first 4000 of 5000 run; N/A omitted)", y=1.0)
    fig.tight_layout()
    manifest["figures"]["fig4_per_algorithm_config_sensitivity_2x2"] = save_fig(fig, "fig4_per_algorithm_config_sensitivity_2x2")
    write_csv(SRC / "fig4_source.csv", fig4_src)
    # zoom version with per-subplot dynamic y
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    for idx, a in enumerate(ALGOS):
        ax = axes[idx // 2, idx % 2]
        for cfg in CONFIG_ORDER:
            c = fair_curves(cfg, a)
            if c:
                plot_line(ax, [x["episode"] for x in c], [x["reward_m100"] for x in c], CONFIG_COLOR[cfg], CONFIG_LABEL[cfg], 1.35)
        zl, zh = zoom_ranges[ALGO_LABEL[a]]
        ax.set_xlim(0, CMP_EP); ax.set_ylim(max(0.0, zl), min(1.0, zh))
        ax.set_title(f"({chr(97+idx)}) {ALGO_LABEL[a]} zoom")
        ax.set_xlabel("Episode"); ax.set_ylabel("Reward M100")
        ax.legend(loc="lower right", fontsize=7)
    fig.suptitle("K11-A: Per-Algorithm Network/LR Sensitivity — Reward M100 Zoom (per-panel y-range)", y=1.0)
    fig.tight_layout()
    manifest["figures"]["fig4b_per_algorithm_config_sensitivity_zoom"] = save_fig(fig, "fig4b_per_algorithm_config_sensitivity_zoom")
    manifest["figures"]["fig4b_per_algorithm_config_sensitivity_zoom"]["zoom_ylim_by_algo"] = zoom_ranges

    # ---------------- Fig5: 8 series vs PPO series ----------------
    label_map = {
        "Original_PPO": "Original PPO", "PPO-A": "PPO-A", "PPO-B": "PPO-B", "PPO-C": "PPO-C",
    }
    series8 = {}
    for name in PPO_ORDER:
        c = ppo.get(name, [])
        if c:
            series8[label_map[name]] = c
    for a in ALGOS:
        c = fair_curves(E, a)
        if c:
            series8[f"{ALGO_LABEL[a]}-256-256-256-FixedLR"] = c
    fig, ax = plt.subplots(figsize=(11.0, 4.4))
    fig5_src = []
    for name, c in series8.items():
        plot_line(ax, [x["episode"] for x in c], [x["reward_m100"] for x in c], SERIES8_COLOR[name], name, 1.5)
        for x in c:
            fig5_src.append({"series": name, **x})
    ax.set_xlim(0, CMP_EP); ax.set_ylim(0.5, 1.0); ax.set_xlabel("Episode"); ax.set_ylabel("Reward M100")
    ax.set_title("K11-A: Four NetDepth-FixedLR Baselines vs PPO Series (fair first-4000 window, Reward M100)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=7.5)
    fig.tight_layout()
    manifest["figures"]["fig5_eight_series_vs_ppo_reward_m100"] = save_fig(fig, "fig5_eight_series_vs_ppo_reward_m100")
    write_csv(SRC / "fig5_source.csv", fig5_src)
    # zoom unified across all 8 series
    zlo5, zhi5 = zoom_limits([[x["reward_m100"] for x in c] for c in series8.values()], lo_default=0.5)
    fig, ax = plt.subplots(figsize=(11.0, 4.4))
    for name, c in series8.items():
        plot_line(ax, [x["episode"] for x in c], [x["reward_m100"] for x in c], SERIES8_COLOR[name], name, 1.5)
    ax.set_xlim(0, CMP_EP); ax.set_ylim(max(0.0, zlo5), min(1.0, zhi5)); ax.set_xlabel("Episode"); ax.set_ylabel("Reward M100")
    ax.set_title("K11-A: Four NetDepth-FixedLR Baselines vs PPO Series — Reward M100 Zoom (unified y-range)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=7.5)
    fig.tight_layout()
    manifest["figures"]["fig5b_eight_series_vs_ppo_reward_zoom"] = save_fig(fig, "fig5b_eight_series_vs_ppo_reward_zoom")
    manifest["figures"]["fig5b_eight_series_vs_ppo_reward_zoom"]["zoom_ylim"] = [max(0.0, zlo5), min(1.0, zhi5)]

    # ---------------- Fig6: MEC action heatmap 2x2 ----------------
    heat = read_csv(nd.DATA / "action_heatmap_bins.csv")
    hi_rows = []
    # matrix[algo][action][bin]
    max_share = 0.0
    n_bins = 1 + max([int(r["bin_index"]) for r in heat] or [19])
    for a in ALGOS:
        mat = [[None] * n_bins for _ in range(10)]
        for r in heat:
            if r["algorithm"] != a:
                continue
            bi = int(r["bin_index"]); mi = int(r["mec_action"]); v = fnum(r["share_in_bin"])
            mat[mi][bi] = v
            if v is not None:
                max_share = max(max_share, v)
        hi_rows.append((a, mat))
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.4), sharex=True, sharey=True)
    # note: bins cover full 5000-episode E training
    vmax = min(1.0, max_share if max_share > 0 else 1.0)
    norm = Normalize(vmin=0.0, vmax=vmax)
    im = None
    for idx, (a, mat) in enumerate(hi_rows):
        ax = axes[idx // 2, idx % 2]
        import numpy as np
        arr = np.array([[0.0 if v is None else v for v in row] for row in mat], dtype=float)
        im = ax.imshow(arr, aspect="auto", origin="lower", cmap="viridis", norm=norm,
                       extent=[0, E_EP, -0.5, 9.5])
        ax.set_title(f"({chr(97+idx)}) {ALGO_LABEL[a]}")
        ax.set_xlabel("Episode bin (200 episodes per bin)")
        ax.set_ylabel("MEC action (node index)")
        ax.set_yticks(range(10))
        ax.grid(False)
    fig.colorbar(im, ax=list(axes.flat), fraction=0.025, pad=0.02, label="Within-bin selection share (unified color scale)")
    fig.suptitle("K11-A-NetDepth-FixedLR: MEC Action Selection Share Heatmaps (Current Four Algorithms)", y=0.995)
    manifest["figures"]["fig6_four_algorithms_mec_action_heatmap"] = save_fig(fig, "fig6_four_algorithms_mec_action_heatmap")
    manifest["figures"]["fig6_four_algorithms_mec_action_heatmap"]["color_scale_max"] = vmax
    # fig6 source CSV: pivot-friendly long format same as heatmap
    write_csv(SRC / "fig6_source.csv", heat)

    fig1_src_trim = fig1_src  # already saved
    manifest["source_csv_dir"] = str(SRC)
    manifest["source_csvs"] = sorted([str(p) for p in SRC.glob("fig*_source.csv")])
    nd.write_json_atomic(PLOTS / "plots_manifest.json", manifest)
    nd.write_json_atomic(nd.DATA / "plots_done.json",
                         {"ok": True, "time": nd.now_bjt(), "n_figures": len(manifest["figures"]),
                          "figures": list(manifest["figures"].keys())})
    print(json.dumps({"ok": True, "time": nd.now_bjt(), "figures": list(manifest["figures"].keys()),
                      "source_csvs": len(manifest["source_csvs"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
