#!/usr/bin/env python3
"""Reproducible Figures 1-5 for K11-A-DDQN-DDPG-B64-LR5e5.

PNG>=300dpi + vector PDF + source CSV; solid lines only; unified axes windows
0-5000; exact full backward moving windows; no extra smoothing/fabrication.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bb_common as bb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

DATA = bb.DATA; PLOTS = bb.PLOTS; SRC = bb.SRC
DPI = int(bb.CONFIG["figures"].get("dpi", 320))
COLORS = {
    "ddqn_original_b128_lr1e4": "#56B4E9", "ddqn_new_b64_lr5e5": "#0072B2",
    "ddpg_original_b128_lr1e4": "#E69F00", "ddpg_new_b64_lr5e5": "#D55E00",
    "td3_original_b128_lr1e4": "#009E73", "sac_original_b128_lr1e4": "#CC79A7",
    "original_ppo": "#000000",
}
LABELS = {
    "ddqn_original_b128_lr1e4": "DDQN-B128-LR1e4", "ddqn_new_b64_lr5e5": "DDQN-B64-LR5e5",
    "ddpg_original_b128_lr1e4": "DDPG-B128-LR1e4", "ddpg_new_b64_lr5e5": "DDPG-B64-LR5e5",
    "td3_original_b128_lr1e4": "TD3-NetDepth-FixedLR", "sac_original_b128_lr1e4": "SAC-NetDepth-FixedLR",
    "original_ppo": "Original K11-A PPO",
}


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.color": "#D9D9D9", "grid.linewidth": 0.6, "grid.alpha": 0.8,
        "axes.edgecolor": "#555555", "axes.linewidth": 0.8,
        "lines.linewidth": 1.45, "lines.linestyle": "-", "legend.frameon": True,
        "legend.framealpha": 0.95, "legend.edgecolor": "#CCCCCC"})


def rcsv(p):
    p = Path(p)
    if not p.exists(): return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        if x is None or str(x).strip() in ("", "None", "nan", "NaN"): return None
        v = float(x); return v if math.isfinite(v) else None
    except Exception:
        return None


def save_fig(fig, base):
    png = PLOTS / f"{base}.png"; pdf = PLOTS / f"{base}.pdf"
    fig.savefig(png, dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf), "png_bytes": png.stat().st_size,
            "pdf_bytes": pdf.stat().st_size, "dpi": DPI}


def load_curves():
    rc = {}; sc = {}
    for r in rcsv(DATA / "training_reward_m100_m150_m200.csv"):
        k = (r["series_key"], r["series_label"], r["algorithm"])
        rc.setdefault(k, []).append({"episode": int(r["episode"]), "m100": fnum(r["reward_m100"]),
                                     "m150": fnum(r["reward_m150"]), "m200": fnum(r["reward_m200"])})
    for r in rcsv(DATA / "training_sr_latency_m100_m200.csv"):
        k = (r["series_key"], r["series_label"], r["algorithm"])
        sc.setdefault(k, []).append({"episode": int(r["episode"]), "sr100": fnum(r["sr_m100_pct"]),
                                     "sr200": fnum(r["sr_m200_pct"]),
                                     "lat100": fnum(r["success_latency_m100_ms"]),
                                     "lat200": fnum(r["success_latency_m200_ms"])})
    for d in (rc, sc):
        for k in d: d[k].sort(key=lambda x: x["episode"])
    return rc, sc


def yrange(vals, pad=0.05, hi_cap=1.0):
    v = [x for x in vals if x is not None and math.isfinite(float(x))]
    if not v: return (0.0, 1.0)
    lo, hi = min(v), max(v)
    if hi - lo < 1e-9: lo -= 0.01; hi += 0.01
    span = hi - lo
    return max(0.0, lo - pad * span), min(hi_cap, hi + pad * span)


def lookup(d, key):
    for (sk, sl, al), v in d.items():
        if sk == key:
            return v
    return []


def plot_pair(ax, rows, key_y, color):
    pts = [(r["episode"], r[key_y]) for r in rows if r.get(key_y) is not None]
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=1.45, linestyle="-", label=LABELS.get(key_y.split("_m")[0] if False else None) or None)


def plot_series(ax, rows, key_m, color, label):
    pts = [(r["episode"], r[key_m]) for r in rows if r.get(key_m) is not None]
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=1.45, linestyle="-", label=label)


def main():
    style(); bb.ensure_dirs()
    rc, sc = load_curves()
    manifest = {"time": bb.now_bjt(), "experiment": bb.EXP, "dpi": DPI,
                "styles": "white background; solid lines only; exact full backward moving windows; no extra smoothing",
                "palette": COLORS, "figures": {}}
    # ---------------- Fig1 & Fig2: 2x3 DDQN/DDPG original vs new ----------------
    def make_12(win_key, base, title, reward_extra=False):
        all_rew = []
        for algo, orig_k, new_k in [("ddqn", "ddqn_original_b128_lr1e4", "ddqn_new_b64_lr5e5"),
                                    ("ddpg", "ddpg_original_b128_lr1e4", "ddpg_new_b64_lr5e5")]:
            for k in (orig_k, new_k):
                all_rew += [r[win_key] for r in lookup(rc, k) if r.get(win_key) is not None]
        yz = yrange(all_rew)
        # latency unified across all curves
        latkey = "lat100" if win_key == "m100" else "lat200"
        all_lat = []
        for k in ("ddqn_original_b128_lr1e4", "ddqn_new_b64_lr5e5", "ddpg_original_b128_lr1e4", "ddpg_new_b64_lr5e5"):
            all_lat += [r[latkey] for r in lookup(sc, k) if r.get(latkey) is not None]
        lat_hi = math.ceil((max(all_lat) if all_lat else 300.0) / 25.0) * 25.0
        src = []
        for k in ("ddqn_original_b128_lr1e4", "ddqn_new_b64_lr5e5", "ddpg_original_b128_lr1e4", "ddpg_new_b64_lr5e5"):
            rmap = {r["episode"]: r for r in lookup(rc, k)}
            smap = {r["episode"]: r for r in lookup(sc, k)}
            for ep in range(100, 5001):
                rr = rmap.get(ep, {}); ss = smap.get(ep, {})
                src.append({"series_key": k, "series_label": LABELS[k], "episode": ep, "window": win_key,
                            "reward": rr.get(win_key), "sr_pct": ss.get("sr100" if win_key == "m100" else "sr200"),
                            "success_latency_ms": ss.get(latkey)})
        bb.write_csv(SRC / f"{base}_source.csv", src)
        def draw(ylim, suffix, mode):
            fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.6), sharex=True)
            for ri, algo in enumerate(("ddqn", "ddpg")):
                ok = f"{algo}_original_b128_lr1e4"; nk = f"{algo}_new_b64_lr5e5"
                rcol = "sr100" if win_key == "m100" else "sr200"
                for ci, metric in enumerate(("reward", "sr", "lat")):
                    ax = axes[ri, ci]
                    for k in (ok, nk):
                        if metric == "reward":
                            plot_series(ax, lookup(rc, k), win_key, COLORS[k], LABELS[k])
                        elif metric == "sr":
                            plot_series(ax, lookup(sc, k), rcol, COLORS[k], LABELS[k])
                        else:
                            plot_series(ax, lookup(sc, k), latkey, COLORS[k], LABELS[k])
                    if metric == "reward":
                        ax.set_title(f"({chr(97+ri*3+ci)}) {algo.upper()} Episode Reward {win_key.upper()}")
                        ax.set_ylabel("Reward"); ax.set_ylim(*ylim)
                    elif metric == "sr":
                        ax.set_title(f"({chr(97+ri*3+ci)}) {algo.upper()} Success Rate {win_key.upper()} (%)")
                        ax.set_ylabel("SR (%)"); ax.set_ylim(0, 100)
                    else:
                        ax.set_title(f"({chr(97+ri*3+ci)}) {algo.upper()} Success Avg Single-Step Latency {win_key.upper()}")
                        ax.set_ylabel("Latency (ms)"); ax.set_ylim(0, lat_hi)
                    ax.set_xlim(0, 5000); ax.set_xlabel("Episode")
            axes[0, 0].legend(loc="lower right", fontsize=7.5)
            axes[1, 0].legend(loc="lower right", fontsize=7.5)
            fig.suptitle(f"{title} (Episodes 1–5000; reward y: {mode})", y=0.995)
            fig.tight_layout()
            return save_fig(fig, base + suffix)
        manifest["figures"][base] = draw(yz, "", f"unified zoom {yz[0]:.3f}–{yz[1]:.3f}")
        if reward_extra:
            manifest["figures"][base + "_reward_ylim_0.5_1.0"] = draw((0.5, 1.0), "_reward_ylim_0.5_1.0", "0.5–1.0")
    make_12("m100", "fig1_batch_lr_comparison_m100",
            "K11-A-DDQN-DDPG-B64-LR5e5 vs Original B128-LR1e4 — M100 Comparison", reward_extra=True)
    make_12("m200", "fig2_batch_lr_comparison_m200",
            "K11-A-DDQN-DDPG-B64-LR5e5 vs Original B128-LR1e4 — M200 Comparison", reward_extra=False)

    # ---------------- Fig3: 1x3 four reward curves M100/M150/M200 ----------------
    keys3 = ["ddqn_original_b128_lr1e4", "ddqn_new_b64_lr5e5", "ddpg_original_b128_lr1e4", "ddpg_new_b64_lr5e5"]
    vals3 = []
    for k in keys3:
        for r in lookup(rc, k):
            vals3 += [r["m100"], r["m150"], r["m200"]]
    y3 = yrange(vals3)
    src3 = []
    for k in keys3:
        for r in lookup(rc, k):
            src3.append({"series_key": k, "series_label": LABELS[k], "episode": r["episode"],
                         "reward_m100": r["m100"], "reward_m150": r["m150"], "reward_m200": r["m200"]})
    bb.write_csv(SRC / "fig3_source.csv", src3)
    def draw_fig3(ylim, suffix, mode):
        fig, axes = plt.subplots(1, 3, figsize=(21.0, 6.4), sharey=True)
        for ci, wk in enumerate(("m100", "m150", "m200")):
            ax = axes[ci]
            for k in keys3:
                plot_series(ax, lookup(rc, k), wk, COLORS[k], LABELS[k])
            ax.set_title(f"({chr(97+ci)}) Reward {wk.upper()}")
            ax.set_xlim(0, 5000); ax.set_ylim(*ylim); ax.set_xlabel("Episode")
            ax.set_ylabel("Reward" if ci == 0 else "")
        axes[0].legend(loc="lower right", fontsize=8)
        fig.suptitle(f"K11-A-DDQN-DDPG-B64-LR5e5: Four-Group Reward Convergence M100/M150/M200 (y={mode})", y=1.01)
        fig.tight_layout()
        return save_fig(fig, "fig3_four_group_reward_convergence" + suffix)
    manifest["figures"]["fig3"] = draw_fig3(y3, "", f"unified zoom {y3[0]:.3f}–{y3[1]:.3f}")
    manifest["figures"]["fig3_reward_ylim_0.5_1.0"] = draw_fig3((0.5, 1.0), "_reward_ylim_0.5_1.0", "0.5–1.0")

    # ---------------- Fig4: 1x3 seven DRL reward curves M100/M150/M200 ----------------
    keys4 = ["ddqn_original_b128_lr1e4", "ddpg_original_b128_lr1e4", "td3_original_b128_lr1e4",
             "sac_original_b128_lr1e4", "original_ppo", "ddqn_new_b64_lr5e5", "ddpg_new_b64_lr5e5"]
    labels4 = {"ddqn_original_b128_lr1e4": "DDQN-NetDepth-FixedLR (B128,LR1e-4)",
               "ddpg_original_b128_lr1e4": "DDPG-NetDepth-FixedLR (B128,LR1e-4)",
               "td3_original_b128_lr1e4": "TD3-NetDepth-FixedLR", "sac_original_b128_lr1e4": "SAC-NetDepth-FixedLR",
               "original_ppo": "Original K11-A PPO", "ddqn_new_b64_lr5e5": "DDQN-B64-LR5e5",
               "ddpg_new_b64_lr5e5": "DDPG-B64-LR5e5"}
    vals4 = []
    for k in keys4:
        for r in lookup(rc, k):
            vals4 += [r["m100"], r["m150"], r["m200"]]
    y4 = yrange(vals4)
    src4 = []
    for k in keys4:
        for r in lookup(rc, k):
            src4.append({"series_key": k, "series_label": labels4[k], "episode": r["episode"],
                         "reward_m100": r["m100"], "reward_m150": r["m150"], "reward_m200": r["m200"]})
    bb.write_csv(SRC / "fig4_source.csv", src4)
    def draw_fig4(ylim, suffix, mode):
        fig, axes = plt.subplots(1, 3, figsize=(21.5, 6.6), sharey=True)
        for ci, wk in enumerate(("m100", "m150", "m200")):
            ax = axes[ci]
            for k in keys4:
                plot_series(ax, lookup(rc, k), wk, COLORS[k], labels4[k])
            ax.set_title(f"({chr(97+ci)}) Reward {wk.upper()}")
            ax.set_xlim(0, 5000); ax.set_ylim(*ylim); ax.set_xlabel("Episode")
            ax.set_ylabel("Reward" if ci == 0 else "")
        axes[0].legend(loc="lower right", fontsize=7.0, ncol=1)
        fig.suptitle(f"K11-A: Seven DRL Algorithms Reward Comparison (all truncated to first 5000 episodes; y={mode})", y=1.01)
        fig.tight_layout()
        return save_fig(fig, "fig4_seven_drl_reward_comparison" + suffix)
    manifest["figures"]["fig4"] = draw_fig4(y4, "", f"unified zoom {y4[0]:.3f}–{y4[1]:.3f}")
    manifest["figures"]["fig4_reward_ylim_0.5_1.0"] = draw_fig4((0.5, 1.0), "_reward_ylim_0.5_1.0", "0.5–1.0")

    # ---------------- Fig5: 2x2 action selection heatmaps ----------------
    heat = rcsv(DATA / "training_action_heatmap_bins.csv")
    bins = ["1-1000", "1001-2000", "2001-3000", "3001-4000", "4001-5000"]
    panels = [("ddqn_original_b128_lr1e4", "(a) DDQN Original B128-LR1e4"),
              ("ddqn_new_b64_lr5e5", "(b) DDQN New B64-LR5e5"),
              ("ddpg_original_b128_lr1e4", "(c) DDPG Original B128-LR1e4"),
              ("ddpg_new_b64_lr5e5", "(d) DDPG New B64-LR5e5")]
    mats = []
    src5 = []
    for key, title in panels:
        mat = np.zeros((10, len(bins)))
        for row in heat:
            if row["series_key"] != key: continue
            if row["stage_bin"] not in bins: continue
            node = int(row["node"]); ci = bins.index(row["stage_bin"])
            f = fnum(row["frequency"])
            mat[node, ci] = f if f is not None else 0.0
            src5.append({"series_key": key, "series_label": LABELS[key], "stage_bin": row["stage_bin"],
                         "start_episode": int(row["start_episode"]), "end_episode": int(row["end_episode"]),
                         "node": node, "count": fnum(row["count"]), "frequency": f,
                         "total_selections": fnum(row["total_selections"]),
                         "max_node_share": fnum(row["max_node_share"]),
                         "most_selected_mec_node": row["most_selected_mec_node"]})
        mats.append(mat)
    vmax = max(float(m.max()) for m in mats) if mats else 1.0
    norm = Normalize(vmin=0.0, vmax=vmax if vmax > 0 else 1.0)
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 12.0))
    for ai, ((key, title), mat) in enumerate(zip(panels, mats)):
        ax = axes[ai // 2, ai % 2]
        im = ax.imshow(mat, aspect="auto", cmap="Blues", norm=norm, origin="lower")
        ax.set_xticks(range(len(bins))); ax.set_xticklabels(bins, rotation=30)
        ax.set_yticks(range(10)); ax.set_yticklabels([str(i) for i in range(10)])
        ax.set_xlabel("Training stage (episodes)"); ax.set_ylabel("MEC node")
        ax.set_title(title)
        for r in range(10):
            for c in range(len(bins)):
                v = mat[r, c]
                ax.text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=6.6,
                        color="white" if v > 0.55 * norm.vmax else "black")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.86, pad=0.02)
    cbar.set_label("Node selection frequency within stage (unified color scale)")
    fig.suptitle("K11-A-DDQN-DDPG-B64-LR5e5: 10-Node Action Selection Heatmaps across Training Stages (unified color scale/bins)", y=1.0)
    manifest["figures"]["fig5"] = save_fig(fig, "fig5_action_selection_heatmaps")
    bb.write_csv(SRC / "fig5_source.csv", src5)
    manifest["figure_sources"] = {f"fig{i}": [f"fig{i}_source.csv"] for i in range(1, 6)}
    bb.write_json_atomic(PLOTS / "plot_manifest.json", manifest)
    bb.write_json_atomic(DATA / "plots_done.json", {"time": bb.now_bjt(), "figures": list(manifest["figures"].keys()), "dpi": DPI})
    print(json.dumps({k: {"png": v["png"], "pdf": v["pdf"]} for k, v in manifest["figures"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
