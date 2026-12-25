#!/usr/bin/env python3
"""Four required figures for K11-A-FixedLR (PNG>=300dpi + PDF + source CSV)."""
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
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixedlr_common as fc

ROOT = fc.ROOT
DATA = fc.DATA
PLOTS = fc.PLOTS
SRC = PLOTS / "source"
PLOTS.mkdir(parents=True, exist_ok=True)
SRC.mkdir(parents=True, exist_ok=True)
DPI = 320
ALGOS = ["ddpg", "td3", "sac"]
ALAB = {"ddpg": "DDPG", "td3": "TD3", "sac": "SAC"}
COL = {"ddpg": "#1f77b4", "td3": "#d95f02", "sac": "#2ca02c"}
DPI_COLORS = {"original": "#555555", "fixed": "#1f77b4"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 11,
    "axes.labelsize": 10, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2, "axes.grid": True, "grid.color": "#d9d9d9",
    "grid.linewidth": 0.6, "grid.alpha": 0.7, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white",
})


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_source(name, rows, fieldnames=None):
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(SRC / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def fnum(x, default=np.nan):
    try:
        if x is None or x == "" or str(x).lower() in ("none", "nan"):
            return default
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def save(fig, stem):
    png = PLOTS / f"{stem}.png"; pdf = PLOTS / f"{stem}.pdf"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return {"file_stem": stem, "png": str(png.relative_to(ROOT)), "pdf": str(pdf.relative_to(ROOT)),
            "png_bytes": png.stat().st_size, "pdf_bytes": pdf.stat().st_size,
            "png_sha256": fc.sha256_file(png), "pdf_sha256": fc.sha256_file(pdf)}


def load_curves():
    rows = read_csv(DATA / "m100_curves_long.csv")
    out = {}
    for r in rows:
        key = (r["condition"], r["algorithm"])
        out.setdefault(key, []).append({
            "episode": int(r["episode"]),
            "reward": fnum(r["reward_m100"]), "sr_pct": fnum(r["sr_pct_m100"]),
            "l_succ": fnum(r["l_succ_m100_ms"]),
        })
    for k in out:
        out[k].sort(key=lambda x: x["episode"])
    return out


def shared_limits(curves, keys, field, lo_ep=1, hi_ep=5000, allow_none=False):
    vals = [p[field] for k in keys for p in curves.get(k, [])
            if lo_ep <= p["episode"] <= hi_ep and np.isfinite(p[field])]
    if not vals:
        return (0.0, 1.0)
    lo = min(vals); hi = max(vals)
    span = hi - lo
    pad = max(0.05 * span, 1e-6)
    return (lo - pad, hi + pad)


def fig1(curves):
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.0))
    fig.suptitle("Figure 1. Original K11-A vs K11-A-FixedLR training curves (M100, episodes 1-5000)", fontsize=14, y=1.01)
    conds = ["original", "fixed"]
    row_labels = {"original": "Original K11-A", "fixed": "K11-A-FixedLR"}
    specs = [("reward", "(a) Episode Reward M100", "(d) Episode Reward M100", "Reward M100"),
             ("sr_pct", "(b) Success Rate M100 (%)", "(e) Success Rate M100 (%)", "SR M100 (%)"),
             ("l_succ", "(c) Successful-task Avg Single-step Latency M100 (ms)", "(f) Successful-task Avg Single-step Latency M100 (ms)", "Latency (ms)")]
    src = []
    for ci, (field, t0, t1, ylab) in enumerate(specs):
        lim = shared_limits(curves, [(c, a) for c in conds for a in ALGOS], field)
        for ri, cond in enumerate(conds):
            ax = axes[ri, ci]
            for a in ALGOS:
                pts = curves.get((cond, a), [])
                xs = [p["episode"] for p in pts]; ys = [p[field] for p in pts]
                ax.plot(xs, ys, color=COL[a], lw=1.35, label=ALAB[a])
            ax.set_title(t0 if ri == 0 else t1)
            ax.set_xlabel("Episode"); ax.set_ylabel(ylab)
            ax.set_xlim(1, 5000); ax.set_ylim(*lim)
            ax.legend(frameon=False, loc="best")
            ax.text(0.01, 0.98, row_labels[cond], transform=ax.transAxes, va="top", ha="left",
                    fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", lw=0.5))
    for r in read_csv(DATA / "m100_curves_long.csv"):
        src.append({"condition": r["condition"], "condition_label": r["condition_label"],
                    "algorithm": r["algorithm"], "episode": r["episode"],
                    "reward_m100": r["reward_m100"], "sr_pct_m100": r["sr_pct_m100"],
                    "l_succ_m100_ms": r["l_succ_m100_ms"]})
    fig.tight_layout()
    m = save(fig, "fig1_original_vs_fixedlr_2x3_training_curves")
    write_source("fig1_original_vs_fixedlr_2x3_training_curves_source.csv", src)
    return m


def fig2(curves):
    fig, axes = plt.subplots(3, 3, figsize=(17.5, 12.5))
    fig.suptitle("Figure 2. Per-algorithm comparison: Original LR (3e-4 -> 1e-4) vs Fixed LR (1e-4)", fontsize=14, y=1.005)
    cols = [("reward", "Episode Reward M100"), ("sr_pct", "Success Rate M100 (%)"),
            ("l_succ", "Successful-task Avg Single-step Latency M100 (ms)")]
    src = []
    for ri, a in enumerate(ALGOS):
        for ci, (field, ylab) in enumerate(cols):
            ax = axes[ri, ci]
            for cond, ls, lab in (("original", "--", "Original LR: 3e-4 -> 1e-4"),
                                  ("fixed", "-", "Fixed LR: 1e-4")):
                pts = curves.get((cond, a), [])
                ax.plot([p["episode"] for p in pts], [p[field] for p in pts],
                        color=COL[a], lw=1.5 if cond == "fixed" else 1.35, ls=ls, label=lab)
            ax.set_title(f"{ALAB[a]} - {ylab}")
            ax.set_xlabel("Episode"); ax.set_ylabel(ylab)
            ax.set_xlim(1, 5000)
            ax.legend(frameon=False, loc="best", fontsize=7.6)
            for cond in ("original", "fixed"):
                for p in curves.get((cond, a), []):
                    src.append({"algorithm": a, "condition": cond, "episode": p["episode"],
                                "field": field, "value": p[field]})
    fig.tight_layout()
    m = save(fig, "fig2_per_algorithm_original_vs_fixedlr_3x3")
    write_source("fig2_per_algorithm_original_vs_fixedlr_3x3_source.csv", src)
    return m


def fig3(curves):
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6))
    fig.suptitle("Figure 3. Reward convergence zoom: Original LR vs Fixed LR (M100; shared zoomed y-range across all three panels)",
                 fontsize=13, y=1.02)
    keys = [("original", a) for a in ALGOS] + [("fixed", a) for a in ALGOS]
    # shared zoomed y-range over episodes 500-5000 across all algorithms/conditions
    lim = shared_limits(curves, keys, "reward", lo_ep=500, hi_ep=5000)
    src = []
    for ax, a in zip(axes, ALGOS):
        for cond, ls, lab in (("original", "--", "Original LR: 3e-4 -> 1e-4"),
                              ("fixed", "-", "Fixed LR: 1e-4")):
            pts = curves.get((cond, a), [])
            ax.plot([p["episode"] for p in pts], [p["reward"] for p in pts],
                    color=COL[a], lw=1.45, ls=ls, label=lab)
            for p in pts:
                if 500 <= p["episode"] <= 5000:
                    src.append({"algorithm": a, "condition": cond, "episode": p["episode"],
                                "reward_m100": p["reward"], "in_zoom_window": True})
        ax.set_title(f"({'abc'[ALGOS.index(a)]}) {ALAB[a]}")
        ax.set_xlabel("Episode"); ax.set_ylabel("Episode Reward M100")
        ax.set_xlim(1, 5000); ax.set_ylim(*lim)
        ax.legend(frameon=False, loc="best", fontsize=7.8)
    fig.tight_layout()
    m = save(fig, "fig3_reward_convergence_zoom")
    write_source("fig3_reward_convergence_zoom_source.csv", src)
    return m


def fig4():
    rows = read_csv(DATA / "action_distribution_by_bin.csv") if (DATA / "action_distribution_by_bin.csv").exists() else []
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 8.6))
    fig.suptitle("Figure 4. MEC action selection distribution heatmaps (10 nodes; 100-episode bins; Original vs FixedLR)",
                 fontsize=13, y=1.01)
    node_cols = [f"node{i}" for i in range(10)]
    by = {}
    for r in rows:
        key = (r["condition"], r["algorithm"])
        by.setdefault(key, []).append(r)
    # global color scale
    vmax = 0.0
    for r in rows:
        for c in node_cols:
            vmax = max(vmax, fnum(r.get(c), 0.0))
    vmax = max(vmax, 0.05)
    im = None; src = []
    for ri, cond in enumerate(("original", "fixed")):
        for ci, a in enumerate(ALGOS):
            ax = axes[ri, ci]
            recs = sorted(by.get((cond, a), []), key=lambda r: int(r["bin_start"]))
            if not recs:
                ax.text(0.5, 0.5, "Action distribution unavailable\nin existing logs", ha="center", va="center",
                        transform=ax.transAxes, fontsize=9)
                ax.set_title(f"{ALAB[a]} - {'Original LR' if cond == 'original' else 'Fixed LR'}")
                continue
            mat = np.zeros((10, len(recs)), float)
            xs = []
            for j, r in enumerate(recs):
                xs.append(float(r["episode_mid"]))
                for i, c in enumerate(node_cols):
                    mat[i, j] = fnum(r.get(c), 0.0)
                    src.append({"condition": cond, "algorithm": a, "bin_start": r["bin_start"],
                                "bin_end": r["bin_end"], "episode_mid": r["episode_mid"],
                                "node": i, "share": mat[i, j]})
            im = ax.imshow(mat, aspect="auto", origin="lower", cmap="viridis", vmin=0.0, vmax=vmax,
                           extent=[min(xs), max(xs), -0.5, 9.5])
            ax.set_yticks(range(10))
            ax.set_title(f"{ALAB[a]} - {'Original LR' if cond == 'original' else 'Fixed LR'}")
            ax.set_xlabel("Episode (100-episode bin midpoint)")
            ax.set_ylabel("MEC node index")
            ax.grid(False)
    if im is not None:
        cax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
        cb = fig.colorbar(im, cax=cax); cb.set_label("Mean action share within bin")
    fig.subplots_adjust(right=0.90)
    fig.tight_layout(rect=[0, 0, 0.90, 0.97])
    m = save(fig, "fig4_mec_action_heatmap")
    write_source("fig4_mec_action_heatmap_source.csv", src)
    return m


def main():
    fc.ensure_dirs()
    curves = load_curves()
    manifest = {"schema": "k11a_fixed_lr_plots_manifest_v1", "generated_at": fc.now_bjt(),
                "dpi": DPI, "figures": []}
    for i, fn in enumerate([
        lambda: fig1(curves), lambda: fig2(curves), lambda: fig3(curves), fig4
    ], start=1):
        m = fn(); m["figure"] = i; manifest["figures"].append(m)
        print(f"figure {i} {m['file_stem']} ok", flush=True)
    manifest["source_csv_count"] = len(list(SRC.glob("*.csv")))
    fc.write_json_atomic(PLOTS / "plots_manifest.json", manifest)
    fc.write_json_atomic(DATA / "plots_done.json", {"time": fc.now_bjt(), "ok": True, "figures": 4})
    print(json.dumps({"ok": True, "figures": [f["file_stem"] for f in manifest["figures"]],
                      "source_csv_count": manifest["source_csv_count"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
