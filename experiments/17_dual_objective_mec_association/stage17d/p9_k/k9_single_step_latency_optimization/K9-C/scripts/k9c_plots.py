#!/usr/bin/env python3
"""K9-C plots: core 2x3 M100, K9-A vs K9-C 2x5, fast-failure 2x3; PNG 300dpi + PDF,
standalone subplots, per-panel source CSVs, no smoothing/outlier deletion."""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent; K9C = HERE.parent
DATA = K9C / "data"; PLOTS = K9C / "plots"; PLOTS.mkdir(exist_ok=True)
ALGOS = ["DQN", "DDPG", "SAC"]
COL = {"DQN": "#2a78d6", "DDPG": "#009e73", "SAC": "#eb6834"}
CONFIGS = ["K9-A", "K9-C"]
DPI = 300

def num(v):
    if v is None: return np.nan
    s = str(v).strip()
    if s == "" or s.lower() in ("nan", "none", "na", "n/a"): return np.nan
    try: return float(s)
    except Exception: return np.nan

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

def load_series():
    rows_c = read_csv(DATA / "K9C_M100_SOURCE_DATA.csv")
    rows_a = read_csv(DATA / "K9C_K9A_M100_SOURCE_DATA.csv")
    all_rows = rows_a + rows_c
    per = {}
    for cfg in CONFIGS:
        for au in ALGOS:
            sub = [r for r in all_rows if r["config_name"] == cfg and r["algorithm"] == au]
            sub.sort(key=lambda r: int(float(r["window_end"])))
            per[(cfg, au)] = sub
    for au in ALGOS:
        n = len(per[("K9-C", au)])
        if n != 4901: raise SystemExit(f"K9-C {au} M100 rows {n} != 4901")
        if len(per[("K9-A", au)]) != 4901: raise SystemExit(f"K9-A {au} M100 rows {len(per[('K9-A', au)])} != 4901")
    return per, all_rows

def save(fig, stem):
    fig.savefig(PLOTS / f"{stem}.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(PLOTS / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

def xy(rows, field, scale=1.0):
    xs = np.asarray([int(float(r["window_end"])) for r in rows], float)
    ys = np.asarray([num(r.get(field)) for r in rows], float) * scale
    return xs, ys

def plot_panel(ax, per, cfg, field, ylabel, title, scale=1.0, hline=None, note=None, ylim=None, letter=None):
    for au in ALGOS:
        rows = per[(cfg, au)]
        xs, ys = xy(rows, field, scale)
        ax.plot(xs, ys, color=COL[au], label=au, lw=1.7, alpha=0.95)
    if hline is not None:
        ax.axhline(hline, color="#555555", ls="--", lw=1.0, alpha=0.85)
    if note:
        ax.text(0.01, 0.02, note, transform=ax.transAxes, fontsize=7.4, color="#444444", va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cccccc", alpha=0.8, lw=0.5))
    if ylim is not None: ax.set_ylim(*ylim)
    ax.set_xlim(1, 5000)
    ax.set_xlabel("Episode", fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_title((f"({letter.lower()}) " if letter else "") + title, fontsize=10.2)
    ax.grid(True, color="#e6e6e6", lw=0.6, alpha=0.8)
    ax.tick_params(labelsize=8.5)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8.2, loc="best", ncol=3)

def compute_ylim(per, cfgs, field, scale=1.0, pad=0.05):
    vals = []
    for cfg in cfgs:
        for au in ALGOS:
            _, ys = xy(per[(cfg, au)], field, scale)
            v = ys[np.isfinite(ys)]
            if len(v): vals.append(v)
    if not vals: return None
    allv = np.concatenate(vals)
    lo, hi = float(np.min(allv)), float(np.max(allv))
    if hi == lo: return (lo - 1.0, hi + 1.0)
    p = (hi - lo) * pad
    return (lo - p, hi + p)

def write_panel_csv(path, per, cfgs, field, scale=1.0):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config_name", "algorithm", "window_start", "window_end", "metric", "value"])
        w.writeheader()
        for cfg in cfgs:
            for au in ALGOS:
                for r in per[(cfg, au)]:
                    v = num(r.get(field))
                    v = v * scale if np.isfinite(v) else np.nan
                    w.writerow({"config_name": cfg, "algorithm": au, "window_start": r["window_start"],
                                "window_end": r["window_end"], "metric": field, "value": "" if not np.isfinite(v) else v})

def main():
    per, all_rows = load_series()
    metadata = {"colors": COL, "dpi": DPI, "m100_points_per_series": 4901, "figures": {}}
    # ---------- 1. K9-C core 2x3 ----------
    core_specs = [
        ("a", "A", "actual_reward_mean", 1.0, "Actual training reward (M100)", "Actual training reward (all tasks, M100)", None),
        ("b", "B", "sr", 100.0, "SR (%)", "Success rate (SR, M100)", "50% line: evaluation reference only (not training constraint)"),
        ("c", "C", "success_single_step_avg_ms", 1.0, "Success avg single-step latency (ms)", "Success avg single-step latency (task-equal, M100)", None),
        ("d", "D", "success_conditional_latency_reward", 1.0, "Success conditional latency reward", "Success conditional latency reward 1 - Mean(L|S=1)/400 (M100)", None),
        ("e", "E", "success_D_avg_ms", 1.0, "Success avg cumulative latency (ms)", "Success avg cumulative service latency (M100)", None),
        ("f", "F", "success_steps_mean", 1.0, "Success avg navigation steps", "Success avg navigation steps (M100)", None),
    ]
    ylims_core = {fld: compute_ylim(per, ["K9-C"], fld, scale) for _, _, fld, scale, _, _, _ in core_specs}
    fig, axes = plt.subplots(2, 3, figsize=(20.0, 9.6))
    for i, (letter_lc, letter, fld, scale, ylab, title, note) in enumerate(core_specs):
        ax = axes[i // 3, i % 3]
        plot_panel(ax, per, "K9-C", fld, ylab, title, scale=scale,
                   hline=(50.0 if fld == "sr" else None), note=note, ylim=ylims_core[fld], letter=letter)
    fig.suptitle("K9-C core training curves (2x3, M100 real trailing-100-episode windows, K9-C direct single-step reward)\n"
                 "(a) all-task training reward; (d) success-only conditional reward; (c) and (d) are linearly equivalent, not independent evidence; "
                 "SR 50% line is evaluation reference only, not a training constraint", fontsize=12.2)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); save(fig, "K9C_CORE_2X3_M100_TRAINING_CURVES")
    core_stems = {}
    for letter_lc, letter, fld, scale, ylab, title, note in core_specs:
        stem = f"K9C_PANEL_{letter}_{fld.upper()}_M100"
        core_stems[letter] = stem
        fig, ax = plt.subplots(figsize=(11.2, 5.3))
        plot_panel(ax, per, "K9-C", fld, ylab, f"K9-C: {title}", scale=scale,
                   hline=(50.0 if fld == "sr" else None), note=note, ylim=ylims_core[fld], letter=letter)
        fig.tight_layout(); save(fig, stem)
        write_panel_csv(DATA / f"K9C_PANEL_{letter}_SOURCE_DATA.csv", per, ["K9-C"], fld, scale)
    metadata["figures"]["K9C_CORE_2X3_M100_TRAINING_CURVES"] = {"panels": [s[2] for s in core_specs], "shared_ylim_within_figure": ylims_core, "standalone": core_stems}
    # ---------- 2. K9-A vs K9-C 2x5 ----------
    comp_specs = [
        ("Unified K9-C reference reward R_ref_C (M100)", "r_ref_c_mean", 1.0, "Unified K9-C reference reward R_ref_C (M100)", None),
        ("SR (%)", "sr", 100.0, "SR (%) M100", "50% line: evaluation reference only (not training constraint)"),
        ("Success avg single-step latency (ms)", "success_single_step_avg_ms", 1.0, "Success avg single-step latency (task-equal, ms)", None),
        ("Success conditional latency reward", "success_conditional_latency_reward", 1.0, "Success conditional latency reward 1 - Mean(L|S=1)/400", None),
        ("Success avg cumulative latency (ms)", "success_D_avg_ms", 1.0, "Success avg cumulative service latency (ms)", None),
    ]
    ylims_comp = {fld: compute_ylim(per, CONFIGS, fld, scale) for _, fld, scale, _, _ in comp_specs}
    fig, axes = plt.subplots(2, 5, figsize=(30.0, 9.8))
    for ri, cfg in enumerate(CONFIGS):
        for ci, (title_col, fld, scale, ylab, note) in enumerate(comp_specs):
            ax = axes[ri, ci]
            letter = chr(ord("A") + ri * 5 + ci)
            plot_panel(ax, per, cfg, fld, ylab, f"{cfg}: {title_col}", scale=scale,
                       hline=(50.0 if fld == "sr" else None), note=note, ylim=ylims_comp[fld], letter=letter)
    fig.suptitle("K9-A vs K9-C core metric comparison (2x5, real M100 windows; same metric shares y-range across configs; "
                 "unified R_ref_C recomputed offline for K9-A; SR 50% line is evaluation reference only, not a constraint)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); save(fig, "K9A_VS_K9C_CORE_2X5")
    comp_stems = {}
    for ri, cfg in enumerate(CONFIGS):
        for ci, (title_col, fld, scale, ylab, note) in enumerate(comp_specs):
            letter = chr(ord("A") + ri * 5 + ci)
            stem = f"K9C_COMPARE_PANEL_{letter}_{cfg.replace('-','')}_{fld.upper()}_M100"
            comp_stems[letter] = stem
            fig, ax = plt.subplots(figsize=(11.2, 5.3))
            plot_panel(ax, per, cfg, fld, ylab, f"{cfg}: {title_col}", scale=scale,
                       hline=(50.0 if fld == "sr" else None), note=note, ylim=ylims_comp[fld], letter=letter)
            fig.tight_layout(); save(fig, stem)
            write_panel_csv(DATA / f"K9C_COMPARE_PANEL_{letter}_SOURCE_DATA.csv", per, CONFIGS, fld, scale)
    metadata["figures"]["K9A_VS_K9C_CORE_2X5"] = {"panels": [s[1] for s in comp_specs], "shared_ylim_across_configs": ylims_comp, "standalone": comp_stems}
    # ---------- 3. Fast-failure 2x3 ----------
    ff_specs = [
        ("Success avg navigation steps", "success_steps_mean", "Success avg navigation steps (M100)", "A"),
        ("Failure avg navigation steps", "failure_steps_mean", "Failure avg navigation steps (M100)", "B"),
        ("Failure avg cumulative latency (ms)", "failure_D_avg_ms", "Failure avg cumulative service latency (ms, M100)", "C"),
    ]
    ylims_ff = {fld: compute_ylim(per, CONFIGS, fld, 1.0) for _, fld, _, _ in ff_specs}
    fig, axes = plt.subplots(2, 3, figsize=(20.0, 9.6))
    for ri, cfg in enumerate(CONFIGS):
        for ci, (title_col, fld, ylab, letter_c) in enumerate(ff_specs):
            ax = axes[ri, ci]; letter = chr(ord("A") + ri * 3 + ci)
            plot_panel(ax, per, cfg, fld, ylab, f"{cfg}: {title_col}", ylim=ylims_ff[fld], letter=letter)
    fig.suptitle("K9-A vs K9-C fast-failure / selective-abandonment comparison (2x3, real M100 windows; same metric shares y-range across configs)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); save(fig, "K9A_VS_K9C_FAST_FAILURE_2X3")
    ff_stems = {}
    for ri, cfg in enumerate(CONFIGS):
        for ci, (title_col, fld, ylab, letter_c) in enumerate(ff_specs):
            letter = chr(ord("A") + ri * 3 + ci)
            stem = f"K9C_FAST_FAILURE_PANEL_{letter}_{cfg.replace('-','')}_{fld.upper()}_M100"
            ff_stems[letter] = stem
            fig, ax = plt.subplots(figsize=(11.2, 5.3))
            plot_panel(ax, per, cfg, fld, ylab, f"{cfg}: {title_col}", ylim=ylims_ff[fld], letter=letter)
            fig.tight_layout(); save(fig, stem)
            write_panel_csv(DATA / f"K9C_FAST_FAILURE_PANEL_{letter}_SOURCE_DATA.csv", per, CONFIGS, fld, 1.0)
    metadata["figures"]["K9A_VS_K9C_FAST_FAILURE_2X3"] = {"panels": [s[1] for s in ff_specs], "shared_ylim_across_configs": ylims_ff, "standalone": ff_stems}
    (DATA / "k9c_plot_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # quick DPI check
    import struct
    def png_dpi(p):
        b = Path(p).read_bytes(); i = b.find(b"pHYs")
        if i < 0: return None
        ppux, ppuy, unit = struct.unpack(">IIB", b[i+4:i+13])
        return ppux * 0.0254 if unit == 1 else None
    for f in sorted(PLOTS.glob("*.png")):
        dpi_v = png_dpi(f)
        if dpi_v is None or dpi_v < 299: print("DPI_WARN", f.name, dpi_v)
    print("K9C_PLOTS_DONE", {"K9-C-" + a: len(per[("K9-C", a)]) for a in ALGOS}, flush=True)

if __name__ == "__main__":
    main()
