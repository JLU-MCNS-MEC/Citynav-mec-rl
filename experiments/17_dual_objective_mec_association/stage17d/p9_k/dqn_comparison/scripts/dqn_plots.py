#!/usr/bin/env python3
"""Five publication figures for K10-A-DQN / K11-A-DQN experiment.
Fixed DQN colors: Standard DQN blue, DDQN orange, Dueling DQN green.
All figures: 300dpi PNG + vector PDF + source CSV; no smoothing/normalization.
Run: python scripts/dqn_plots.py [--require-full]
"""
from __future__ import annotations
import argparse, csv, json, math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dqn_common as dc

ROOT = dc.ROOT; PLOT_DIR = ROOT / "plots"; DATA_DIR = PLOT_DIR / "data"; DATA_DIR.mkdir(parents=True, exist_ok=True)
EXPS = ["K10-A-DQN", "K11-A-DQN"]
DQN_ORDER = ["DQN", "DDQN", "Dueling DQN"]
ALL_ORDER = ["DQN", "DDQN", "Dueling DQN", "DDPG", "TD3", "SAC", "PPO"]
EXPERT_ORDER = ["small", "medium", "ts", "tm", "large"]
NODE_TYPES = [EXPERT_ORDER[i % 5] for i in range(10)]
C3 = dc.COLORS3; C7 = dc.COLORS7
EXP_STYLE = {"K10-A-DQN": {"color": "#1f4e79", "linestyle": "-", "label": "K10-A-DQN"},
             "K11-A-DQN": {"color": "#b15928", "linestyle": "--", "label": "K11-A-DQN"}}
METRICS = {"reward": ("Reward M100", "reward_m100", 1.0), "sr": ("SR M100 (%)", "sr_m100", 100.0),
           "latency": ("Success single-step latency M100 (ms)", "latency_m100_ms", 1.0)}


def _finite(x):
    try: return x is not None and math.isfinite(float(x))
    except Exception: return False


def load_m100():
    p = DATA_DIR / "dqn_m100_series.csv"
    if not p.exists(): raise SystemExit(f"missing {p}; run dqn_analysis.py first")
    out = {}
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["experiment"], r["algorithm"])
            d = out.setdefault(key, {"ep": [], "reward_m100": [], "sr_m100": [], "latency_m100_ms": [], "window_start": [], "window_end": [],
                                     "reused_history": [], "dqn_variant": r.get("dqn_variant", ""), "task_id": r.get("task_id", "")})
            d["ep"].append(int(r["episode"]))
            for k in ("reward_m100", "sr_m100", "latency_m100_ms"):
                d[k].append(float(r[k]) if r[k] not in ("", None) else float("nan"))
            d["window_start"].append(int(r["window_start"])); d["window_end"].append(int(r["window_end"]))
            d["reused_history"].append(int(r.get("reused_history") or 0))
    for key, d in out.items():
        for k in ("ep", "window_start", "window_end"):
            d[k] = np.asarray(d[k], dtype=int)
        for k in ("reward_m100", "sr_m100", "latency_m100_ms"):
            d[k] = np.asarray(d[k], dtype=float)
    return out


def reward_bounds(data, keys):
    vals = []
    for k in keys:
        if k in data: vals.extend(data[k]["reward_m100"][np.isfinite(data[k]["reward_m100"])].tolist())
    if not vals: return (0.50, 0.74)
    lo = min(0.50, math.floor(min(vals) * 100.0) / 100.0)
    hi = max(0.74, math.ceil(max(vals) * 100.0) / 100.0)
    if lo >= hi: hi = lo + 0.05
    return (lo, hi)


def latency_bounds(data, keys):
    vals = []
    for k in keys:
        if k in data: vals.extend(data[k]["latency_m100_ms"][np.isfinite(data[k]["latency_m100_ms"])].tolist())
    if not vals: return (80.0, 220.0)
    lo = math.floor(min(vals) / 10.0) * 10.0
    hi = math.ceil(max(vals) / 10.0) * 10.0
    if hi - lo < 10: hi = lo + 10
    return (lo, hi)


def save(fig, stem):
    fig.savefig(PLOT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(PLOT_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_src(name, rows, cols):
    with open(DATA_DIR / name, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); wr.writeheader()
        for r in rows:
            wr.writerow({k: ("" if isinstance(r.get(k), float) and not math.isfinite(r[k]) else r.get(k, "")) for k in cols})


def m100_rows(data, exps, algos):
    rows = []
    for exp in exps:
        for a in algos:
            d = data.get((exp, a))
            if not d: continue
            for j in range(len(d["ep"])):
                rows.append({"experiment": exp, "algorithm": a, "task_id": d.get("task_id", ""),
                             "reused_history": int(d["reused_history"][j]) if d["reused_history"] else 0,
                             "episode": int(d["ep"][j]), "window_start": int(d["window_start"][j]), "window_end": int(d["window_end"][j]),
                             "reward_m100": float(d["reward_m100"][j]), "sr_m100": float(d["sr_m100"][j]),
                             "sr_m100_percent": float(d["sr_m100"][j] * 100.0) if _finite(d["sr_m100"][j]) else float("nan"),
                             "latency_m100_ms": float(d["latency_m100_ms"][j])})
    return rows


def style(ax):
    ax.set_xlim(0, 6000); ax.grid(True, alpha=0.22, linewidth=0.5)
    for s in ("top", "right"): ax.spines[s].set_visible(False)


def fig1(data):
    keys = [(e, a) for e in EXPS for a in DQN_ORDER]
    rb = reward_bounds(data, keys); lb = latency_bounds(data, keys)
    bounds = {"reward": rb, "sr": (0.0, 100.0), "latency": lb}
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.8), sharex=True)
    for i, exp in enumerate(EXPS):
        for j, metric in enumerate(["reward", "sr", "latency"]):
            ax = axes[i, j]; ylabel, key, scale = METRICS[metric]
            for a in DQN_ORDER:
                d = data[(exp, a)]
                ax.plot(d["ep"], d[key] * scale, color=C3[a], linewidth=1.05, label=a, alpha=0.95)
            ax.set_ylim(*bounds[metric]); style(ax)
            ax.set_title(f"{exp} — {ylabel}", fontsize=10.5)
            if i == 1: ax.set_xlabel("Episode", fontsize=9.5)
            if j == 0: ax.set_ylabel(ylabel, fontsize=9.5)
            ax.tick_params(labelsize=8.5)
            if i == 0 and j == 0:
                ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    fig.suptitle("K10-A-DQN / K11-A-DQN: three DQN algorithms, M100 training curves (Episode 1–6000; Standard DQN=DQN)", fontsize=13.5, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975]); save(fig, "fig1_dqn_three_algo_m100_grid")
    write_src("fig1_dqn_three_algo_m100_grid_source.csv", m100_rows(data, EXPS, DQN_ORDER),
              ["experiment", "algorithm", "task_id", "episode", "window_start", "window_end", "reward_m100", "sr_m100", "sr_m100_percent", "latency_m100_ms"])
    return {"fig": 1, "bounds": {"reward": rb, "sr": [0, 100], "latency": lb}}


def fig2(data):
    keys = [(e, a) for e in EXPS for a in DQN_ORDER]
    rb = reward_bounds(data, keys)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), sharey=True)
    for j, exp in enumerate(EXPS):
        ax = axes[j]
        for a in DQN_ORDER:
            d = data[(exp, a)]
            ax.plot(d["ep"], d["reward_m100"], color=C3[a], linewidth=1.05, label=a, alpha=0.95)
        ax.set_ylim(*rb); style(ax)
        ax.set_title(f"{exp} — Reward M100 (shared y {rb[0]:.2f}–{rb[1]:.2f})", fontsize=11)
        ax.set_xlabel("Episode"); ax.set_ylabel("Reward M100"); ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
        ax.tick_params(labelsize=8.5)
    fig.suptitle("K10-A-DQN / K11-A-DQN: Reward M100 algorithm discrimination (Episode 1–6000; identical y-axis)", fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); save(fig, "fig2_dqn_reward_m100_zoom_comparison")
    write_src("fig2_dqn_reward_m100_zoom_comparison_source.csv", m100_rows(data, EXPS, DQN_ORDER),
              ["experiment", "algorithm", "task_id", "episode", "window_start", "window_end", "reward_m100", "sr_m100", "sr_m100_percent", "latency_m100_ms"])
    return {"fig": 2, "bounds": {"reward": rb}}


def fig3(data):
    keys = [(e, a) for e in EXPS for a in DQN_ORDER]
    bounds = {"reward": reward_bounds(data, keys), "sr": (0.0, 100.0), "latency": latency_bounds(data, keys)}
    rows_metrics = ["reward", "sr", "latency"]
    fig, axes = plt.subplots(3, 3, figsize=(16.5, 11.5), sharex=True)
    for i, metric in enumerate(rows_metrics):
        ylabel, key, scale = METRICS[metric]
        for j, algo in enumerate(DQN_ORDER):
            ax = axes[i, j]
            for exp in EXPS:
                d = data[(exp, algo)]; st = EXP_STYLE[exp]
                ax.plot(d["ep"], d[key] * scale, color=st["color"], linestyle=st["linestyle"], linewidth=1.05, label=st["label"], alpha=0.95)
            ax.set_ylim(*bounds[metric]); style(ax); ax.tick_params(labelsize=8)
            if i == 0: ax.set_title(algo, fontsize=12, fontweight="bold")
            if j == 0: ax.set_ylabel(ylabel, fontsize=9.5)
            if i == 2: ax.set_xlabel("Episode", fontsize=9.5)
            if i == 0 and j == 0: ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    handles = [plt.Line2D([0], [0], color=EXP_STYLE[e]["color"], linestyle=EXP_STYLE[e]["linestyle"], label=EXP_STYLE[e]["label"]) for e in EXPS]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.975))
    fig.suptitle("K10-A-DQN (solid) vs K11-A-DQN (dashed) state-space comparison by DQN algorithm and metric (Episode 1–6000; unified y per metric)", fontsize=13, y=0.997)
    fig.tight_layout(rect=[0, 0, 1, 0.955]); save(fig, "fig3_dqn_state_space_comparison_grid")
    write_src("fig3_dqn_state_space_comparison_grid_source.csv", m100_rows(data, EXPS, DQN_ORDER),
              ["experiment", "algorithm", "task_id", "episode", "window_start", "window_end", "reward_m100", "sr_m100", "sr_m100_percent", "latency_m100_ms"])
    return {"fig": 3, "bounds": bounds}


def fig4():
    p = ROOT / "DQN_ACTION_CONCENTRATION.csv"
    if not p.exists(): raise SystemExit(f"missing {p}; run dqn_analysis.py")
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    W = "5001-6000"
    fig, axes = plt.subplots(2, 2, figsize=(18.5, 10.0))
    norm = Normalize(vmin=0.0, vmax=100.0); cmap = plt.get_cmap("Blues").copy(); cmap.set_bad(color="#d9d9d9")
    src = []
    for i, exp in enumerate(EXPS):
        for j, target_type in enumerate(["mec", "expert"]):
            ax = axes[i, j]
            if target_type == "mec":
                cols = [f"mec_{k}" for k in range(10)]; labels = [f"M{k}\n({NODE_TYPES[k]})" for k in range(10)]
            else:
                cols = EXPERT_ORDER; labels = EXPERT_ORDER
            mat = np.full((len(DQN_ORDER), len(cols)), np.nan)
            for ri, algo in enumerate(DQN_ORDER):
                rr = None
                for r in rows:
                    if r["experiment"] == exp and r["algorithm"] == algo and r["window"] == W: rr = r; break
                avail = bool(rr) and str(rr.get("available", "")).lower() == "true"
                for ci, c in enumerate(cols):
                    cnt = rr.get(f"{c}_count", "") if rr else ""; sh = rr.get(f"{c}_share", "") if rr else ""
                    v = None
                    try:
                        if avail and sh not in ("", None): v = float(sh) * 100.0
                    except Exception: v = None
                    if v is not None: mat[ri, ci] = v
                    src.append({"experiment": exp, "window": W, "algorithm": algo, "target_type": target_type,
                                "target": c, "count": cnt, "share_pct": "" if v is None else v,
                                "n_service_steps": rr.get("n_service_steps", "") if rr else "",
                                "available": avail, "missing_reason": (rr.get("unavailable_reason", "") if rr else "row missing")})
            xe = np.arange(len(cols) + 1); ye = np.arange(len(DQN_ORDER) + 1)
            ax.pcolormesh(xe, ye, np.ma.masked_invalid(mat), cmap=cmap, norm=norm, edgecolors="white", linewidth=0.8)
            ax.set_xticks(np.arange(len(cols)) + 0.5); ax.set_xticklabels(labels, fontsize=7.3 if target_type == "mec" else 8.5, rotation=0 if target_type == "expert" else 20)
            ax.set_yticks(np.arange(len(DQN_ORDER)) + 0.5); ax.set_yticklabels(DQN_ORDER, fontsize=8.5); ax.invert_yaxis()
            for ri in range(len(DQN_ORDER)):
                for ci in range(len(cols)):
                    v = mat[ri, ci]; txt = f"{v:.1f}%" if np.isfinite(v) else "N/A"
                    col = "white" if np.isfinite(v) and v >= 55 else ("#555555" if not np.isfinite(v) else "#222222")
                    ax.text(ci + 0.5, ri + 0.5, txt, ha="center", va="center", fontsize=7.3 if target_type == "mec" else 8.5, color=col)
            if j == 0: ax.set_ylabel("Algorithm", fontsize=9.5)
            if i == 1: ax.set_xlabel("MEC node (node type)" if target_type == "mec" else "Expert", fontsize=9.5)
            ax.set_title(f"{exp} — " + ("10 MEC nodes" if target_type == "mec" else "5 experts") + f" (Ep {W}, last 1000)", fontsize=10.8)
    sm = ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    fig.subplots_adjust(left=0.08, right=0.87, top=0.90, bottom=0.12, hspace=0.34, wspace=0.20)
    cax = fig.add_axes([0.89, 0.16, 0.015, 0.68]); cb = fig.colorbar(sm, cax=cax); cb.set_label("Selection share (%) [0–100, unified]", fontsize=9)
    fig.suptitle("K10-A-DQN / K11-A-DQN: action selection distribution (last 1000 Episodes 5001–6000; training behavior policy, not closed-loop)", fontsize=12.5, y=0.98)
    fig.text(0.5, 0.012, "Gray N/A = action field unavailable; all percentages computed from per-episode model_selection/expert_selection counts. Includes exploration.", ha="center", fontsize=8.3, color="#444")
    save(fig, "fig4_dqn_action_selection_heatmaps")
    write_src("fig4_dqn_action_selection_heatmaps_source.csv", src,
              ["experiment", "window", "algorithm", "target_type", "target", "count", "share_pct", "n_service_steps", "available", "missing_reason"])
    return {"fig": 4, "window": W}


def fig5(data):
    keys = [(e, a) for e in EXPS for a in ALL_ORDER]
    bounds = {"reward": reward_bounds(data, keys), "sr": (0.0, 100.0), "latency": latency_bounds(data, keys)}
    fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.2), sharex=True)
    for i, exp in enumerate(EXPS):
        for j, metric in enumerate(["reward", "sr", "latency"]):
            ax = axes[i, j]; ylabel, key, scale = METRICS[metric]
            for a in ALL_ORDER:
                d = data[(exp, a)]
                ax.plot(d["ep"], d[key] * scale, color=C7[a], linewidth=1.0, label=a, alpha=0.9)
            ax.set_ylim(*bounds[metric]); style(ax); ax.tick_params(labelsize=8.3)
            ax.set_title(f"{exp} — {ylabel}", fontsize=10.5)
            if i == 1: ax.set_xlabel("Episode", fontsize=9.5)
            if j == 0: ax.set_ylabel(ylabel, fontsize=9.5)
    handles = [plt.Line2D([0], [0], color=C7[a], linewidth=1.4, label=a) for a in ALL_ORDER]
    fig.legend(handles=handles, loc="upper center", ncol=7, fontsize=8.8, frameon=False, bbox_to_anchor=(0.5, 0.975))
    fig.suptitle("K10-A-DQN / K11-A-DQN: 7-algorithm comparison (Episode 1–6000; DQN=Standard DQN; DDQN & DDPG/TD3/SAC/PPO historical reuse)", fontsize=12.5, y=0.997)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save(fig, "fig5_dqn_seven_algorithm_m100_comparison")
    write_src("fig5_dqn_seven_algorithm_m100_comparison_source.csv", m100_rows(data, EXPS, ALL_ORDER),
              ["experiment", "algorithm", "task_id", "reused_history", "episode", "window_start", "window_end", "reward_m100", "sr_m100", "sr_m100_percent", "latency_m100_ms"])
    return {"fig": 5, "bounds": bounds}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--require-full", action="store_true"); args = ap.parse_args()
    data = load_m100()
    missing = []
    for exp in EXPS:
        for a in ALL_ORDER:
            d = data.get((exp, a))
            if not d or len(d["ep"]) != 6000 or int(d["ep"][0]) != 1 or int(d["ep"][-1]) != 6000:
                missing.append(f"{exp}/{a}: {0 if not d else len(d['ep'])} rows")
    if args.require_full and missing:
        raise SystemExit("--require-full failed: " + "; ".join(missing))
    outs = [fig1(data), fig2(data), fig3(data), fig4(), fig5(data)]
    stems = ["fig1_dqn_three_algo_m100_grid", "fig2_dqn_reward_m100_zoom_comparison", "fig3_dqn_state_space_comparison_grid",
             "fig4_dqn_action_selection_heatmaps", "fig5_dqn_seven_algorithm_m100_comparison"]
    sv = [{"verify": v, "stem": s, "png_exists": (PLOT_DIR / f"{s}.png").exists(), "pdf_exists": (PLOT_DIR / f"{s}.pdf").exists(),
           "source_exists": (DATA_DIR / f"{s}_source.csv").exists()} for v, s in zip(outs, stems)]
    dc.atomic_json(ROOT / "diagnostics/dqn_plots_manifest.json", {"generated_at": dc.now_bjt(), "colors3": C3, "colors7": C7,
                                                                   "missing_data": missing, "figures": sv})
    print("plots written:", len(sv), "missing:", len(missing))


if __name__ == "__main__":
    main()
