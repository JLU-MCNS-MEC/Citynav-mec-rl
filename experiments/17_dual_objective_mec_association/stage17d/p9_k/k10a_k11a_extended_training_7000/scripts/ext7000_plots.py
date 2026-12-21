#!/usr/bin/env python3
"""EXT7000 publication figures (7 figures), PNG 300 dpi + vector PDF + source CSV.

Fixed algorithm colors:
  DQN blue, SAC orange, TD3 purple, PPO red, DDPG green
  (hex values below are the single fixed palette used in every multi-algorithm plot).
All curves use exact M100 series from ext7000_analysis.py: no normalization, no smoothing.
Run: /home/zhangty/envs/citynav-mec/bin/python scripts/ext7000_plots.py [--require-full]
"""
from __future__ import annotations
import argparse, csv, json, math, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ext7000_common as ec

ROOT = ec.ROOT
PLOT_DIR = ROOT / "plots"
DATA_DIR = PLOT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

ALGO_ORDER = ["dqn", "ddpg", "td3", "sac", "ppo"]
ALGOS_LEGEND = ["dqn", "sac", "td3", "ppo", "ddpg"]  # fixed order in legend: DQN blue, SAC orange, TD3 purple, PPO red, DDPG green
DISPLAY = {"dqn": "DQN", "ddpg": "DDPG", "td3": "TD3", "sac": "SAC", "ppo": "PPO"}
COLORS = {"dqn": "#1f77b4", "sac": "#ff7f0e", "td3": "#9467bd", "ppo": "#d62828", "ddpg": "#2ca02c"}
EXPS = ["K10-A", "K11-A"]
EXP_TITLE = {"K10-A": "K10-A (Macro-F1 pool-quality state)", "K11-A": "K11-A (frozen expert closed-loop SR state)"}
EXPERT_ORDER = ["small", "medium", "ts", "tm", "large"]
NODE_TYPES = [EXPERT_ORDER[i % 5] for i in range(10)]
WINDOWS_ACTION = [(4001, 5000), (5001, 6000), (6001, 7000)]
METRICS_FIG = {
    "reward": ("Reward M100", "reward_m100", 1.0, None),
    "sr": ("SR M100 (%)", "sr_m100", 100.0, None),
    "latency": ("Success single-step latency M100 (ms)", "latency_m100_ms", 1.0, None),
}
GROUP_STYLE = {"K10-A": {"color": "#1f4e79", "linestyle": "-", "label": "K10-A"},
               "K11-A": {"color": "#b15928", "linestyle": "--", "label": "K11-A"}}
EP_MARK = 5000


def _finite(x):
    try: return x is not None and math.isfinite(float(x))
    except Exception: return False


def load_m100():
    p = DATA_DIR / "ext7000_m100_series.csv"
    if not p.exists(): raise SystemExit(f"missing {p}; run ext7000_analysis.py first")
    data = {e: {a: {"ep": [], "reward_m100": [], "sr_m100": [], "latency_m100_ms": [],
                    "window_start": [], "window_end": []} for a in ALGO_ORDER} for e in EXPS}
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            e = r["experiment"]; a = r["algorithm"]
            if e not in data or a not in data[e]: continue
            d = data[e][a]
            d["ep"].append(int(r["episode"]))
            for k in ("reward_m100", "sr_m100", "latency_m100_ms"):
                v = r.get(k, "")
                d[k].append(float(v) if v not in ("", None) else float("nan"))
            d["window_start"].append(int(r["window_start"])); d["window_end"].append(int(r["window_end"]))
    for e in EXPS:
        for a in ALGO_ORDER:
            d = data[e][a]
            for k in ("ep", "reward_m100", "sr_m100", "latency_m100_ms", "window_start", "window_end"):
                if k != "ep" and k != "window_start" and k != "window_end":
                    d[k] = np.asarray(d[k], dtype=float)
                else:
                    d[k] = np.asarray(d[k], dtype=int)
    return data


def load_stats():
    p = ROOT / "EXT7000_TRAINING_STATS.csv"
    if not p.exists(): raise SystemExit(f"missing {p}; run ext7000_analysis.py first")
    out = {}
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["experiment"], r["algorithm"], r["window"])
            dd = {}
            for k, v in r.items():
                if k in ("experiment", "variant", "algorithm", "algorithm_display", "window"): dd[k] = v
                elif k in ("window_start", "window_end", "n_episodes", "n_success", "n_failure"): dd[k] = int(float(v)) if v else 0
                elif k == "available": dd[k] = (v.lower() == "true")
                else: dd[k] = float(v) if v not in ("", None) else float("nan")
            out[key] = dd
    # Merge composite/equal windows and any extra windows from the analysis JSON
    # (e.g. 4001-5000 and 6001-7000 used by Fig5) without changing fixed TRAINING_STATS rows.
    ap = ROOT / "diagnostics/ext7000_analysis.json"
    if ap.exists():
        an = json.loads(ap.read_text(encoding="utf-8"))
        for tid, t in an.get("tasks", {}).items():
            e = t.get("experiment"); a = t.get("algorithm")
            for wn, wm in t.get("windows", {}).items():
                key = (e, a, wn)
                dd = dict(out.get(key, {}))
                dd.setdefault("experiment", e); dd.setdefault("algorithm", a); dd.setdefault("window", wn)
                dd["available"] = bool(wm.get("available", False))
                for k, v in wm.items():
                    if k in ("available", "start_window", "end_window", "slope_note"): continue
                    if isinstance(v, (int, float)):
                        dd[k] = float(v)
                    elif isinstance(v, bool):
                        dd[k] = v
                out[key] = dd
    return out


def load_actions():
    p = ROOT / "diagnostics/ext7000_action_distributions.json"
    if not p.exists(): raise SystemExit(f"missing {p}; run ext7000_analysis.py first")
    return json.loads(p.read_text(encoding="utf-8"))


def bounds_latency(data, eps_filter=None):
    vals = []
    for e in EXPS:
        for a in ALGO_ORDER:
            v = data[e][a]["latency_m100_ms"]
            if eps_filter is not None:
                v = v[(data[e][a]["ep"] >= eps_filter[0]) & (data[e][a]["ep"] <= eps_filter[1])]
            vals.extend(v[np.isfinite(v)].tolist())
    if not vals: return (80.0, 220.0)
    lo = min(80.0, math.floor(min(vals) / 10.0) * 10.0)
    hi = max(220.0, math.ceil(max(vals) / 10.0) * 10.0)
    if lo >= hi: hi = lo + 10.0
    return (lo, hi)


def bounds_reward_shared(data):
    vals = []
    for e in EXPS:
        for a in ALGO_ORDER:
            v = data[e][a]["reward_m100"]
            vals.extend(v[np.isfinite(v)].tolist())
    if not vals: return (0.46, 0.74)
    lo = min(0.46, math.floor(min(vals) * 100.0) / 100.0)
    hi = max(0.74, math.ceil(max(vals) * 100.0) / 100.0)
    if lo >= hi: hi = lo + 0.05
    return (lo, hi)


def style_axis(ax, xlim=(0, 7000)):
    ax.set_xlim(*xlim)
    ax.grid(True, alpha=0.22, linewidth=0.5)
    ax.axvline(EP_MARK, color="0.45", linestyle="--", linewidth=1.1, zorder=1)
    for s in ("top", "right"): ax.spines[s].set_visible(False)


def plot_m100_panel(ax, data, exp, metric, ylim=None, eps_filter=None):
    ylabel, key, scale, _ = METRICS_FIG[metric]
    for a in ALGOS_LEGEND:
        d = data[exp][a]
        ep = d["ep"]; y = d[key] * scale
        if eps_filter is not None:
            m = (ep >= eps_filter[0]) & (ep <= eps_filter[1])
            ep = ep[m]; y = y[m]
        if len(ep) == 0: continue
        ax.plot(ep, y, color=COLORS[a], label=DISPLAY[a], linewidth=1.05, alpha=0.95, zorder=3)
    if ylim is not None: ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_xlabel("Episode", fontsize=9.5)
    ax.tick_params(labelsize=8.5)
    style_axis(ax, xlim=(0, 7000) if eps_filter is None else (eps_filter[0], eps_filter[1]))


def write_fig_source(name, rows, fieldnames):
    p = DATA_DIR / name
    with open(p, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fieldnames)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("" if isinstance(r.get(k), float) and not math.isfinite(r[k]) else r.get(k)) for k in fieldnames})
    return p


def m100_source_rows(data, eps_filter=None, include_group_style=False):
    rows = []
    for e in EXPS:
        for a in ALGO_ORDER:
            d = data[e][a]
            for j in range(len(d["ep"])):
                ep = int(d["ep"][j])
                if eps_filter is not None and not (eps_filter[0] <= ep <= eps_filter[1]): continue
                rows.append({"experiment": e, "algorithm": a, "algorithm_display": DISPLAY[a], "episode": ep,
                             "window_start": int(d["window_start"][j]), "window_end": int(d["window_end"][j]),
                             "reward_m100": float(d["reward_m100"][j]), "sr_m100": float(d["sr_m100"][j]),
                             "sr_m100_percent": float(d["sr_m100"][j] * 100.0) if _finite(d["sr_m100"][j]) else float("nan"),
                             "latency_m100_ms": float(d["latency_m100_ms"][j])})
    return rows


def save_fig(fig, stem):
    png = PLOT_DIR / f"{stem}.png"; pdf = PLOT_DIR / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png, pdf


def fig1(data):
    lat_lim = bounds_latency(data)
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.8), sharex=True)
    for i, exp in enumerate(EXPS):
        for j, metric in enumerate(["reward", "sr", "latency"]):
            ax = axes[i, j]
            ylim = (0.0, 1.0) if metric == "reward" else ((0.0, 100.0) if metric == "sr" else lat_lim)
            plot_m100_panel(ax, data, exp, metric, ylim=ylim)
            ax.set_title(f"{exp} — {METRICS_FIG[metric][0]}", fontsize=11)
            if i == 0 and j == 2:
                ax.legend(loc="lower right", fontsize=8, ncol=1, framealpha=0.9)
    fig.suptitle("EXT7000: M100 training curves (Episodes 1–7000; grey dashed = Episode 5000)", fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    stem = "fig1_ext7000_m100_grid"
    p = save_fig(fig, stem)
    write_fig_source(f"{stem}_source.csv", m100_source_rows(data), ["experiment", "algorithm", "algorithm_display", "episode", "window_start", "window_end", "reward_m100", "sr_m100", "sr_m100_percent", "latency_m100_ms"])
    return p


def fig2(data):
    ylim = bounds_reward_shared(data)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.3), sharey=True)
    for j, exp in enumerate(EXPS):
        ax = axes[j]
        plot_m100_panel(ax, data, exp, "reward", ylim=ylim)
        ax.set_title(f"{exp} — Reward M100 (shared y-axis {ylim[0]:.2f}–{ylim[1]:.2f})", fontsize=11)
        ax.legend(loc="lower right", fontsize=8, ncol=1, framealpha=0.9)
    fig.suptitle("EXT7000: Reward M100, K10-A vs K11-A (Episodes 1–7000; identical y-axis; grey dashed = Episode 5000)", fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    stem = "fig2_ext7000_reward_m100_k10a_vs_k11a"
    p = save_fig(fig, stem)
    write_fig_source(f"{stem}_source.csv", m100_source_rows(data), ["experiment", "algorithm", "algorithm_display", "episode", "window_start", "window_end", "reward_m100", "sr_m100", "sr_m100_percent", "latency_m100_ms"])
    return p


def fig3(data):
    lat_lim = bounds_latency(data, eps_filter=(3500, 7000))
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.8), sharex=True)
    for i, exp in enumerate(EXPS):
        for j, metric in enumerate(["reward", "sr", "latency"]):
            ax = axes[i, j]
            ylim = (0.0, 1.0) if metric == "reward" else ((0.0, 100.0) if metric == "sr" else lat_lim)
            plot_m100_panel(ax, data, exp, metric, ylim=ylim, eps_filter=(3500, 7000))
            ax.set_title(f"{exp} — {METRICS_FIG[metric][0]} (Ep 3500–7000)", fontsize=11)
            if i == 0 and j == 2:
                ax.legend(loc="lower right", fontsize=8, ncol=1, framealpha=0.9)
    fig.suptitle("EXT7000: Zoom Episodes 3500–7000 of M100 curves (grey dashed = Episode 5000)", fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    stem = "fig3_ext7000_m100_zoom_3500_7000"
    p = save_fig(fig, stem)
    write_fig_source(f"{stem}_source.csv", m100_source_rows(data, eps_filter=(3500, 7000)), ["experiment", "algorithm", "algorithm_display", "episode", "window_start", "window_end", "reward_m100", "sr_m100", "sr_m100_percent", "latency_m100_ms"])
    return p


def fig4(data):
    lat_lim = bounds_latency(data)
    metric_rows = ["reward", "sr", "latency"]
    fig, axes = plt.subplots(3, 5, figsize=(23.0, 12.0), sharex=True)
    for i, metric in enumerate(metric_rows):
        ylabel, key, scale, _ = METRICS_FIG[metric]
        ylim = (0.0, 1.0) if metric == "reward" else ((0.0, 100.0) if metric == "sr" else lat_lim)
        for j, algo in enumerate(ALGO_ORDER):
            ax = axes[i, j]
            for exp in EXPS:
                d = data[exp][algo]
                ep = d["ep"]; y = d[key] * scale
                ls = "-" if exp == "K10-A" else "--"
                lw = 1.15 if exp == "K10-A" else 1.05
                ax.plot(ep, y, color=COLORS[algo], linestyle=ls, linewidth=lw, label=f"{exp} ({'solid' if exp == 'K10-A' else 'dashed'})", alpha=0.95)
            ax.set_ylim(*ylim)
            style_axis(ax, xlim=(0, 7000))
            ax.tick_params(labelsize=8)
            if i == 0: ax.set_title(DISPLAY[algo], fontsize=12, fontweight="bold")
            if j == 0: ax.set_ylabel(ylabel, fontsize=9.5)
            if i == 2: ax.set_xlabel("Episode", fontsize=9.5)
            if i == 0 and j == 0:
                ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    handles = [plt.Line2D([0], [0], color="#222222", linestyle="-", linewidth=1.15, label="K10-A (solid)"),
               plt.Line2D([0], [0], color="#222222", linestyle="--", linewidth=1.05, label="K11-A (dashed)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=11, frameon=False, bbox_to_anchor=(0.5, 0.975))
    fig.suptitle("EXT7000: K10-A (solid) vs K11-A (dashed) by algorithm (panel line color = fixed algorithm color) and metric; unified y-axis per metric; grey dashed = Episode 5000", fontsize=13.5, y=0.998)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    stem = "fig4_ext7000_algo_vs_group_grid"
    p = save_fig(fig, stem)
    write_fig_source(f"{stem}_source.csv", m100_source_rows(data), ["experiment", "algorithm", "algorithm_display", "episode", "window_start", "window_end", "reward_m100", "sr_m100", "sr_m100_percent", "latency_m100_ms"])
    return p


def fig5(stats, data):
    wa, wb = (4001, 5000), (6001, 7000)
    metrics = [("avg_actual_reward", "Avg actual reward", "reward"),
               ("success_rate", "Success rate (%)", "sr"),
               ("success_single_step_latency_ms", "Success single-step latency (ms)", "latency")]
    fig, axes = plt.subplots(2, 3, figsize=(18.0, 10.0), sharex=True)
    rows = []
    for i, exp in enumerate(EXPS):
        for j, (mkey, mlabel, kind) in enumerate(metrics):
            ax = axes[i, j]
            vals_a = []; vals_b = []
            for a in ALGO_ORDER:
                da = stats.get((exp, a, f"{wa[0]}-{wa[1]}"), {})
                db = stats.get((exp, a, f"{wb[0]}-{wb[1]}"), {})
                va = da.get(mkey, float("nan")); vb = db.get(mkey, float("nan"))
                if kind == "sr": va = va * 100.0 if _finite(va) else float("nan"); vb = vb * 100.0 if _finite(vb) else float("nan")
                vals_a.append(va); vals_b.append(vb)
            finite = [v for v in vals_a + vals_b if _finite(v)]
            ymax = max(finite) if finite else 1.0
            ymin = 0.0
            span = (ymax - ymin) if ymax > ymin else max(abs(ymax), 1.0) * 0.1
            ax.set_ylim(ymin, ymax + 0.22 * span if ymax > ymin else ymax + span)
            x = np.arange(len(ALGO_ORDER)); w = 0.36
            for k, a in enumerate(ALGO_ORDER):
                va, vb = vals_a[k], vals_b[k]
                c = COLORS[a]
                if _finite(va):
                    ax.bar(x[k] - w / 2, va, width=w, color=c, alpha=0.40, hatch="///", edgecolor=c, linewidth=0.7)
                    ax.text(x[k] - w / 2, va + 0.012 * span, f"{va:.3f}" if kind == "reward" else (f"{va:.1f}" if kind == "sr" else f"{va:.1f}"),
                            ha="center", va="bottom", rotation=90, fontsize=6.5)
                if _finite(vb):
                    ax.bar(x[k] + w / 2, vb, width=w, color=c, alpha=1.0, edgecolor=c, linewidth=0.7)
                    ax.text(x[k] + w / 2, vb + 0.012 * span, f"{vb:.3f}" if kind == "reward" else (f"{vb:.1f}" if kind == "sr" else f"{vb:.1f}"),
                            ha="center", va="bottom", rotation=90, fontsize=6.5)
                delta = (vb - va) if (_finite(va) and _finite(vb)) else float("nan")
                if _finite(delta):
                    if kind == "reward": ds = f"Δ{delta:+.4f}"
                    elif kind == "sr": ds = f"Δ{delta:+.2f}pp"
                    else: ds = f"Δ{delta:+.2f}ms"
                    ax.text(x[k], max(va if _finite(va) else ymin, vb if _finite(vb) else ymin) + 0.10 * span, ds,
                            ha="center", va="bottom", fontsize=6.3, color="#222222")
                rows.append({"experiment": exp, "algorithm": a, "algorithm_display": DISPLAY[a], "metric": mkey,
                             "window_a": f"{wa[0]}-{wa[1]}", "value_a": va,
                             "window_b": f"{wb[0]}-{wb[1]}", "value_b": vb,
                             "delta_b_minus_a": delta,
                             "unit": "fraction" if kind == "reward" else ("percent" if kind == "sr" else "ms")})
            ax.set_xticks(x); ax.set_xticklabels([DISPLAY[a] for a in ALGO_ORDER], fontsize=8.5)
            for tick, a in zip(ax.get_xticklabels(), ALGO_ORDER):
                tick.set_color(COLORS[a]); tick.set_fontweight("bold")
            ax.set_title(f"{exp} — {mlabel}", fontsize=11)
            ax.set_ylabel(mlabel, fontsize=9.5)
            ax.grid(True, axis="y", alpha=0.22, linewidth=0.5)
            for s in ("top", "right"): ax.spines[s].set_visible(False)
    legend_handles = [Patch(facecolor="0.6", alpha=0.4, hatch="///", edgecolor="0.3", label="Ep 4001–5000 (hatched)"),
                      Patch(facecolor="0.35", alpha=1.0, label="Ep 6001–7000 (solid)")]
    fig.legend(handles=legend_handles, loc="upper center", ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle("EXT7000: Equal-window comparison Ep 4001–5000 vs 6001–7000 (bar color = fixed algorithm color; Δ = Ep6001–7000 minus Ep4001–5000)", fontsize=12.5, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    stem = "fig5_ext7000_window_comparison_bars"
    p = save_fig(fig, stem)
    write_fig_source(f"{stem}_source.csv", rows, ["experiment", "algorithm", "algorithm_display", "metric", "window_a", "value_a", "window_b", "value_b", "delta_b_minus_a", "unit"])
    return p


def _heatmap_grid(action_json, mode, stem):
    """mode='expert' => 5 experts; mode='mec' => 10 MEC nodes."""
    if mode == "expert":
        cols = EXPERT_ORDER; col_labels = EXPERT_ORDER
    else:
        cols = [f"mec_{i}" for i in range(10)]
        col_labels = [f"N{i}\n({NODE_TYPES[i]})" for i in range(10)]
    ncols = len(cols)
    rows_algos = ALGO_ORDER
    fig, axes = plt.subplots(2, 3, figsize=(18.0 if mode == "expert" else 21.0, 10.6))
    norm = Normalize(vmin=0.0, vmax=100.0)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(color="#d9d9d9")
    src_rows = []
    for i, exp in enumerate(EXPS):
        for j, w in enumerate(WINDOWS_ACTION):
            ax = axes[i, j]
            wk = f"{w[0]}-{w[1]}"
            mat = np.full((len(rows_algos), ncols), np.nan, dtype=float)
            counts = {}
            avail_info = []
            for ri, a in enumerate(rows_algos):
                tid = ec.task_id(exp, a)
                t = action_json["tasks"].get(tid)
                ad = t["windows"].get(wk) if t else None
                if not ad or not ad.get("available"):
                    avail_info.append(f"{DISPLAY[a]}: unavailable")
                    for ci, cname in enumerate(cols):
                        src_rows.append({"experiment": exp, "window": wk, "algorithm": a, "target_type": mode,
                                         "target": cname, "count": "", "share_pct": "",
                                         "n_service_steps": ad.get("n_service_steps", 0) if ad else 0,
                                         "available": False, "missing_reason": (ad.get("unavailable_reason") if ad else "history unavailable")})
                    continue
                shares = ad["expert_shares"] if mode == "expert" else ad["mec_shares"]
                cc = ad["expert_counts"] if mode == "expert" else ad["mec_counts"]
                for ci, cname in enumerate(cols):
                    v = shares.get(cname)
                    if v is not None:
                        mat[ri, ci] = float(v) * 100.0
                    src_rows.append({"experiment": exp, "window": wk, "algorithm": a, "target_type": mode,
                                     "target": cname, "count": cc.get(cname, ""),
                                     "share_pct": (float(v) * 100.0) if v is not None else "",
                                     "n_service_steps": ad.get("n_service_steps", 0),
                                     "available": True, "missing_reason": ad.get("unavailable_reason") or ""})
            # draw with pcolormesh (vector in PDF)
            xedges = np.arange(ncols + 1); yedges = np.arange(len(rows_algos) + 1)
            masked = np.ma.masked_invalid(mat)
            im = ax.pcolormesh(xedges, yedges, masked, cmap=cmap, norm=norm, edgecolors="white", linewidth=0.8)
            ax.set_xticks(np.arange(ncols) + 0.5); ax.set_xticklabels(col_labels, fontsize=7.5 if mode == "mec" else 8.5, rotation=0 if mode == "expert" else 35, ha="center")
            ax.set_yticks(np.arange(len(rows_algos)) + 0.5); ax.set_yticklabels([DISPLAY[a] for a in rows_algos], fontsize=8.5)
            ax.invert_yaxis()
            for ri in range(len(rows_algos)):
                for ci in range(ncols):
                    v = mat[ri, ci]
                    txt = f"{v:.1f}%" if np.isfinite(v) else "N/A"
                    color = "white" if np.isfinite(v) and v >= 55.0 else "#222222"
                    if not np.isfinite(v): color = "#555555"
                    ax.text(ci + 0.5, ri + 0.5, txt, ha="center", va="center", fontsize=7.5 if mode == "mec" else 8.5, color=color)
            ax.set_title(f"{exp} | Ep {wk}", fontsize=11)
            if j == 0: ax.set_ylabel("Algorithm", fontsize=9.5)
            if i == 1: ax.set_xlabel("Expert" if mode == "expert" else "MEC node (node_type)", fontsize=9.5)
            if avail_info:
                ax.text(0.0, -0.24, "; ".join(avail_info), transform=ax.transAxes, fontsize=6.8, color="#b00020")
    sm = ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    fig.subplots_adjust(left=0.06, right=0.86, top=0.93, bottom=0.14, hspace=0.34, wspace=0.18)
    cax = fig.add_axes([0.885, 0.16, 0.015, 0.70])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Selection share (%) [0–100]", fontsize=9.5)
    title = ("EXT7000: Expert action distribution over training windows (% of service steps; gray N/A = unavailable)"
             if mode == "expert" else
             "EXT7000: MEC node action distribution over training windows (% of service steps; gray N/A = unavailable; node = MEC index (expert type))")
    fig.suptitle(title, fontsize=13.5, y=0.995)
    fig.text(0.5, 0.012, "Training behavior-policy action distribution (includes exploration); NOT deterministic closed-loop policy.", ha="center", fontsize=8.5, color="#444444")
    p = save_fig(fig, stem)
    fields = ["experiment", "window", "algorithm", "target_type", "target", "count", "share_pct", "n_service_steps", "available", "missing_reason"]
    write_fig_source(f"{stem}_source.csv", src_rows, fields)
    return p


def fig6(action_json):
    return _heatmap_grid(action_json, "expert", "fig6_ext7000_expert_action_heatmaps")


def fig7(action_json):
    return _heatmap_grid(action_json, "mec", "fig7_ext7000_mec_node_action_heatmaps")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-full", action="store_true")
    args = ap.parse_args()
    data = load_m100()
    # full completeness check if requested
    if args.require_full:
        missing = []
        for e in EXPS:
            for a in ALGO_ORDER:
                d = data[e][a]
                if len(d["ep"]) != 7000 or (len(d["ep"]) and (int(d["ep"][0]) != 1 or int(d["ep"][-1]) != 7000)):
                    missing.append(f"{e}/{a}: {len(d['ep'])} rows")
        if missing: raise SystemExit("plots --require-full: incomplete M100 data: " + "; ".join(missing))
    stats = load_stats()
    actions = load_actions()
    outs = []
    outs.append(fig1(data)); outs.append(fig2(data)); outs.append(fig3(data)); outs.append(fig4(data))
    outs.append(fig5(stats, data)); outs.append(fig6(actions)); outs.append(fig7(actions))
    summary = {"created_at": ec.now_bjt(), "algorithm_colors": COLORS, "m100_definition": "W_e=[max(1,e-99),e]",
               "group_style_fig4": {"K10-A": "solid line", "K11-A": "dashed line", "panel_color": "fixed algorithm color"}, "figures": []}
    for stem in ["fig1_ext7000_m100_grid", "fig2_ext7000_reward_m100_k10a_vs_k11a", "fig3_ext7000_m100_zoom_3500_7000",
                 "fig4_ext7000_algo_vs_group_grid", "fig5_ext7000_window_comparison_bars",
                 "fig6_ext7000_expert_action_heatmaps", "fig7_ext7000_mec_node_action_heatmaps"]:
        summary["figures"].append({"stem": stem, "png": f"plots/{stem}.png", "pdf": f"plots/{stem}.pdf",
                                   "source_csv": f"plots/data/{stem}_source.csv",
                                   "png_exists": (PLOT_DIR / f"{stem}.png").exists(), "pdf_exists": (PLOT_DIR / f"{stem}.pdf").exists(),
                                   "source_exists": (DATA_DIR / f"{stem}_source.csv").exists()})
    ec.atomic_json(ROOT / "diagnostics/ext7000_plots_manifest.json", summary)
    print("plots written:", len(outs))


if __name__ == "__main__":
    main()
