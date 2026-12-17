#!/usr/bin/env python3
"""K8-C core figures: 2x3 six-panel combined M100 figure + six standalone
figures, all PNG>=300dpi + PDF. Raw trailing-100-episode points only; no
interpolation, smoothing, or outlier deletion. Same-column y-ranges are shared
between K8-C1 and K8-C2 for direct comparison; algorithm colors fixed and
consistent across configs."""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
K8C = HERE.parent
DATA = K8C / "data"; FIG = K8C / "figures"; REP = K8C / "reports"
FIG.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
CONFIGS = [("K8-C1", 0.3, 0.7), ("K8-C2", 0.2, 0.8)]
ALGOS = [("DQN", "dqn"), ("SAC", "sac"), ("TD3", "td3"), ("DDPG", "ddpg"), ("PPO", "ppo")]
COL = {"DQN": "#2a78d6", "SAC": "#eb6834", "TD3": "#8e44ad", "DDPG": "#009e73", "PPO": "#b8860b"}
plt.rcParams.update({
    "font.size": 10.0, "axes.titlesize": 11.5, "axes.labelsize": 10.0,
    "legend.fontsize": 8.8, "xtick.labelsize": 8.8, "ytick.labelsize": 8.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 120, "savefig.dpi": 300,
    "savefig.bbox": "tight", "lines.linewidth": 1.7,
})

def fnum(s):
    if s is None or s == "": return np.nan
    try:
        v = float(s); return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan

def load_m100():
    p = DATA / "K8C_M100_SOURCE_DATA.csv"
    if not p.exists(): raise SystemExit(f"missing {p}; run k8c_analysis.py first")
    rows = list(csv.DictReader(open(p)))
    series = {(c, a): [] for c, _, _ in CONFIGS for a, _ in ALGOS}
    for r in rows:
        key = (r["config_name"], r["algorithm"])
        if key in series:
            series[key].append(r)
    for k in series:
        series[k].sort(key=lambda r: int(r["window_end"]))
    return rows, series

def xy(rs, field, scale=1.0):
    x = np.asarray([int(r["window_end"]) for r in rs], float)
    y = np.asarray([fnum(r.get(field)) * scale for r in rs], float)
    return x, y

def shared_ranges(series):
    """Same-column y-range across both configs. Return per metric (bottom, top)."""
    out = {}
    for metric, field, scale in (("reward", "actual_reward_mean", 1.0),
                                  ("sr", "sr", 100.0),
                                  ("successD", "d_success_avg_sec", 1.0)):
        vals = []
        for k, rs in series.items():
            if not rs: continue
            _, y = xy(rs, field, scale)
            y = y[np.isfinite(y)]
            if len(y): vals.append(y)
        if vals:
            allv = np.concatenate(vals)
            lo = float(allv.min()); hi = float(allv.max())
            span = hi - lo
            if span <= 0: span = max(abs(hi), 1.0)
            pad = 0.05 * span
            if metric == "sr":
                bottom = 0.0; top = max(100.0 if hi >= 90 else hi + pad, 50.0 + 1e-6)
                # keep same top across configs; show 0..max(hi+pad, 60) capped 100
                top = min(100.0, max(hi + pad, 55.0))
            elif metric == "successD":
                bottom = 0.0; top = hi + pad
            else:
                bottom = max(0.0, lo - pad) if lo >= 0 else lo - pad
                top = hi + pad
            out[metric] = (bottom, top)
        else:
            out[metric] = (0.0, 1.0)
    return out

def save(fig, stem):
    fig.savefig(FIG / f"{stem}.png", dpi=300)
    fig.savefig(FIG / f"{stem}.pdf")
    plt.close(fig)

def plot_panel(ax, series, cfg, field, scale, ylabel, title, rng, hline=None, legend=True, letters=None):
    for au, al in ALGOS:
        rs = series.get((cfg, au), [])
        if not rs: continue
        x, y = xy(rs, field, scale)
        ax.plot(x, y, color=COL[au], label=au, lw=1.65)
    if hline is not None:
        ax.axhline(hline, color="#555555", ls=":", lw=1.0, label=("50% SR" if legend else None))
    ax.set_xlim(1, 5000)
    ax.set_ylim(*rng)
    ax.set_xlabel("Episode")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if legend:
        ax.legend(loc="best", frameon=False, ncol=3 if field == "sr" else 2, fontsize=8.2)
    if letters:
        ax.text(-0.07, 1.04, letters, transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom")

def main():
    rows, series = load_m100()
    ranges = shared_ranges(series)
    print("ranges", ranges, flush=True)
    # dedicated all-task average D M100 CSV + full source note
    with open(DATA / "K8C_M100_ALL_TASK_AVG_D.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config_name", "algorithm", "window_start", "window_end", "n_episodes", "d_all_avg_ms", "d_all_avg_sec", "src"])
        for cfg, _, _ in CONFIGS:
            for au, _ in ALGOS:
                for r in series[(cfg, au)]:
                    w.writerow([cfg, au, r["window_start"], r["window_end"], r["n_episodes"], r["d_all_avg_ms"], r.get("d_all_avg_sec", ""), "K8C_M100_SOURCE_DATA.csv"])
    # combined 2x3 figure
    fig, axes = plt.subplots(2, 3, figsize=(19.0, 10.2))
    letters = [["a", "b", "c"], ["d", "e", "f"]]
    panels = [
        ("actual_reward_mean", 1.0, "Actual K8-C reward (M100 mean)", "Reward M100"),
        ("sr", 100.0, "Success rate SR (%)", "SR M100 (%)"),
        ("d_success_avg_sec", 1.0, "Success avg cumulative latency (s, M100)", "Success avg cumulative latency (s)"),
    ]
    for ri, (cfg, a, b) in enumerate(CONFIGS):
        for ci, (field, scale, ylab, short) in enumerate(panels):
            metric = ("reward", "sr", "successD")[ci]
            ttl = f"{cfg} ({a:.1f}/{b:.1f}) — {short}"
            plot_panel(axes[ri, ci], series, cfg, field, scale, ylab, ttl, ranges[metric],
                       hline=(50.0 if field == "sr" else None), legend=(ci == 0 or field == "sr"),
                       letters=letters[ri][ci])
    # ensure legends visible for all panels? add compact legend on SR panels too already; add to f? we did legend only ci==0 or field==sr; so reward & successD panels in col1/2 lack legend. Add legend for all panels small.
    for ri in range(2):
        for ci in range(3):
            ax = axes[ri, ci]
            if ax.get_legend() is None:
                h, l = ax.get_legend_handles_labels()
                ax.legend(h, l, loc="best", frameon=False, ncol=2, fontsize=8.0)
    fig.suptitle("K8-C two weight configs × five DRL algorithms: M100 training curves (trailing 100 consecutive episodes; raw points, no smoothing)", fontsize=13.5)
    fig.tight_layout(rect=[0, 0.0, 1, 0.965])
    save(fig, "K8C_TWO_CONFIGS_FIVE_ALGORITHMS_M100_6PANELS")
    # six standalone figures (same shared y-ranges as combined)
    for cfg, a, b in CONFIGS:
        ctag = "C1" if cfg == "K8-C1" else "C2"
        for field, scale, ylab, title, metric, stem in [
            ("actual_reward_mean", 1.0, "Actual K8-C reward (M100 mean)",
             f"{cfg} ({a:.1f}/{b:.1f}): reward M100 curve (5 algorithms)", "reward", f"K8C_{ctag}_REWARD_M100"),
            ("sr", 100.0, "Success rate SR (%)",
             f"{cfg} ({a:.1f}/{b:.1f}): SR M100 curve (5 algorithms)", "sr", f"K8C_{ctag}_SR_M100"),
            ("d_success_avg_sec", 1.0, "Success avg cumulative latency (s, M100)",
             f"{cfg} ({a:.1f}/{b:.1f}): success avg cumulative latency M100 curve (5 algorithms)", "successD", f"K8C_{ctag}_SUCCESS_CUMULATIVE_LATENCY_M100"),
        ]:
            fig, ax = plt.subplots(figsize=(11.2, 5.4))
            plot_panel(ax, series, cfg, field, scale, ylab, title, ranges[metric],
                       hline=(50.0 if field == "sr" else None), legend=True, letters=None)
            fig.tight_layout()
            save(fig, stem)
    # figure metadata + sanity
    meta = {"generated_at": __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source_data": "data/K8C_M100_SOURCE_DATA.csv",
            "all_task_avg_D_csv": "data/K8C_M100_ALL_TASK_AVG_D.csv",
            "m100_definition": "trailing 100 consecutive episodes; success latency conditional on successes in window; no interpolation/smoothing/outlier deletion",
            "colors": COL, "shared_y_ranges": {k: list(v) for k, v in ranges.items()},
            "files": sorted([p.name for p in FIG.glob("K8C_*M100*")])}
    (DATA / "k8c_plot_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    # verify points per series
    counts = {f"{c}-{a}": len(series[(c, a)]) for c, _, _ in CONFIGS for a, _ in ALGOS}
    print("K8C_PLOTS_DONE", counts, flush=True)
    return 0 if all(v == 4901 for v in counts.values()) else 4

if __name__ == "__main__":
    raise SystemExit(main())
