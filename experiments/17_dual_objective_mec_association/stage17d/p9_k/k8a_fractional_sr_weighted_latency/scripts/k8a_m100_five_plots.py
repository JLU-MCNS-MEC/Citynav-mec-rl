#!/usr/bin/env python3
"""K8-A five-algorithm M100 summary curves (reward, SR, cumulative latency).
Trailing 100 consecutive episodes per point; all five algorithms
(DQN/SAC/TD3/DDPG/PPO) on 3 separate PNG>=300dpi+PDF figures plus a combined
3-panel figure and source CSV."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
K8A = HERE.parent
REP = K8A / "reports"; REP.mkdir(parents=True, exist_ok=True)
DATA = K8A / "data"; DATA.mkdir(parents=True, exist_ok=True)
FIG = K8A / "figures"; FIG.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8a")
ALGOS = [("dqn", "DQN"), ("sac", "SAC"), ("td3", "TD3"), ("ddpg", "DDPG"), ("ppo", "PPO")]
COL = {"DQN": "#2a78d6", "SAC": "#eb6834", "TD3": "#8e44ad", "DDPG": "#009e73", "PPO": "#b8860b"}
D_UPPER = 80000.0
FIXED_ETA = 25000.0

plt.rcParams.update({
    "font.size": 10.5, "axes.titlesize": 12.0, "axes.labelsize": 10.5,
    "legend.fontsize": 9.0, "xtick.labelsize": 9.0, "ytick.labelsize": 9.0,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 120, "savefig.dpi": 300,
    "savefig.bbox": "tight", "lines.linewidth": 1.9,
})


def load_hist(algo):
    p = RUNROOT / f"D_{algo}/history.jsonl"
    if not p.exists():
        return []
    rows = []
    for ln in p.read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            r["success"] = bool(r.get("success"))
            r["d_sum_ms"] = float(r["d_sum_ms"])
            r["service_count"] = int(r["service_count"])
            r["steps"] = int(r["steps"])
            r["reward"] = float(r["reward"])
            rows.append(r)
    rows.sort(key=lambda x: int(x["episode"]))
    # enforce contiguous episodes 1..n (take prefix)
    out = []
    for i, r in enumerate(rows, 1):
        if int(r["episode"]) != i:
            break
        out.append(r)
    return out


def m100_series(rows, window=100):
    n = len(rows)
    if n < window:
        return []
    S = np.asarray([1.0 if r["success"] else 0.0 for r in rows], np.float64)
    D = np.asarray([r["d_sum_ms"] for r in rows], np.float64)
    sc = np.asarray([max(int(r["service_count"]), 1) for r in rows], np.float64)
    st = np.asarray([int(r["steps"]) for r in rows], np.float64)
    rw = np.asarray([r["reward"] for r in rows], np.float64)
    k7 = np.asarray([r.get("k7d_reference_reward", 0.3 * (1.0 if r["success"] else 0.0) + 0.7 * (1.0 - r["d_sum_ms"] / D_UPPER)) for r in rows], np.float64)
    k8 = np.asarray([r.get("k8a_reference_reward", (FIXED_ETA * (1.0 if r["success"] else 0.0) - r["d_sum_ms"]) / D_UPPER) for r in rows], np.float64)
    # prefix sums
    def ps(a):
        return np.concatenate([[0.0], np.cumsum(a)])
    pS, pD, psc, pst, prw, pk7, pk8 = map(ps, (S, D, sc, st, rw, k7, k8))
    out = []
    for end in range(window, n + 1):
        a, b = end - window, end
        ns = pS[b] - pS[a]; nf = window - ns
        sumD = pD[b] - pD[a]
        sr = ns / window
        d_avg = sumD / window
        # conditional sums via boolean-prefix
        Ss = S[a:b] > 0.5
        Ds = D[a:b]; scs = sc[a:b]; sts = st[a:b]
        scs_all = sc[a:b]; sts_all = st[a:b]
        sumDs = Ds[Ss].sum(); sumDf = Ds[~Ss].sum()
        sumScs = scs[Ss].sum(); sumScf = scs[~Ss].sum()
        sumSts = sts[Ss].sum(); sumStf = sts[~Ss].sum()
        rec = {
            "window_start": a + 1, "window_end": b, "n_episodes": window,
            "n_success": int(round(ns)), "n_failure": int(round(nf)),
            "actual_reward_mean": float((prw[b] - prw[a]) / window),
            "k7d_ref_reward_mean": float((pk7[b] - pk7[a]) / window),
            "k8a_fixed_ref_reward_mean": float((pk8[b] - pk8[a]) / window),
            "sr": float(sr),
            "d_avg_ms": float(d_avg),
            "sr_weighted_e2e_ms": (float(d_avg / sr) if sr > 0 else None),
            "success_mean_D_ms": (float(sumDs / ns) if ns > 0 else None),
            "failure_mean_D_ms": (float(sumDf / nf) if nf > 0 else None),
            "success_single_step_ratio_ms": (float(sumDs / sumScs) if sumScs > 0 else None),
            "failure_single_step_ratio_ms": (float(sumDf / sumScf) if sumScf > 0 else None),
            "success_steps_mean": (float(sumSts / ns) if ns > 0 else None),
            "failure_steps_mean": (float(sumStf / nf) if nf > 0 else None),
        }
        out.append(rec)
    return out


def fmt(v, nd=6):
    if v is None:
        return ""
    if isinstance(v, float) and not np.isfinite(v):
        return ""
    return round(float(v), nd) if isinstance(v, (float, np.floating)) else v


def save_fig(fig, stem):
    fig.savefig(FIG / f"{stem}.png", dpi=300)
    fig.savefig(FIG / f"{stem}.pdf")
    plt.close(fig)


def plot_one(series_by_algo, field, ylabel, title, stem, scale=1.0, hline=None, fname=None):
    fig, ax = plt.subplots(figsize=(11.0, 5.6))
    for a, au in ALGOS:
        rs = series_by_algo.get(au, [])
        if not rs:
            continue
        x = np.asarray([r["window_end"] for r in rs], float)
        y = np.asarray([np.nan if r.get(field) is None else r[field] * scale for r in rs], float)
        ax.plot(x, y, color=COL[au], label=au, lw=1.9)
    if hline is not None:
        ax.axhline(hline, color="#555555", ls=":", lw=1.0, label=("50% SR" if field == "sr" else None))
    ax.set_xlim(100, 5000)
    ax.set_xlabel("Episode (end of trailing 100-episode window)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if field in ("sr", "d_avg_ms"):
        ax.set_ylim(bottom=0)
    ax.legend(loc="best", frameon=False, ncol=5 if field == "sr" else 1)
    fig.tight_layout()
    save_fig(fig, stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=100)
    args = ap.parse_args()
    all_rows = {}
    for a, au in ALGOS:
        rows = load_hist(a)
        all_rows[au] = m100_series(rows, args.window)
        print(f"{au}: history={len(rows)} m100_points={len(all_rows[au])}", flush=True)
    # source csv
    fields = ["algo", "window_start", "window_end", "n_episodes", "n_success", "n_failure",
              "actual_reward_mean", "k7d_ref_reward_mean", "k8a_fixed_ref_reward_mean",
              "sr", "d_avg_ms", "sr_weighted_e2e_ms", "success_mean_D_ms", "failure_mean_D_ms",
              "success_single_step_ratio_ms", "failure_single_step_ratio_ms",
              "success_steps_mean", "failure_steps_mean"]
    src = []
    for a, au in ALGOS:
        for r in all_rows[au]:
            rec = {"algo": au}
            for k in fields[1:]:
                rec[k] = fmt(r.get(k))
            src.append(rec)
    with open(DATA / "K8A_M100_FIVE_ALGOS_SOURCE_DATA.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(src)
    # three required figures
    plot_one(all_rows, "actual_reward_mean",
             "Fractional training reward (M100 mean)",
             "K8-A five DRL algorithms: reward M100 curve (actual dynamic-eta training reward)",
             "K8A_FIVE_M100_REWARD")
    plot_one(all_rows, "sr",
             "Success rate SR (%, M100)",
             "K8-A five DRL algorithms: SR M100 curve",
             "K8A_FIVE_M100_SR", scale=100.0, hline=50.0)
    plot_one(all_rows, "d_avg_ms",
             "Average cumulative E2E latency (ms, M100)",
             "K8-A five DRL algorithms: average cumulative latency M100 curve",
             "K8A_FIVE_M100_CUMULATIVE_LATENCY")
    # combined 1x3 convenience figure
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.4))
    panels = [
        ("actual_reward_mean", "Reward M100", 1.0, None, "Fractional training reward"),
        ("sr", "SR M100 (%)", 100.0, 50.0, "SR (%)"),
        ("d_avg_ms", "Avg cumulative E2E M100 (ms)", 1.0, None, "D_avg (ms)"),
    ]
    for ax, (field, title, scale, hline, ylab) in zip(axes, panels):
        for a, au in ALGOS:
            rs = all_rows[au]
            if not rs:
                continue
            x = np.asarray([r["window_end"] for r in rs], float)
            y = np.asarray([np.nan if r.get(field) is None else r[field] * scale for r in rs], float)
            ax.plot(x, y, color=COL[au], label=au, lw=1.8)
        if hline is not None:
            ax.axhline(hline, color="#555555", ls=":", lw=1.0)
        ax.set_title(title)
        ax.set_xlabel("Episode")
        ax.set_ylabel(ylab)
        ax.set_xlim(100, 5000)
        if field in ("sr", "d_avg_ms"):
            ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("K8-A five DRL algorithms: M100 summary curves (reward, SR, cumulative E2E latency)", fontsize=13)
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    save_fig(fig, "K8A_FIVE_M100_THREE_PANELS")
    # also mirror canonical single-file names for 3 charts convenience
    print("FIVE_M100_PLOTS_DONE", {au: len(r) for au, r in all_rows.items()}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
