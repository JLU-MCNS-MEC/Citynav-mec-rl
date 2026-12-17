#!/usr/bin/env python3
"""K8-A training figures (Fig 1-5). PNG >= 300 dpi + PDF; source CSVs in ../data and ../reports."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
K8A = HERE.parent
REP = K8A / "reports"
DATA = K8A / "data"
FIG = K8A / "figures"; FIG.mkdir(parents=True, exist_ok=True)
ALGOS = ["DQN", "SAC", "TD3"]
COL = {"DQN": "#2a78d6", "SAC": "#eb6834", "TD3": "#8e44ad"}
LS = {"K8-A": "-", "K7-D": "--"}

plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 120, "savefig.dpi": 300,
    "savefig.bbox": "tight", "lines.linewidth": 1.8,
})


def load_csv(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def num(x):
    if x is None or x == "":
        return np.nan
    try:
        return float(x)
    except Exception:
        return np.nan


def savefig(fig, stem):
    fig.savefig(FIG / f"{stem}.png", dpi=300)
    fig.savefig(FIG / f"{stem}.pdf")
    plt.close(fig)


def get_series(rows, exp, algo, xkey, ykey, scale=1.0):
    sub = [r for r in rows if r["experiment"] == exp and r["algo"] == algo]
    sub.sort(key=lambda r: float(r[xkey]))
    x = np.asarray([num(r[xkey]) for r in sub], float)
    y = np.asarray([num(r[ykey]) * scale for r in sub], float)
    return x, y


def fig1(mrows):
    panels = [
        ("Actual training reward (M100)", "actual_reward_mean", 1.0),
        ("K7-D reference reward (M100)", "k7d_ref_reward_mean", 1.0),
        ("K8-A fixed-eta reference reward (M100)", "k8a_ref_reward_mean", 1.0),
        ("Success rate (M100)", "sr", 100.0),
        ("Average cumulative E2E latency (M100, ms)", "d_avg_ms", 1.0),
        ("SR-weighted average cumulative E2E (M100, ms)", "sr_weighted_e2e_ms", 1.0),
        ("Success avg cumulative E2E (M100, ms)", "success_mean_D_ms", 1.0),
        ("Success avg single-step latency (M100, ms)", "success_single_step_ratio_ms", 1.0),
        ("Failure avg navigation steps (M100)", "failure_steps_mean", 1.0),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(14.5, 10.5))
    for ax, (title, key, sc) in zip(axes.ravel(), panels):
        for a in ALGOS:
            x, y = get_series(mrows, "K8-A", a, "window_end", key, sc)
            ax.plot(x, y, color=COL[a], label=a, lw=1.7)
        ax.set_title(title)
        ax.set_xlabel("Episode (trailing 100-episode window end)")
        if key == "sr":
            ax.set_ylabel("Success rate (%)")
            ax.axhline(50.0, color="#555555", ls=":", lw=1.0, label="50% SR")
            ax.set_ylim(bottom=0)
        elif key in ("actual_reward_mean", "k7d_ref_reward_mean", "k8a_ref_reward_mean"):
            ax.set_ylabel("Reward")
        elif key == "failure_steps_mean":
            ax.set_ylabel("Steps")
        else:
            ax.set_ylabel("ms")
            ax.set_ylim(bottom=0)
        ax.set_xlim(100, 5000)
        ax.legend(loc="best", frameon=False, ncol=2)
    fig.suptitle("K8-A training curves (M100 trailing windows, 3 algorithms)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    savefig(fig, "K8A_FIG1_TRAINING_CURVES_M100")


def fig2(mrows):
    fig, axes = plt.subplots(3, 3, figsize=(14.0, 10.0), sharex=True)
    cols = [
        ("K7-D unified reference reward (M100)", "k7d_ref_reward_mean"),
        ("Success rate (M100, %)", "sr"),
        ("SR-weighted avg cumulative E2E (M100, ms)", "sr_weighted_e2e_ms"),
    ]
    for i, a in enumerate(ALGOS):
        for j, (title, key) in enumerate(cols):
            ax = axes[i, j]
            sc = 100.0 if key == "sr" else 1.0
            for exp in ("K7-D", "K8-A"):
                x, y = get_series(mrows, exp, a, "window_end", key, sc)
                ax.plot(x, y, color=COL[a], ls=LS[exp], lw=1.6 if exp == "K8-A" else 1.1,
                        alpha=1.0 if exp == "K8-A" else 0.85, label=exp)
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(f"{a}\n" + ("Reward" if key != "sr" and "reward" in key else ("SR (%)" if key == "sr" else "ms")))
            if i == 2:
                ax.set_xlabel("Episode (trailing 100-episode window end)")
            if key == "sr":
                ax.axhline(50.0, color="#555555", ls=":", lw=0.9)
                ax.set_ylim(bottom=0)
            elif key == "actual_reward_mean":
                pass
            else:
                ax.set_ylim(bottom=0)
            ax.set_xlim(100, 5000)
            if i == 0 and j == 0:
                ax.legend(loc="best", frameon=False)
    fig.suptitle("K8-A vs K7-D corresponding algorithms: unified reference reward, SR and SR-weighted E2E (M100)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    savefig(fig, "K8A_FIG2_K7D_VS_K8A_M100")


def fig3(mrows):
    panels = [
        ("Success avg cumulative E2E (M100, ms)", "success_mean_D_ms"),
        ("Failure avg cumulative E2E (M100, ms)", "failure_mean_D_ms"),
        ("Success avg navigation steps (M100)", "success_steps_mean"),
        ("Failure avg navigation steps (M100)", "failure_steps_mean"),
        ("Success avg single-step latency (M100, ms)", "success_single_step_ratio_ms"),
        ("Failure avg single-step latency (M100, ms)", "failure_single_step_ratio_ms"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 11.0), sharex=True)
    for ax, (title, key) in zip(axes.ravel(), panels):
        for a in ALGOS:
            for exp in ("K8-A", "K7-D"):
                x, y = get_series(mrows, exp, a, "window_end", key)
                ax.plot(x, y, color=COL[a], ls=LS[exp], lw=1.6 if exp == "K8-A" else 1.0,
                        alpha=1.0 if exp == "K8-A" else 0.8,
                        label=f"{a} K8-A" if exp == "K8-A" else f"{a} K7-D")
        ax.set_title(title)
        ax.set_ylabel("Steps" if "steps" in key else "ms")
        ax.set_xlim(100, 5000)
        ax.set_ylim(bottom=0)
    for ax in axes[-1]:
        ax.set_xlabel("Episode (trailing 100-episode window end)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # order labels nicely: DQN/SAC/TD3 K8A then K7D
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("K8-A vs K7-D history controls: success/failure latency and step diagnostics (M100)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    savefig(fig, "K8A_FIG3_SUCCESS_FAILURE_DIAGNOSTICS_M100")


def fig4(eta_rows, stats_rows):
    # write combined plot source data
    src = []
    for r in eta_rows:
        src.append({"series": "eta_update", "algo": r["algo"], "episode": r["phase_end_ep"],
                    "eta_before": r["eta_before"], "eta_next": r["eta_next"],
                    "SR_k": r["SR_k"], "D_avg_k_ms": r["D_avg_k_ms"], "warning": r.get("warning", "")})
    fig, axes = plt.subplots(3, 3, figsize=(14.0, 10.5), sharex=False)
    blocks = [r for r in stats_rows if r.get("window", "").startswith("E") and r["experiment"] == "K8-A"]
    for i, a in enumerate(ALGOS):
        eu = [r for r in eta_rows if r["algo"] == a]
        eu.sort(key=lambda r: int(float(r["phase_end_ep"])))
        # step eta trajectory from training blocks
        bl = [r for r in blocks if r["algo"] == a]
        bl.sort(key=lambda r: int(r["ep_start"]))
        ax = axes[i, 0]
        xs, ys = [], []
        for r in bl:
            xs += [int(r["ep_start"]), int(r["ep_end"])]
            ys += [num(r["eta_used_block"]), num(r["eta_used_block"])]
        if xs:
            ax.plot(xs, ys, color=COL[a], lw=1.8, label="eta used in training")
        # update points at phase end
        ux = [int(float(r["phase_end_ep"])) for r in eu]
        uy = [num(r["eta_next"]) for r in eu]
        if ux:
            ax.scatter(ux, uy, color=COL[a], edgecolor="white", s=38, zorder=5,
                       label="eta after 500-ep update" if i == 0 else None)
            for x, y, r in zip(ux, uy, eu):
                ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 6),
                            ha="center", fontsize=6.5, color="#333333", rotation=35)
        for k in range(500, 5001, 500):
            ax.axvline(k, color="#999999", ls=":", lw=0.6)
        ax.set_title(f"{a}: eta trajectory (ms)")
        ax.set_ylabel("eta (ms)")
        ax.set_xlabel("Episode")
        ax.legend(loc="best", frameon=False, fontsize=7)
        ax.set_xlim(0, 5100)
        # phase SR
        ax2 = axes[i, 1]
        centers = [(int(r["ep_start"]) + int(r["ep_end"])) / 2 for r in bl]
        sr = [num(r["SR"]) * 100 for r in bl]
        ax2.plot(centers, sr, marker="o", ms=4, color=COL[a], lw=1.7)
        for c, v in zip(centers, sr):
            if math.isfinite(v):
                ax2.annotate(f"{v:.1f}", (c, v), textcoords="offset points", xytext=(0, 5),
                             ha="center", fontsize=6.5, color="#333333")
        ax2.axhline(50.0, color="#555555", ls=":", lw=0.9)
        ax2.set_title(f"{a}: phase SR (each 500 eps)")
        ax2.set_ylabel("SR (%)")
        ax2.set_xlabel("Episode (phase center)")
        ax2.set_ylim(bottom=0)
        # phase D_avg
        ax3 = axes[i, 2]
        davg = [num(r["D_avg_ms"]) for r in bl]
        ax3.plot(centers, davg, marker="s", ms=4, color=COL[a], lw=1.7)
        for c, v in zip(centers, davg):
            if math.isfinite(v):
                ax3.annotate(f"{v:.0f}", (c, v), textcoords="offset points", xytext=(0, 5),
                             ha="center", fontsize=6.5, color="#333333")
        ax3.set_title(f"{a}: phase avg cumulative D (each 500 eps)")
        ax3.set_ylabel("D_avg (ms)")
        ax3.set_xlabel("Episode (phase center)")
        ax3.set_ylim(bottom=0)
        for axx in (ax2, ax3):
            axx.set_xlim(0, 5050)
    (DATA / "fig4_eta_source_data.csv").write_text("")
    if src:
        fields = list(src[0].keys())
        with open(DATA / "fig4_eta_source_data.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(src)
    fig.suptitle("K8-A eta dynamics (updated every 500 episodes) with phase SR and average cumulative latency", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    savefig(fig, "K8A_FIG4_ETA_DYNAMICS")


def fig5(dec_rows):
    comps = [
        ("Failure service count", "contrib5_failure_service_count_ms"),
        ("Success per-service latency", "contrib5_success_per_service_latency_ms"),
        ("Failure per-service latency", "contrib5_failure_per_service_latency_ms"),
        ("SR composition", "contrib5_SR_composition_ms"),
        ("Success service count", "contrib5_success_service_count_ms"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0))
    x = np.arange(len(comps))
    w = 0.36
    for ax, a in zip(axes, ALGOS):
        rows = {r["experiment"]: r for r in dec_rows if r["algo"] == a}
        if "K7-D" in rows and "K8-A" in rows:
            y7 = [num(rows["K7-D"][k]) for _, k in comps]
            y8 = [num(rows["K8-A"][k]) for _, k in comps]
            b1 = ax.bar(x - w / 2, y7, width=w, color=COL[a], alpha=0.45, edgecolor=COL[a],
                        hatch="//", label="K7-D")
            b2 = ax.bar(x + w / 2, y8, width=w, color=COL[a], alpha=0.95, edgecolor="white",
                        label="K8-A")
            for bars in (b1, b2):
                for b in bars:
                    h = b.get_height()
                    if not math.isfinite(h):
                        continue
                    ax.annotate(f"{h:+.0f}", (b.get_x() + b.get_width() / 2, h),
                                textcoords="offset points",
                                xytext=(0, 3 if h >= 0 else -9), ha="center", fontsize=6.4,
                                color="#222222")
            dt7 = num(rows["K7-D"]["delta_D_all_ms"])
            dt8 = num(rows["K8-A"]["delta_D_all_ms"])
            ax.set_title(f"{a}\nTotal ΔD_all: K7-D {dt7:+.1f} ms, K8-A {dt8:+.1f} ms")
            ax.legend(loc="best", frameon=False, fontsize=8)
        ax.axhline(0.0, color="#333333", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([c for c, _ in comps], rotation=25, ha="right")
        ax.set_ylabel("Contribution to ΔD_all (ms)\n(negative = latency reduction)")
        ax.set_xlabel("Shapley contribution component")
    fig.suptitle("Five-factor exact Shapley decomposition of cumulative latency change (first 500 -> last 500): K7-D vs K8-A", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    savefig(fig, "K8A_FIG5_LATENCY_DECOMPOSITION_COMPARISON")


def main():
    mrows = load_csv(DATA / "k8a_m100_source_data.csv")
    eta_rows = load_csv(REP / "K8A_ETA_UPDATE_HISTORY.csv")
    stats_rows = load_csv(REP / "K8A_TRAINING_STATISTICS.csv")
    dec_rows = load_csv(REP / "K8A_LATENCY_DECOMPOSITION.csv")
    fig1(mrows)
    fig2(mrows)
    fig3(mrows)
    fig4(eta_rows, stats_rows)
    fig5(dec_rows)
    print("PLOTS_DONE", sorted(p.name for p in FIG.iterdir()))


if __name__ == "__main__":
    main()
