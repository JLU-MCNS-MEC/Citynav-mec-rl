#!/usr/bin/env python3
"""P7-B analysis: fixed-policy MA100, stability, correlations and ΔG."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
P7 = HERE.parent
P6 = P7.parent / "p6"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)

POLICIES = ["random", "max_rate", "min_latency", "max_quality",
            "fixed_small", "fixed_ts", "fixed_large", "frozen_ppo"]
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac",
          "#008a17", "#8c564b", "#e377c2"]


def load(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    df = pd.DataFrame(rows).sort_values("episode").reset_index(drop=True)
    df["success"] = df["success"].astype(int)
    for c in ("reward", "success", "d_sum_ms"):
        df[f"{c}_ma100"] = df[c].rolling(100, min_periods=100).mean()
    return df


def stats(df, col):
    x = df[f"{col}_ma100"].dropna()
    if not len(x):
        return {}
    mu = float(x.mean())
    return {"mean": mu, "std": float(x.std()),
            "relstd": float(x.std() / max(abs(mu), 1e-9)),
            "fraction_within_5pct": float(((x - mu).abs() <= 0.05 * abs(mu)).mean())}


def main():
    data = {}
    for p in POLICIES:
        hp = HERE / "runs" / p / "history.jsonl"
        if hp.exists() and len(hp.read_text().splitlines()) >= 100:
            data[p] = load(hp)
    drl = {}
    for name, p in (("R3 PPO (P6)", P6 / "runs/stage3/R3_ppo_fixed/history.jsonl"),
                    ("R3 DQN (P6)", P6 / "runs/stage3/R3_dqn/history.jsonl")):
        if p.exists():
            d = load(p)
            if "reward_base" in d:
                d["reward"] = d["reward_base"]
            drl[name] = d[d.episode <= 1000].reset_index(drop=True)

    summary = {}
    for p, df in data.items():
        summary[p] = {"n": len(df), "reward": stats(df, "reward"),
                      "sr": stats(df, "success"), "delay_ms": stats(df, "d_sum_ms"),
                      "fallback": None,
                      "mean_reward": float(df.reward.mean()),
                      "mean_sr": float(df.success.mean()),
                      "mean_delay": float(df.d_sum_ms.mean())}
        sj = HERE / "runs" / p / "summary.json"
        if sj.exists():
            summary[p]["fallback"] = json.loads(sj.read_text()).get("fallback_total")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(summary).T.to_csv(OUT / "summary.csv")

    # MA100 curves
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for ax, (col, title) in zip(axes, [
            ("reward_ma100", "Original return MA100"),
            ("success_ma100", "Success rate MA100"),
            ("d_sum_ms_ma100", "Cumulative delay MA100 (ms)")]):
        for i, (p, df) in enumerate(data.items()):
            ax.plot(df.episode, df[col], color=COLORS[i % len(COLORS)],
                    lw=1.6, label=p)
        ax.set_title(title, loc="left", fontsize=11, fontweight="semibold")
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.set_xlim(0, 1000)
    axes[0].legend(frameon=False, ncol=4, fontsize=7)
    axes[-1].set_xlabel("Episode")
    fig.suptitle("P7-B fixed-policy controls (same 1,000 tasks)", x=0.07,
                 y=0.985, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "fixed_policy_ma100.png", dpi=200)
    plt.close(fig)

    # correlations on aligned episodes
    names = [p for p in POLICIES if p in data]
    n = min(len(data[p]) for p in names)
    rew = np.stack([data[p].reward.to_numpy()[:n] for p in names])
    corr = np.corrcoef(rew)
    fig, ax = plt.subplots(figsize=(6.2, 5))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center", fontsize=6)
    ax.set_title("Fixed-policy per-episode reward correlation", loc="left",
                 fontsize=10.5, fontweight="semibold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(OUT / "policy_correlation.png", dpi=200)
    plt.close(fig)

    # Delta G: P6 DRL minus each fixed policy on the same task order
    delta = {}
    for dn, dd in drl.items():
        for p in names:
            m = min(len(dd), len(data[p]))
            g = dd.reward.to_numpy()[:m] - data[p].reward.to_numpy()[:m]
            delta[f"{dn} - {p}"] = g
            if m >= 100:
                ma = pd.Series(g).rolling(100, min_periods=100).mean().to_numpy()
                delta[f"{dn} - {p}"] = ma
    if delta:
        fig, ax = plt.subplots(figsize=(12, 4.5))
        for i, (name, y) in enumerate(delta.items()):
            ax.plot(np.arange(1, len(y) + 1), y, lw=1.3, label=name,
                    color=COLORS[i % len(COLORS)])
        ax.axhline(0, color="#888888", lw=0.8)
        ax.set_xlabel("Episode"); ax.set_ylabel("Delta original return MA100")
        ax.set_title("P7-B ΔG = DRL(P6, same task) − fixed policy", loc="left",
                     fontsize=11, fontweight="semibold")
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, ncol=4, fontsize=6)
        fig.tight_layout(); fig.savefig(OUT / "delta_g_ma100.png", dpi=200)
        plt.close(fig)
        (OUT / "delta_g_summary.json").write_text(json.dumps({
            k: {"mean": float(np.nanmean(v)), "last100": float(np.nanmean(v[-100:]))}
            for k, v in delta.items()}, indent=2))
    print(json.dumps(summary, indent=2)[:4000])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
