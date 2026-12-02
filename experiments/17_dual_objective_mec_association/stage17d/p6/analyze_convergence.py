#!/usr/bin/env python3
"""P6 alternative convergence diagnostics.

Compares the early 500 episodes with the late 500 / late 1000 episodes using
the *unshaped* task return, SR and cumulative E2E delay, and measures how much
the MA100 fluctuation range decays.  This is a diagnostic table for human
judgement, not a new automatic convergence gate.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "results_convergence"
OUT.mkdir(exist_ok=True)

RUNS = {
    "R1 DQN": HERE / "runs/stage1/R1_dqn",
    "R1 PPO": HERE / "runs/stage1/R1_ppo",
    "R2 DQN": HERE / "runs/stage2/R2_dqn",
    "R2 PPO": HERE / "runs/stage2/R2_ppo_fixed",
    "R3 DQN": HERE / "runs/stage3/R3_dqn",
    "R3 PPO": HERE / "runs/stage3/R3_ppo_fixed",
    "R4 DQN": HERE / "runs/stage1/R4_dqn",
    "R4 PPO": HERE / "runs/stage1/R4_ppo",
    "DDPG R3": HERE / "runs/stage4/ddpg",
    "TD3 R3": HERE / "runs/stage4/td3",
    "SAC R3": HERE / "runs/stage4/sac",
    "P4 DQN (R0)": HERE.parent / "p4/dqn",
}
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac",
          "#008a17", "#8c564b", "#e377c2", "#17becf", "#bcbd22",
          "#7f7f7f", "#000000"]


def load(d: Path):
    hp = d / "history.jsonl"
    if not hp.exists():
        return None
    rows = [json.loads(x) for x in hp.read_text().splitlines() if x.strip()]
    df = pd.DataFrame(rows).sort_values("episode").reset_index(drop=True)
    df["success"] = df["success"].astype(int)
    if "reward_base" not in df:
        df["reward_base"] = df["reward"]
    df["ma100_base"] = df["reward_base"].rolling(100, min_periods=100).mean()
    dev = []
    dp = d / "dev.jsonl"
    if dp.exists():
        dev = [json.loads(x) for x in dp.read_text().splitlines() if x.strip()]
    return df, dev


def stats(df, dev):
    e = df[df.episode <= 500]
    l5 = df.tail(500)
    l10 = df.tail(1000)
    ma_e = df.loc[(df.episode >= 100) & (df.episode <= 500), "ma100_base"].dropna()
    ma_l5 = l5["ma100_base"].dropna()
    ma_l10 = l10["ma100_base"].dropna()
    def m(x, k): return float(np.mean(x[k])) if len(x) else None
    def sd(x, k): return float(np.std(x[k])) if len(x) else None
    def rng(x, k): return float(np.max(x[k]) - np.min(x[k])) if len(x) else None
    late = l10 if len(df) >= 2000 else l5
    late_label = 1000 if len(df) >= 2000 else 500
    out = {
        "late_window": late_label,
        "episodes": int(len(df)),
        "early500": {"n": int(len(e)), "reward": m(e, "reward_base"),
                     "sr": m(e, "success"), "delay_ms": m(e, "d_sum_ms")},
        "late500": {"n": int(len(l5)), "reward": m(l5, "reward_base"),
                    "sr": m(l5, "success"), "delay_ms": m(l5, "d_sum_ms")},
        "late1000": {"n": int(len(l10)), "reward": m(l10, "reward_base"),
                     "sr": m(l10, "success"), "delay_ms": m(l10, "d_sum_ms")},
        "ma100_early": {"mean": float(ma_e.mean()) if len(ma_e) else None,
                        "std": float(ma_e.std()) if len(ma_e) else None,
                        "range": float(ma_e.max() - ma_e.min()) if len(ma_e) else None},
        "ma100_late500": {"mean": float(ma_l5.mean()) if len(ma_l5) else None,
                          "std": float(ma_l5.std()) if len(ma_l5) else None,
                          "range": float(ma_l5.max() - ma_l5.min()) if len(ma_l5) else None},
        "ma100_late1000": {"mean": float(ma_l10.mean()) if len(ma_l10) else None,
                           "std": float(ma_l10.std()) if len(ma_l10) else None,
                           "range": float(ma_l10.max() - ma_l10.min()) if len(ma_l10) else None},
    }
    o = out
    late_stats = o["late1000"] if late_label == 1000 else o["late500"]
    o["improvement_reward"] = (late_stats["reward"] - o["early500"]["reward"]
                               if late_stats["reward"] is not None else None)
    o["improvement_sr_pp"] = (100 * (late_stats["sr"] - o["early500"]["sr"])
                              if late_stats["sr"] is not None else None)
    o["improvement_delay_pct"] = (100 * (late_stats["delay_ms"] / o["early500"]["delay_ms"] - 1)
                                  if late_stats["delay_ms"] else None)
    def ratio(a, b):
        return float(a / b) if a is not None and b not in (None, 0) else None
    o["std_decay_500"] = ratio(o["ma100_late500"]["std"], o["ma100_early"]["std"])
    o["std_decay_1000"] = ratio(o["ma100_late1000"]["std"], o["ma100_early"]["std"])
    o["range_decay_500"] = ratio(o["ma100_late500"]["range"], o["ma100_early"]["range"])
    o["range_decay_1000"] = ratio(o["ma100_late1000"]["range"], o["ma100_early"]["range"])
    o["std_decay_window"] = (o["std_decay_1000"] if late_label == 1000 else o["std_decay_500"])
    # Dev early (first 5 evals) vs late (last 5 evals)
    if dev:
        def dmean(rows, key):
            vals = [r.get(key) for r in rows if isinstance(r.get(key), (int, float))]
            return float(np.mean(vals)) if vals else None
        de, dl = dev[:5], dev[-5:]
        o["dev_early"] = {"sr": dmean(de, "sr"), "delay_ms": dmean(de, "d_sum_ms"),
                          "reward": dmean(de, "score")}
        o["dev_late"] = {"sr": dmean(dl, "sr"), "delay_ms": dmean(dl, "d_sum_ms"),
                         "reward": dmean(dl, "score")}
        o["dev_sr_change_pp"] = (100 * (o["dev_late"]["sr"] - o["dev_early"]["sr"])
                                 if o["dev_late"]["sr"] is not None else None)
    return out


def main():
    results = {}
    series = {}
    for name, d in RUNS.items():
        got = load(d)
        if got is None:
            continue
        df, dev = got
        if len(df) < 500:
            continue
        results[name] = stats(df, dev)
        series[name] = df
    (OUT / "summary.json").write_text(json.dumps(results, indent=2))

    rows = []
    for name, r in results.items():
        rows.append({
            "run": name, "episodes": r["episodes"],
            "early_reward": r["early500"]["reward"],
            "late_window": r.get("late_window"),
            "late_reward": (r["late1000"] if r.get("late_window") == 1000 else r["late500"])["reward"],
            "reward_gain": r["improvement_reward"],
            "early_sr": r["early500"]["sr"],
            "late_sr": (r["late1000"] if r.get("late_window") == 1000 else r["late500"])["sr"],
            "sr_gain_pp": r["improvement_sr_pp"],
            "early_delay_ms": r["early500"]["delay_ms"],
            "late_delay_ms": (r["late1000"] if r.get("late_window") == 1000 else r["late500"])["delay_ms"],
            "delay_change_pct": r["improvement_delay_pct"],
            "ma100_std_early": r["ma100_early"]["std"],
            "ma100_std_late500": r["ma100_late500"]["std"],
            "std_decay_500": r["std_decay_500"],
            "std_decay_1000": r["std_decay_1000"],
            "std_decay_window": r["std_decay_window"],
            "dev_sr_change_pp": r.get("dev_sr_change_pp"),
        })
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    # MA100 curves
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=False)
    for i, (name, df) in enumerate(series.items()):
        c = COLORS[i % len(COLORS)]
        axes[0].plot(df.episode, df.ma100_base, color=c, lw=1.4, label=name)
        axes[1].plot(df.episode, df.success.rolling(100, min_periods=100).mean(),
                     color=c, lw=1.4, label=name)
    for ax, title in zip(axes, ["Original task return MA100",
                                "Success rate MA100"]):
        ax.set_title(title, loc="left", fontsize=12, fontweight="semibold")
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.set_xlabel("Episode")
    axes[0].legend(frameon=False, ncol=4, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "ma100_curves.png", dpi=180)
    plt.close(fig)

    # early vs late reward / SR
    names = list(results)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.arange(len(names)); w = 0.36
    axes[0].bar(x - w / 2, [results[n]["early500"]["reward"] for n in names], w,
                color="#9ecae1", label="early 500")
    axes[0].bar(x + w / 2, [results[n]["late1000"]["reward"] for n in names], w,
                color="#257de0", label="late 1000")
    axes[0].set_title("Original task return", loc="left")
    axes[1].bar(x - w / 2, [100 * results[n]["early500"]["sr"] for n in names], w,
                color="#fdae6b", label="early 500")
    axes[1].bar(x + w / 2, [100 * results[n]["late1000"]["sr"] for n in names], w,
                color="#f47230", label="late 1000")
    axes[1].set_title("Success rate (%)", loc="left")
    axes[2].bar(x - w / 2, [results[n]["early500"]["delay_ms"] / 1000 for n in names], w,
                color="#b2dfdb", label="early 500")
    axes[2].bar(x + w / 2, [results[n]["late1000"]["delay_ms"] / 1000 for n in names], w,
                color="#00b894", label="late 1000")
    axes[2].set_title("Cumulative delay (s)", loc="left")
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=55, ha="right", fontsize=7)
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "early_vs_late.png", dpi=180)
    plt.close(fig)

    # fluctuation decay
    fig, ax = plt.subplots(figsize=(10, 3.8))
    vals = [results[n]["std_decay_500"] for n in names]
    ax.bar(names, vals, color="#6a4ce2")
    ax.axhline(1.0, color="#888888", lw=0.8, ls="--")
    ax.axhline(0.5, color="#ec4647", lw=0.8, ls="--")
    ax.set_ylabel("std(late500 MA100) / std(early MA100)")
    ax.set_title("MA100 fluctuation decay (lower = more stable)", loc="left",
                 fontsize=11, fontweight="semibold")
    ax.tick_params(axis="x", rotation=55, labelsize=7)
    ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "fluctuation_decay.png", dpi=180)
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
