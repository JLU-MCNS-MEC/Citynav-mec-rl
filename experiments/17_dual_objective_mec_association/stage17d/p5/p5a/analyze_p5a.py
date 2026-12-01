#!/usr/bin/env python3
"""P5-A diagnostics and latency-weight sensitivity analysis.

Part 1 uses existing P4 records (no retraining):
  * five-algorithm Dev-60 curves;
  * cross-algorithm synchrony and map-difficulty check;
  * exploration / entropy / loss / gradient / Q diagnostics;
  * success-vs-failure statistics;
  * reward-code audit (T_max * D_max = 80,000 ms).

Part 2 uses DQN A0 (P4 first 1000, reused) and A1/A2/A3 (lambda_D 1/2/4):
  * MA100 reward / SR / cumulative delay;
  * Dev-60 metrics and a unified-reference Dev reward;
  * expert-selection evolution;
  * reward-term scales, success/failure statistics, failure taxonomy;
  * checks for gaming via early stopping / failure.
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
P5 = HERE.parent
P4 = P5.parent / "p4"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
T_MAX, D_MAX = 200, 400
SCALE = T_MAX * D_MAX
LAM_REF = 0.5
ALGOS = ["dqn", "ddpg", "td3", "sac", "ppo"]
EXP = ["small", "medium", "ts", "tm", "large"]
EXP_COLORS = {"small": "#257de0", "medium": "#f47230", "ts": "#00b894",
              "tm": "#f2a600", "large": "#ee7fac"}
ALGO_COLORS = {"dqn": "#257de0", "ddpg": "#f47230", "td3": "#00b894",
               "sac": "#f2a600", "ppo": "#ee7fac"}
GROUP_COLORS = {"A0": "#257de0", "A1": "#f47230", "A2": "#00b894",
                "A3": "#6a4ce2"}


def load_hist(path: Path) -> pd.DataFrame:
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    df = pd.DataFrame(rows).sort_values("episode").reset_index(drop=True)
    df["success"] = df["success"].astype(int)
    for col in ("reward", "success", "d_sum_ms"):
        df[f"{col}_ma100"] = df[col].rolling(100, min_periods=100).mean()
    df["fail"] = 1 - df["success"]
    df["fail_ma100"] = df["fail"].rolling(100, min_periods=100).mean()
    return df


def load_dev(path: Path) -> pd.DataFrame:
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    df = pd.DataFrame(rows).sort_values("episode").reset_index(drop=True)
    df["reward_ref"] = df["sr"] - LAM_REF * df["d_sum_ms"] / SCALE
    return df


def add_terms(df: pd.DataFrame, lam: float) -> pd.DataFrame:
    df = df.copy()
    df["bonus"] = df["success"].astype(float)
    df["penalty"] = -lam * df["d_sum_ms"] / SCALE
    df["reward_calc"] = df["bonus"] + df["penalty"]
    df["reward_ref"] = df["success"] - LAM_REF * df["d_sum_ms"] / SCALE
    df["reward_err"] = (df["reward_calc"] - df["reward"]).abs()
    return df


def p4_diagnostics() -> dict:
    data = {a: load_hist(P4 / a / "history.jsonl") for a in ALGOS}
    dev = {a: load_dev(P4 / a / "dev.jsonl") for a in ALGOS}

    # Dev-60 five-algorithm curves
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.6), sharex=True)
    specs = [("sr", "Dev-60 success rate", lambda v: f"{v*100:.1f}%"),
             ("d_sum_ms", "Dev-60 cumulative delay (s)", None),
             ("reward_ref", "Dev-60 reward (reference lambda_D=0.5)", None)]
    for ax, (col, title, fmt) in zip(axes, specs):
        for a in ALGOS:
            d = dev[a]
            y = d[col] / (1000 if col == "d_sum_ms" else 1)
            ax.plot(d["episode"], y, color=ALGO_COLORS[a], lw=1.7,
                    marker="o", ms=2.5, label=a.upper())
        ax.set_title(title, loc="left", fontsize=11, fontweight="semibold")
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[-1].set_xlabel("Episode")
    axes[0].legend(frameon=False, ncol=5, fontsize=8.5)
    fig.suptitle("P4 existing records: Dev-60 metrics (60 tasks, every 100 episodes)",
                 x=0.07, y=0.98, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "p4_dev60_five_algorithms.png", dpi=200)
    plt.close(fig)

    # synchrony: per-episode reward/success Pearson correlation
    n = min(len(data[a]) for a in ALGOS)
    rew = np.stack([data[a]["reward"].to_numpy()[:n] for a in ALGOS])
    suc = np.stack([data[a]["success"].to_numpy()[:n] for a in ALGOS])
    corr_r = np.corrcoef(rew)
    corr_s = np.corrcoef(suc)
    fig, ax = plt.subplots(figsize=(5.2, 4.3))
    im = ax.imshow(corr_r, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(5)); ax.set_xticklabels([a.upper() for a in ALGOS])
    ax.set_yticks(range(5)); ax.set_yticklabels([a.upper() for a in ALGOS])
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{corr_r[i,j]:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if corr_r[i, j] > 0.6 else "#222")
    ax.set_title("Per-episode reward correlation (same task order)",
                 loc="left", fontsize=10.5, fontweight="semibold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(OUT / "p4_reward_synchrony.png", dpi=200)
    plt.close(fig)

    # map difficulty
    maps = sorted(set().union(*[set(data[a]["map"]) for a in ALGOS]))
    map_sr = {}
    for a in ALGOS:
        map_sr[a] = data[a].groupby("map")["success"].mean().reindex(maps)
    map_df = pd.DataFrame(map_sr)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(maps)); w = 0.15
    for i, a in enumerate(ALGOS):
        ax.bar(x + (i - 2) * w, map_df[a].to_numpy(), w,
               color=ALGO_COLORS[a], label=a.upper())
    ax.set_xticks(x); ax.set_xticklabels(maps, rotation=45, ha="right",
                                         fontsize=7)
    ax.set_ylim(0, 1); ax.set_ylabel("success rate")
    ax.set_title("P4 success rate by training map (shared task order)",
                 loc="left", fontsize=10.5, fontweight="semibold")
    ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=5, fontsize=7.5)
    fig.tight_layout(); fig.savefig(OUT / "p4_map_difficulty.png", dpi=200)
    plt.close(fig)

    # exploration / entropy / loss / grad / Q diagnostics
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 9), sharex=True)
    for a in ALGOS:
        d = data[a]
        eps = (1.0 - d["total_steps"] / 60000).clip(lower=0.05)
        axes[0, 0].plot(d["episode"], eps, color=ALGO_COLORS[a], lw=1.5,
                        label=a.upper())
        ent = d["policy_entropy"] if d["policy_entropy"].notna().any() else d.get("entropy")
        if ent is not None and ent.notna().any():
            axes[0, 1].plot(d["episode"], ent, color=ALGO_COLORS[a], lw=1.2,
                            label=a.upper(), alpha=0.85)
        for col, ax in (("loss_q", axes[1, 0]), ("grad_q", axes[1, 1]),
                        ("mean_q1", axes[2, 0]),
                        ("approx_kl", axes[2, 1])):
            if col in d and d[col].notna().any():
                ax.plot(d["episode"], d[col], color=ALGO_COLORS[a], lw=1.2,
                        label=a.upper(), alpha=0.85)
        axes[0, 0].set_ylabel("epsilon (off-policy)")
        axes[0, 1].set_ylabel("policy entropy")
        axes[1, 0].set_ylabel("loss_q")
        axes[1, 1].set_ylabel("grad_q")
        axes[2, 0].set_ylabel("mean_q1")
        axes[2, 1].set_ylabel("approx_kl")
    for ax in axes.flat:
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0, 0].legend(frameon=False, ncol=5, fontsize=7)
    axes[2, 0].set_xlabel("Episode"); axes[2, 1].set_xlabel("Episode")
    fig.suptitle("P4 existing records: exploration, entropy, loss, gradient and Q",
                 x=0.06, y=0.99, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "p4_training_diagnostics.png", dpi=200)
    plt.close(fig)

    # P4 expert-selection shares by 100-episode block
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, sharey=True)
    for ax, a in zip(axes.flat, ALGOS):
        d = data[a].copy()
        d["block"] = ((d["episode"] - 1) // 100) * 100 + 1
        for e in EXP:
            vals, xs = [], []
            for b, sub in d.groupby("block"):
                tot = sub["expert_selection"].apply(lambda x: sum(x.values())).sum()
                vals.append(sub["expert_selection"].apply(
                    lambda x: x.get(e, 0)).sum() / max(tot, 1))
                xs.append(b)
            ax.plot(xs, vals, color=EXP_COLORS[e], lw=1.4, label=e)
        ax.set_title(a.upper(), loc="left", fontsize=10.5)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes.flat[-1].axis("off")
    axes[0, 0].legend(frameon=False, ncol=5, fontsize=7.5)
    fig.suptitle("P4 existing records: expert-selection share per 100 episodes",
                 x=0.06, y=0.98, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "p4_expert_shares.png", dpi=200)
    plt.close(fig)

    # success / failure statistics (all and last 100)
    stats = {}
    for a in ALGOS:
        d = data[a]
        row = {}
        for label, sub in (("all", d), ("last100", d.tail(100))):
            s = sub[sub.success == 1]; f = sub[sub.success == 0]
            row[label] = {
                "n": int(len(sub)), "success_rate": float(sub.success.mean()),
                "d_sum_success_mean": float(s.d_sum_ms.mean()) if len(s) else None,
                "d_sum_failure_mean": float(f.d_sum_ms.mean()) if len(f) else None,
                "steps_success_mean": float(s.steps.mean()) if len(s) else None,
                "steps_failure_mean": float(f.steps.mean()) if len(f) else None,
                "reward_ref_success": float(
                    (s.success - LAM_REF * s.d_sum_ms / SCALE).mean()) if len(s) else None,
                "reward_ref_failure": float(
                    (f.success - LAM_REF * f.d_sum_ms / SCALE).mean()) if len(f) else None,
                "failures": f["failure"].value_counts().to_dict(),
                "expert_share_success": {
                    k: float(s.expert_selection.apply(lambda x: x.get(k, 0)).sum() /
                             max(s.expert_selection.apply(lambda x: sum(x.values())).sum(), 1))
                    for k in EXP},
                "expert_share_failure": {
                    k: float(f.expert_selection.apply(lambda x: x.get(k, 0)).sum() /
                             max(f.expert_selection.apply(lambda x: sum(x.values())).sum(), 1))
                    for k in EXP},
            }
        stats[a] = row
    (OUT / "p4_success_failure_stats.json").write_text(json.dumps(stats, indent=2))

    # epsilon floor episode and map-level variance share
    eps_floor = {}
    for a in ("dqn", "ddpg", "td3"):
        d = data[a]
        hit = d.loc[d["total_steps"] >= 57000, "episode"]
        eps_floor[a] = int(hit.iloc[0]) if len(hit) else None
    eta2_map = {}
    for a in ALGOS:
        d = data[a]
        mu = d["success"].mean()
        ss = sum(len(g) * (g["success"].mean() - mu) ** 2
                 for _, g in d.groupby("map"))
        var = d["success"].var(ddof=0)
        eta2_map[a] = float(ss / len(d) / var) if var > 0 else None

    return {
        "n_aligned": int(n),
        "reward_corr": {f"{ALGOS[i]}|{ALGOS[j]}": float(corr_r[i, j])
                        for i in range(5) for j in range(i + 1, 5)},
        "success_corr": {f"{ALGOS[i]}|{ALGOS[j]}": float(corr_s[i, j])
                         for i in range(5) for j in range(i + 1, 5)},
        "epsilon_floor_episode": eps_floor,
        "map_eta_squared": eta2_map,
        "map_success": {m: {a: (None if pd.isna(map_df.loc[m, a]) else float(map_df.loc[m, a]))
                            for a in ALGOS} for m in maps},
        "reward_scale_audit": {"T_max": T_MAX, "D_max": D_MAX,
                               "normaliser_ms": SCALE,
                               "reward_code": "stage17c/reward17c.py: scale_ms = d_max_ms * t_max",
                               "max_abs_reward_decomposition_error": {
                                   a: float((data[a]["success"]
                                             - LAM_REF * data[a]["d_sum_ms"] / SCALE
                                             - data[a]["reward"]).abs().max())
                                   for a in ALGOS}},
        "success_failure": stats,
    }


def p5a_weights() -> dict:
    # A0 reuses P4 DQN's first 1000 episodes (same seed/config; DQN epsilon is
    # total-step based, so the first 1000 episodes are unaffected by total length).
    sources = {
        "A0": (P4 / "dqn/history.jsonl", P4 / "dqn/dev.jsonl", 0.5, 1000),
        "A1": (HERE / "runs/A1/history.jsonl", HERE / "runs/A1/dev.jsonl", 1.0, 1000),
        "A2": (HERE / "runs/A2/history.jsonl", HERE / "runs/A2/dev.jsonl", 2.0, 1000),
        "A3": (HERE / "runs/A3/history.jsonl", HERE / "runs/A3/dev.jsonl", 4.0, 1000),
    }
    groups = {}
    for g, (hp, dp, lam, cap) in sources.items():
        if not hp.exists():
            print(f"skip {g}: {hp} missing")
            continue
        h = load_hist(hp)
        h = h[h.episode <= cap].copy()
        h = add_terms(h, lam)
        d = load_dev(dp) if dp.exists() else pd.DataFrame()
        if len(d):
            d = d[d.episode <= cap].copy()
        groups[g] = {"hist": h, "dev": d, "lam": lam,
                     "source": str(hp)}

    if not groups:
        return {}

    # MA100 curves: own reward, reference reward, SR, delay
    fig, axes = plt.subplots(4, 1, figsize=(11, 10.5), sharex=True)
    specs = [("reward_ma100", "Reward MA100 (own lambda_D; not cross-comparable)"),
             ("reward_ref_ma100", "Reward MA100 (unified reference lambda_D=0.5)"),
             ("success_ma100", "Success rate MA100"),
             ("d_sum_ms_ma100", "Cumulative delay MA100 (s)")]
    # reference reward MA100 needs its own rolling column
    for g in groups:
        h = groups[g]["hist"]
        h["reward_ref_ma100"] = h["reward_ref"].rolling(100, min_periods=100).mean()
        h["d_sum_ms_ma100"] = h["d_sum_ms"].rolling(100, min_periods=100).mean()
    for ax, (col, title) in zip(axes, specs):
        for g, gr in groups.items():
            h = gr["hist"]
            y = h[col] / (1000 if col == "d_sum_ms_ma100" else 1)
            ax.plot(h["episode"], y, color=GROUP_COLORS[g], lw=1.7,
                    label=f"{g} (lambda_D={gr['lam']:g})")
        ax.set_title(title, loc="left", fontsize=11, fontweight="semibold")
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[0].legend(frameon=False, ncol=4, fontsize=8.5)
    axes[-1].set_xlabel("Episode")
    fig.suptitle("P5-A DQN latency-weight sensitivity (1000 episodes, MA100)",
                 x=0.07, y=0.985, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "p5a_ma100_curves.png", dpi=200)
    plt.close(fig)

    # Dev-60 curves
    if all(len(gr["dev"]) for gr in groups.values()):
        fig, axes = plt.subplots(3, 1, figsize=(11, 8.6), sharex=True)
        specs = [("reward_ref", "Dev-60 reward (reference lambda_D=0.5)"),
                 ("sr", "Dev-60 success rate"),
                 ("d_sum_ms", "Dev-60 cumulative delay (s)")]
        for ax, (col, title) in zip(axes, specs):
            for g, gr in groups.items():
                d = gr["dev"]
                y = d[col] / (1000 if col == "d_sum_ms" else 1)
                ax.plot(d["episode"], y, color=GROUP_COLORS[g], lw=1.7,
                        marker="o", ms=3, label=f"{g} (lambda_D={gr['lam']:g})")
            ax.set_title(title, loc="left", fontsize=11, fontweight="semibold")
            ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        axes[0].legend(frameon=False, ncol=4, fontsize=8.5)
        axes[-1].set_xlabel("Episode")
        fig.suptitle("P5-A Dev-60 metrics (60 fixed tasks, every 100 episodes)",
                     x=0.07, y=0.985, ha="left", fontsize=13, fontweight="semibold")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(OUT / "p5a_dev60_curves.png", dpi=200)
        plt.close(fig)

    # expert shares over 100-episode blocks
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)
    for ax, (g, gr) in zip(axes.flat, groups.items()):
        h = gr["hist"].copy()
        h["block"] = ((h["episode"] - 1) // 100) * 100 + 1
        for e in EXP:
            vals = []
            xs = []
            for b, sub in h.groupby("block"):
                tot = sub["expert_selection"].apply(lambda x: sum(x.values())).sum()
                vals.append(sub["expert_selection"].apply(lambda x: x.get(e, 0)).sum() /
                            max(tot, 1))
                xs.append(b)
            ax.plot(xs, vals, color=EXP_COLORS[e], lw=1.5, marker="o", ms=2.5,
                    label=e)
        ax.set_title(f"{g} (lambda_D={gr['lam']:g})", loc="left", fontsize=10)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[0, 0].legend(frameon=False, ncol=5, fontsize=7.5)
    fig.suptitle("P5-A expert-selection share by 100-episode block",
                 x=0.06, y=0.98, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "p5a_expert_shares.png", dpi=200)
    plt.close(fig)

    # reward terms and success/failure stats
    terms = {}
    for g, gr in groups.items():
        h = gr["hist"]
        terms[g] = {
            "lambda_D": gr["lam"],
            "mean_success_bonus": float(h["bonus"].mean()),
            "mean_latency_penalty": float(h["penalty"].mean()),
            "mean_reward": float(h["reward"].mean()),
            "mean_reward_ref": float(h["reward_ref"].mean()),
            "max_reward_decomposition_error": float(h["reward_err"].max()),
            "success_rate": float(h["success"].mean()),
            "failure_rate": float(h["fail"].mean()),
            "mean_d_sum_success": float(h.loc[h.success == 1, "d_sum_ms"].mean()),
            "mean_d_sum_failure": float(h.loc[h.success == 0, "d_sum_ms"].mean()),
            "mean_steps_success": float(h.loc[h.success == 1, "steps"].mean()),
            "mean_steps_failure": float(h.loc[h.success == 0, "steps"].mean()),
            "premature_stop_rate": float((h["failure"] == "premature_stop").mean()),
            "failure_counts": h["failure"].value_counts().to_dict(),
            "expert_share": {
                e: float(h["expert_selection"].apply(lambda x: x.get(e, 0)).sum() /
                         max(h["expert_selection"].apply(lambda x: sum(x.values())).sum(), 1))
                for e in EXP},
            "expert_share_success": {
                e: float(h.loc[h.success == 1, "expert_selection"].apply(lambda x: x.get(e, 0)).sum() /
                         max(h.loc[h.success == 1, "expert_selection"].apply(lambda x: sum(x.values())).sum(), 1))
                for e in EXP},
            "expert_share_failure": {
                e: float(h.loc[h.success == 0, "expert_selection"].apply(lambda x: x.get(e, 0)).sum() /
                         max(h.loc[h.success == 0, "expert_selection"].apply(lambda x: sum(x.values())).sum(), 1))
                for e in EXP},
        }
    with (OUT / "p5a_weight_summary.json").open("w") as fh:
        json.dump(terms, fh, indent=2)

    # reward-term scale
    gs = list(terms)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(gs)); w = 0.36
    b1 = ax.bar(x - w / 2, [terms[g]["mean_success_bonus"] for g in gs], w,
                color="#257de0", label="success bonus")
    b2 = ax.bar(x + w / 2, [-terms[g]["mean_latency_penalty"] for g in gs], w,
                color="#f47230", label="|latency penalty|")
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f"{r.get_height():.3f}",
                        (r.get_x() + r.get_width() / 2, r.get_height()),
                        ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{g}\nlambda={terms[g]['lambda_D']:g}" for g in gs])
    ax.set_ylabel("mean per-episode value")
    ax.set_title("P5-A reward term scale", loc="left", fontsize=11,
                 fontweight="semibold")
    ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "p5a_reward_terms.png", dpi=200)
    plt.close(fig)

    # gaming checks
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    lams = [terms[g]["lambda_D"] for g in gs]
    axes[0].plot(lams, [terms[g]["failure_rate"] for g in gs], marker="o", color="#ec4647")
    axes[0].set_title("Failure rate", loc="left")
    axes[1].plot(lams, [terms[g]["premature_stop_rate"] for g in gs], marker="o", color="#f2a600")
    axes[1].set_title("Premature-stop rate", loc="left")
    axes[2].plot(lams, [terms[g]["mean_d_sum_failure"] for g in gs], marker="o", color="#6a4ce2", label="failure")
    axes[2].plot(lams, [terms[g]["mean_d_sum_success"] for g in gs], marker="s", color="#257de0", label="success")
    axes[2].set_title("Mean cumulative delay (ms)", loc="left")
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xlabel("lambda_D"); ax.grid(axis="y", color="#e6e6e6")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.suptitle("P5-A check: does a larger latency weight reduce delay via failure?",
                 x=0.06, y=1.02, ha="left", fontsize=11.5, fontweight="semibold")
    fig.tight_layout(); fig.savefig(OUT / "p5a_gaming_check.png", dpi=200)
    plt.close(fig)

    # failure taxonomy
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    cats = ["out_of_bounds", "premature_stop", "step_cap", "collision"]
    x = np.arange(len(gs)); w = 0.2
    for i, c in enumerate(cats):
        vals = [terms[g]["failure_counts"].get(c, 0) / 1000 for g in gs]
        ax.bar(x + (i - 1.5) * w, vals, w, label=c)
    ax.set_xticks(x); ax.set_xticklabels([f"{g}\nlambda={terms[g]['lambda_D']:g}" for g in gs])
    ax.set_ylabel("rate per episode")
    ax.set_title("P5-A failure taxonomy", loc="left", fontsize=11,
                 fontweight="semibold")
    ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=4, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "p5a_failure_taxonomy.png", dpi=200)
    plt.close(fig)

    # success vs failure bars (reference reward)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for ax, (key, title) in zip(axes, [
            ("mean_d_sum_success", "Cumulative delay (s)"),
            ("mean_steps_success", "Navigation steps"),
            ("mean_reward_ref", "Reward (reference lambda_D=0.5)")]):
        if key == "mean_reward_ref":
            sv = [float(gr["hist"].loc[gr["hist"].success == 1, "reward_ref"].mean()) for gr in groups.values()]
            fv = [float(gr["hist"].loc[gr["hist"].success == 0, "reward_ref"].mean()) for gr in groups.values()]
        elif key == "mean_d_sum_success":
            sv = [terms[g]["mean_d_sum_success"] / 1000 for g in gs]
            fv = [terms[g]["mean_d_sum_failure"] / 1000 for g in gs]
        else:
            sv = [terms[g]["mean_steps_success"] for g in gs]
            fv = [terms[g]["mean_steps_failure"] for g in gs]
        x = np.arange(len(gs)); w = 0.36
        ax.bar(x - w / 2, sv, w, color="#257de0", label="success")
        ax.bar(x + w / 2, fv, w, color="#ec4647", label="failure")
        ax.set_xticks(x); ax.set_xticklabels(gs)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("P5-A success vs failure (aggregate over 1000 episodes)",
                 x=0.06, y=1.02, ha="left", fontsize=11.5, fontweight="semibold")
    fig.tight_layout(); fig.savefig(OUT / "p5a_success_failure.png", dpi=200)
    plt.close(fig)

    return {"groups": terms,
            "sources": {g: groups[g]["source"] for g in groups},
            "window": 100,
            "normaliser_ms": SCALE}


def main():
    report = {"reward_audit": {
        "normaliser": "T_max * D_max = 200 * 400 = 80,000 ms",
        "code": "stage17c/reward17c.py: scale_ms = d_max_ms * t_max",
        "per_step": "r_t = lambda_Q*1[success] - lambda_D*D_coll_t/(T_max*D_max)",
        "episode": "G = lambda_Q*S - lambda_D*D_sum/(T_max*D_max)",
    }}
    print("== P4 existing-record diagnostics ==")
    report["p4"] = p4_diagnostics()
    print("== P5-A weight sensitivity ==")
    report["p5a"] = p5a_weights()
    (OUT / "analysis_summary.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
