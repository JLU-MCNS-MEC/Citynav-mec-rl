#!/usr/bin/env python3
"""P9-H0 offline diagnosis from the saved 2498-task eval journals and G1-E histories."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EVAL = Path("/data/citynav_mec/runs/p9g_eval_2498")
P9G = Path(__file__).resolve().parents[2] / "p9_g_revised"
OUT = Path(__file__).resolve().parents[1] / "h0_diagnosis"
PLOTS = Path(__file__).resolve().parents[1] / "plots"
METHODS = ["dqn", "sac", "ppo", "td3", "ddpg",
           "max_quality", "min_latency", "weighted05"]
EXPERTS = ["small", "medium", "ts", "tm", "large"]
ALGOS = ["dqn", "sac", "ppo", "td3", "ddpg"]
COLORS = {"dqn": "#1f77b4", "sac": "#ff7f0e", "ppo": "#2ca02c",
          "td3": "#9467bd", "ddpg": "#8c564b"}


def load_journal(m):
    rows = []
    for s in (0, 1):
        p = EVAL / m / f"shard{s}" / "journal.jsonl"
        if p.exists():
            rows.extend(json.loads(l) for l in p.read_text().splitlines())
    return rows


def load_hist(a):
    p = P9G / "runs/G1-E" / a / "history.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()]


def ma100(vals):
    v = np.asarray(vals, float)
    out = np.full_like(v, np.nan)
    for i in range(len(v)):
        seg = v[max(0, i - 99):i + 1]
        seg = seg[~np.isnan(seg)]
        if len(seg) >= 20:
            out[i] = seg.mean()
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    stats = {}
    expert_frac = []
    mec_frac = []
    regret_rows = []
    pareto = []
    for m in METHODS:
        rows = load_journal(m)
        if not rows:
            print("missing", m); continue
        n = len(rows)
        steps = sum(r["steps"] for r in rows)
        node = np.zeros(10)
        exp = np.zeros(5)
        for r in rows:
            node += np.asarray(r["model_selection"], float)
            for i, e in enumerate(EXPERTS):
                exp[i] += r["expert_selection"].get(e, 0)
        node_n = node / max(node.sum(), 1)
        exp_n = exp / max(exp.sum(), 1)
        mec_frac.append(node_n)
        expert_frac.append(exp_n)
        reg = np.asarray([r["latency_regret_mean"] for r in rows
                          if r["latency_regret_mean"] is not None], float)
        reg_s = np.asarray([r["latency_regret_mean"] for r in rows
                            if r["success"] and r["latency_regret_mean"] is not None], float)
        reg_f = np.asarray([r["latency_regret_mean"] for r in rows
                            if not r["success"] and r["latency_regret_mean"] is not None], float)
        ent = float(-(node_n[node_n > 0] * np.log(node_n[node_n > 0])).sum())
        d = np.asarray([r["d_sum_ms"] for r in rows], float)
        sr = float(np.mean([r["success"] for r in rows]))
        stats[m] = {
            "n": n, "sr": sr, "mean_steps": float(np.mean([r["steps"] for r in rows])),
            "d_sum_ms": float(d.mean()), "d_sum_success_ms": float(np.mean([
                r["d_sum_ms"] for r in rows if r["success"]])),
            "node_entropy": ent, "node_frac": node_n.tolist(),
            "expert_frac": exp_n.tolist(),
            "regret_mean": float(reg.mean()), "regret_p50": float(np.percentile(reg, 50)),
            "regret_p95": float(np.percentile(reg, 95)),
            "regret_success_mean": float(reg_s.mean()) if len(reg_s) else None,
            "regret_failure_mean": float(reg_f.mean()) if len(reg_f) else None,
            "experts": dict(zip(EXPERTS, exp_n.tolist())),
        }
        pareto.append((m, sr, float(d.mean())))
        for r in rows:
            if r["latency_regret_mean"] is not None:
                regret_rows.append((m, r["latency_regret_mean"],
                                    1 if r["success"] else 0))

    expert_frac = np.asarray(expert_frac)
    mec_frac = np.asarray(mec_frac)
    np.save(OUT / "expert_frac.npy", expert_frac)
    np.save(OUT / "mec_frac.npy", mec_frac)
    (OUT / "selection_stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    # expert selection bars
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=160)
    x = np.arange(len(METHODS))
    w = 0.15
    for i, e in enumerate(EXPERTS):
        ax.bar(x + (i - 2) * w, expert_frac[:, i], width=w, label=e)
    ax.set_xticks(x); ax.set_xticklabels(METHODS, rotation=20)
    ax.set_ylabel("Selection fraction"); ax.legend(ncol=5, frameon=False)
    ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    fig.savefig(PLOTS / "h0_expert_selection.png"); plt.close(fig)

    # MEC node heatmap
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=160)
    im = ax.imshow(mec_frac, aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(METHODS))); ax.set_yticklabels(METHODS)
    ax.set_xticks(range(10)); ax.set_xlabel("MEC node")
    fig.colorbar(im, ax=ax, label="Selection fraction")
    fig.tight_layout(); fig.savefig(PLOTS / "h0_mec_node_heatmap.png"); plt.close(fig)

    # regret boxplot
    groups = [np.asarray([r[1] for r in regret_rows if r[0] == m]) for m in METHODS]
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=160)
    ax.boxplot(groups, tick_labels=METHODS, showfliers=False)
    ax.set_ylabel("Latency regret (ms, per service step)")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    fig.savefig(PLOTS / "h0_regret_box.png"); plt.close(fig)

    # Pareto scatter
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=160)
    for m, sr, d in pareto:
        ax.scatter(d, sr * 100, s=60)
        ax.annotate(m, (d, sr * 100), textcoords="offset points", xytext=(5, 4),
                    fontsize=8)
    ax.set_xlabel("Mean cumulative E2E (ms)"); ax.set_ylabel("SR (%)")
    ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(PLOTS / "h0_pareto_sr_e2e.png"); plt.close(fig)

    # G1-E curve correlations and task/round decomposition
    hist = {a: load_hist(a) for a in ALGOS}
    series = {}
    for a, rows in hist.items():
        series[a] = {
            "reward": ma100([r["reward"] for r in rows]),
            "sr": ma100([1.0 if r["success"] else 0.0 for r in rows]),
            "e2e": ma100([r["d_sum_ms"] for r in rows]),
        }
    n = min(len(v["sr"]) for v in series.values())
    corr = {}
    for k in ("reward", "sr", "e2e"):
        mat = np.zeros((len(ALGOS), len(ALGOS)))
        for i, a in enumerate(ALGOS):
            for j, b in enumerate(ALGOS):
                x, y = series[a][k][:n], series[b][k][:n]
                ok = np.isfinite(x) & np.isfinite(y)
                mat[i, j] = np.corrcoef(x[ok], y[ok])[0, 1]
        corr[k] = mat.tolist()
    (OUT / "curve_correlations.json").write_text(json.dumps(
        {"algorithms": ALGOS, "corr": corr}, indent=2) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=150)
    for ax, k in zip(axes, ("reward", "sr", "e2e")):
        im = ax.imshow(np.asarray(corr[k]), vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(5)); ax.set_xticklabels(ALGOS, rotation=20)
        ax.set_yticks(range(5)); ax.set_yticklabels(ALGOS)
        ax.set_title(f"MA100 {k} correlation")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(PLOTS / "h0_curve_correlations.png"); plt.close(fig)

    # task vs round variance decomposition (G1-E)
    task_stats = {}
    for a, rows in hist.items():
        # per (task_index) success across rounds
        by_task = {}
        for r in rows:
            by_task.setdefault(r["task_index"], []).append(
                (r["round"], 1.0 if r["success"] else 0.0,
                 r["d_sum_ms"]))
        succ = np.array([[x[1] for x in v] for v in by_task.values()])
        task_mean = succ.mean(1)
        grand = succ.mean()
        eta = float(np.var(task_mean) / max(np.var(succ) + 1e-12, 1e-12))
        # same order repeated: rounds 5,6 reuse orders 0,1; compare with 1,2
        pairs = []
        for r in rows:
            if r["round"] in (5, 6):
                pairs.append((r["task_index"], r["round"] - 4,
                              1.0 if r["success"] else 0.0, r["d_sum_ms"]))
        pm = {}
        for t, o, s, d in pairs:
            pm.setdefault((t, o), []).append(s)
        corr_rep = []
        for (t, o), v in pm.items():
            base = [x[1] for x in by_task[t] if x[0] == o]
            if base:
                corr_rep.append((np.mean(base), np.mean(v)))
        rep = np.asarray(corr_rep) if corr_rep else np.zeros((0, 2))
        task_stats[a] = {"eta2_task": eta,
                         "repeat_corr": float(np.corrcoef(rep[:, 0], rep[:, 1])[0, 1])
                         if len(rep) > 5 else None,
                         "n_tasks": len(by_task)}
    (OUT / "task_round_stats.json").write_text(json.dumps(task_stats, indent=2) + "\n")

    print(json.dumps({"methods": list(stats), "eta2": {a: task_stats[a]["eta2_task"]
                                                     for a in ALGOS}}, indent=1))


if __name__ == "__main__":
    main()
