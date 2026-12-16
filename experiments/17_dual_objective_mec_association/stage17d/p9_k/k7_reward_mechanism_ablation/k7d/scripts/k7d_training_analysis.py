#!/usr/bin/env python3
"""K7-D training curves, trend analysis, checkpoint/ablation training comparisons."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
K7D = HERE.parent
K7ROOT = HERE.parents[1]
P9K = HERE.parents[2]
REP = K7D / "reports"; PLOT = K7D / "plots"
REP.mkdir(parents=True, exist_ok=True); PLOT.mkdir(parents=True, exist_ok=True)
R = Path("/data/citynav_mec/runs/p9_k")
ALGOS = ["DQN", "SAC", "TD3", "DDPG", "PPO"]
ALGO_COL = {"DQN": "#2a78d6", "SAC": "#eb6834", "PPO": "#1b9e77",
            "TD3": "#8e44ad", "DDPG": "#9c6644"}
CFG_COL = {"K6-B": "#2a78d6", "K6-D": "#eb6834", "K7-A": "#1b9e77", "K7-D": "#8e44ad"}
PATHS_K7D = {a: R / f"k7d/D_{a.lower()}/history.jsonl" for a in ALGOS}
PATHS_ABL = {
    "K6-B": {"DQN": R / "k6/B_dqn/history.jsonl", "SAC": R / "k6/B_sac/history.jsonl",
             "TD3": R / "k6_ext/B_td3/history.jsonl", "DDPG": R / "k6_ext/B_ddpg/history.jsonl",
             "PPO": R / "k6_ext/B_ppo/history.jsonl"},
    "K6-D": {"DQN": R / "k6_ext/D_dqn/history.jsonl", "SAC": R / "k6d_ext/D_sac/history.jsonl",
             "TD3": R / "k6d_ext/D_td3/history.jsonl", "DDPG": R / "k6d_ext/D_ddpg/history.jsonl",
             "PPO": R / "k6d_ext/D_ppo/history.jsonl"},
    "K7-A": {"DQN": R / "k7/A_dqn/history.jsonl", "SAC": R / "k7/A_sac/history.jsonl"},
}
plt.rcParams.update({"axes.facecolor": "#fcfcfb", "figure.facecolor": "#fcfcfb"})


def load(p):
    p = Path(p)
    if not p.exists(): return None
    rows = []
    for ln in p.read_text().splitlines():
        if ln.strip():
            try: rows.append(json.loads(ln))
            except Exception: pass
    if not rows: return None
    by = {}
    for r in rows: by[int(r["episode"])] = r
    rows = [by[k] for k in sorted(by)]
    s = np.array([1.0 if r["success"] else 0.0 for r in rows])
    d = np.array([float(r["d_sum_ms"]) for r in rows])
    return {
        "ep": np.array([int(r["episode"]) for r in rows], float),
        "rew": np.array([float(r["reward"]) for r in rows]),
        "sr": s, "e2e": d,
        "reg": np.array([float(r.get("latency_regret_mean") or 0.0) for r in rows]),
        # K7-D unified reference reward (offline from S,D; comparable across configs)
        "ref_k7d": 0.3 * s + 0.7 * (1.0 - d / 80000.0),
        "ref_k6b": 0.1 * s + 0.9 * (1.0 - d / 80000.0),
        "steps": np.array([float(r.get("steps", 0)) for r in rows]),
        "rows": rows,
    }


def m100(y, w=100):
    y = np.asarray(y, float)
    if len(y) == 0: return y
    c = np.cumsum(np.r_[0.0, y]); i = np.arange(1, len(y) + 1)
    lo = np.maximum(1, i - w + 1)
    return (c[i] - c[lo - 1]) / (i - lo + 1)


def win(rows, lo, hi):
    r = rows[lo:hi]
    if not r: return None
    s = np.array([1.0 if x["success"] else 0.0 for x in r])
    d = np.array([float(x["d_sum_ms"]) for x in r])
    rew = np.array([float(x["reward"]) for x in r])
    reg = [x.get("latency_regret_mean") for x in r if x.get("latency_regret_mean") is not None]
    sr = float(s.mean()); e2e = float(d.mean())
    return {
        "n": len(r), "actual": float(rew.mean()),
        "reference_k7d": float(np.mean(0.3 * s + 0.7 * (1 - d / 80000.0))),
        "reference_k6b": float(np.mean(0.1 * s + 0.9 * (1 - d / 80000.0))),
        "sr": sr, "e2e": e2e,
        "sr_weighted_e2e": e2e / sr if sr > 0 else float("nan"),
        "regret": float(np.mean(reg)) if reg else float("nan"),
        "steps": float(np.mean([x.get("steps", 0) for x in r])),
        "reward_std": float(rew.std()), "sr_std": float(s.std()),
        "e2e_std": float(d.std()),
    }


def plot_k7d(d):
    avail = {a: v for a, v in d.items() if v is not None}
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.0))
    for ax, key, title, scale in zip(axes, ("rew", "sr", "e2e"),
        ("(a) K7-D Episode Reward M100", "(b) K7-D Success Rate M100 (%)",
         "(c) K7-D Cumulative E2E M100 (ms)"), (1.0, 100.0, 1.0)):
        for a, v in avail.items():
            ax.plot(v["ep"], m100(v[key]) * scale, color=ALGO_COL[a], lw=1.3, label=a)
        if key == "sr":
            ax.axhline(50.0, color="#555555", ls="--", lw=1.0,
                       label="50% reference (analysis only; no SR constraint in training)")
            ax.set_ylim(0, 100)
        ax.set_xlim(0, 5000)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Episode")
        ax.grid(axis="y", color="#e1e0d9", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle("K7-D (fixed denominator 0.3/0.7, no SR denominator) five DRL algorithms: MA100 training curves",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PLOT / "k7d_five_algorithms_ma100_3panel.png", dpi=300)
    fig.savefig(PLOT / "k7d_five_algorithms_ma100_3panel.pdf"); plt.close(fig)
    # individual auxiliary curves
    for fname, key, title, scale in (
            ("k7d_five_algorithms_reward_ma100", "rew", "K7-D Episode Reward M100", 1.0),
            ("k7d_five_algorithms_sr_ma100", "sr", "K7-D Success Rate M100 (%)", 100.0),
            ("k7d_five_algorithms_e2e_ma100", "e2e", "K7-D Cumulative E2E M100 (ms)", 1.0),
            ("k7d_five_algorithms_regret_ma100", "reg", "K7-D Latency Regret M100 (ms)", 1.0),
            ("k7d_five_algorithms_reference_reward_ma100", "ref_k7d",
             "K7-D Reference Reward M100 (0.3S+0.7(1-D/80000))", 1.0)):
        fig, ax = plt.subplots(figsize=(7.4, 4.6))
        for a, v in avail.items():
            ax.plot(v["ep"], m100(v[key]) * scale, color=ALGO_COL[a], lw=1.2, label=a)
        if key == "sr": ax.axhline(50.0, color="#555555", ls="--", lw=0.9); ax.set_ylim(0, 100)
        ax.set_xlim(0, 5000); ax.set_title(title, fontsize=10); ax.set_xlabel("Episode")
        ax.grid(axis="y", color="#e1e0d9", lw=0.7); ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(PLOT / f"{fname}.png", dpi=300); fig.savefig(PLOT / f"{fname}.pdf"); plt.close(fig)
    # plot data CSV
    with (REP / "k7d_plot_data.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algorithm", "episode", "reward_m100", "sr_m100", "e2e_m100",
                    "regret_m100", "reference_k7d_m100"])
        for a, v in avail.items():
            rw, sr, e2e, reg, ref = (m100(v["rew"]), m100(v["sr"])*100,
                                      m100(v["e2e"]), m100(v["reg"]), m100(v["ref_k7d"]))
            for i in range(len(v["ep"])):
                w.writerow([a, int(v["ep"][i]), f"{rw[i]:.6f}", f"{sr[i]:.4f}",
                            f"{e2e[i]:.4f}", f"{reg[i]:.4f}", f"{ref[i]:.6f}"])


def metrics_and_reports(d):
    out = []
    for a in ALGOS:
        v = d.get(a)
        if v is None: continue
        n = len(v["rows"])
        for label, lo, hi in (("first500", 0, min(500, n)),
                              ("last100", max(0, n - 100), n),
                              ("last500", max(0, n - 500), n),
                              ("last1000", max(0, n - 1000), n)):
            if hi <= lo: continue
            m = win(v["rows"], lo, hi)
            if m:
                out.append({"run": f"K7-D-{a}", "config": "K7-D", "algorithm": a,
                            "reward_a": 0.3, "reward_b": 0.7, "window": label,
                            "episode_from": lo + 1, "episode_to": hi,
                            "available_episodes": n, **m})
    if out:
        with (REP / "k7d_five_algorithms_metrics.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    # trend analysis per 500
    lines = ["# K7-D 五算法训练趋势分析（每500 Episode）", "",
             "配置：159维状态，K7-D固定分母奖励 G=0.3S+0.7(1-D/80000)（无历史SR分母），Seed=42，5000 Episodes。",
             "Actual Reward为各自训练实际奖励；Reference Reward为统一K7-D公式从成功/累积时延离线重算，可跨配置比较。", ""]
    for a in ALGOS:
        v = d.get(a)
        lines.append(f"## K7-D-{a}")
        if v is None:
            lines.append("尚无训练数据。\n"); continue
        n = len(v["rows"]); lines.append(f"当前已记录 {n}/5000 Episodes。")
        lines += ["", "| 区间 | 平均Actual Reward | 统一Reference Reward | SR | 平均累积E2E ms | Regret ms |",
                  "|---|---:|---:|---:|---:|---:|"]
        segs = []
        for lo in range(0, n, 500):
            hi = min(lo + 500, n)
            m = win(v["rows"], lo, hi)
            if m:
                segs.append((lo + 1, hi, m))
                lines.append(f"| {lo+1}–{hi} | {m['actual']:.4f} | {m['reference_k7d']:.4f} | "
                             f"{m['sr']*100:.1f}% | {m['e2e']:.0f} | {m['regret']:.1f} |")
        if segs:
            f500 = segs[0][2]; l500 = segs[-1][2]
            prev = segs[-2][2] if len(segs) >= 2 else None
            lines += ["", f"- 末500相对首500：Actual {l500['actual']-f500['actual']:+.4f}，"
                      f"Reference {l500['reference_k7d']-f500['reference_k7d']:+.4f}，"
                      f"SR {(l500['sr']-f500['sr'])*100:+.1f} pp，"
                      f"E2E {l500['e2e']-f500['e2e']:+.0f} ms，Regret {l500['regret']-f500['regret']:+.1f} ms。"]
            if prev:
                lines.append(f"- 末500相对前500：Actual {l500['actual']-prev['actual']:+.4f}，"
                             f"SR {(l500['sr']-prev['sr'])*100:+.1f} pp，E2E {l500['e2e']-prev['e2e']:+.0f} ms。")
            lines.append(f"- 后期波动：末500 Reward std {l500['reward_std']:.4f}，SR std {l500['sr_std']:.4f}，"
                         f"E2E std {l500['e2e_std']:.0f} ms。")
        lines.append("")
    # K7-D training/summary report
    fl = ["# K7-D 五算法训练报告", "",
          "日期：2026-12-16。配置：159维，K7-D固定分母奖励 G=0.3S+0.7(1-D/80000)，无历史SR分母；"
          "历史SR动态窗口仅保留在159维状态通道（索引128）；Seed=42，5000 Episodes，mu_eta=0。", "",
          "| 算法 | Episode数 | 首500 Actual | 末500 Actual | 末500 Reference(K7-D) | 末500 SR | 末500 E2E ms | 末500 Regret ms | 末500 Reward std |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    all_full = True
    for a in ALGOS:
        v = d.get(a)
        if v is None:
            fl.append(f"| {a} | 0 | – | – | – | – | – | – | – |"); all_full = False; continue
        n = len(v["rows"])
        if n < 5000: all_full = False
        i5 = win(v["rows"], max(0, n - 500), n); f5 = win(v["rows"], 0, min(500, n))
        fl.append(f"| {a} | {n} | {f5['actual']:.4f} | {i5['actual']:.4f} | {i5['reference_k7d']:.4f} | "
                  f"{i5['sr']*100:.1f}% | {i5['e2e']:.0f} | {i5['regret']:.1f} | {i5['reward_std']:.4f} |")
    fl += ["", f"状态：{'五算法均已完成5000 Episodes。' if all_full else '训练进行中（阶段性报告，随500 Episode里程碑自动更新）。'}",
           "", "图：`../plots/k7d_five_algorithms_ma100_3panel.png/.pdf`；数据：`k7d_five_algorithms_metrics.csv`、`k7d_plot_data.csv`。", ""]
    (REP / "K7D_FIVE_ALGORITHMS_TRAINING_REPORT.md").write_text("\n".join(fl) + "\n")
    (REP / "K7D_FIVE_ALGORITHMS_TREND_ANALYSIS.md").write_text("\n".join(lines) + "\n")


def ablation():
    k7d = {a: load(PATHS_K7D[a]) for a in ALGOS}
    abl = {cfg: {a: load(p) for a, p in mp.items()} for cfg, mp in PATHS_ABL.items()}
    abl["K7-D"] = k7d
    # 2x2 DQN/SAC: reward actual, SR, E2E, unified reference K7-D
    for algo in ("DQN", "SAC"):
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.4))
        for ax, key, title, scale in zip(axes.flat,
            ("rew", "ref_k7d", "sr", "e2e"),
            ("(a) Actual Training Reward M100", "(b) Unified Reference Reward K7-D M100\n0.3S+0.7(1-D/80000)",
             "(c) Success Rate M100 (%)", "(d) Cumulative E2E M100 (ms)"),
            (1.0, 1.0, 100.0, 1.0)):
            for cfg in ("K6-B", "K6-D", "K7-A", "K7-D"):
                v = abl.get(cfg, {}).get(algo)
                if v is None: continue
                ax.plot(v["ep"], m100(v[key]) * scale, color=CFG_COL[cfg], lw=1.2, label=cfg)
            if key == "sr": ax.set_ylim(0, 100)
            ax.set_xlim(0, 5000); ax.set_title(title, fontsize=10); ax.set_xlabel("Episode")
            ax.grid(axis="y", color="#e1e0d9", lw=0.7); ax.spines[["top", "right"]].set_visible(False)
        axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
        fig.suptitle(f"{algo}: K6-B (SR-denom 0.1/0.9) vs K6-D (SR-denom 0.3/0.7) vs "
                     f"K7-A (fixed 0.1/0.9) vs K7-D (fixed 0.3/0.7)", fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(PLOT / f"k7d_ablation_{algo.lower()}_2x2_reward_sr_e2e.png", dpi=300)
        fig.savefig(PLOT / f"k7d_ablation_{algo.lower()}_2x2_reward_sr_e2e.pdf"); plt.close(fig)
    # Other common algorithms K6-B/K6-D/K7-D (TD3/DDPG/PPO)
    for algo in ("TD3", "DDPG", "PPO"):
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
        for ax, key, title, scale in zip(axes, ("ref_k7d", "sr", "e2e"),
            ("Unified Reference Reward K7-D M100", "Success Rate M100 (%)", "Cumulative E2E M100 (ms)"),
            (1.0, 100.0, 1.0)):
            for cfg in ("K6-B", "K6-D", "K7-D"):
                v = abl[cfg].get(algo)
                if v is None: continue
                ax.plot(v["ep"], m100(v[key]) * scale, color=CFG_COL[cfg], lw=1.2, label=cfg)
            if key == "sr": ax.set_ylim(0, 100)
            ax.set_xlim(0, 5000); ax.set_title(title, fontsize=9); ax.set_xlabel("Episode")
            ax.grid(axis="y", color="#e1e0d9", lw=0.7); ax.spines[["top", "right"]].set_visible(False)
        axes[0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"{algo}: K6-B vs K6-D vs K7-D training comparison (same episode interval)", fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(PLOT / f"k7d_ablation_{algo.lower()}_k6b_k6d_k7d.png", dpi=300)
        fig.savefig(PLOT / f"k7d_ablation_{algo.lower()}_k6b_k6d_k7d.pdf"); plt.close(fig)
    # First/last 500 stats chart for DQN/SAC across 4 configs
    stats_rows = []
    for algo in ("DQN", "SAC"):
        for cfg in ("K6-B", "K6-D", "K7-A", "K7-D"):
            v = abl.get(cfg, {}).get(algo)
            if v is None: continue
            n = len(v["rows"])
            if n < 500: continue
            f = win(v["rows"], 0, 500); l = win(v["rows"], n - 500, n)
            stats_rows.append({"algorithm": algo, "config": cfg, "n": n,
                               "first500_actual": f["actual"], "first500_ref": f["reference_k7d"],
                               "first500_sr": f["sr"], "first500_e2e": f["e2e"],
                               "last500_actual": l["actual"], "last500_ref": l["reference_k7d"],
                               "last500_sr": l["sr"], "last500_e2e": l["e2e"],
                               "delta_actual": l["actual"] - f["actual"],
                               "delta_ref": l["reference_k7d"] - f["reference_k7d"],
                               "delta_sr_pp": (l["sr"] - f["sr"]) * 100,
                               "delta_e2e_ms": l["e2e"] - f["e2e"]})
    if stats_rows:
        with (REP / "k7d_ablation_first_last500_stats.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(stats_rows[0])); w.writeheader(); w.writerows(stats_rows)
    # ablation figure: delta metrics bars
    if stats_rows:
        fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
        metrics = [("delta_ref", "Δ Unified Reference Reward (last500 − first500)", 1.0),
                   ("delta_sr_pp", "Δ SR (pp)", 1.0),
                   ("delta_e2e_ms", "Δ Cumulative E2E (ms)", 1.0),
                   ("last500_ref", "Last500 Unified Reference Reward", 1.0)]
        labels = [f"{r['algorithm']}\n{r['config']}" for r in stats_rows]
        xs = np.arange(len(stats_rows))
        cols = [CFG_COL[r["config"]] for r in stats_rows]
        for ax, (key, title, scale) in zip(axes, metrics):
            vals = [r[key] * scale for r in stats_rows]
            ax.bar(xs, vals, color=cols, edgecolor="#333", linewidth=0.5)
            for i, val in enumerate(vals):
                ax.text(xs[i], val, f"{val:+.3f}" if key != "delta_e2e_ms" else f"{val:+.0f}",
                        ha="center", va="bottom", fontsize=6)
            ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=6, rotation=45, ha="right")
            ax.set_title(title, fontsize=9); ax.grid(axis="y", color="#e1e0d9", lw=0.7)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle("Reward-mechanism 2×2 ablation: first500 vs last500 training statistics", fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(PLOT / "k7d_ablation_first_last500_stats.png", dpi=300)
        fig.savefig(PLOT / "k7d_ablation_first_last500_stats.pdf"); plt.close(fig)
    # ablation report
    lines = ["# K6-B / K6-D / K7-A / K7-D 奖励机制2×2消融报告", "",
             "矩阵：历史SR分母(0.1/0.9)=K6-B，(0.3/0.7)=K6-D；固定时延分母(0.1/0.9)=K7-A，(0.3/0.7)=K7-D。",
             "Actual Reward是各配置真实训练奖励，公式不同不可直接用绝对值排序；统一Reference Reward使用K7-D公式 "
             "`0.3S+0.7(1-D/80000)`对已有训练逐任务记录离线重算，可与SR/E2E一起公平比较。", "",
             "## DQN / SAC：四配置首500与末500", "",
             "| 算法 | 配置 | N | 首500 Actual | 末500 Actual | 首500 Ref(K7-D) | 末500 Ref(K7-D) | ΔRef | 首500 SR | 末500 SR | ΔSR(pp) | 首500 E2E | 末500 E2E | ΔE2E(ms) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in stats_rows:
        lines.append(f"| {r['algorithm']} | {r['config']} | {r['n']} | {r['first500_actual']:.4f} | {r['last500_actual']:.4f} | "
                     f"{r['first500_ref']:.4f} | {r['last500_ref']:.4f} | {r['delta_ref']:+.4f} | "
                     f"{r['first500_sr']*100:.1f}% | {r['last500_sr']*100:.1f}% | {r['delta_sr_pp']:+.1f} | "
                     f"{r['first500_e2e']:.0f} | {r['last500_e2e']:.0f} | {r['delta_e2e_ms']:+.0f} |")
    lines += ["", "## 其余共同算法（K6-B / K6-D / K7-D：TD3、DDPG、PPO）", "",
              "| 算法 | 配置 | N | 末500 Ref(K7-D) | 末500 SR | 末500 E2E ms |", "|---|---|---:|---:|---:|---:|"]
    for algo in ("TD3", "DDPG", "PPO"):
        for cfg in ("K6-B", "K6-D", "K7-D"):
            v = abl[cfg].get(algo)
            if v is None: continue
            n = len(v["rows"]); l = win(v["rows"], max(0, n - 500), n)
            lines.append(f"| {algo} | {cfg} | {n} | {l['reference_k7d']:.4f} | {l['sr']*100:.1f}% | {l['e2e']:.0f} |")
    lines += ["", "图：`k7d_ablation_dqn_2x2_reward_sr_e2e.png`、`k7d_ablation_sac_2x2_reward_sr_e2e.png`、"
              "`k7d_ablation_{td3,ddpg,ppo}_k6b_k6d_k7d.png`、`k7d_ablation_first_last500_stats.png`；"
              "CSV：`k7d_ablation_first_last500_stats.csv`。", ""]
    comp = REP / "K6B_K6D_K7D_VAL_COMPARISON.md"
    if comp.exists():
        lines += ["", "## 正式闭环对照（K6-B / K6-D / K7-D）", "",
                  "以下内容引用正式Val-Seen/Val-Unseen闭环统一Reference对比（K7-A无正式Val结果，不填充）："
                  "`K6B_K6D_K7D_VAL_COMPARISON.md`；另见 `k6b_k6d_k7d_val_seen_comparison.png/pdf` 与 "
                  "`k6b_k6d_k7d_val_unseen_comparison.png/pdf`。", ""]
        lines += comp.read_text().splitlines()[4:]
    (REP / "K6B_K6D_K7A_K7D_ABLATION_REPORT.md").write_text("\n".join(lines) + "\n")
    return stats_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    d = {a: load(PATHS_K7D[a]) for a in ALGOS}
    plot_k7d(d)
    metrics_and_reports(d)
    ablation()
    if not args.quiet:
        print("K7D_TRAIN_ANALYSIS_UPDATED", {a: (len(v["rows"]) if v else 0) for a, v in d.items()})


if __name__ == "__main__":
    main()
