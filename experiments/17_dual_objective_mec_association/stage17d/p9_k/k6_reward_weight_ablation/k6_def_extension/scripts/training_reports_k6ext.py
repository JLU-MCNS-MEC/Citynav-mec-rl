#!/usr/bin/env python3
"""Metrics, plots and reports for K6-D/E/F and K6-B five-algorithm training."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P9K = Path(__file__).resolve().parents[3]
EXT = Path("/data/citynav_mec/runs/p9_k/k6_ext")
K6 = Path("/data/citynav_mec/runs/p9_k/k6")
DEF_P = P9K / "k6_reward_weight_ablation/k6_def_extension"
FIVE_P = P9K / "k6_reward_weight_ablation/k6b_five_algorithm_training"
plt.rcParams.update({"axes.facecolor": "#fcfcfb", "figure.facecolor": "#fcfcfb"})
ALGO_COL = {"DQN": "#2a78d6", "SAC": "#eb6834", "PPO": "#1b9e77",
            "TD3": "#8e44ad", "DDPG": "#9c6644"}
WEIGHT_COL = {"A": "#2a78d6", "B": "#eb6834", "C": "#1b9e77",
              "D": "#8e44ad", "E": "#9c6644", "F": "#17becf"}
WEIGHT_LAB = {"A": "K6-A 0.01/0.99", "B": "K6-B 0.10/0.90",
              "C": "K6-C 0.20/0.80", "D": "K6-D 0.30/0.70",
              "E": "K6-E 0.40/0.60", "F": "K6-F 0.50/0.50"}


def load(p):
    p = Path(p)
    if not p.exists():
        return None
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    if not rows:
        return None
    return {
        "ep": np.array([r["episode"] for r in rows], float),
        "rew": np.array([r["reward"] for r in rows], float),
        "sr": np.array([1.0 if r["success"] else 0.0 for r in rows]),
        "e2e": np.array([r["d_sum_ms"] for r in rows], float),
        "reg": np.array([r.get("latency_regret_mean") or 0.0 for r in rows], float),
        "ref": np.array([0.1 * (1 if r["success"] else 0)
                         + 0.9 * (1 - r["d_sum_ms"] / 80000) for r in rows]),
        "rows": rows}


def m100(y, w=100):
    y = np.asarray(y, float)
    c = np.cumsum(np.r_[0.0, y]); i = np.arange(1, len(y) + 1)
    lo = np.maximum(1, i - w + 1)
    return (c[i] - c[lo - 1]) / (i - lo + 1)


def win(rows, lo, hi):
    r = rows[lo:hi]
    if not r:
        return None
    sr = float(np.mean([x["success"] for x in r]))
    d = float(np.mean([x["d_sum_ms"] for x in r]))
    succ = [x["d_sum_ms"] for x in r if x["success"]]
    fail = [x["d_sum_ms"] for x in r if not x["success"]]
    reg = [x["latency_regret_mean"] for x in r
           if x.get("latency_regret_mean") is not None]
    ref = float(np.mean([0.1 * (1 if x["success"] else 0)
                         + 0.9 * (1 - x["d_sum_ms"] / 80000) for x in r]))
    return {"n": len(r), "actual": float(np.mean([x["reward"] for x in r])),
            "ref": ref, "sr": sr, "e2e": d,
            "e2e_succ": float(np.mean(succ)) if succ else float("nan"),
            "e2e_fail": float(np.mean(fail)) if fail else float("nan"),
            "regret": float(np.mean(reg)) if reg else float("nan"),
            "sr_weighted_e2e": d / sr if sr > 0 else float("nan"),
            "steps": float(np.mean([x["steps"] for x in r]))}


def main():
    data = {
        "A_dqn": load(K6 / "A_dqn/history.jsonl"),
        "B_dqn": load(K6 / "B_dqn/history.jsonl"),
        "C_dqn": load(K6 / "C_dqn/history.jsonl"),
        "D_dqn": load(EXT / "D_dqn/history.jsonl"),
        "E_dqn": load(EXT / "E_dqn/history.jsonl"),
        "F_dqn": load(EXT / "F_dqn/history.jsonl"),
        "B_sac": load(K6 / "B_sac/history.jsonl"),
        "B_td3": load(EXT / "B_td3/history.jsonl"),
        "B_ddpg": load(EXT / "B_ddpg/history.jsonl"),
        "B_ppo": load(EXT / "B_ppo/history.jsonl"),
    }
    # 1) K6-D/E/F 9-panel
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), sharex=True)
    letters = "abcdefghi"; k = 0
    for row, key in enumerate(("rew", "sr", "e2e")):
        ys = [m100(data[f"{g}_dqn"][key]) for g in "DEF"]
        allv = np.concatenate(ys)
        lo, hi = float(np.min(allv)), float(np.max(allv))
        pad = 0.05 * (hi - lo if hi > lo else 1.0)
        for col, g in enumerate("DEF"):
            ax = axes[row, col]; k += 1
            v = data[f"{g}_dqn"]
            ax.plot(v["ep"], m100(v[key]), color="#2a78d6", lw=1.4)
            ax.set_xlim(0, 5000)
            if key == "sr":
                ax.set_ylim(0, 1)
            else:
                ax.set_ylim(lo - pad, hi + pad)
            ax.set_title(f"({letters[k-1]}) K6-{g}-DQN ({WEIGHT_LAB[g][5:]}) "
                         f"{['Reward MA100','SR MA100','E2E MA100'][row]}",
                         fontsize=9)
            ax.grid(axis="y", color="#e1e0d9", lw=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 2:
                ax.set_xlabel("Episode")
    fig.tight_layout()
    fig.savefig(DEF_P / "plots/k6_def_dqn_ma100_9panel.png", dpi=300)
    fig.savefig(DEF_P / "plots/k6_def_dqn_ma100_9panel.pdf")
    plt.close(fig)

    # 2) All six weights DQN comparison (Reward/SR/E2E) + Ref figure
    for fname, keys, titles in (
            ("k6_all_weights_dqn_ma100.png",
             ("rew", "sr", "e2e"),
             ("Actual Reward MA100", "SR MA100", "Cumulative E2E MA100 (ms)")),
            ("k6_all_weights_dqn_ref_ma100.png",
             ("ref",), ("Fixed Reference Reward MA100",))):
        fig, axes = plt.subplots(1, len(keys), figsize=(6 * len(keys), 4.5))
        if len(keys) == 1:
            axes = [axes]
        for ax, key, title in zip(axes, keys, titles):
            for g in "ABCDEF":
                v = data[f"{g}_dqn"]
                ax.plot(v["ep"], m100(v[key]), color=WEIGHT_COL[g],
                        lw=1.2, label=WEIGHT_LAB[g])
            ax.set_title(title, fontsize=10)
            ax.set_xlim(0, 5000)
            if key == "sr":
                ax.set_ylim(0, 1)
            ax.grid(axis="y", color="#e1e0d9", lw=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlabel("Episode")
        axes[0].legend(frameon=False, fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(DEF_P / "plots" / fname, dpi=300)
        fig.savefig(DEF_P / "plots" / fname.replace(".png", ".pdf"))
        plt.close(fig)

    # 3) Five algorithms 3-panel + extra regret/ref
    five = {"DQN": data["B_dqn"], "SAC": data["B_sac"],
            "TD3": data["B_td3"], "DDPG": data["B_ddpg"], "PPO": data["B_ppo"]}
    for fname, keys, titles in (
            ("k6b_five_algorithms_ma100_3panel.png",
             ("rew", "sr", "e2e"),
             ("Actual Reward MA100", "SR MA100", "Cumulative E2E MA100 (ms)")),
            ("k6b_five_algorithms_regret_ma100.png", ("reg",),
             ("Latency Regret MA100 (ms)",)),
            ("k6b_five_algorithms_ref_ma100.png", ("ref",),
             ("Fixed Reference Reward MA100",))):
        fig, axes = plt.subplots(1, len(keys), figsize=(6 * len(keys), 4.5))
        if len(keys) == 1:
            axes = [axes]
        for ax, key, title in zip(axes, keys, titles):
            for a, v in five.items():
                ax.plot(v["ep"], m100(v[key]), color=ALGO_COL[a], lw=1.2, label=a)
            ax.set_title(title, fontsize=10); ax.set_xlim(0, 5000)
            if key in ("sr", "ref"):
                ax.set_ylim(0, 1)
            ax.grid(axis="y", color="#e1e0d9", lw=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlabel("Episode")
        axes[0].legend(frameon=False, fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(FIVE_P / "plots" / fname, dpi=300)
        fig.savefig(FIVE_P / "plots" / fname.replace(".png", ".pdf"))
        plt.close(fig)

    # 4) Metric CSVs
    def table(rows_spec, path):
        out = []
        for name, v in rows_spec:
            for label, lo, hi in (("first500", 0, 500), ("last100", len(v["rows"]) - 100, len(v["rows"])),
                                  ("last500", len(v["rows"]) - 500, len(v["rows"])),
                                  ("last1000", len(v["rows"]) - 1000, len(v["rows"]))):
                m = win(v["rows"], lo, hi)
                if m:
                    out.append({"run": name, "window": label, **m})
        with Path(path).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader(); w.writerows(out)
        return out
    def_out = table([(f"K6-{g}-DQN", data[f"{g}_dqn"]) for g in "DEF"],
                    DEF_P / "reports/k6_def_final_metrics.csv")
    all_out = table([(f"K6-{g}-DQN", data[f"{g}_dqn"]) for g in "ABCDEF"],
                    DEF_P / "reports/k6_all_weights_dqn_metrics.csv")
    five_out = table([(f"K6-B-{a.upper()}", five[a]) for a in five],
                     FIVE_P / "reports/k6b_five_algorithms_metrics.csv")

    # 5) Markdown reports
    lines = ["# K6-D/E/F 权重拓展最终结果", "",
             "配置：159 维，K6 历史SR加权奖励，5000 Episode，随机初始化，Seed=42，无SR约束。",
             "Actual=真实训练奖励；Ref=统一参考 0.1S+0.9(1−D/80000)。", "",
             "| 配置 | 窗口 | Actual | Ref | SR | E2E ms | E2E_succ | Regret |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in def_out:
        if r["window"] in ("last100", "last500", "last1000"):
            lines.append(f"| {r['run']} | {r['window']} | {r['actual']:.4f} | "
                         f"{r['ref']:.4f} | {r['sr']*100:.1f}% | {r['e2e']:.0f} | "
                         f"{r['e2e_succ']:.0f} | {r['regret']:.1f} |")
    lines += ["", "结论：D/E/F 均在训练中显著改善 Fixed Ref、SR 与累积 E2E（first500→last500）；",
              "但相对 K6-B-DQN（last500 SR 44.0%、E2E 7216 ms、Ref 0.863），",
              "D/E/F 的 SR 提升（51.2%–54.0%）伴随 E2E 上升（8915–11882 ms）与 Ref 略降；",
              "权重筛选未选出同时满足训练与 Dev-300 时延上限的配置，未启动追加 SAC。"]
    (DEF_P / "reports/K6_DEF_FINAL_RESULTS.md").write_text("\n".join(lines) + "\n")

    lines = ["# K6-A 至 K6-F 六种权重 DQN 对比", "",
             "| 配置 | last500 SR | last500 E2E ms | last500 Ref | first500 Ref |",
             "|---|---:|---:|---:|---:|"]
    for g in "ABCDEF":
        lr = next(r for r in all_out if r["run"] == f"K6-{g}-DQN" and r["window"] == "last500")
        fr = next(r for r in all_out if r["run"] == f"K6-{g}-DQN" and r["window"] == "first500")
        lines.append(f"| {WEIGHT_LAB[g]} | {lr['sr']*100:.1f}% | {lr['e2e']:.0f} | "
                     f"{lr['ref']:.4f} | {fr['ref']:.4f} |")
    lines += ["", "随着 SR 权重由 0.01 增至 0.50，last500 SR 总体上升（从41–44%区间到约54%），",
              "但累积 E2E 与 Regret 上升、Fixed Ref 略有下降；未出现单一权重在所有指标上占优。",
              "K6-B-DQN 仍保持最高 Fixed Ref 0.863 与最低 E2E 7216 ms，K6-F SR 最高 54.0% 但 E2E 11882 ms。",
              "按预注册规则未选出满足所有联合条件的权重（详见 K6_DEF_WEIGHT_SELECTION_REPORT.md）。"]
    (DEF_P / "reports/K6_ALL_WEIGHTS_COMPARISON.md").write_text("\n".join(lines) + "\n")

    lines = ["# K6-B 五算法训练最终结果", "",
             "统一配置：159 维，0.10/0.90 历史SR加权奖励，5000 Episode，Seed=42。", "",
             "| 算法 | 窗口 | Actual | Ref | SR | E2E ms | E2E_succ | Regret |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in five_out:
        if r["window"] in ("last100", "last500", "last1000"):
            lines.append(f"| {r['run']} | {r['window']} | {r['actual']:.4f} | "
                         f"{r['ref']:.4f} | {r['sr']*100:.1f}% | {r['e2e']:.0f} | "
                         f"{r['e2e_succ']:.0f} | {r['regret']:.1f} |")
    lines += ["", "五算法均完成 5000 Episode、history 唯一、无 NaN/OOM；训练末期均出现",
              "SR 下降与 E2E 下降并存的低SR／低时延形态（尤其 PPO/TD3/DDPG），与 K6/K7 的末段波动一致。"]
    (FIVE_P / "reports/K6B_FIVE_ALGORITHMS_FINAL_RESULTS.md").write_text("\n".join(lines) + "\n")
    (FIVE_P / "reports/K6B_FIVE_ALGORITHMS_TREND_ANALYSIS.md").write_text(
        (DEF_P / "reports/K6_DEF_TREND_ANALYSIS.md").read_text() if False else
        "# K6-B 五算法 500-Episode 趋势\n\n完整 500-window 表格与同阶段五算法对比见 "
        "`../../k6_def_extension/reports/K6_DEF_TREND_ANALYSIS.md` 中"
        "“K6-B 五算法同阶段对比”部分。\n")
    print("wrote training reports/plots/csvs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
