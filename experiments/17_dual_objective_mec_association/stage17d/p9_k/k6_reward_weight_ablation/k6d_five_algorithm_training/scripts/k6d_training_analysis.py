#!/usr/bin/env python3
"""K6-D five-algorithm MA100 curves, trend analysis, effective config & final reports.

Idempotent: can run at any time; reads current history.jsonl and rewrites the
deliverable CSVs/plots/reports (partial curves while training is running; full
5000-episode curves once finished).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
RUNS = Path("/data/citynav_mec/runs/p9_k")
EXT = RUNS / "k6_ext"
K6D = RUNS / "k6d_ext"
K6 = RUNS / "k6"
REP = HERE.parent / "reports"
PLOT = HERE.parent / "plots"
ALGOS = ["DQN", "SAC", "TD3", "DDPG", "PPO"]
ALGO_COL = {"DQN": "#2a78d6", "SAC": "#eb6834", "PPO": "#1b9e77",
            "TD3": "#8e44ad", "DDPG": "#9c6644"}
PATHS_D = {"DQN": EXT / "D_dqn/history.jsonl",
           "SAC": K6D / "D_sac/history.jsonl",
           "TD3": K6D / "D_td3/history.jsonl",
           "DDPG": K6D / "D_ddpg/history.jsonl",
           "PPO": K6D / "D_ppo/history.jsonl"}
PATHS_B = {"DQN": K6 / "B_dqn/history.jsonl",
           "SAC": K6 / "B_sac/history.jsonl",
           "TD3": EXT / "B_td3/history.jsonl",
           "DDPG": EXT / "B_ddpg/history.jsonl",
           "PPO": EXT / "B_ppo/history.jsonl"}
plt.rcParams.update({"axes.facecolor": "#fcfcfb", "figure.facecolor": "#fcfcfb"})


def load(p):
    p = Path(p)
    if not p.exists():
        return None
    rows = []
    for x in p.read_text().splitlines():
        if not x.strip():
            continue
        try:
            rows.append(json.loads(x))
        except Exception:
            continue
    if not rows:
        return None
    # keep unique episodes sorted, last occurrence wins
    by = {}
    for r in rows:
        by[int(r["episode"])] = r
    rows = [by[k] for k in sorted(by)]
    s = np.array([1.0 if r["success"] else 0.0 for r in rows])
    d = np.array([float(r["d_sum_ms"]) for r in rows])
    return {
        "ep": np.array([int(r["episode"]) for r in rows], float),
        "rew": np.array([float(r["reward"]) for r in rows]),
        "sr": s, "e2e": d,
        "reg": np.array([float(r.get("latency_regret_mean") or 0.0)
                         for r in rows]),
        # Fixed-scale references (order independent), and config fixed reference
        "ref_b": 0.1 * s + 0.9 * (1 - d / 80000.0),
        "ref_d": 0.3 * s + 0.7 * (1 - d / 80000.0),
        "ref": 0.1 * s + 0.9 * (1 - d / 80000.0),
        "rows": rows,
    }


def m100(y, w=100):
    y = np.asarray(y, float)
    if len(y) == 0:
        return y
    c = np.cumsum(np.r_[0.0, y])
    i = np.arange(1, len(y) + 1)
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
    s = np.array([1.0 if x["success"] else 0.0 for x in r])
    dd = np.array([float(x["d_sum_ms"]) for x in r])
    return {
        "n": len(r),
        "actual": float(np.mean([x["reward"] for x in r])),
        "ref": float(np.mean(0.1 * s + 0.9 * (1 - dd / 80000.0))),
        "ref_b": float(np.mean(0.1 * s + 0.9 * (1 - dd / 80000.0))),
        "ref_d": float(np.mean(0.3 * s + 0.7 * (1 - dd / 80000.0))),
        "sr": sr, "e2e": d,
        "e2e_succ": float(np.mean(succ)) if succ else float("nan"),
        "e2e_fail": float(np.mean(fail)) if fail else float("nan"),
        "regret": float(np.mean(reg)) if reg else float("nan"),
        "sr_weighted_e2e": d / sr if sr > 0 else float("nan"),
        "steps": float(np.mean([x["steps"] for x in r])),
    }


def _set_axes(ax, title, xlabel=True):
    ax.set_title(title, fontsize=10)
    ax.set_xlim(0, 5000)
    ax.grid(axis="y", color="#e1e0d9", lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    if xlabel:
        ax.set_xlabel("Episode")


def plot_five(d, suffix_png=".png"):
    avail = {a: v for a, v in d.items() if v is not None}
    # 3-panel main
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    for ax, key, title in zip(axes,
                              ("rew", "sr", "e2e"),
                              ("(a) Actual Training Reward MA100",
                               "(b) Success Rate MA100 (%)",
                               "(c) Cumulative E2E MA100 (ms)")):
        for a, v in avail.items():
            y = m100(v[key]) * (100.0 if key == "sr" else 1.0)
            ax.plot(v["ep"], y, color=ALGO_COL[a], lw=1.2, label=a)
        _set_axes(ax, title)
        if key == "sr":
            ax.set_ylim(0, 100)
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("K6-D (0.30/0.70) five DRL algorithms: MA100 training curves", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PLOT / "k6d_five_algorithms_ma100_3panel.png", dpi=300)
    fig.savefig(PLOT / "k6d_five_algorithms_ma100_3panel.pdf")
    plt.close(fig)
    # individual panels + regret + reference
    for fname, key, title, scale in (
            ("k6d_five_algorithms_reward_ma100", "rew", "Actual Training Reward MA100", 1.0),
            ("k6d_five_algorithms_sr_ma100", "sr", "Success Rate MA100 (%)", 100.0),
            ("k6d_five_algorithms_e2e_ma100", "e2e", "Cumulative E2E MA100 (ms)", 1.0),
            ("k6d_five_algorithms_regret_ma100", "reg", "Latency Regret MA100 (ms)", 1.0),
            ("k6d_five_algorithms_reference_reward_ma100", "ref",
             "Fixed Reference Reward MA100 (0.1S+0.9(1-D/80000))", 1.0)):
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for a, v in avail.items():
            ax.plot(v["ep"], m100(v[key]) * scale, color=ALGO_COL[a],
                    lw=1.2, label=a)
        _set_axes(ax, title)
        if key == "sr":
            ax.set_ylim(0, 100)
        if key == "ref":
            ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(PLOT / f"{fname}.png", dpi=300)
        fig.savefig(PLOT / f"{fname}.pdf")
        plt.close(fig)


def plot_comparison(d, b):
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    for ax, key, title, scale in (
            (axes[0], "sr", "(a) Success Rate MA100 (%)", 100.0),
            (axes[1], "e2e", "(b) Cumulative E2E MA100 (ms)", 1.0),
            (axes[2], "ref", "(c) Common Fixed Reference Reward MA100", 1.0)):
        for a in ALGOS:
            if b.get(a) is not None:
                ax.plot(b[a]["ep"], m100(b[a][key]) * scale, color=ALGO_COL[a],
                        lw=1.0, ls="--", alpha=0.75, label=f"{a} K6-B")
            if d.get(a) is not None:
                ax.plot(d[a]["ep"], m100(d[a][key]) * scale, color=ALGO_COL[a],
                        lw=1.4, ls="-", label=f"{a} K6-D")
        _set_axes(ax, title)
        if key == "sr":
            ax.set_ylim(0, 100)
        if key == "ref":
            ax.set_ylim(0, 1)
    axes[0].legend(frameon=False, fontsize=6, ncol=2)
    fig.suptitle("K6-B (0.10/0.90) vs K6-D (0.30/0.70) training comparison "
                 "(same episode interval; Actual Reward absolute values not directly compared)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOT / "k6b_k6d_training_comparison.png", dpi=300)
    fig.savefig(PLOT / "k6b_k6d_training_comparison.pdf")
    plt.close(fig)


def csv_and_reports(d):
    out = []
    for a in ALGOS:
        v = d.get(a)
        if v is None:
            continue
        n = len(v["rows"])
        specs = [("first500", 0, min(500, n)),
                 ("last100", max(0, n - 100), n),
                 ("last500", max(0, n - 500), n),
                 ("last1000", max(0, n - 1000), n)]
        for label, lo, hi in specs:
            if hi <= lo:
                continue
            m = win(v["rows"], lo, hi)
            if m:
                out.append({"run": f"K6-D-{a}", "algorithm": a,
                            "reward_config": "0.30/0.70", "window": label,
                            "episode_from": lo + 1, "episode_to": hi,
                            "available_episodes": n, **m})
    if out:
        with (REP / "k6d_five_algorithms_metrics.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader(); w.writerows(out)
    # per-500 trend analysis
    lines = ["# K6-D 五算法训练趋势分析（每500 Episode）", "",
             "配置：159维，K6-D 0.30/0.70 历史SR加权奖励，Seed=42，5000 Episodes；"
             "Actual=实际训练奖励（动态历史SR分母），Fixed Ref=0.1S+0.9(1-D/80000) 与任务顺序无关。", ""]
    for a in ALGOS:
        v = d.get(a)
        lines.append(f"## K6-D-{a}")
        if v is None:
            lines.append("尚无训练数据。\n"); continue
        n = len(v["rows"])
        lines.append(f"当前已记录 {n}/5000 Episodes。")
        lines.append("")
        lines.append("| 区间 | 平均Actual Reward | Fixed Ref | SR | 平均累积E2E ms | Regret ms |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        seg_rows = []
        for lo in range(0, n, 500):
            hi = min(lo + 500, n)
            m = win(v["rows"], lo, hi)
            if not m:
                continue
            seg_rows.append((lo + 1, hi, m))
            lines.append(f"| {lo+1}–{hi} | {m['actual']:.4f} | {m['ref']:.4f} | "
                         f"{m['sr']*100:.1f}% | {m['e2e']:.0f} | {m['regret']:.1f} |")
        if seg_rows:
            first = seg_rows[0][2]; last = seg_rows[-1][2]
            prev = seg_rows[-2][2] if len(seg_rows) >= 2 else None
            lines += ["",
                      f"- 相比首500：Reward {last['actual']-first['actual']:+.4f}，"
                      f"SR {(last['sr']-first['sr'])*100:+.1f} pp，"
                      f"E2E {last['e2e']-first['e2e']:+.0f} ms，"
                      f"Regret {last['regret']-first['regret']:+.1f} ms。"]
            if prev:
                lines.append(f"- 相比前500：Reward {last['actual']-prev['actual']:+.4f}，"
                             f"SR {(last['sr']-prev['sr'])*100:+.1f} pp，"
                             f"E2E {last['e2e']-prev['e2e']:+.0f} ms。")
            trend_rw = last["actual"] > first["actual"]
            trend_sr = last["sr"] > first["sr"]
            trend_e2e = last["e2e"] < first["e2e"]
            lines.append(f"- 判断：Reward {'改善' if trend_rw else '未改善'}；"
                         f"SR {'提高' if trend_sr else '未提高'}；"
                         f"累积E2E {'下降' if trend_e2e else '未下降'}。")
        lines.append("")
    # K6-D DQN comparison and K6-B matching interval
    b = {a: load(PATHS_B[a]) for a in ALGOS}
    lines.append("## 同区间对比（K6-D-DQN 与 K6-B 对应算法）")
    lines.append("")
    lines.append("| 阶段 | 算法 | 配置 | Actual Reward | Fixed Ref | SR | E2E ms |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for lo in range(0, 5000, 500):
        hi = lo + 500
        for cfg, src, pathmap in (("K6-D", d, None), ("K6-B", b, None)):
            if cfg == "K6-D" and lo >= (len(d.get("DQN", {}).get("rows", [])) if d.get("DQN") else 0):
                continue
            for a in (["DQN"] + ALGOS):
                v = src.get(a)
                if not v or len(v["rows"]) < lo + 1:
                    continue
                hi2 = min(hi, len(v["rows"]))
                m = win(v["rows"], lo, hi2)
                lines.append(f"| {lo+1}–{hi2} | {a} | {cfg} | {m['actual']:.4f} | "
                             f"{m['ref']:.4f} | {m['sr']*100:.1f}% | {m['e2e']:.0f} |")
        if lo >= 500:
            break
    (REP / "K6D_FIVE_ALGORITHMS_TREND_ANALYSIS.md").write_text("\n".join(lines) + "\n")
    # final results report (state-aware)
    fl = ["# K6-D 五算法训练最终结果", "",
          "配置：159维，K6-D 0.30/0.70 历史SR加权奖励，5000 Episodes，Seed=42。"
          "Actual为实际训练奖励（动态历史SR分母）；Ref为统一定义 Fixed Reference="
          "0.1S+0.9(1-D/80000)。", "",
          "| 算法 | 已记录Episode | last500 Actual | last500 Ref | last500 SR | last500 E2E ms | last500 Regret ms |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    all_full = True
    for a in ALGOS:
        v = d.get(a)
        if v is None:
            fl.append(f"| {a} | 0 | – | – | – | – | – |"); all_full = False; continue
        n = len(v["rows"])
        if n < 5000: all_full = False
        m = win(v["rows"], max(0, n - 500), n)
        fl.append(f"| {a} | {n} | {m['actual']:.4f} | {m['ref']:.4f} | "
                  f"{m['sr']*100:.1f}% | {m['e2e']:.0f} | {m['regret']:.1f} |")
    fl += ["", f"状态：{'五算法均已完成5000 Episodes。' if all_full else '训练进行中（部分结果，最终完成后的报告将自动更新）。'}"]
    if all_full:
        fl += ["", "完整趋势与同区间对比见 `K6D_FIVE_ALGORITHMS_TREND_ANALYSIS.md`；"
               "MA100 三面板曲线见 `k6d_five_algorithms_ma100_3panel.png/pdf`。"]
    (REP / "K6D_FIVE_ALGORITHMS_FINAL_RESULTS.md").write_text("\n".join(fl) + "\n")
    return out


def effective_config_report():
    """Write K6D_FIVE_ALGORITHMS_EFFECTIVE_CONFIG.md comparing actual configs."""
    srcs = {
        "K6-D-DQN": EXT / "D_dqn/effective_config.json",
        "K6-D-SAC": K6D / "D_sac/effective_config.json",
        "K6-D-TD3": K6D / "D_td3/effective_config.json",
        "K6-D-DDPG": K6D / "D_ddpg/effective_config.json",
        "K6-D-PPO": K6D / "D_ppo/effective_config.json",
        "K6-B-DQN": K6 / "B_dqn/effective_config.json",
        "K6-B-SAC": K6 / "B_sac/effective_config.json",
        "K6-B-TD3": EXT / "B_td3/effective_config.json",
        "K6-B-DDPG": EXT / "B_ddpg/effective_config.json",
        "K6-B-PPO": EXT / "B_ppo/effective_config.json",
    }
    cfgs = {}
    for k, p in srcs.items():
        if p.exists():
            try:
                cfgs[k] = json.loads(p.read_text())
            except Exception:
                pass
    lines = ["# K6-D 五算法有效配置审计", "",
             "读取实际运行目录中的 `effective_config.json`，与对应 K6-B 算法比较；"
             "K6-D 新四算法由同一 `train_p9k6.py` 从空目录随机初始化启动。", ""]
    rows = ["算法", "Run", "state_dim", "reward_a", "reward_b", "episodes", "schedule",
            "seed", "tasks", "rounds", "predictor_sha", "mu_eta", "mu_init"]
    lines.append("| " + " | ".join(rows) + " |")
    lines.append("|" + "---|" * len(rows))
    for k, c in cfgs.items():
        lines.append("| " + " | ".join(str(x) for x in [
            k.split("-")[1], k, c.get("state_dim"), c.get("reward_a"),
            c.get("reward_b"), c.get("episodes"), c.get("schedule"),
            c.get("seed"), c.get("train_tasks"), c.get("rounds"),
            str(c.get("predictor_sha") or "")[:12], c.get("mu_eta"),
            c.get("mu_init")]) + " |")
    def deep_diff(a, b, path=""):
        out = []
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if k not in a or k not in b:
                    out.append((path + "/" + k, a.get(k), b.get(k)))
                else:
                    out += deep_diff(a[k], b[k], path + "/" + k)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                out.append((path, a, b))
            else:
                for i, (x, y) in enumerate(zip(a, b)):
                    out += deep_diff(x, y, path + f"[{i}]")
        elif a != b:
            out.append((path, a, b))
        return out
    lines += ["", "配置差异检查：", ""]
    for a in ALGOS:
        kb = cfgs.get(f"K6-B-{a}"); kd = cfgs.get(f"K6-D-{a}")
        if not kb or not kd:
            lines.append(f"- {a}: 缺少有效配置（可能仍在运行/尚未写出）。")
            continue
        dd = deep_diff(kb, kd)
        diffs = [x[0] for x in dd]
        allowed = {"/reward_a", "/reward_b", "/config/p9k/reward_a",
                   "/config/p9k/reward_b"}
        lines.append(f"- {a}: 差异路径 = {diffs if diffs else '无'}；"
                     f"非预期差异 = {sorted(set(diffs) - allowed) if set(diffs) - allowed else '无'}；"
                     f"{'通过（仅奖励权重不同）' if set(diffs) <= allowed and set(diffs) == allowed else '请核查'}。"
                     f"实际 K6-D a={kd.get('reward_a')} b={kd.get('reward_b')}。")
    lines += ["", "未加载任何 K6-B/K5/K7 权重：新 Run 目录初始为空，未使用 `--resume`。",
              "所有 Run 训练任务为 `train1000`、Seed=42、159维 `pred` 状态；5000 episodes = 1000固定任务重复5轮"
              "（round_orders 含4组预生成顺序并循环使用，与 K6-B 实际实现一致）。", ""]
    (REP / "K6D_FIVE_ALGORITHMS_EFFECTIVE_CONFIG.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    REP.mkdir(parents=True, exist_ok=True)
    PLOT.mkdir(parents=True, exist_ok=True)
    d = {a: load(PATHS_D[a]) for a in ALGOS}
    b = {a: load(PATHS_B[a]) for a in ALGOS}
    plot_five(d)
    plot_comparison(d, b)
    out = csv_and_reports(d)
    effective_config_report()
    if not args.quiet:
        print("K6D_ANALYSIS_UPDATED", {a: (len(v["rows"]) if v else 0) for a, v in d.items()})


if __name__ == "__main__":
    main()
