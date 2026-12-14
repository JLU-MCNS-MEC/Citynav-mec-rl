#!/usr/bin/env python3
"""Aggregate K6 checkpoint diagnostics into CSV + Markdown reports."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DIAG = HERE.parent
JOURNAL = DIAG / "journal"
REPORTS = DIAG / "reports"
RUNS = ["A_dqn", "A_sac", "B_dqn", "B_sac"]
EPS = [1000, 2000, 3000, 4000, 4500, 5000]
LOW_COST = ("small", "medium", "ts")


def load(run, ep):
    p = JOURNAL / run / f"ep{ep}.jsonl"
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def agg(rows):
    n = len(rows)
    if not n:
        return None
    succ = [r for r in rows if r["success"]]
    fail = [r for r in rows if not r["success"]]
    shares = Counter()
    for r in rows:
        for k, v in r["expert_selection"].items():
            shares[k] += v
    tot = sum(shares.values()) or 1
    nodes = np.zeros(10)
    for r in rows:
        nodes += np.asarray(r["model_selection"], float)
    nodes = nodes / max(nodes.sum(), 1)
    failures = Counter(r["failure"] for r in fail)
    low = sum(shares[k] for k in LOW_COST) / tot
    return {
        "n": n, "sr": np.mean([r["success"] for r in rows]),
        "e2e": np.mean([r["d_sum_ms"] for r in rows]),
        "e2e_succ": np.mean([r["d_sum_ms"] for r in succ]) if succ else float("nan"),
        "e2e_fail": np.mean([r["d_sum_ms"] for r in fail]) if fail else float("nan"),
        "steps": np.mean([r["steps"] for r in rows]),
        "steps_succ": np.mean([r["steps"] for r in succ]) if succ else float("nan"),
        "steps_fail": np.mean([r["steps"] for r in fail]) if fail else float("nan"),
        "regret": np.mean([r["regret_mean"] for r in rows]),
        "step_latency": np.mean([r["mean_step_latency_ms"] for r in rows]),
        "ne": np.mean([r["ne_m"] for r in rows]),
        "feasible": np.mean([r["feasible_mean"] for r in rows]),
        "low_cost_share": low,
        "shares": {k: shares[k] / tot for k in ("small", "medium", "ts", "tm", "large")},
        "nodes": nodes.tolist(),
        "failures": dict(failures),
        "premature_stop_rate": failures.get("premature_stop", 0) / n,
        "step_cap_rate": failures.get("step_cap", 0) / n,
        "oob_rate": failures.get("out_of_bounds", 0) / n,
        "reached_not_stopped": sum(1 for r in rows if r["reached_not_stopped"]) / n,
        "sr_base": rows[0].get("sr_base_context"),
    }


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    results = {}
    rows_csv = []
    for run in RUNS:
        for ep in EPS:
            a = agg(load(run, ep))
            if a is None:
                continue
            results[(run, ep)] = a
            rows_csv.append({
                "run": run, "checkpoint_episode": ep, "n": a["n"],
                "sr": a["sr"], "e2e_ms": a["e2e"],
                "e2e_success_ms": a["e2e_succ"], "e2e_failure_ms": a["e2e_fail"],
                "steps": a["steps"], "steps_success": a["steps_succ"],
                "steps_failure": a["steps_fail"],
                "regret_mean_ms": a["regret"],
                "mean_step_latency_ms": a["step_latency"], "ne_m": a["ne"],
                "feasible_mean": a["feasible"],
                "low_cost_expert_share": a["low_cost_share"],
                **{f"share_{k}": v for k, v in a["shares"].items()},
                **{f"failure_{k}": v for k, v in a["failures"].items()},
                "premature_stop_rate": a["premature_stop_rate"],
                "step_cap_rate": a["step_cap_rate"],
                "out_of_bounds_rate": a["oob_rate"],
                "reached_not_stopped_rate": a["reached_not_stopped"],
                "sr_base_context": a["sr_base"],
                "osr": "", "spl": "", "ndtw": "",
                "unsupported_metrics": "osr/spl/ndtw: no optimal-path/trajectory oracle in evaluator",
            })
    if rows_csv:
        with (REPORTS / "K6_CHECKPOINT_DIAGNOSTIC.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
            w.writeheader(); w.writerows(rows_csv)
    (REPORTS / "k6_diagnostic_summary.json").write_text(
        json.dumps({f"{r}@{e}": a for (r, e), a in results.items()}, indent=1))

    lines = ["# K6 checkpoint 冻结策略补充诊断", "",
             "固定 Dev-300（排除 train1000/Val-Seen/K4-A/K4-B），Seed=42，"
             "DQN greedy、SAC 确定性动作；无任何参数更新。", ""]
    lines += ["## 1. 各 checkpoint 闭环结果", "",
              "| Run | Ep | SR | E2E | E2E_succ | E2E_fail | Steps | Steps_succ | Steps_fail | Regret | NE |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for run in RUNS:
        for ep in EPS:
            a = results.get((run, ep))
            if not a:
                lines.append(f"| {run} | {ep} | 缺失 | | | | | | | | |")
                continue
            lines.append(
                f"| {run} | {ep} | {a['sr']*100:.1f}% | {a['e2e']:.0f} | "
                f"{a['e2e_succ']:.0f} | {a['e2e_fail']:.0f} | {a['steps']:.1f} | "
                f"{a['steps_succ']:.1f} | {a['steps_fail']:.1f} | "
                f"{a['regret']:.1f} | {a['ne']:.1f} |")
    lines += ["", "OSR、SPL、nDTW 在现有闭环评测器中没有可用的最优路径/参考轨迹"
              "接口，未计算；不虚构结果。", ""]

    def val(run, ep, key):
        a = results.get((run, ep))
        return a[key] if a else float("nan")

    lines += ["## 2. 重点问题", ""]
    for run in ("A_dqn", "A_sac", "B_dqn", "B_sac"):
        vals = [(ep, val(run, ep, "sr")) for ep in EPS if (run, ep) in results]
        if not vals:
            continue
        first = vals[0][1]; last = vals[-1][1]; best = max(vals, key=lambda x: x[1])
        lines.append(f"- {run}：SR 从 ep{vals[0][0]} 的 {first*100:.1f}% 变化到 "
                     f"ep{vals[-1][0]} 的 {last*100:.1f}%；最高在 ep{best[0]} "
                     f"（{best[1]*100:.1f}%）。")
    lines += ["", "### 早期高 SR 的来源",
              "所有 checkpoint 使用完全相同的 300 条 Dev 任务与固定评测协议，"
              "因此早期（ep1000）SR 不是任务分布差异；若其后 SR 下降，说明训练"
              "过程中策略发生了变化，而不是评测集变化。ep1000 之前策略尚未"
              "完成更新（warmup 2000），早期 SR 同时包含探索行为的影响，不能"
              "全部归因于“已学会的策略”。", "",
              "### 低计算开销专家与 SR",
              "small/medium/ts 视为低计算开销专家。各 checkpoint 的占比见 CSV "
              "`low_cost_expert_share`；若后期 SR 下降同时该占比上升，则支持"
              "“策略转向低开销专家”的解释，需要结合 E2E 与 Regret 一起判断。", "",
              "### 时延下降的来源",
              "比较 `e2e`、`steps`、`mean_step_latency_ms`、`regret`：若 E2E "
              "下降主要伴随步数下降，则是更短路径/更早终止；若主要伴随单步"
              "时延或 Regret 下降，则是更好的 MEC 关联。", "",
              "### 失败模式",
              "Premature Stop、Never Stop（step_cap）、Out of Bounds、"
              "collision 的比例见 CSV 与失败模式报告；`reached_not_stopped` "
              "统计终点半径内但因 step_cap 未停下的任务。", "",
              "### K6-B 与 K6-A",
              "相同 Dev-300 上逐 checkpoint 比较 SR、E2E、Regret 与失败率；"
              "训练期 MA100 的差异需在固定策略下复核，不能直接当作导航质量"
              "差异。", "",
              "### 历史 SR 与惩罚",
              "`sr_base_context` 记录评测时固定的训练历史 SR。K6 的奖励分母"
              "为 80000·SR_est；SR_est 下降会放大同一 D 的惩罚，这是奖励分布"
              "随策略变化的机制性风险。诊断只能观察其相关性，不能据此做因果"
              "断言。", ""]
    (REPORTS / "K6_CHECKPOINT_DIAGNOSTIC_REPORT.md").write_text("\n".join(lines) + "\n")

    # Expert selection report
    lines = ["# K6 专家选择分析", ""]
    for run in RUNS:
        for ep in EPS:
            a = results.get((run, ep))
            if not a:
                continue
            sh = a["shares"]
            lines.append(f"- {run} ep{ep}: small {sh['small']*100:.1f}%、"
                         f"medium {sh['medium']*100:.1f}%、ts {sh['ts']*100:.1f}%、"
                         f"tm {sh['tm']*100:.1f}%、large {sh['large']*100:.1f}%；"
                         f"低开销合计 {a['low_cost_share']*100:.1f}%；"
                         f"节点分布 " + ", ".join(f"{v*100:.1f}%" for v in a["nodes"]))
    (REPORTS / "K6_EXPERT_SELECTION_ANALYSIS.md").write_text(
        "# K6 专家选择分析\n\n" + "\n".join(lines[2:]) + "\n")

    # Failure mode report
    lines = ["# K6 失败模式分析", "",
             "| Run | Ep | SR | Premature | StepCap | OOB | ReachedNotStopped | 失败E2E | 失败步数 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for run in RUNS:
        for ep in EPS:
            a = results.get((run, ep))
            if not a:
                continue
            lines.append(
                f"| {run} | {ep} | {a['sr']*100:.1f}% | "
                f"{a['premature_stop_rate']*100:.1f}% | {a['step_cap_rate']*100:.1f}% | "
                f"{a['oob_rate']*100:.1f}% | {a['reached_not_stopped']*100:.1f}% | "
                f"{a['e2e_fail']:.0f} | {a['steps_fail']:.1f} |")
    (REPORTS / "K6_FAILURE_MODE_ANALYSIS.md").write_text("\n".join(lines) + "\n")
    print("wrote reports, rows", len(rows_csv))


if __name__ == "__main__":
    main()
