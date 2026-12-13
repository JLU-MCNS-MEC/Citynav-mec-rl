#!/usr/bin/env python3
"""Write K1_RESULTS.md / K2_RESULTS.md from the final training histories."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RUNS = Path("/data/citynav_mec/runs/p9_k")
OUT = Path(__file__).resolve().parents[1] / "reports"
ALGOS = ("dqn", "sac", "ppo", "td3", "ddpg")
TITLES = {"k1": "P9-K1 最终结果（129 维状态 + G1-C 奖励 + SR≥50% 约束）",
          "k2": "P9-K2 最终结果（159 维预测增强状态 + G1-C 奖励 + SR≥50% 约束）"}


def mean(rows, key, n):
    v = [r[key] for r in rows[-n:] if r.get(key) is not None]
    return float(np.mean(v))


def table(phase):
    lines = [f"# {TITLES[phase]}", "",
             "任务：1000 任务 ×6 轮 = 6000 Episode；训练分布，非 Val-Seen。", "",
             "| 算法 | SR 100 | SR 500 | E2E_succ 100 (ms) | d_sum 100 (ms) | "
             "g_base 100 | g_opt 100 | mu_sr 终值 | SR<50% 窗口占比(后1000) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ALGOS:
        rows = [json.loads(ln) for ln in
                (RUNS / phase / a / "history.jsonl").read_text().splitlines()
                if ln.strip()]
        tail = rows[-1000:]
        viol = float(np.mean([r["sr_window"] < 0.5 for r in tail]))
        lines.append(
            f"| {a} | {mean(rows, 'success', 100):.1%} | "
            f"{mean(rows, 'success', 500):.1%} | "
            f"{mean(rows, 'e2e_ms_success', 100):.0f} | "
            f"{mean(rows, 'd_sum_ms', 100):.0f} | "
            f"{mean(rows, 'g_base', 100):.3f} | "
            f"{mean(rows, 'g_opt', 100):.3f} | "
            f"{rows[-1]['mu_sr_end']:.3f} | {viol:.0%} |")
    lines += ["",
              "- 指标为训练分布上最近窗口均值；`E2E_succ` 仅统计成功 episode 的协作时延。",
              "- 约束按 100-episode 窗口估计；“窗口占比”为最后 1000 Episode 中 "
              "SR_est<50% 的比例。",
              "- 该表为训练结果汇总；正式 K3 评测将在 2498 条 Val-Seen 上统一口径比较。"]
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for phase, name in (("k1", "K1_RESULTS.md"), ("k2", "K2_RESULTS.md")):
        (OUT / name).write_text(table(phase))
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
