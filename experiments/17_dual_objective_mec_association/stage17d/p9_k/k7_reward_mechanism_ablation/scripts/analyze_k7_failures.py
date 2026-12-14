#!/usr/bin/env python3
"""K7 failure-mode and expert-selection analysis from training histories."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("/data/citynav_mec/runs/p9_k")
OUT = Path(__file__).resolve().parents[1] / "reports/K7_FAILURE_MODE_ANALYSIS.md"
RUNS = {"K6-B": {"dqn": ROOT / "k6/B_dqn", "sac": ROOT / "k6/B_sac"},
        "K7-A": {"dqn": ROOT / "k7/A_dqn", "sac": ROOT / "k7/A_sac"},
        "K7-B": {"dqn": ROOT / "k7/B_dqn", "sac": ROOT / "k7/B_sac"},
        "K7-C": {"dqn": ROOT / "k7/C_dqn", "sac": ROOT / "k7/C_sac"}}
LOW = ("small", "medium", "ts")


def load(d):
    p = d / "history.jsonl"
    return ([json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            if p.exists() else [])


def block(rows, n):
    r = rows[-n:]
    if not r:
        return None
    succ = [x for x in r if x["success"]]
    fail = [x for x in r if not x["success"]]
    fc = Counter(x["failure"] for x in fail)
    sh = Counter()
    for x in r:
        for k, v in x.get("expert_selection", {}).items():
            sh[k] += v
    tot = sum(sh.values()) or 1
    return {
        "n": len(r), "sr": len(succ) / len(r),
        "e2e_s": np.mean([x["d_sum_ms"] for x in succ]) if succ else np.nan,
        "e2e_f": np.mean([x["d_sum_ms"] for x in fail]) if fail else np.nan,
        "steps_s": np.mean([x["steps"] for x in succ]) if succ else np.nan,
        "steps_f": np.mean([x["steps"] for x in fail]) if fail else np.nan,
        "prem": fc.get("premature_stop", 0) / len(r),
        "cap": fc.get("step_cap", 0) / len(r),
        "oob": fc.get("out_of_bounds", 0) / len(r),
        "coll": fc.get("collision", 0) / len(r),
        "low": sum(sh[k] for k in LOW) / tot,
        "shares": {k: sh[k] / tot for k in ("small", "medium", "ts", "tm", "large")},
    }


def main():
    lines = ["# K7 失败模式与专家选择分析", "",
             "基于训练 history 的最近 500/1000 Episode；成功/失败时延与步数均"
             "为实际训练探索策略下的统计，不是冻结评测。", ""]
    for n in (1000, 500):
        lines += [f"## 最近 {n} Episode", "",
                  "| 实验 | 算法 | SR | E2E_succ | E2E_fail | Steps_succ | Steps_fail | Premature | StepCap | OOB | Collision | Low-cost share |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for lab, ps in RUNS.items():
            for a, d in ps.items():
                b = block(load(d), n)
                if not b:
                    continue
                lines.append(
                    f"| {lab} | {a.upper()} | {b['sr']*100:.1f}% | {b['e2e_s']:.0f} | "
                    f"{b['e2e_f']:.0f} | {b['steps_s']:.1f} | {b['steps_f']:.1f} | "
                    f"{b['prem']*100:.1f}% | {b['cap']*100:.1f}% | {b['oob']*100:.1f}% | "
                    f"{b['coll']*100:.1f}% | {b['low']*100:.1f}% |")
        lines.append("")
    lines += ["## 专家分布（最近 500）", ""]
    for lab, ps in RUNS.items():
        for a, d in ps.items():
            b = block(load(d), 500)
            if not b:
                continue
            s = b["shares"]
            lines.append(f"- {lab}-{a.upper()}: small {s['small']*100:.1f}%、"
                         f"medium {s['medium']*100:.1f}%、ts {s['ts']*100:.1f}%、"
                         f"tm {s['tm']*100:.1f}%、large {s['large']*100:.1f}%")
    lines += ["", "判断原则：失败任务 E2E 不高于成功任务时，不能称为“快速失败”；"
              "Premature Stop 上升表示过早停止，StepCap 上升表示未能及时停止或"
              "路径过长，OOB 表示越界。低开销专家占比只描述关联选择，不直接等价"
              "于低质量，需结合 SR 与 Regret。"]
    OUT.write_text("\n".join(lines) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
