#!/usr/bin/env python3
"""P9-J 30-minute monitor: J0 dataset / J1 training / J2 closed loop."""
from __future__ import annotations

import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np

RUNS = Path("/data/citynav_mec/runs/p9_j")
LOGD = Path("/data/citynav_mec/logs/p9j")
DATASET = RUNS / "dataset_r"
J1 = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
          "17_dual_objective_mec_association/stage17d/p9_j/j1_predictors")
J2 = RUNS / "j2_eval"
POLICIES = ("max_quality", "weighted05", "min_latency")


def running(pattern):
    try:
        return bool(subprocess.run(["pgrep", "-f", pattern],
                                   capture_output=True, text=True).stdout.strip())
    except Exception:
        return False


def gpu_lines():
    return subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
         "--format=csv,noheader"], capture_output=True, text=True).stdout.splitlines()


def count_states(paths, limit=300):
    n = 0
    for p in paths[:limit]:
        try:
            with np.load(p) as d:
                n += int(len(d["step"]))
        except Exception:
            pass
    return n


def sample_disagree(paths, limit=200):
    dis = tot = 0
    for p in paths[:limit]:
        try:
            with np.load(p) as d:
                dis += int(np.sum(d["disagree"])); tot += len(d["disagree"])
        except Exception:
            pass
    return dis, tot


def j0_block(lines):
    files = sorted(DATASET.glob("shard*/*/*.npz"))
    total = 0
    for shard in range(3):
        fs = sorted(DATASET.glob(f"shard{shard}/*/*.npz"))
        st = count_states(fs)
        total += st
        stat = "运行中" if running(f"gen_dataset_r.py.*--shard {shard} ") else (
            "已完成" if len(fs) >= 3000 // 3 else "排队")
        lines.append(f"| Dataset-R shard{shard} | GPU{shard} | {len(fs)} episode / "
                     f"{st} 状态 | - | - | {stat} |")
    dis, tot = sample_disagree(files)
    rate = dis / max(tot, 1)
    # throughput over the last 30 min
    now = time.time()
    recent = sum(1 for p in files if now - p.stat().st_mtime < 1800)
    eta = ((3000 - len(files)) / max(recent, 1)) * 0.5 if files else None
    lines.append(f"| **Dataset-R 合计** | - | {len(files)}/3000 episode，{total} 状态 | "
                 f"分歧率 {100*rate:.2f}%（抽样） | "
                 f"{'-' if eta is None else f'{eta:.1f}h'} | - |")


def j1_block(lines):
    hist_files = sorted(J1.glob("*/*/history.jsonl"))
    if not hist_files:
        lines.append("| J1 预测器 | GPU0 | 等待数据 | - | - | 排队 |")
        return
    for h in hist_files:
        name = h.parent.name
        rows = [json.loads(x) for x in h.read_text().splitlines()]
        if not rows:
            continue
        last = rows[-1]
        best = max(rows, key=lambda r: r.get("metric", -1))
        status = "运行中" if running("train_predictor.py") else (
            "已完成" if (h.parent / "test_metrics.json").exists() else "中断")
        key = (f"metric={last.get('metric', 0):.3f}"
               if "metric" in last else str(last)[:60])
        lines.append(f"| {name} | GPU0 | ep{last['epoch']} | {key} "
                     f"(best {best.get('metric', 0):.3f}@{best['epoch']}) | - | {status} |")


def j2_block(lines):
    if not J2.exists():
        return
    for summ in sorted(J2.glob("*/summary.json")):
        try:
            s = json.loads(summ.read_text())
        except Exception:
            continue
        name = summ.parent.name
        status = "运行中" if running(f"eval_pred.py.*{name}") else "已完成"
        lines.append(f"| J2 {name} | - | {s.get('completed', '-')} | "
                     f"SR {s.get('sr', 0):.3f}，E2E {s.get('d_sum_ms', 0):.0f}ms，"
                     f"净 {s.get('net_d_sum_ms', 0):.0f}ms | - | {status} |")


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    lines = [f"[{time.strftime('%m-%d %H:%M')}] P9-J", "",
             "| 阶段/实验 | GPU | 进度 | 关键结果 | ETA | 状态 |",
             "|---|---|---|---|---|---|"]
    j0_block(lines)
    j1_block(lines)
    j2_block(lines)
    for g in gpu_lines():
        lines.append(f"- GPU {g}")
    text = "\n".join(lines) + "\n"
    (LOGD / "latest.md").write_text(text)
    with (LOGD / "monitor.log").open("a") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
