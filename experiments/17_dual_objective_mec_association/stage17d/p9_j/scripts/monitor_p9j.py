#!/usr/bin/env python3
"""P9-J 30-minute monitor: J0 dataset progress and later stages."""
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
POLICIES = ("max_quality", "weighted05", "min_latency")


def count_states(path: Path) -> int:
    try:
        with np.load(path) as d:
            return int(len(d["step"]))
    except Exception:
        return 0


def sample_labels(files):
    acts = Counter()
    disagree = agree = total = 0
    for p in files[:200]:
        try:
            with np.load(p) as d:
                a = d["actions"]
                for row in a:
                    for k in range(5):
                        acts[int(row[k])] += 1
                disagree += int(np.sum(d["disagree"]))
                agree += int(np.sum(d["agree"]))
                total += len(d["disagree"])
        except Exception:
            continue
    return acts, disagree, agree, total


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    lines = [f"[{time.strftime('%m-%d %H:%M')}] P9-J", "",
             "| 阶段/实验 | GPU | 进度 | 关键结果 | ETA | 状态 |",
             "|---|---|---|---|---|---|"]
    all_files = []
    total_states = 0
    done_tasks = 0
    for shard in range(3):
        files = sorted(DATASET.glob(f"shard{shard}/*/*.npz"))
        all_files += files
        states = sum(count_states(p) for p in files)
        total_states += states
        done_tasks = max(done_tasks, len(files))
        running = subprocess.run(
            ["pgrep", "-af", f"gen_dataset_r.py.*--shard {shard} "],
            capture_output=True, text=True).stdout.strip()
        status = "运行中" if running else ("已完成" if files else "排队")
        lines.append(f"| Dataset-R shard{shard} | GPU{shard} | "
                     f"{len(files)} episode 文件 / {states} 状态 | - | - | {status} |")
    acts, dis, agr, tot = sample_labels(all_files)
    if tot:
        lines.append(f"| **Dataset-R 合计** | - | {total_states} 状态 | "
                     f"分歧率 {dis/tot*100:.2f}%；TS 一致率 {agr/(4*tot)*100:.2f}%；"
                     f"动作分布 {dict(acts)} | - | - |")
    for g in subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader"], capture_output=True, text=True).stdout.splitlines():
        lines.append(f"- GPU {g}")
    text = "\n".join(lines) + "\n"
    (LOGD / "latest.md").write_text(text)
    with (LOGD / "monitor.log").open("a") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
