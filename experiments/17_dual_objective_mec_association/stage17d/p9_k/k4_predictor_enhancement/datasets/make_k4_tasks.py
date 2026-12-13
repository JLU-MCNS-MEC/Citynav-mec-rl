#!/usr/bin/env python3
"""Build the K4-B independent fixed-policy task pool (500 tasks, task splits).

Excludes the 1000 DRL training tasks and the 300 K4-A diagnostic tasks.
Tasks come from the original CityNav train_seen teacher pool.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

BASE = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
            "17_dual_objective_mec_association/stage17d")
OUT = Path(__file__).resolve().parent


def main():
    d = json.loads(Path("/data/datasets/CityNav/data/citynav/"
                        "citynav_train_seen.json").read_text())
    t1000 = json.loads((BASE / "p9_g_positive_linear_reward/configs/"
                        "train1000_tasks.json").read_text())
    dev = json.loads((OUT / "k4_dev_tasks.json").read_text())["tasks"]
    used = {int(t["index"]) for t in t1000} | {int(t["index"]) for t in dev}
    keys = sorted(int(k) for k in json.loads(Path(
        "/data/citynav_mec/features/11b_data/train_seen_memmap/"
        "ep_ranges.json").read_text()))
    cands = [i for i in keys if i not in used]
    rng = random.Random(20261213)
    by = defaultdict(list)
    for i in cands:
        e = d[i]
        by[f"{e['area']}_block_{e['block']}"].append(i)
    for m in by:
        rng.shuffle(by[m])
    sel = []
    maps = sorted(by)
    while len(sel) < 500:
        for m in maps:
            if by[m] and len(sel) < 500:
                sel.append(by[m].pop())
    tasks = []
    for i in sorted(sel):
        e = d[i]
        tr = e["trajectory"]
        tp = e["target_positions"][-1]
        tasks.append({
            "episode_id": f"train:{i}", "index": i,
            "map": f"{e['area']}_block_{e['block']}",
            "start_x": float(tr[0][0]), "start_y": float(tr[0][1]),
            "start_yaw": float(tr[0][3]),
            "target_x": float(tp[0]), "target_y": float(tp[1])})
    rng2 = random.Random(20261214)
    order = list(range(len(tasks)))
    rng2.shuffle(order)
    split = {}
    n = len(tasks)
    for pos, idx in enumerate(order):
        split[int(tasks[idx]["index"])] = (
            "train" if pos < int(0.8 * n) else
            "val" if pos < int(0.9 * n) else "test")
    out = {"seed": 20261213, "n_tasks": len(tasks),
           "source": "citynav_train_seen.json",
           "excluded": {"drl_train_1000": True, "k4a_dev_300": True,
                        "val_seen": True},
           "splits": split, "tasks": tasks}
    p = OUT / "k4_train_tasks_500.json"
    p.write_text(json.dumps(out, indent=1))
    from collections import Counter
    print("wrote", p, "n", len(tasks), "maps", len(set(t["map"] for t in tasks)),
          "splits", Counter(split.values()),
          "sha256", hashlib.sha256(p.read_bytes()).hexdigest()[:16])


if __name__ == "__main__":
    main()
