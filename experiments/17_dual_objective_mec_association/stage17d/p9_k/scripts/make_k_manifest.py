#!/usr/bin/env python3
"""P9-K0: task/order manifest with 6 cyclic rounds and Val-Seen isolation."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P9K = HERE.parent
REPO = P9K.parents[3]
P9G = P9K.parent / "p9_g_revised"
TASKS = (REPO / "experiments/17_dual_objective_mec_association/stage17d/"
         "p9_g_positive_linear_reward/configs/train1000_tasks.json")
ORDERS = (REPO / "experiments/17_dual_objective_mec_association/stage17d/"
          "p9_g_positive_linear_reward/configs/round_orders.json")
MANIFEST = (REPO / "experiments/06_closed_loop_success_rate/results/seed42/"
            "manifest.json")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    tasks = json.loads(TASKS.read_text())
    orders = json.loads(ORDERS.read_text())["orders"]
    val = [t for t in json.loads(MANIFEST.read_text())["tasks"]
           if t.get("split") == "val_seen"]
    # 6000-episode schedule: cycles 1-6 use order rounds 1-4,1,2 (G1-E rule)
    sched = []
    for ep in range(1, 6001):
        cyc = (ep - 1) // 1000
        ridx = cyc % len(orders)
        pos = (ep - 1) % 1000
        ti = int(orders[ridx][pos])
        t = tasks[ti]
        sched.append({"episode": ep, "order_round": ridx + 1,
                      "round": cyc + 1, "pos": pos, "index": int(t["index"])})
    train_xy = {(round(float(t["start_x"]), 1), round(float(t["start_y"]), 1),
                 round(float(t["target_x"]), 1), round(float(t["target_y"]), 1))
                for t in tasks}
    val_xy = {(round(float(t["start_x"]), 1), round(float(t["start_y"]), 1),
               round(float(t["target_x"]), 1), round(float(t["target_y"]), 1))
              for t in val}
    dist = np.asarray([np.linalg.norm([t["target_x"] - t["start_x"],
                                       t["target_y"] - t["start_y"]])
                       for t in tasks])
    manifest = {
        "tasks_file": str(TASKS), "tasks_sha256": sha(TASKS),
        "orders_file": str(ORDERS), "orders_sha256": sha(ORDERS),
        "n_tasks": len(tasks), "n_rounds": 6, "episodes": 6000,
        "order_rule": "rounds 5-6 repeat order rounds 1-2 (same as G1-E)",
        "episode_schedule_sha256": hashlib.sha256(
            json.dumps(sched, sort_keys=True).encode()).hexdigest(),
        "map_counts": dict(Counter(t["map"] for t in tasks)),
        "distance_m": {"min": float(dist.min()), "p25": float(np.percentile(dist, 25)),
                       "median": float(np.median(dist)),
                       "p75": float(np.percentile(dist, 75)),
                       "max": float(dist.max())},
        "val_seen_tasks": len(val),
        "overlap_xy_rounded_0.1m": len(train_xy & val_xy),
        "episode_schedule": sched,
    }
    (P9K / "configs/k_tasks_manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({k: manifest[k] for k in
                      ("n_tasks", "n_rounds", "episodes",
                       "overlap_xy_rounded_0.1m", "distance_m")}, indent=1))


if __name__ == "__main__":
    main()
