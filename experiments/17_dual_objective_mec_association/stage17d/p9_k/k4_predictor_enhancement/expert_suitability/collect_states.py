#!/usr/bin/env python3
"""K4-D: collect candidate states from fixed-policy trajectories (no DRL data).

Runs Max-Quality / Weighted05 with the oracle five-expert scan and saves every
visited state with expert actions, feasibility and snapshot metadata.  A later
stage replays each saved state and executes the five counterfactual branches.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P9K = HERE.parents[1]
STAGE17D = P9K.parent
sys.path.insert(0, str(STAGE17D / "p9_i/scripts"))

import oracle_common as oc                            # noqa: E402
from pool17 import load_pool                          # noqa: E402

TASKS = P9K / "k4_predictor_enhancement/datasets/k4_train_tasks_500.json"
OUT = Path("/data/citynav_mec/runs/p9_k/k4d/states")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-json", default=str(TASKS))
    ap.add_argument("--num-tasks", type=int, default=0)
    ap.add_argument("--refs", default="max_quality,weighted05")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    raw = json.loads(Path(args.tasks_json).read_text())
    tasks = raw["tasks"] if isinstance(raw, dict) else raw
    for t in tasks:
        t.setdefault("episode_id", f"train:{t['index']}")
    if args.num_tasks:
        tasks = tasks[:args.num_tasks]
    tasks = tasks[args.shard::args.num_shards]
    out = Path(args.out) / f"shard{args.shard}"
    out.mkdir(parents=True, exist_ok=True)
    pool = load_pool("stage14r", args.device)
    env, cfg = oc.build_env(args.device, pool)
    refs = args.refs.split(",")
    t0 = time.time(); n_states = 0; n_ep = 0
    for ti, task in enumerate(tasks):
        for ref in refs:
            rec, rows = oc.run_episode(env, task, ref, pool, cfg, "replay")
            n_ep += 1
            for r in rows:
                acts = r.get("expert_actions") or {}
                if len(acts) < 2:
                    continue
                key = f"{task['index']}_{ref}_{r['step']:03d}"
                path = out / f"state_{key}.json"
                if path.exists():
                    continue
                rec_state = {
                    "task_index": int(task["index"]),
                    "episode_id": task["episode_id"], "map": task["map"],
                    "start": [task["start_x"], task["start_y"],
                              task["start_yaw"]],
                    "target": [task["target_x"], task["target_y"]],
                    "ref_policy": ref, "step": int(r["step"]),
                    "pos": [r["pos_x"], r["pos_y"]], "yaw": r["yaw"],
                    "expert_actions": {k: int(v) for k, v in acts.items()},
                    "type_latency_ms": r["type_latency_ms"],
                    "ref_node": r["ref_node"], "ref_type": r["ref_type"],
                    "feasible": r.get("feasible"),
                    "disagree": len(set(int(v) for v in acts.values())) > 1,
                    "episode_success": rec["success"],
                    "episode_d_sum_ms": rec["d_sum_ms"],
                }
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(rec_state))
                tmp.replace(path)
                n_states += 1
        if (ti + 1) % 10 == 0:
            rate = n_states / max(time.time() - t0, 1e-9)
            print(f"[{ti+1}/{len(tasks)}] episodes={n_ep} states={n_states} "
                  f"rate={rate:.1f}/s", flush=True)
    print(json.dumps({"tasks": len(tasks), "episodes": n_ep,
                      "states": n_states,
                      "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
