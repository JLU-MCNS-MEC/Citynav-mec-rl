#!/usr/bin/env python3
"""P9-J0: Dataset-R — labelled states along fixed-policy training trajectories.

For every training task and policy (max_quality, weighted05, min_latency), the
fixed policy drives the deterministic closed loop; at each visited state all
five frozen experts are queried (labels), while the percept is computed once
and reused for the executed reference step.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import j0_common as jc                                # noqa: E402


def save_episode(path: Path, feats, labels, metas, summary, task, policy):
    import gzip
    cols = {
        "state129": np.stack([f["state129"] for f in feats]),
        "cur_pool": np.stack([f["cur_pool"] for f in feats]),
        "target": np.stack([f["target"] for f in feats]),
        "hist_vis": np.stack([f["hist_vis"] for f in feats]),
        "belief": np.stack([f["belief"] for f in feats]),
        "match": np.stack([f["match"] for f in feats]),
        "landmarks": np.stack([f["landmarks"] for f in feats]),
        "uav": np.stack([f["uav"] for f in feats]),
        "hist_pose": np.stack([f["hist_pose"] for f in feats]),
        "hist_act": np.stack([f["hist_act"] for f in feats]),
        "actions": np.stack([l["actions"] for l in labels]),
        "logits": np.stack([l["logits"] for l in labels]),
        "agree": np.stack([l["agree"] for l in labels]),
        "disagree": np.asarray([l["disagree"] for l in labels], np.uint8),
        "ref_node": np.asarray([m["ref_node"] for m in metas], np.int8),
        "ref_action": np.asarray([m["ref_action"] for m in metas], np.int8),
        "d_coll": np.asarray([m["d_coll"] for m in metas], np.float32),
        "feasible": np.asarray([m["feasible"] for m in metas], np.uint8),
        "step": np.asarray([m["step"] for m in metas], np.int16),
        "n_feasible": np.asarray([m["n_feasible"] for m in metas], np.int16),
    }
    meta = {"task_index": int(task["index"]), "map": task["map"],
            "episode_id": task["episode_id"], "policy": policy,
            "success": bool(summary["success"]), "steps": summary["steps"],
            "failure": summary["failure"], "d_sum_ms": summary["d_sum_ms"],
            "types_order": list(jc.KEYS)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.stem + ".tmp.npz")
    np.savez(tmp, **cols, meta_json=np.asarray(json.dumps(meta)))
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--policies", default="max_quality,weighted05,min_latency")
    ap.add_argument("--limit-tasks", type=int, default=0)
    ap.add_argument("--out", default=str(jc.DATASET))
    ap.add_argument("--task-stride", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "6")))
    policies = args.policies.split(",")
    tasks = jc.load_train_tasks()[::args.task_stride]
    if args.limit_tasks:
        tasks = tasks[:args.limit_tasks]
    my = tasks[args.shard::args.num_shards]
    out = Path(args.out) / f"shard{args.shard}"
    pool = jc.lean_pool(args.device)
    env, cfg = jc.build_env(args.device, pool)
    t0 = time.time()
    done = 0
    n_states = 0
    for ti, task in enumerate(my):
        for policy in policies:
            path = out / policy / f"task_{int(task['index']):05d}.npz"
            if path.exists():
                continue
            t1 = time.time()
            feats, labels, metas, summary = jc.run_labeled_episode(
                env, pool, task, policy, cfg)
            save_episode(path, feats, labels, metas, summary, task, policy)
            done += 1
            n_states += len(feats)
            print(f"[{ti+1}/{len(my)}] {policy} task={task['index']} "
                  f"steps={len(feats)} success={summary['success']} "
                  f"{time.time()-t1:.1f}s states={n_states}", flush=True)
        if (ti + 1) % 10 == 0:
            rate = n_states / max(time.time() - t0, 1e-6)
            print(f"PROGRESS shard={args.shard} tasks={ti+1}/{len(my)} "
                  f"episodes={done} states={n_states} "
                  f"rate={rate:.1f} states/s", flush=True)
    print(json.dumps({"shard": args.shard, "tasks": len(my), "episodes": done,
                      "states": n_states,
                      "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
