#!/usr/bin/env python3
"""K4-B: extend Dataset-R with fixed-policy states on 500 independent tasks.

Same labelling pipeline as P9-J Dataset-R (Max-Quality / Weighted05 /
Min-Latency), but tasks come from the K4-B independent pool (not the DRL 1000,
not the K4-A 300, not Val-Seen).  No DRL data is used.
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
P9K = HERE.parents[1]
STAGE17D = P9K.parent
sys.path.insert(0, str(STAGE17D / "p9_j/scripts"))

import j0_common as jc                                # noqa: E402

OUT = Path("/data/citynav_mec/runs/p9_k/k4/dataset_r2")


def save_episode(path, feats, labels, metas, summary, task, policy):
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
    ap.add_argument("--tasks-file", default=str(
        P9K / "k4_predictor_enhancement/datasets/k4_train_tasks_500.json"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--policies", default="max_quality,weighted05,min_latency")
    ap.add_argument("--limit-tasks", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "6")))
    policies = args.policies.split(",")
    raw = json.loads(Path(args.tasks_file).read_text())
    tasks = raw["tasks"] if isinstance(raw, dict) else raw
    for t in tasks:
        t.setdefault("episode_id", f"train:{t['index']}")
    if args.limit_tasks:
        tasks = tasks[:args.limit_tasks]
    my = tasks[args.shard::args.num_shards]
    out = Path(args.out) / f"shard{args.shard}"
    pool = jc.lean_pool(args.device)
    env, cfg = jc.build_env(args.device, pool)
    t0 = time.time()
    episodes = states = 0
    for ti, task in enumerate(my):
        for policy in policies:
            path = out / policy / f"task_{int(task['index']):05d}.npz"
            if path.exists():
                continue
            t1 = time.time()
            feats, labels, metas, summary = jc.run_labeled_episode(
                env, pool, task, policy, cfg)
            save_episode(path, feats, labels, metas, summary, task, policy)
            episodes += 1
            states += len(feats)
            print(f"[{ti+1}/{len(my)}] {policy} task={task['index']} "
                  f"steps={len(feats)} success={summary['success']} "
                  f"{time.time()-t1:.1f}s states={states}", flush=True)
    print(json.dumps({"shard": args.shard, "tasks": len(my),
                      "episodes": episodes, "states": states,
                      "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
