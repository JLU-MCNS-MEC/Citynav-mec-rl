#!/usr/bin/env python3
"""P9-I0 light consistency test on a small fixed set of training tasks.

Checks per step: oracle node feasible, action-consistent, d_oracle<=d_ref;
per episode: closed-loop executed action equals the reference action;
same-type nodes produce identical expert actions; replay vs closed
trajectory/paired-latency equality.  Also measures throughput vs the stock
1-expert reference evaluator.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
P9I = HERE.parent
sys.path.insert(0, str(P9I / "scripts"))

import oracle_common as oc                             # noqa: E402
import eval_p9g_revised as ev                          # noqa: E402
from env16 import build_deployment_by_map              # noqa: E402
from env17 import EpisodeEnv17                         # noqa: E402
from pool17 import load_pool                           # noqa: E402


def check_same_type(env, table, percept):
    mtypes = [r["model_type"] for r in table]
    out = {}
    for t in sorted(set(mtypes), key=oc.KEYS.index):
        nodes = [i for i, x in enumerate(mtypes) if x == t]
        acts = {int(env.decide(i, percept)["nav_action"]) for i in nodes}
        out[t] = {"nodes": nodes, "actions": sorted(acts)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=40)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(P9I / "i0_validation"))
    ap.add_argument("--tasks-json", default=str(
        P9I.parent / "p9_g_positive_linear_reward/configs/train1000_tasks.json"))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    tasks = oc.load_oracle_tasks(args.tasks_json, args.tasks)
    pool = load_pool("stage14r", args.device)
    env, cfg = oc.build_env(args.device, pool)

    results = {"tasks": len(tasks), "pool_sha": dict(pool.sha256), "runs": {}}
    per_mode = {}
    same_type = None
    for ref in ("weighted05", "max_quality"):
        for mode in ("replay", "closed"):
            t0 = time.time()
            recs = []
            for task in tasks:
                rec, srows = oc.run_episode(env, task, ref, pool, cfg, mode)
                for r in srows:
                    if "or_node" not in r:
                        continue
                    assert r["or_d_ms"] <= r["ref_d_ms"] + 1e-9, "latency inversion"
                    assert r["or_action"] == r["ref_action"], "action mismatch"
                    if mode == "closed":
                        assert r["exec_action"] == r["ref_action"], "exec action"
                if same_type is None and mode == "closed":
                    # query same-type equivalence at the first feasible state
                    env.start(task)
                    table = env.candidate_table()
                    feas = [i for i, x in enumerate(table) if x["feasible"]]
                    if feas:
                        percept = env.perceive()
                        same_type = check_same_type(env, table, percept)
                recs.append(rec)
            wall = time.time() - t0
            per_mode[(ref, mode)] = {r["episode_id"]: r for r in recs}
            results["runs"][f"{ref}_{mode}"] = {
                "n": len(recs),
                "sr": float(np.mean([r["success"] for r in recs])),
                "d_sum_ms": float(np.mean([r["d_sum_ms"] for r in recs])),
                "d_ref_sum_ms": float(np.mean([r["d_ref_sum_ms"] for r in recs])),
                "d_or_sum_ms": float(np.mean([r["d_or_sum_ms"] for r in recs])),
                "delta_d_ms": float(np.mean([r["delta_d_ms"] for r in recs])),
                "savings_ratio": float(np.mean([r["savings_ratio"] for r in recs])),
                "switch_node_rate": float(np.mean([r["switch_node_rate"] for r in recs])),
                "switch_type_rate": float(np.mean([r["switch_type_rate"] for r in recs])),
                "mean_consistent_nodes": float(np.mean(
                    [r["mean_consistent_nodes"] for r in recs
                     if r["mean_consistent_nodes"] is not None])),
                "wall_seconds": round(wall, 1),
                "sec_per_task": round(wall / len(recs), 3),
                "expert_forwards": int(sum(r["total_expert_forwards"] for r in recs)),
            }

    # trajectory / paired equality between replay and closed per task
    cmp = {}
    for ref in ("weighted05", "max_quality"):
        rep = per_mode[(ref, "replay")]
        clo = per_mode[(ref, "closed")]
        ids = sorted(rep.keys() & clo.keys())
        cmp[ref] = {
            "n": len(ids),
            "success_equal": int(sum(rep[i]["success"] == clo[i]["success"]
                                     for i in ids)),
            "steps_equal": int(sum(rep[i]["steps"] == clo[i]["steps"] for i in ids)),
            "traj_hash_equal": int(sum(rep[i]["traj_hash"] == clo[i]["traj_hash"]
                                       for i in ids)),
            "d_ref_equal": int(sum(abs(rep[i]["d_ref_sum_ms"]
                                       - clo[i]["d_ref_sum_ms"]) < 1e-6 for i in ids)),
            "d_or_equal": int(sum(abs(rep[i]["d_or_sum_ms"]
                                      - clo[i]["d_or_sum_ms"]) < 1e-6 for i in ids)),
        }
    results["replay_vs_closed"] = cmp
    results["same_type_equivalence"] = same_type

    # stock 1-expert reference evaluator throughput on the same tasks
    del env
    torch.cuda.empty_cache()
    stock = EpisodeEnv17(build_deployment_by_map(), args.device, pool.models,
                         ev.load_norm_file(oc.NORM), cfg, flops_map=pool.flops,
                         state_e2e_from_pool=True, step_cap=oc.STEP_CAP)
    t0 = time.time()
    for task in tasks:
        ev.run_one(stock, task, None, None, cfg, 0.5, args.device,
                   policy="weighted05", pool=pool)
    results["stock_reference_wall_seconds"] = round(time.time() - t0, 1)
    results["stock_sec_per_task"] = round((time.time() - t0) / len(tasks), 3)

    (out / "light_test.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
