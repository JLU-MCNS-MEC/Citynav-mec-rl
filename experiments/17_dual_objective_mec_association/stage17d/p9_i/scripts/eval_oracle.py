#!/usr/bin/env python3
"""P9-I1 action-consistent oracle evaluation (replay or closed loop).

Writes journal.jsonl (per-episode), steps.jsonl.gz (per-step paired records)
and summary.json; supports sharding and resume (skips completed episode_ids).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import oracle_common as oc                             # noqa: E402
from pool17 import load_pool                           # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_done(journal: Path):
    done = set()
    rows = []
    if journal.exists():
        for line in journal.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add(r["episode_id"])
            rows.append(r)
    return done, rows


def write_summary(out: Path, rows, prov):
    summary = oc.episode_summary(rows)
    steps = [r for r in rows if r.get("n_steps_logged")]
    tot_dref = float(sum(r.get("d_ref_sum_ms", 0.0) for r in steps))
    tot_dor = float(sum(r.get("d_or_sum_ms", 0.0) for r in steps))
    total_steps = int(sum(r.get("n_steps_logged", 0) for r in steps))
    switch = int(sum(r.get("n_switched_node", 0) for r in steps))
    switch_t = int(sum(r.get("n_switched_type", 0) for r in steps))
    extras = {
        "oracle": {
            "n_episodes": len(steps),
            "n_steps": total_steps,
            "d_ref_sum_ms": tot_dref,
            "d_or_sum_ms": tot_dor,
            "delta_d_ms": tot_dref - tot_dor,
            "savings_ratio": ((tot_dref - tot_dor) / tot_dref
                              if tot_dref > 0 else None),
            "switched_node": switch,
            "switch_node_rate": switch / max(total_steps, 1),
            "switched_type": switch_t,
            "switch_type_rate": switch_t / max(total_steps, 1),
            "mean_saved_ms_per_step": ((tot_dref - tot_dor)
                                       / max(total_steps, 1)),
            "mean_consistent_nodes": (
                float(np.mean([r["mean_consistent_nodes"] for r in steps
                               if r.get("mean_consistent_nodes") is not None]))
                if any(r.get("mean_consistent_nodes") is not None
                       for r in steps) else None),
            "total_expert_forwards": int(sum(
                r.get("total_expert_forwards", 0) for r in steps)),
            "extra_expert_forwards": int(sum(
                r.get("extra_expert_forwards", 0) for r in steps)),
            "wall_seconds": round(float(sum(
                r.get("wall_seconds", 0.0) for r in steps)), 1),
        },
    }
    (out / "summary.json").write_text(json.dumps(
        {**summary, **extras, **prov}, indent=2) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, choices=["weighted05", "max_quality"])
    ap.add_argument("--mode", required=True, choices=["replay", "closed"])
    ap.add_argument("--tasks-json", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pool", default="stage14r")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--no-steps", action="store_true")
    args = ap.parse_args()

    torch_threads = int(os.environ.get("S17C_THREADS", "8"))
    import torch
    torch.set_num_threads(torch_threads)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    journal = out / "journal.jsonl"
    steps_path = out / "steps.jsonl.gz"
    done, rows = load_done(journal)
    tasks = oc.load_oracle_tasks(args.tasks_json, args.limit,
                                 args.shard, args.num_shards)
    todo = [t for t in tasks if t["episode_id"] not in done]
    print(f"tasks={len(tasks)} done={len(done)} todo={len(todo)}", flush=True)
    if args.max_episodes:
        todo = todo[:args.max_episodes]

    pool = load_pool(args.pool, args.device)
    env, cfg = oc.build_env(args.device, pool)
    t0 = time.time()
    with journal.open("a") as jf, gzip.open(steps_path, "at") as sf:
        for k, task in enumerate(todo):
            rec, srows = oc.run_episode(env, task, args.ref, pool, cfg,
                                        args.mode)
            jf.write(json.dumps(rec) + "\n")
            jf.flush()
            if not args.no_steps:
                for r in srows:
                    sf.write(json.dumps(r) + "\n")
                sf.flush()
            rows.append(rec)
            if (k + 1) % 10 == 0 or k + 1 == len(todo):
                print(f"[{k+1}/{len(todo)}] {task['episode_id']} "
                      f"success={rec['success']} d_ref={rec['d_ref_sum_ms']:.0f} "
                      f"d_or={rec['d_or_sum_ms']:.0f}", flush=True)
            if (len(rows) % 100 == 0) or (k + 1 == len(todo)):
                write_summary(out, rows, {
                    "method": f"{args.ref}_oracle", "mode": args.mode,
                    "ref_policy": args.ref, "pool": args.pool,
                    "pool_sha": dict(pool.sha256),
                    "task_file": args.tasks_json or "val_seen_manifest",
                    "shard": args.shard, "num_shards": args.num_shards,
                    "completed_episodes": len(rows), "n_tasks": len(tasks),
                    "seconds": round(time.time() - t0, 1),
                    "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")})

    prov = {"method": f"{args.ref}_oracle", "mode": args.mode,
            "ref_policy": args.ref, "pool": args.pool,
            "pool_sha": dict(pool.sha256),
            "norm_file": oc.NORM, "norm_sha": sha256(Path(oc.NORM)),
            "task_file": args.tasks_json or "val_seen_manifest",
            "shard": args.shard, "num_shards": args.num_shards,
            "completed_episodes": len(rows), "n_tasks": len(tasks),
            "seconds": round(time.time() - t0, 1),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "step_cap": oc.STEP_CAP, "success_radius_m": 20.0}
    summary = write_summary(out, rows, prov)
    print(json.dumps({k: summary.get(k) for k in
                      ("n", "sr", "spl", "d_sum_ms", "latency_regret_mean")},
                     indent=1))


if __name__ == "__main__":
    main()
