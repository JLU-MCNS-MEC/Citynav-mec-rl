#!/usr/bin/env python3
"""Lean fixed-policy evaluation (same semantics as eval_p9g_revised.run_one)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import j0_common as jc                                # noqa: E402
import eval_p9g_revised as ev                         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True,
                    choices=["max_quality", "weighted05", "min_latency"])
    ap.add_argument("--tasks-json", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    torch.set_num_threads(int(__import__("os").environ.get("S17C_THREADS", "6")))
    tasks = json.loads(Path(args.tasks_json).read_text())
    for t in tasks:
        t.setdefault("episode_id", f"train:{t.get('index', -1)}")
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    pool = jc.lean_pool(args.device)
    env, cfg = jc.build_env(args.device, pool)
    rows = []
    t0 = time.time()
    for i, task in enumerate(tasks):
        rec = ev.run_one(env, task, None, None, cfg, 0.5, args.device,
                         policy=args.policy, pool=pool)
        rows.append(rec)
        if (i + 1) % 20 == 0:
            print(f"[{i+1}/{len(tasks)}] sr="
                  f"{np.mean([r['success'] for r in rows]):.3f}", flush=True)
    summary = ev.summarize(rows)
    with (out / "journal.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary.update({"method": f"fixed_{args.policy}", "policy": args.policy,
                    "n_tasks": len(tasks), "seconds": round(time.time() - t0, 1),
                    "completed_episodes": len(rows),
                    "pool_sha": dict(pool.sha256)})
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("n", "sr", "d_sum_ms")}))


if __name__ == "__main__":
    main()
