#!/usr/bin/env python3
"""Wait until a new method finishes both 2498-task eval shards, then print it.

Run in the background after each merge; exits as soon as at least one method
not already complete at startup has both shard summaries.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path("/data/citynav_mec/runs/p9g_eval_2498")
METHODS = ("dqn", "sac", "ppo", "td3", "ddpg",
           "min_latency", "max_quality", "weighted05")


def done(m):
    return all((ROOT / m / f"shard{s}" / "summary.json").exists()
               for s in (0, 1))


base = {m for m in METHODS if done(m)}
print(f"baseline: {sorted(base)}", flush=True)
for _ in range(360):
    cur = {m for m in METHODS if done(m)}
    new = cur - base
    if new:
        print("EVAL_METHOD_DONE " + " ".join(sorted(new)), flush=True)
        for m in sorted(new):
            try:
                d = json.loads((ROOT / m / "summary_merged.json").read_text())
                print(f"{m}: n={d['n']} sr={d['sr']:.4f} "
                      f"d_sum={d['d_sum_ms']:.1f} mean_reward={d['mean_reward']:.4f}",
                      flush=True)
            except Exception:
                pass
        sys.exit(0)
    time.sleep(30)
print("EVAL_WAIT_TIMEOUT", flush=True)
