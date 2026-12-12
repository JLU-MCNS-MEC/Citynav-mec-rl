#!/usr/bin/env python3
"""P9-I2: collect expert-disagreement states on training tasks.

Runs Weighted05 and Max-Quality references with the oracle scan (5 experts per
step) and saves every state where the feasible experts disagree, together with
metadata for stratified selection.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P9I = HERE.parent
sys.path.insert(0, str(HERE))

import oracle_common as oc                             # noqa: E402
from pool17 import load_pool                           # noqa: E402

ACTIONS = ("stop", "forward", "turn_left", "turn_right")


def select_tasks(path, n):
    tasks = json.loads(Path(path).read_text())
    for t in tasks:
        t.setdefault("episode_id", f"train:{t.get('index', -1)}")
    # deterministic spread across maps and distance quartiles
    lstar = np.asarray([np.linalg.norm([t["target_x"] - t["start_x"],
                                        t["target_y"] - t["start_y"]])
                        for t in tasks])
    q = np.quantile(lstar, [0.25, 0.5, 0.75])
    buckets = [[], [], [], []]
    for t, d in zip(tasks, lstar):
        b = 0 if d <= q[0] else 1 if d <= q[1] else 2 if d <= q[2] else 3
        buckets[b].append(t)
    out = []
    per = max(1, n // 4)
    for b in buckets:
        # spread within the bucket: stride
        stride = max(1, len(b) // per)
        out.extend(b[::stride][:per])
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-json", default=str(
        P9I.parent / "p9_g_positive_linear_reward/configs/train1000_tasks.json"))
    ap.add_argument("--num-tasks", type=int, default=150)
    ap.add_argument("--refs", default="weighted05,max_quality")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=str(P9I / "i2_counterfactual/collect"))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tasks = select_tasks(args.tasks_json, args.num_tasks)
    refs = args.refs.split(",")
    pool = load_pool("stage14r", args.device)
    env, cfg = oc.build_env(args.device, pool)

    states = []
    episodes = []
    for ref in refs:
        for ti, task in enumerate(tasks):
            rec, rows = oc.run_episode(env, task, ref, pool, cfg, "replay")
            episodes.append({"episode_id": task["episode_id"],
                             "ref_policy": ref,
                             "success": rec["success"],
                             "steps": rec["steps"],
                             "d_sum_ms": rec["d_sum_ms"]})
            for r in rows:
                acts = r.get("expert_actions") or {}
                if len(acts) < 2:
                    continue
                vals = sorted(set(int(v) for v in acts.values()))
                if len(vals) < 2:
                    continue
                phase = r["step"] / 200.0
                states.append({
                    "state_id": len(states),
                    "task_index": int(task.get("index", -1)),
                    "episode_id": task["episode_id"],
                    "map": task["map"],
                    "ref_policy": ref,
                    "step": int(r["step"]),
                    "phase": float(phase),
                    "phase_bucket": ("early" if phase <= 0.33 else
                                     "mid" if phase <= 0.66 else "late"),
                    "distance_to_target_m": float(np.linalg.norm(
                        np.asarray([r["pos_x"], r["pos_y"]])
                        - np.asarray([task["target_x"], task["target_y"]]))),
                    "ref_node": r["ref_node"], "ref_type": r["ref_type"],
                    "ref_action": r["ref_action"],
                    "ref_d_ms": r["ref_d_ms"],
                    "expert_actions": r["expert_actions"],
                    "actions_sorted": "/".join(ACTIONS[v] for v in vals),
                    "n_actions": len(vals),
                    "type_latency_ms": r.get("type_latency_ms"),
                    "latency_spread_ms": float(
                        r.get("type_latency_spread_ms", 0.0)),
                    "episode_success": rec["success"],
                })
            if (ti + 1) % 10 == 0:
                print(f"[{ref} {ti+1}/{len(tasks)}] states={len(states)}",
                      flush=True)
    (out / "all_disagreement_states.jsonl").write_text(
        "\n".join(json.dumps(s) for s in states) + "\n")
    (out / "collect_episodes.jsonl").write_text(
        "\n".join(json.dumps(e) for e in episodes) + "\n")
    meta = {"tasks": len(tasks), "refs": refs, "episodes": len(episodes),
            "disagreement_states": len(states),
            "by_ref": dict(Counter(s["ref_policy"] for s in states)),
            "by_map": dict(Counter(s["map"] for s in states)),
            "by_phase": dict(Counter(s["phase_bucket"] for s in states))}
    (out / "collect_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
