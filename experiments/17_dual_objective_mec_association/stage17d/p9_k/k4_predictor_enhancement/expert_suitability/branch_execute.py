#!/usr/bin/env python3
"""K4-D: counterfactual branches from selected fixed-policy states.

For each selected state we replay the original fixed-policy trajectory to the
state, clone the environment, execute one step with each distinct expert
navigation action available (representative expert), then continue with the
Max-Quality reference policy to termination.  No DRL data is used.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P9K = HERE.parents[1]
STAGE17D = P9K.parent
sys.path.insert(0, str(STAGE17D / "p9_j/scripts"))

import j0_common as jc                                # noqa: E402
import eval_p9g_revised as ev                         # noqa: E402

SEL = Path("/data/citynav_mec/runs/p9_k/k4d/selected/selected_states.jsonl")
TASKS = P9K / "k4_predictor_enhancement/datasets/k4_train_tasks_500.json"
OUT = Path("/data/citynav_mec/runs/p9_k/k4d/branches")


def clone_env(env):
    new = copy.copy(env)
    new.pos = np.array(env.pos, copy=True)
    new.yaw = float(env.yaw)
    if hasattr(env, "target"):
        new.target = np.array(env.target, copy=True)
    new.belief = copy.deepcopy(env.belief)
    new.hist = copy.deepcopy(env.hist)
    new.model_selection = env.model_selection.copy()
    new.episode_e2e = list(env.episode_e2e)
    new.step_records = [dict(r) for r in env.step_records]
    new._percept_cache = None
    if hasattr(env, "_cache"):
        new._cache = None
    return new


def rollout(env, pool):
    while not env.done:
        env.clear_cache()
        table = env.candidate_table()
        feas = [i for i, r in enumerate(table) if r["feasible"]]
        if not feas:
            env.step(None)
            break
        node = ev.choose_fixed(table, feas, pool, "max_quality")
        percept = env.perceive()
        env.prepare(percept)
        env.step(node)
    tx, ty = float(env.target[0]), float(env.target[1])
    return {"success": bool(env.success), "steps": int(env.step_idx),
            "d_sum_ms": float(env.cumulative_coll_latency_ms),
            "energy_j": float(env.cumulative_energy_j),
            "ne_m": float(np.hypot(env.pos[0] - tx, env.pos[1] - ty))}


def branch_state(env, pool, state):
    env.clear_cache()
    table = env.candidate_table()
    mtypes = [r["model_type"] for r in table]
    feas = [i for i, r in enumerate(table) if r["feasible"]]
    d = [float(r["latency"]["d_coll_ms"]) for r in table]
    percept = env.perceive()
    acts = {}
    for t in sorted({mtypes[i] for i in feas}, key=jc.KEYS.index):
        rep = min((i for i in feas if mtypes[i] == t), key=lambda i: d[i])
        acts[t] = int(env.decide(rep, percept)["nav_action"])
    groups = defaultdict(list)
    for t, a in acts.items():
        groups[a].append(t)
    d0 = float(env.cumulative_coll_latency_ms)
    s0 = int(env.step_idx)
    branches = []
    for action, types in sorted(groups.items()):
        cand = [i for i in feas if mtypes[i] in types]
        node = min(cand, key=lambda i: (d[i], i))
        clone = clone_env(env)
        clone.prepare(percept)
        clone.step(node)
        out = rollout(clone, pool)
        branches.append({
            "action": int(action), "types": list(types),
            "node": int(node), "type": mtypes[node],
            **out,
            "d_from_state_ms": out["d_sum_ms"] - d0,
            "steps_from_state": out["steps"] - s0,
        })
        del clone
    return d0, s0, branches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=str(SEL))
    ap.add_argument("--tasks-json", default=str(TASKS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit-groups", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    states = [json.loads(l) for l in Path(args.states).read_text().splitlines()
              if l.strip()]
    by = defaultdict(list)
    for s in states:
        by[(int(s["task_index"]), s["ref_policy"])].append(s)
    groups = sorted(by)
    groups = groups[args.shard::args.num_shards]
    if args.limit_groups:
        groups = groups[:args.limit_groups]
    raw = json.loads(Path(args.tasks_json).read_text())
    tasks = {int(t["index"]): t for t in
             (raw["tasks"] if isinstance(raw, dict) else raw)}
    out = Path(args.out) / f"shard{args.shard}"
    out.mkdir(parents=True, exist_ok=True)
    pool = jc.lean_pool(args.device)
    env, cfg = jc.build_env(args.device, pool)
    t0 = time.time(); n_states = 0; n_branches = 0
    for gi, (tid, ref) in enumerate(groups):
        task = tasks[tid]
        todo = sorted(by[(tid, ref)], key=lambda s: s["step"])
        pending = []
        env.start(task)
        env.clear_cache()
        si = 0
        while not env.done and si < len(todo):
            env.clear_cache()
            st = todo[si]
            if int(env.step_idx) == int(st["step"]):
                pos_err = float(np.hypot(env.pos[0] - st["pos"][0],
                                         env.pos[1] - st["pos"][1]))
                if pos_err > 1.0:
                    si += 1
                    continue
                d0, s0, br = branch_state(env, pool, st)
                pending.append({"state": st, "d0": d0, "s0": s0,
                                "branches": br})
                si += 1
            table = env.candidate_table()
            feas = [i for i, r in enumerate(table) if r["feasible"]]
            if not feas:
                env.step(None)
                break
            node = ev.choose_fixed(table, feas, pool, ref)
            percept = env.perceive()
            env.prepare(percept)
            env.step(node)
        for p in pending:
            st = p["state"]
            rec = {
                "task_index": tid, "episode_id": st["episode_id"],
                "map": st["map"], "ref_policy": ref,
                "step": int(st["step"]), "class": st["class_"],
                "expert_actions": st["expert_actions"],
                "ref_success": bool(env.success),
                "ref_d_from_state_ms": float(env.cumulative_coll_latency_ms
                                             - p["d0"]),
                "ref_steps_from_state": int(env.step_idx - p["s0"]),
                "branches": p["branches"],
            }
            n_states += 1; n_branches += len(p["branches"])
            path = out / f"state_{tid}_{ref}_{st['step']:03d}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec))
            tmp.replace(path)
        if (gi + 1) % 5 == 0:
            print(f"[{gi+1}/{len(groups)}] states={n_states} "
                  f"branches={n_branches} "
                  f"rate={n_states/max(time.time()-t0,1e-9):.2f}/s", flush=True)
    print(json.dumps({"groups": len(groups), "states": n_states,
                      "branches": n_branches,
                      "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
