#!/usr/bin/env python3
"""P9-I2 counterfactual branches at expert-disagreement states.

Layer 1 (nav): force a divergent navigation action while charging the
reference MEC's service latency/energy (diagnostic isolation of navigation).
Layer 2 (mec): select the min-latency node of each feasible expert type and
charge its real latency/energy.  All branches continue with the same
reference association policy and start from the identical state.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P9I = HERE.parent
sys.path.insert(0, str(HERE))

import oracle_common as oc                             # noqa: E402
import eval_p9g_revised as ev                          # noqa: E402
from pool17 import load_pool                           # noqa: E402

ACTIONS = ("stop", "forward", "turn_left", "turn_right")


def replay_to(env, pool, task, target_step, ref_policy):
    env.start(task)
    env.clear_cache()
    while env.step_idx < target_step and not env.done:
        table = env.candidate_table()
        feas = [i for i, r in enumerate(table) if r["feasible"]]
        a = ev.choose_fixed(table, feas, pool, ref_policy) if feas else None
        env.step(a)
    return (not env.done) and env.step_idx == target_step


def continue_ref(env, pool, ref_policy, positions):
    while not env.done:
        table = env.candidate_table()
        feas = [i for i, r in enumerate(table) if r["feasible"]]
        a = ev.choose_fixed(table, feas, pool, ref_policy) if feas else None
        positions.append((float(env.pos[0]), float(env.pos[1])))
        env.step(a)


def outcome(env, pool, task, ref_policy, layer, label, forced_action, node,
            expert_type, d_branch, pos0, n_steps0, d0):
    positions = [pos0]
    continue_ref(env, pool, ref_policy, positions)
    target = np.asarray([task["target_x"], task["target_y"]], np.float64)
    start = np.asarray([task["start_x"], task["start_y"]], np.float64)
    l_star = float(np.linalg.norm(start - target))
    path_len = float(env.n_forward * 5.0)
    spl = float(env.success) * (min(1.0, l_star / path_len) if path_len > 0 else 0.0)
    return {
        "layer": layer, "label": label,
        "forced_action": int(forced_action) if forced_action is not None else None,
        "node": int(node) if node is not None else None,
        "expert_type": expert_type,
        "d_branch_ms": float(d_branch),
        "success": bool(env.success), "failure": env.failure,
        "steps_total": int(env.step_idx),
        "steps_after_branch": int(env.step_idx - n_steps0),
        "d_sum_total_ms": float(env.cumulative_coll_latency_ms),
        "d_after_branch_ms": float(env.cumulative_coll_latency_ms) - float(d0),
        "spl": spl,
        "ne_m": float(np.linalg.norm(np.asarray(env.pos, np.float64) - target)),
        "min_dist_m": float(env.min_dist),
        "energy_j": float(env.cumulative_energy_j),
        "positions": positions,
    }


def branch_once(env, pool, task, ref_policy, target_step, spec):
    """Replay to the state, execute one branch, continue with ref policy."""
    if not replay_to(env, pool, task, target_step, ref_policy):
        return None
    table = env.candidate_table()
    feas = [i for i, r in enumerate(table) if r["feasible"]]
    if not feas:
        return None
    mtypes = [r["model_type"] for r in table]
    d = [float(r["latency"]["d_coll_ms"]) for r in table]
    percept = env.perceive()
    feas_types = sorted({mtypes[i] for i in feas}, key=oc.KEYS.index)
    acts = {}
    for t in feas_types:
        rep = min((i for i in feas if mtypes[i] == t), key=lambda i: d[i])
        acts[t] = int(env.decide(rep, percept)["nav_action"])
    ref_node = ev.choose_fixed(table, feas, pool, ref_policy)

    kind = spec["kind"]
    pos0 = (float(env.pos[0]), float(env.pos[1]))
    n0, d0 = int(env.step_idx), float(env.cumulative_coll_latency_ms)
    if kind == "ref":
        node, forced, label = ref_node, None, "reference"
    elif kind == "nav":
        forced = int(spec["action"])
        node, label = ref_node, f"nav:{ACTIONS[forced]}"
        env.prepare(percept, {t: forced for t in feas_types})
    elif kind == "mec":
        t = spec["type"]
        node = min((i for i in feas if mtypes[i] == t), key=lambda i: d[i])
        forced, label = None, f"mec:{t}"
    else:
        raise ValueError(kind)

    if kind != "nav":
        env.prepare(percept, acts)
    branch = table[node]
    _, _, info = env.step(node)
    env.clear_cache()
    out = outcome(env, pool, task, ref_policy, kind, label, forced, node,
                  branch["model_type"], float(branch["latency"]["d_coll_ms"]),
                  pos0, n0, d0)
    out.update({
        "state_ref_node": int(ref_node),
        "state_ref_type": mtypes[ref_node],
        "state_ref_action": int(acts[mtypes[ref_node]]),
        "state_feasible_types": feas_types,
        "state_expert_actions": acts,
        "state_type_latency_ms": {t: min(d[i] for i in feas if mtypes[i] == t)
                                  for t in feas_types},
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=str(
        P9I / "i2_counterfactual/selected_states.jsonl"))
    ap.add_argument("--tasks-json", default=str(
        P9I.parent / "p9_g_positive_linear_reward/configs/train1000_tasks.json"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=str(P9I / "i2_counterfactual/results"))
    ap.add_argument("--max-states", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    states = [json.loads(x) for x in Path(args.states).read_text().splitlines()
              if x.strip()]
    if args.max_states:
        states = states[:args.max_states]
    tasks = {int(t["index"]): t for t in
             json.loads(Path(args.tasks_json).read_text())}
    for t in tasks.values():
        t.setdefault("episode_id", f"train:{t.get('index', -1)}")
    pool = load_pool("stage14r", args.device)
    env, cfg = oc.build_env(args.device, pool)
    t_start = time.time()
    done_states = {int(p.stem.split("_")[1]) for p in (out / "states").glob("state_*.json")}
    for si, s in enumerate(states):
        if si in done_states:
            continue
        task = tasks[int(s["task_index"])]
        ref = s["ref_policy"]
        target = int(s["step"])
        rows = []
        # reference branch
        b = branch_once(env, pool, task, ref, target, {"kind": "ref"})
        if b is None:
            continue
        rows.append(b)
        ref_out = b
        # layer 1: distinct divergent actions
        acts = s["expert_actions"]
        for a in sorted({int(v) for v in acts.values()}):
            if a == int(s["ref_action"]):
                continue
            b = branch_once(env, pool, task, ref, target,
                            {"kind": "nav", "action": a})
            if b is not None:
                rows.append(b)
        # layer 2: every feasible expert type
        for t in s.get("expert_actions", {}).keys():
            b = branch_once(env, pool, task, ref, target,
                            {"kind": "mec", "type": t})
            if b is not None:
                rows.append(b)
        rec = {"state_id": si, "state": {k: v for k, v in s.items()},
               "reference": ref_out, "branches": rows,
               "collection_reference": {
                   "episode_success": s.get("episode_success")},
               "wall_seconds": round(time.time() - t_start, 1)}
        (out / "states").mkdir(parents=True, exist_ok=True)
        tmp = out / "states" / f"state_{si}.json.tmp"
        tmp.write_text(json.dumps(rec) + "\n")
        tmp.rename(out / "states" / f"state_{si}.json")
        print(f"[{si+1}/{len(states)}] branches={len(rows)} "
              f"ref_success={ref_out['success']}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
