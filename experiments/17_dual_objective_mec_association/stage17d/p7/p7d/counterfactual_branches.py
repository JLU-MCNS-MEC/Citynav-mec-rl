#!/usr/bin/env python3
"""P7-D counterfactual branches on states where the five experts disagree.

For each divergent recorded state, replay the deterministic Max-Quality
trajectory to the exact pre-decision state, force one expert node, then
continue with the same Max-Quality reference association policy.  Compare
5/10-step positions, final success, remaining steps and cumulative delay.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
for p in [HERE,
          REPO / "experiments/17_dual_objective_mec_association/stage17c",
          REPO / "experiments/17_dual_objective_mec_association/src",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p6",
          REPO / "experiments/16_cumulative_e2e_association/p1",
          REPO / "experiments/12_hetero_mec_association/scripts"]:
    sys.path.insert(0, str(p))

import train17c as base  # noqa: E402
from tasks_p6 import splits  # noqa: E402

TYPES = ["small", "medium", "ts", "tm", "large"]


def nodes_of(env):
    out = {}
    for key in TYPES:
        for i, n in enumerate(env.nodes):
            if n["model_type"] == key:
                out[key] = i
                break
    return out


def maxq_node(env, pool):
    rows = env.candidate_table()
    feas = [i for i, r in enumerate(rows) if r["feasible"]]
    if not feas:
        return None
    return max(feas, key=lambda i: (pool.quality[rows[i]["model_type"]],
                                    -rows[i]["latency"]["d_coll_ms"]))


def replay(env, pool, task, target_step):
    env.start(task)
    while env.step_idx < target_step:
        a = maxq_node(env, pool)
        _, done, _ = env.step(a)
        if done:
            return None
    return np.asarray(env.pos, np.float64).copy()


def run_branch(env, pool, task, target_step, node, horizon=10):
    if replay(env, pool, task, target_step) is None:
        return None
    if node is None:
        node = maxq_node(env, pool)
    _, done, _ = env.step(node)
    positions = [np.asarray(env.pos, np.float64).copy()]
    steps = 0
    while not done and steps < 200:
        a = maxq_node(env, pool)
        _, done, _ = env.step(a)
        steps += 1
        if steps <= horizon:
            positions.append(np.asarray(env.pos, np.float64).copy())
    return {"success": bool(env.success), "steps": int(env.step_idx),
            "d_sum_ms": float(env.cumulative_coll_latency_ms),
            "positions": positions}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=str(HERE / "runs/max_quality/states.jsonl"))
    ap.add_argument("--max-states", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    states = [json.loads(x) for x in Path(args.states).read_text().splitlines()
              if x.strip()]
    div = []
    for s in states:
        acts = [s["expert_actions"][k] for k in TYPES]
        if len(set(acts)) > 1:
            div.append(s)
        if len(div) >= args.max_states:
            break
    pool = base.load_pool("p4", args.device)
    cfg = base.load_config(str(REPO / "experiments/17_dual_objective_mec_association/configs/default.json"))
    env = base.EpisodeEnv17(base.build_deployment_by_map(), args.device,
                            pool.models, base.load_norm(), cfg,
                            flops_map=pool.flops, state_e2e_from_pool=True,
                            step_cap=cfg.max_steps)
    all_tasks = {int(t["index"]): t for t in splits()["train"]}
    rows = []
    for si, s in enumerate(div):
        task = all_tasks[int(s["task_index"])]
        target = int(s["step"]) - 1
        env.start(task)
        nodes = nodes_of(env)
        ref = run_branch(env, pool, task, target, None)
        if ref is None:
            continue
        ref_pos = ref["positions"]
        for key in TYPES:
            b = run_branch(env, pool, task, target, nodes[key])
            if b is None:
                continue
            def dist(k):
                if len(b["positions"]) > k and len(ref_pos) > k:
                    return float(np.linalg.norm(b["positions"][k] - ref_pos[k]))
                return None
            rows.append({
                "state_index": si, "task_index": int(s["task_index"]),
                "target_step": target, "expert": key,
                "expert_action": int(s["expert_actions"][key]),
                "success": b["success"], "steps": b["steps"],
                "d_sum_ms": b["d_sum_ms"],
                "ref_success": ref["success"], "ref_steps": ref["steps"],
                "ref_d_sum_ms": ref["d_sum_ms"],
                "pos_diff_5": dist(5), "pos_diff_10": dist(10),
            })
        print(f"state {si+1}/{len(div)} task={task['index']} step={target}",
              flush=True)
    (out / "branches.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n")
    # summary
    by_state = {}
    for r in rows:
        by_state.setdefault(r["state_index"], []).append(r)
    changed_success = sum(1 for rs in by_state.values()
                          if len({r["success"] for r in rs}) > 1)
    changed_steps = sum(1 for rs in by_state.values()
                        if len({r["steps"] for r in rs}) > 1)
    diffs5 = [r["pos_diff_5"] for r in rows if r["pos_diff_5"] is not None]
    diffs10 = [r["pos_diff_10"] for r in rows if r["pos_diff_10"] is not None]
    summary = {
        "n_divergent_states": len(by_state), "n_branches": len(rows),
        "states_with_success_change": changed_success,
        "states_with_step_change": changed_steps,
        "success_change_rate": changed_success / max(len(by_state), 1),
        "step_change_rate": changed_steps / max(len(by_state), 1),
        "mean_pos_diff_5": float(np.mean(diffs5)) if diffs5 else None,
        "mean_pos_diff_10": float(np.mean(diffs10)) if diffs10 else None,
        "by_expert": {k: {"success_rate": float(np.mean([r["success"] for r in rows if r["expert"] == k])),
                          "mean_steps": float(np.mean([r["steps"] for r in rows if r["expert"] == k])),
                          "mean_delay": float(np.mean([r["d_sum_ms"] for r in rows if r["expert"] == k]))}
                      for k in TYPES if any(r["expert"] == k for r in rows)},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
