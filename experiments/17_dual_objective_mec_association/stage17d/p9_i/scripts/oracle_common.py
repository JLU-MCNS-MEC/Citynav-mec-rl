#!/usr/bin/env python3
"""P9-I action-consistent oracle: shared env, episode runner and metrics.

The oracle is implemented as a thin cache over EpisodeEnv17: each decision
step runs perception once and queries every feasible expert type (<=5
forwards); step() then reuses exactly that percept and the cached decision,
so belief/history bookkeeping is identical to the stock env (no double
perception update).

Two modes:
  replay : execute the reference policy's trajectory; the oracle choice is a
           counterfactual (strictly paired per-state latency saving).
  closed : execute the oracle's MEC choice; its expert action is equal to the
           reference action by construction, so the navigation trajectory
           should match the reference one except where energy feasibility
           diverges.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CITYNAV_DATA",
                      "/data/citynav_mec/datasets/citynav_data")

import numpy as np

HERE = Path(__file__).resolve().parent
P9I = HERE.parent
STAGE17D = P9I.parent
ASSOC = STAGE17D.parent
REPO = ASSOC.parents[1]
P9G = STAGE17D / "p9_g_revised"
for p in [ASSOC / "src", ASSOC / "stage17c", ASSOC / "stage17d",
          REPO / "experiments/16_cumulative_e2e_association/p1",
          REPO / "experiments/12_hetero_mec_association/scripts",
          REPO / "experiments/14_mec_expert_retraining",
          REPO / "experiments/11_teacher_geometry_ablation/11B_transformer_m_v4/scripts",
          P9G / "scripts"]:
    sys.path.insert(0, str(p))

import eval_p9g_revised as ev                        # noqa: E402
from config17 import load_config                     # noqa: E402
from env16 import build_deployment_by_map            # noqa: E402
from env17 import EpisodeEnv17                       # noqa: E402
from pool17 import KEYS, load_pool                   # noqa: E402
from logger17 import episode_record                  # noqa: E402

NORM = "/data/citynav_mec/features/normalization_statistics_stage14_retrain.json"
MANIFEST = REPO / "experiments/06_closed_loop_success_rate/results/seed42/manifest.json"
STEP_CAP = 200


class OracleEnv17(EpisodeEnv17):
    """EpisodeEnv17 with a one-step perception/decision cache.

    ``prepare(percept, actions)`` must be called after ``perceive()`` and the
    per-type ``decide()`` queries; the following ``step()`` reuses both.
    """

    _cache = None

    def clear_cache(self):
        self._cache = None

    def prepare(self, percept, actions):
        self._cache = {"percept": percept,
                       "actions": {str(k): int(v) for k, v in actions.items()}}

    def perceive(self):
        if self._cache is not None:
            return self._cache["percept"]
        return super().perceive()

    def decide(self, node, percept):
        if self._cache is not None:
            mtype = self.metrics()[int(node)].node["model_type"]
            return {"nav_action": int(self._cache["actions"][mtype]),
                    "logits": None}
        return super().decide(node, percept)


def build_env(device, pool):
    cfg = load_config(ASSOC / "configs/default.json")
    env = OracleEnv17(build_deployment_by_map(), device, pool.models,
                      ev.load_norm_file(NORM), cfg, flops_map=pool.flops,
                      state_e2e_from_pool=True, step_cap=STEP_CAP)
    return env, cfg


def load_oracle_tasks(tasks_json="", limit=0, shard=0, num_shards=1):
    """Training-task JSON or val-seen manifest selection (same as ev)."""
    if tasks_json:
        tasks = ev.load_dev_tasks(tasks_json, limit)
    else:
        tasks = ev.load_tasks("", limit)
    if num_shards > 1:
        tasks = tasks[shard::num_shards]
    return tasks


def _traj_key(step, pos, yaw, action):
    return f"{step}|{pos[0]:.6f}|{pos[1]:.6f}|{yaw:.6f}|{action}"


def _hash_lines(lines):
    h = hashlib.sha256()
    for x in lines:
        h.update((x + "\n").encode())
    return h.hexdigest()


def run_episode(env, task, ref_policy, pool, cfg, mode, sr_base=0.5):
    """Run one episode; returns (episode_dict, step_records)."""
    assert mode in ("replay", "closed")
    env.start(task)
    env.clear_cache()
    rows = []
    step_t0 = time.time()

    while not env.done:
        table = env.candidate_table()
        feas = [i for i, r in enumerate(table) if r["feasible"]]
        pre_pos = np.asarray(env.pos, np.float64).copy()
        pre_yaw = float(env.yaw)
        step = int(env.step_idx)

        if not feas:
            env.step(None)
            rows.append({"episode_id": task["episode_id"], "step": step,
                         "ref_policy": ref_policy, "mode": mode,
                         "n_feasible": 0, "pos_x": float(pre_pos[0]),
                         "pos_y": float(pre_pos[1]), "yaw": pre_yaw})
            break

        ref_node = ev.choose_fixed(table, feas, pool, ref_policy)
        if ref_node is None:
            env.step(None)
            break
        mtypes = [r["model_type"] for r in table]
        d = [float(r["latency"]["d_coll_ms"]) for r in table]
        min_d = min(d[i] for i in feas)

        percept = env.perceive()
        feas_types = sorted({mtypes[i] for i in feas}, key=KEYS.index)
        acts = {}
        type_lat = {}
        for t in feas_types:
            rep = min((i for i in feas if mtypes[i] == t), key=lambda i: d[i])
            acts[t] = int(env.decide(rep, percept)["nav_action"])
            type_lat[t] = float(d[rep])

        ref_type = mtypes[ref_node]
        u_ref = acts[ref_type]
        consistent = [i for i in feas if acts[mtypes[i]] == u_ref]
        # deterministic tie-break: lowest latency, then node index
        or_node = min(consistent, key=lambda i: (d[i], i))
        or_type = mtypes[or_node]
        or_act = acts[or_type]
        or_d = d[or_node]
        if or_d > d[ref_node] + 1e-9:
            raise RuntimeError(
                f"oracle latency inversion: {or_d} > {d[ref_node]} "
                f"(task {task.get('episode_id')} step {step})")

        exec_node = ref_node if mode == "replay" else or_node
        exec_type = mtypes[exec_node]
        exec_act = acts[exec_type]
        if mode == "closed" and exec_act != u_ref:
            raise RuntimeError("closed-loop oracle action != reference action")

        env.prepare(percept, acts)
        _, done, info = env.step(exec_node)
        env.clear_cache()
        if int(info.get("nav_action", -1)) != exec_act:
            raise RuntimeError(
                f"executed nav action {info.get('nav_action')} != cached {exec_act}")

        rows.append({
            "episode_id": task["episode_id"], "step": step,
            "ref_policy": ref_policy, "mode": mode,
            "n_feasible": len(feas), "n_types": len(feas_types),
            "pos_x": float(pre_pos[0]), "pos_y": float(pre_pos[1]),
            "yaw": pre_yaw, "min_d_ms": min_d,
            "ref_node": int(ref_node), "ref_type": ref_type,
            "ref_d_ms": d[ref_node], "ref_action": int(u_ref),
            "or_node": int(or_node), "or_type": or_type,
            "or_d_ms": or_d, "or_action": int(or_act),
            "saved_ms": d[ref_node] - or_d,
            "n_consistent_nodes": len(consistent),
            "n_consistent_types": len({mtypes[i] for i in consistent}),
            "switch_node": int(or_node != ref_node),
            "switch_type": int(or_type != ref_type),
            "expert_actions": acts,
            "type_latency_ms": type_lat,
            "type_latency_spread_ms": (max(type_lat.values())
                                       - min(type_lat.values())),
            "ref_expert_gflops": float(pool.flops[ref_type]),
            "queried_expert_gflops": float(
                sum(pool.flops[t] for t in feas_types)),
            "exec_node": int(exec_node), "exec_action": int(exec_act),
            "energy_remaining_j": float(env.remaining_energy_j),
            "done": bool(done),
        })

    wall = time.time() - step_t0
    rec = dataclasses.asdict(episode_record(env, 0, task, cfg))
    rec.pop("service_latency_components", None)
    target = np.asarray([task["target_x"], task["target_y"]], np.float64)
    start = np.asarray([task["start_x"], task["start_y"]], np.float64)
    svc = max(int(env.service_attempt_count), 1)
    ref_sel = {k: 0 for k in KEYS}
    or_sel = {k: 0 for k in KEYS}
    for r in rows:
        if "ref_type" in r:
            ref_sel[r["ref_type"]] += 1
            or_sel[r["or_type"]] += 1
    d_ref = float(sum(r.get("ref_d_ms", 0.0) for r in rows))
    d_or = float(sum(r.get("or_d_ms", 0.0) for r in rows))
    n_switch = int(sum(r.get("switch_node", 0) for r in rows))
    n_switch_type = int(sum(r.get("switch_type", 0) for r in rows))
    traj = [_traj_key(r["step"], (r["pos_x"], r["pos_y"]), r["yaw"],
                      r.get("exec_action", -1)) for r in rows]

    rec.update({
        "episode_id": task["episode_id"], "map": task["map"],
        "index": int(task.get("index", -1)),
        "mode": mode, "ref_policy": ref_policy,
        "failure": env.failure, "collision": bool(env.collision),
        "out_of_bounds": bool(env.oob),
        "min_dist_m": float(env.min_dist),
        "path_len_m": float(env.n_forward * cfg.forward_m),
        "l_star_m": float(np.linalg.norm(start - target)),
        "d_sum_ms": float(env.cumulative_coll_latency_ms),
        "d_ref_sum_ms": d_ref, "d_or_sum_ms": d_or,
        "delta_d_ms": d_ref - d_or,
        "savings_ratio": (d_ref - d_or) / d_ref if d_ref > 0 else 0.0,
        "mean_step_latency_ms": float(env.cumulative_coll_latency_ms) / svc,
        "latency_regret_mean": (
            float(np.mean([r["ref_d_ms"] - r["min_d_ms"] for r in rows
                           if "ref_d_ms" in r])) if mode == "replay" else
            float(np.mean([r["or_d_ms"] - r["min_d_ms"] for r in rows
                           if "or_d_ms" in r])) if any("or_d_ms" in r for r in rows)
            else None),
        "ref_regret_mean": (
            float(np.mean([r["ref_d_ms"] - r["min_d_ms"] for r in rows
                           if "ref_d_ms" in r]))
            if any("ref_d_ms" in r for r in rows) else None),
        "or_regret_mean": (
            float(np.mean([r["or_d_ms"] - r["min_d_ms"] for r in rows
                           if "or_d_ms" in r]))
            if any("or_d_ms" in r for r in rows) else None),
        "e2e_ms_success": (float(env.cumulative_coll_latency_ms)
                           if env.success else None),
        "energy_j": float(env.cumulative_energy_j),
        "energy_ratio": float(env.cumulative_energy_j)
        / max(env.energy_budget_j, 1e-9),
        "steps": int(env.step_idx),
        "attempts": int(env.service_attempt_count),
        "model_selection": [int(v) for v in env.model_selection],
        "expert_selection": ref_sel if mode == "replay" else or_sel,
        "ref_expert_selection": ref_sel,
        "or_expert_selection": or_sel,
        "n_steps_logged": len(rows),
        "n_switched_node": n_switch,
        "n_switched_type": n_switch_type,
        "switch_node_rate": n_switch / max(len(rows), 1),
        "switch_type_rate": n_switch_type / max(len(rows), 1),
        "mean_consistent_nodes": (
            float(np.mean([r["n_consistent_nodes"] for r in rows]))
            if any("n_consistent_nodes" in r for r in rows) else None),
        "mean_saved_ms": (d_ref - d_or) / max(len(rows), 1),
        "extra_expert_forwards": int(sum(max(0, r.get("n_types", 0) - 1)
                                        for r in rows)),
        "total_expert_forwards": int(sum(r.get("n_types", 0) for r in rows)),
        "ref_expert_gflops": float(sum(r.get("ref_expert_gflops", 0.0)
                                       for r in rows)),
        "queried_expert_gflops": float(sum(r.get("queried_expert_gflops", 0.0)
                                           for r in rows)),
        "traj_hash": _hash_lines(traj),
        "action_seq_hash": _hash_lines(
            [str(r.get("exec_action", -1)) for r in rows]),
        "final_pos_x": float(env.pos[0]), "final_pos_y": float(env.pos[1]),
        "wall_seconds": round(wall, 3),
        "energy_budget_violation_count": int(env.energy_budget_violation_count),
        "deadline_violation_count": int(env.deadline_violation_count),
        "invalid_mec_action_count": int(env.invalid_mec_action_count),
        "sr_base_state": float(sr_base),
    })
    return rec, rows


def episode_summary(rows):
    return ev.summarize(rows)
