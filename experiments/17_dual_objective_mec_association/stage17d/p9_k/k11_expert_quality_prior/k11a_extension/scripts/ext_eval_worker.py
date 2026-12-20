#!/usr/bin/env python3
"""K11-A Extension closed-loop evaluation worker (continuous non-sharded task order).
Extends K11 worker with RAGA greedy policy (raw Q_SR, fixed 400ms denominator)
and same-state Weighted01 counterfactual audit. Reuses K11/K10 evaluation logic.

Supports:
  * DRL checkpoints for K10-A (K11-C new runs), K11-A, K11-B (state constructors
    in k11_common; frozen predictor/expert pool; deterministic act_p9 explore=False);
  * weighted alpha fixed policies alpha=0.0..1.0 (exact K7-D-SR greedy formula).

History SR is independent per job/checkpoint, empty start, Beta prior mean0.5
weight20, window100, updated after task. K10-A reward via k10_common.K10Reward.
Journal fsync per task; strict resume validation; output dirs isolated.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import k11_common as kc  # noqa: E402
sys.path.insert(0, str(HERE.parent))
import ext_common as ec  # noqa: E402
from k11_metrics import (compute_metrics, lcsr_curve, audit_journal, read_journal,
                         sha256_file)  # noqa: E402
from k10_common import ref_k10a, sr_estimate, D_REF_MS, K10_ALPHA, K10_BETA  # noqa: E402
import k_common as kcenv  # noqa: E402
import train17c as base  # noqa: E402
from updates_p9 import act_p9, make_agents_p9  # noqa: E402
from train_p6 import epsilon  # noqa: E402

ALGO_DISPLAY = {"dqn": "DQN", "ddpg": "DDPG", "td3": "TD3", "sac": "SAC", "ppo": "PPO"}
SINGLE_FIXED_KEYS = ["min_latency", "max_quality_sr", "weighted05_sr"]


def now_bjt():
    return kc.now_bjt()


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def write_json_atomic(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, p)


def append_row_fsync(path, row):
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line); f.flush(); os.fsync(f.fileno())


def normalize_existing_row(r, oi, tasks, strategy, strategy_name, algorithm, variant, ep, sha, alpha):
    t = tasks[oi]
    if int(r.get("order_idx", -1)) != oi:
        raise ValueError(f"journal row {oi} order_idx mismatch")
    if str(r.get("task_id")) != t["episode_id"] or int(r.get("task_index", -1)) != int(t["index"]):
        raise ValueError(f"journal row {oi} task identity mismatch")
    if r.get("strategy") != strategy:
        raise ValueError(f"journal row {oi} strategy mismatch {r.get('strategy')} != {strategy}")
    if (r.get("algorithm") or "") != (algorithm or ""):
        raise ValueError(f"journal row {oi} algorithm mismatch")
    if r.get("variant") != variant:
        raise ValueError(f"journal row {oi} variant mismatch")
    if ep is not None and r.get("checkpoint_episode") != ep:
        raise ValueError(f"journal row {oi} checkpoint episode mismatch")
    if sha is not None and r.get("checkpoint_sha256") != sha:
        raise ValueError(f"journal row {oi} checkpoint sha mismatch")
    if alpha is not None and abs(float(r.get("alpha", -999)) - float(alpha)) > 1e-9:
        raise ValueError(f"journal row {oi} alpha mismatch")


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32), np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def make_env(device):
    pool = kc.load_pool_k11(kc.POOL_VERSION, device)
    env_cfg = base.load_config(str(kc.ENV_CONFIG_PATH))
    env = kcenv.K2Env(base.build_deployment_by_map(), device, pool.models,
                      load_norm_file(kc.NORM_FILE), env_cfg, flops_map=pool.flops,
                      state_e2e_from_pool=True, step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ctx = kcenv.PredictorCtx(device, pool)
    return pool, env_cfg, env, ctx


def build_agent(algo, ck, device):
    cfg = ck["config"]
    ag = make_agents_p9(algo, device, cfg, int(ck["state_dim"]))
    for k, v in ck["policy"].items():
        if k == "log_alpha":
            with torch.no_grad():
                ag["log_alpha"].copy_(v.to(ag["log_alpha"].device))
        elif k in ag:
            ag[k].load_state_dict(v)
    for v in ag.values():
        if isinstance(v, torch.nn.Module):
            v.eval()
            for p in v.parameters():
                p.requires_grad_(False)
    return ag


def expert_counts(env):
    ex = {k: 0 for k in kcenv.TYPES}
    for i, v in enumerate(env.model_selection):
        ex[env.nodes[i]["model_type"]] += int(v)
    return ex


def choose_weighted_alpha(rows, feas, prior_values, alpha):
    """Exact K7-D-SR weighted greedy generalized to alpha:
    U=alpha*minmax(Q_SR)+(1-alpha)*(1-minmax(D)); argmax first feasible tie.
    Returns (action, stats)."""
    if not feas:
        return None, {"n_feasible": 0, "no_feasible": 1, "single_feasible": 0,
                      "tie_dmin": 0, "tie_qmax": 0, "mismatch_min_latency": 0,
                      "mismatch_weighted05_ref": 0, "mismatch_max_quality_random_tie": 0}
    def mtype(i):
        return rows[i]["model_type"]
    def dlat(i):
        return float(rows[i]["latency"]["d_coll_ms"])
    q = np.asarray([float(prior_values[mtype(i)]) for i in feas], float)
    d = np.asarray([dlat(i) for i in feas], float)
    qn = ((q - q.min()) / (q.max() - q.min())) if q.max() > q.min() else np.zeros_like(q)
    dn = ((d - d.min()) / (d.max() - d.min())) if d.max() > d.min() else np.zeros_like(d)
    u = alpha * qn + (1.0 - alpha) * (1.0 - dn)
    a = int(feas[int(u.argmax())])
    st = {
        "n_feasible": len(feas), "no_feasible": 0, "single_feasible": 1 if len(feas) == 1 else 0,
        "tie_dmin": int(np.sum(d == d.min())) if len(feas) > 1 else 0,
        "tie_qmax": int(np.sum(q == q.max())) if len(feas) > 1 else 0,
        "mismatch_min_latency": 0, "mismatch_weighted05_ref": 0, "mismatch_max_quality_random_tie": 0,
    }
    # Boundary comparisons on exactly the same candidate set.
    if alpha == 0.0:
        ml = int(min(feas, key=dlat))
        st["mismatch_min_latency"] = int(ml != a)
    if abs(alpha - 0.5) < 1e-12:
        a05 = int(feas[int((0.5 * qn + 0.5 * (1.0 - dn)).argmax())])
        st["mismatch_weighted05_ref"] = int(a05 != a)
    return a, st


_FP_MOD = None

def _get_fp_mod():
    global _FP_MOD
    if _FP_MOD is None:
        fp = kc.K10A_DIR / "scripts/k10a_fixed_policy.py"
        import importlib.util
        spec = importlib.util.spec_from_file_location("k10a_fp_exact", fp)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        _FP_MOD = mod
    return _FP_MOD


def exact_max_quality_sr_choice(rows, feas, prior_values, seed, task_id, decision_step):
    mod = _get_fp_mod()
    return mod.choose_fixed_policy(rows, feas, "max_quality_sr", prior_values=prior_values,
                                   seed=seed, task_id=task_id, decision_step=decision_step)


def eval_one_task_drl(env, env_cfg, reward, ctx, ag, algo, variant, device, task, rng, q_sr, q_f1):
    env.start(task)
    env.clear_cache()
    sr_base = reward.begin_episode()
    hist_before = float(reward.history_sr_raw)
    hist_clipped_before = float(reward.history_sr_clipped)
    hist_len_before = int(reward.history_len)
    percept = env.perceive()
    s, meta = kc.build_state_k11(env, env_cfg, reward, percept, ctx, variant, q_sr, q_f1=q_f1)
    if s.shape[0] != kc.state_dim_for(variant):
        raise RuntimeError(f"expected {kc.state_dim_for(variant)}-d state, got {s.shape}")
    env.prepare(percept)
    ep_r = 0.0; r_lat_sum = 0.0; term_sum = 0.0
    terminal_events = 0; n_service_events = 0; no_feasible_events = 0
    no_feasible_initial = False; no_feasible_after_action = False
    while True:
        fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
        if fm.any():
            a, _logp, _val = act_p9(algo, ag, s, meta["feasible_mec_mask"], device, rng, 1, explore=False)
            if a is not None and not bool(fm[int(a)]):
                raise RuntimeError(f"agent selected infeasible action {a}")
        else:
            a = None
        if a is None:
            no_feasible_events += 1
            t_b = int(env.completed_inference_count)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms)
            n_svc = int(env.completed_inference_count)
            if n_svc != t_b:
                raise RuntimeError("completed_inference_count changed on None step")
            r, rl, term, _c = reward.step(new_d, n_svc, True, bool(env.success))
            ep_r += r; r_lat_sum += rl; term_sum += term; terminal_events += 1
            if n_service_events == 0:
                no_feasible_initial = True
            else:
                no_feasible_after_action = True
            break
        env.prepare(percept)
        prev_d = float(env.cumulative_coll_latency_ms)
        prev_t = int(env.completed_inference_count)
        _rew, done_env, _info = env.step(int(a))
        new_d = float(env.cumulative_coll_latency_ms)
        new_t = int(env.completed_inference_count)
        if new_t != prev_t + 1:
            raise RuntimeError("valid MEC action did not increment service count")
        n_service_events += 1
        r, rl, term, _c = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        ep_r += r; r_lat_sum += rl; term_sum += term
        if done_env:
            terminal_events += 1
            break
        env.clear_cache()
        percept2 = env.perceive()
        s2, meta2 = kc.build_state_k11(env, env_cfg, reward, percept2, ctx, variant, q_sr, q_f1=q_f1)
        if not bool(np.any(np.asarray(meta2["feasible_mec_mask"]) > 0.5)):
            no_feasible_events += 1
            if n_service_events == 0:
                no_feasible_initial = True
            else:
                no_feasible_after_action = True
            t_b = int(env.completed_inference_count)
            env.step(None)
            new_d2 = float(env.cumulative_coll_latency_ms)
            n2 = int(env.completed_inference_count)
            if n2 != t_b:
                raise RuntimeError("completed_inference_count changed on after-action None step")
            r2, rl2, term2, _c2 = reward.step(new_d2, n2, True, bool(env.success))
            ep_r += r2; r_lat_sum += rl2; term_sum += term2; terminal_events += 1
            break
        s, meta, percept = s2, meta2, percept2
    if not bool(env.done):
        raise RuntimeError("episode loop ended without env.done")
    D = float(env.cumulative_coll_latency_ms); T = int(env.completed_inference_count)
    success = bool(env.success)
    if T != n_service_events:
        raise RuntimeError(f"valid service count mismatch: {T} vs {n_service_events}")
    comp = reward.components(D, T, success)
    formula = float(ref_k10a(success, D, T))
    if abs(float(comp["training_reward"]) - formula) > 1e-12:
        raise RuntimeError("K10Reward.components != ref_k10a")
    if abs(ep_r - formula) > 1e-7:
        raise RuntimeError(f"episode reward identity mismatch: {ep_r} vs {formula}")
    if abs((r_lat_sum + term_sum) - ep_r) > 1e-7:
        raise RuntimeError("step reward sum mismatch")
    if terminal_events != 1:
        raise RuntimeError(f"terminal_events != 1: {terminal_events}")
    if T == 0 and abs(ep_r) > 1e-10:
        raise RuntimeError(f"zero-service reward nonzero: {ep_r}")
    reward.end_episode(success)
    hist_after = float(sr_estimate(reward.hist)[0])
    avg_L = (D / T) if T > 0 else None
    return {
        "success": success, "failure": env.failure,
        "termination_reason": env.terminated_reason or env.failure or ("success" if success else "unknown"),
        "navigation_steps": int(env.step_idx),
        "service_attempt_count": int(env.service_attempt_count),
        "valid_mec_service_count": int(T),
        "cumulative_e2e_ms": float(D),
        "avg_single_step_latency_ms": avg_L,
        "actual_episode_reward": float(ep_r),
        "formula_episode_reward": float(comp["training_reward"]),
        "sum_step_rewards": float(r_lat_sum + term_sum),
        "reward_identity_error": float(abs(ep_r - formula)),
        "history_sr_before": float(sr_base),
        "history_sr_clipped_before": float(hist_clipped_before),
        "history_sr_after": float(hist_after),
        "history_len_before": int(hist_len_before),
        "history_len_after": int(len(reward.hist)),
        "no_feasible_mec_count": int(no_feasible_events),
        "no_feasible_initial": bool(no_feasible_initial),
        "no_feasible_after_action": bool(no_feasible_after_action),
        "expert_selection_counts": expert_counts(env),
        "zero_service_task": bool(T == 0),
    }


def eval_one_task_weighted(env, env_cfg, reward, alpha, prior_values, task, seed, variant="K11-D"):
    env.start(task)
    sr_base = reward.begin_episode()
    hist_before = float(reward.history_sr_raw)
    hist_clipped_before = float(reward.history_sr_clipped)
    hist_len_before = int(reward.history_len)
    ep_r = 0.0; r_lat_sum = 0.0; term_sum = 0.0
    terminal_events = 0; n_service_events = 0; no_feasible_events = 0
    decision_step = 0
    bstat = {"n_decisions": 0, "n_feasible_sum": 0, "no_feasible_decisions": 0,
             "single_feasible_decisions": 0, "tie_dmin_decisions": 0, "tie_qmax_decisions": 0,
             "mismatch_min_latency": 0, "mismatch_weighted05_ref": 0,
             "mismatch_max_quality_random_tie": 0, "tie_qmax_random_tie_different": 0}
    while not bool(env.done):
        rows = env.candidate_table()
        feas = [i for i, r in enumerate(rows) if r["feasible"]]
        if not feas:
            no_feasible_events += 1
        a, st = choose_weighted_alpha(rows, feas, prior_values, alpha)
        bstat["n_decisions"] += 1
        bstat["n_feasible_sum"] += len(feas)
        if not feas:
            bstat["no_feasible_decisions"] += 1
        if len(feas) == 1:
            bstat["single_feasible_decisions"] += 1
        if len(feas) > 1:
            if st["tie_dmin"] > 1: bstat["tie_dmin_decisions"] += 1
            if st["tie_qmax"] > 1: bstat["tie_qmax_decisions"] += 1
        bstat["mismatch_min_latency"] += st["mismatch_min_latency"]
        bstat["mismatch_weighted05_ref"] += st["mismatch_weighted05_ref"]
        if alpha == 1.0 and len(feas) > 1 and st["tie_qmax"] > 1:
            # exact random tie choice from Max-Quality-SR rule for this task/step
            mq = exact_max_quality_sr_choice(rows, feas, prior_values, seed,
                                             task["episode_id"], decision_step)
            if int(mq) != int(a):
                bstat["mismatch_max_quality_random_tie"] += 1
                bstat["tie_qmax_random_tie_different"] += 1
        decision_step += 1
        if a is None:
            t_b = int(env.completed_inference_count)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms)
            n_svc = int(env.completed_inference_count)
            if n_svc != t_b:
                raise RuntimeError("completed_inference_count changed on None step")
            r, rl, term, _c = reward.step(new_d, n_svc, True, bool(env.success))
            ep_r += r; r_lat_sum += rl; term_sum += term; terminal_events += 1
            break
        prev_t = int(env.completed_inference_count)
        _rew, done_env, _info = env.step(int(a))
        new_d = float(env.cumulative_coll_latency_ms)
        new_t = int(env.completed_inference_count)
        if new_t != prev_t + 1:
            raise RuntimeError("valid MEC action did not increment service count")
        n_service_events += 1
        r, rl, term, _c = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        ep_r += r; r_lat_sum += rl; term_sum += term
        if done_env:
            terminal_events += 1
            break
    if not bool(env.done):
        raise RuntimeError("weighted episode loop ended without env.done")
    D = float(env.cumulative_coll_latency_ms); T = int(env.completed_inference_count)
    success = bool(env.success)
    if T != n_service_events:
        raise RuntimeError(f"valid service count mismatch: {T} vs {n_service_events}")
    comp = reward.components(D, T, success)
    formula = float(ref_k10a(success, D, T))
    if abs(ep_r - formula) > 1e-7:
        raise RuntimeError(f"episode reward identity mismatch: {ep_r} vs {formula}")
    if abs((r_lat_sum + term_sum) - ep_r) > 1e-7:
        raise RuntimeError("step reward sum mismatch")
    if terminal_events != 1:
        raise RuntimeError("terminal_events != 1")
    reward.end_episode(success)
    hist_after = float(sr_estimate(reward.hist)[0])
    avg_L = (D / T) if T > 0 else None
    return {
        "success": success, "failure": env.failure,
        "termination_reason": env.terminated_reason or env.failure or ("success" if success else "unknown"),
        "navigation_steps": int(env.step_idx),
        "service_attempt_count": int(env.service_attempt_count),
        "valid_mec_service_count": int(T),
        "cumulative_e2e_ms": float(D),
        "avg_single_step_latency_ms": avg_L,
        "actual_episode_reward": float(ep_r),
        "formula_episode_reward": float(comp["training_reward"]),
        "sum_step_rewards": float(r_lat_sum + term_sum),
        "reward_identity_error": float(abs(ep_r - formula)),
        "history_sr_before": float(sr_base),
        "history_sr_clipped_before": float(hist_clipped_before),
        "history_sr_after": float(hist_after),
        "history_len_before": int(hist_len_before),
        "history_len_after": int(len(reward.hist)),
        "no_feasible_mec_count": int(no_feasible_events),
        "no_feasible_initial": bool(no_feasible_events > 0 and n_service_events == 0),
        "no_feasible_after_action": bool(no_feasible_events > 0 and n_service_events > 0),
        "expert_selection_counts": expert_counts(env),
        "zero_service_task": bool(T == 0),
        "boundary_audit": bstat,
    }


def eval_one_task_raga(env, env_cfg, reward, prior_values, task, seed=42):
    """RAGA greedy association per decision step: U=0.1*Q_SR+0.9*(1-D/400).
    Raw expert closed-loop SR probability, raw d_coll_ms ms, fixed 400 ms
    denominator, deterministic first feasible tie. No min-max normalization,
    no history DRL SR, no final success info. Weighted01 counterfactual is
    computed on the exact same candidate table state without acting on it."""
    env.start(task)
    sr_base = reward.begin_episode()
    hist_before = float(reward.history_sr_raw)
    hist_clipped_before = float(reward.history_sr_clipped)
    hist_len_before = int(reward.history_len)
    ep_r = 0.0; r_lat_sum = 0.0; term_sum = 0.0
    terminal_events = 0; n_service_events = 0; no_feasible_events = 0
    decision_step = 0
    bstat = {"n_decisions": 0, "n_feasible_sum": 0, "no_feasible_decisions": 0,
             "single_feasible_decisions": 0, "tie_utility_decisions": 0,
             "mismatch_weighted01": 0, "counterfactual_weighted01_none": 0,
             "counterfactual_weighted01_same_action": 0,
             "counterfactual_weighted01_same_model_type": 0,
             "counterfactual_weighted01_diff_model_type": 0,
             "chosen_q_sr_sum": 0.0, "chosen_d_coll_ms_sum": 0.0,
             "chosen_utility_sum": 0.0}
    chosen_models = {k: 0 for k in kcenv.TYPES}
    while not bool(env.done):
        rows = env.candidate_table()
        feas = [i for i, r in enumerate(rows) if r["feasible"]]
        if not feas:
            no_feasible_events += 1
        a, st = ec.choose_raga(rows, feas, prior_values)
        bstat["n_decisions"] += 1
        bstat["n_feasible_sum"] += len(feas)
        if not feas:
            bstat["no_feasible_decisions"] += 1
        if len(feas) == 1:
            bstat["single_feasible_decisions"] += 1
        if st["tie_utility"] > 1:
            bstat["tie_utility_decisions"] += 1
        if st["mismatch_weighted01"]:
            bstat["mismatch_weighted01"] += 1
        w01 = st["counterfactual_weighted01_action"]
        if w01 is None:
            bstat["counterfactual_weighted01_none"] += 1
        else:
            if int(w01) == int(a) if a is not None else False:
                bstat["counterfactual_weighted01_same_action"] += 1
            else:
                if a is not None:
                    bstat["counterfactual_weighted01_diff_model_type"] += int(rows[int(w01)]["model_type"] != rows[int(a)]["model_type"])
                    bstat["counterfactual_weighted01_same_model_type"] += int(rows[int(w01)]["model_type"] == rows[int(a)]["model_type"])
        if a is not None:
            chosen_models[rows[int(a)]["model_type"]] += 1
            bstat["chosen_q_sr_sum"] += float(st["chosen_q_sr"])
            bstat["chosen_d_coll_ms_sum"] += float(st["chosen_d_coll_ms"])
            bstat["chosen_utility_sum"] += float(st["chosen_utility"])
        decision_step += 1
        if a is None:
            t_b = int(env.completed_inference_count)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms)
            n_svc = int(env.completed_inference_count)
            if n_svc != t_b:
                raise RuntimeError("completed_inference_count changed on None step")
            r, rl, term, _c = reward.step(new_d, n_svc, True, bool(env.success))
            ep_r += r; r_lat_sum += rl; term_sum += term; terminal_events += 1
            break
        prev_t = int(env.completed_inference_count)
        _rew, done_env, _info = env.step(int(a))
        new_d = float(env.cumulative_coll_latency_ms)
        new_t = int(env.completed_inference_count)
        if new_t != prev_t + 1:
            raise RuntimeError("valid MEC action did not increment service count")
        n_service_events += 1
        r, rl, term, _c = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        ep_r += r; r_lat_sum += rl; term_sum += term
        if done_env:
            terminal_events += 1
            break
    if not bool(env.done):
        raise RuntimeError("raga episode loop ended without env.done")
    D = float(env.cumulative_coll_latency_ms); T = int(env.completed_inference_count)
    success = bool(env.success)
    if T != n_service_events:
        raise RuntimeError(f"valid service count mismatch: {T} vs {n_service_events}")
    comp = reward.components(D, T, success)
    formula = float(ref_k10a(success, D, T))
    if abs(float(comp["training_reward"]) - formula) > 1e-12:
        raise RuntimeError("K10Reward.components != ref_k10a")
    if abs(ep_r - formula) > 1e-7:
        raise RuntimeError(f"episode reward identity mismatch: {ep_r} vs {formula}")
    if abs((r_lat_sum + term_sum) - ep_r) > 1e-7:
        raise RuntimeError("step reward sum mismatch")
    if terminal_events != 1:
        raise RuntimeError("terminal_events != 1")
    if T == 0 and abs(ep_r) > 1e-10:
        raise RuntimeError(f"zero-service reward nonzero: {ep_r}")
    reward.end_episode(success)
    hist_after = float(sr_estimate(reward.hist)[0])
    avg_L = (D / T) if T > 0 else None
    nd = max(1, bstat["n_decisions"])
    return {
        "success": success, "failure": env.failure,
        "termination_reason": env.terminated_reason or env.failure or ("success" if success else "unknown"),
        "navigation_steps": int(env.step_idx),
        "service_attempt_count": int(env.service_attempt_count),
        "valid_mec_service_count": int(T),
        "cumulative_e2e_ms": float(D),
        "avg_single_step_latency_ms": avg_L,
        "actual_episode_reward": float(ep_r),
        "formula_episode_reward": float(comp["training_reward"]),
        "sum_step_rewards": float(r_lat_sum + term_sum),
        "reward_identity_error": float(abs(ep_r - formula)),
        "history_sr_before": float(sr_base),
        "history_sr_clipped_before": float(hist_clipped_before),
        "history_sr_after": float(hist_after),
        "history_len_before": int(hist_len_before),
        "history_len_after": int(len(reward.hist)),
        "no_feasible_mec_count": int(no_feasible_events),
        "no_feasible_initial": bool(no_feasible_events > 0 and n_service_events == 0),
        "no_feasible_after_action": bool(no_feasible_events > 0 and n_service_events > 0),
        "expert_selection_counts": expert_counts(env),
        "raga_decision_model_type_counts": chosen_models,
        "zero_service_task": bool(T == 0),
        "raga_counterfactual_weighted01_mismatch": int(bstat["mismatch_weighted01"]),
        "raga_counterfactual_weighted01_mismatch_rate": float(bstat["mismatch_weighted01"] / nd),
        "raga_decision_steps": int(bstat["n_decisions"]),
        "boundary_audit": bstat,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev300", "val_seen"], required=True)
    ap.add_argument("--kind", choices=["drl", "weighted", "raga"], required=True)
    ap.add_argument("--variant", choices=["K10-A", "K11-A", "K11-B", "K11-A-EXT"], default="K11-A")
    ap.add_argument("--algorithm", default="")
    ap.add_argument("--episode", type=int, default=None)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--checkpoint-sha256", default="")
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--job-id", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tasks", type=int, default=0)
    args = ap.parse_args()

    split = args.split
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    lockf = open(out / "worker.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"ANOTHER WORKER HOLDS LOCK {out}", flush=True)
        return 3
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tasks, _mpath, manifest_sha = kc.load_tasks(split)
    ids_sha = hashlib.sha256("\n".join(str(t["episode_id"]) for t in tasks).encode()).hexdigest()
    if args.max_tasks:
        tasks = tasks[:args.max_tasks]
    is_weighted = (args.kind == "weighted")
    is_raga = (args.kind == "raga")
    if is_weighted:
        if args.alpha is None or abs(args.alpha * 10 - round(args.alpha * 10)) > 1e-9 or not (0.0 <= args.alpha <= 1.0):
            raise SystemExit("weighted requires alpha in {0.0,0.1,...,1.0}")
        alpha = round(float(args.alpha), 1)
        tag = f"{alpha:.1f}"
        strategy = f"weighted_alpha_{tag}"
        strategy_name = f"Weighted-SR alpha={tag}"
        algorithm = ""
        variant = "K11-D"
        ep = None; ck_path = None; ck_sha = None
        seed_for_tie = args.seed
    elif is_raga:
        alpha = None
        strategy = "raga"
        strategy_name = "RAGA (Reward-Aligned Greedy Association)"
        algorithm = ""
        variant = "K11-A-EXT"
        ep = None; ck_path = None; ck_sha = None
        seed_for_tie = None
    else:
        algorithm = args.algorithm
        if algorithm not in ALGO_DISPLAY:
            raise SystemExit(f"unknown algorithm {algorithm}")
        variant = args.variant
        if args.episode is None:
            raise SystemExit("--episode required for drl")
        ep = int(args.episode)
        if args.checkpoint:
            ck_path = Path(args.checkpoint)
        elif variant == "K10-A":
            ck_path = Path("/data/citynav_mec/runs/p9_k/k10/K10-A") / f"D_{algorithm}/stage_{ep}.pt"
        else:
            ck_path = kc.SERVER_RUN_ROOT / variant / f"D_{algorithm}" / f"stage_{ep}.pt"
        ck_sha = sha256_file(ck_path) if ck_path.exists() else None
        if ck_sha is None:
            raise SystemExit(f"checkpoint not found: {ck_path}")
        if args.checkpoint_sha256 and args.checkpoint_sha256 != ck_sha:
            raise SystemExit(f"checkpoint sha mismatch: {ck_sha} != {args.checkpoint_sha256}")
        strategy = algorithm
        strategy_name = ALGO_DISPLAY[algorithm]
        alpha = None
        seed_for_tie = None
    if not args.job_id:
        if is_weighted:
            args.job_id = f"{split}:weighted_alpha_{alpha:.1f}"
        elif is_raga:
            args.job_id = f"{split}:raga"
        else:
            args.job_id = f"{split}:{variant}:{algorithm}:ep{ep}"

    jp = out / "journal.jsonl"; state_p = out / "state.json"; done_p = out / "DONE"
    # If DONE exists, validate and skip.
    if done_p.exists() and not args.max_tasks:
        rows = read_journal(jp)
        aud = audit_journal(rows, tasks, split, expect_checkpoint_episode=ep, expect_checkpoint_sha256=ck_sha)
        if aud["audit_pass"]:
            print(f"ALREADY_DONE {args.job_id} n={len(rows)}", flush=True)
            return 0
        done_p.unlink()

    rows = read_journal(jp, drop_partial=True)
    if len(rows) > len(tasks):
        raise SystemExit(f"journal rows {len(rows)} > tasks {len(tasks)}")
    hist = deque(maxlen=100)
    for i, r in enumerate(rows):
        normalize_existing_row(r, i, tasks, strategy, strategy_name, algorithm, variant, ep, ck_sha, alpha)
        if not bool(r["success"]) and int(r["valid_mec_service_count"]) <= 0 and abs(float(r["actual_episode_reward"])) > 1e-10:
            raise SystemExit(f"invalid prior zero-service row {i}")
        exp_before = float(sr_estimate(hist)[0])
        if abs(float(r.get("history_sr_before", exp_before)) - exp_before) > 1e-9:
            raise SystemExit(f"prior history_sr_before mismatch at row {i}")
        hist.append(1 if bool(r["success"]) else 0)
        exp_after = float(sr_estimate(hist)[0])
        if abs(float(r.get("history_sr_after", exp_after)) - exp_after) > 1e-9:
            raise SystemExit(f"prior history_sr_after mismatch at row {i}")
    start = len(rows)
    if start == len(tasks):
        aud = audit_journal(rows, tasks, split, expect_checkpoint_episode=ep, expect_checkpoint_sha256=ck_sha)
        if not aud["audit_pass"]:
            raise SystemExit(f"complete journal failed audit: {aud['errors'][:10]}")
        write_json_atomic(out / "complete.json", {
            "job_id": args.job_id, "split": split, "kind": args.kind, "variant": variant,
            "strategy": strategy, "strategy_name": strategy_name, "algorithm": algorithm or None,
            "checkpoint_episode": ep, "checkpoint_sha256": ck_sha, "alpha": alpha,
            "n_rows": len(rows), "audit_pass": True, "metrics": aud["metrics"], "finished_at": now_bjt()})
        done_p.write_text("ok\n")
        print(f"ALREADY_COMPLETE {args.job_id} n={len(rows)}", flush=True)
        return 0

    meta = {
        "job_id": args.job_id, "split": split, "kind": args.kind, "variant": variant,
        "strategy": strategy, "strategy_name": strategy_name, "algorithm": algorithm or None,
        "checkpoint_episode": ep, "checkpoint_path": str(ck_path) if ck_path else None,
        "checkpoint_sha256": ck_sha, "alpha": alpha, "device": args.device, "seed": args.seed,
        "manifest_sha256": manifest_sha, "task_ids_sha256": ids_sha, "n_tasks_expected": len(tasks),
        "max_tasks_smoke": args.max_tasks or None,
        "reward": {"config_name": "K10-A", "alpha": K10_ALPHA, "beta": K10_BETA,
                   "lambda_hist": 0.0, "d_ref_ms": D_REF_MS, "gamma": 1.0},
        "started_or_resumed_at": now_bjt(),
    }
    rmp = out / "run_meta.json"
    if not rmp.exists():
        write_json_atomic(rmp, meta)
    else:
        old = json.loads(rmp.read_text())
        for k in ("split", "strategy", "checkpoint_sha256", "variant", "n_tasks_expected"):
            if str(old.get(k)) != str(meta.get(k)):
                raise SystemExit(f"run_meta mismatch {k}: {old.get(k)} vs {meta.get(k)}")

    t0 = time.time()
    pool, env_cfg, env, ctx = make_env(args.device)
    qtab = kc.load_expert_quality_tables()
    q_sr = qtab["q_sr"]; q_f1 = qtab["q_f1"]
    ag = None; prior_values = None
    if not is_weighted and not is_raga:
        ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
        pred_sha = dict(ctx.sha)
        if variant == "K10-A":
            if not ck.get("k10") or ck.get("k10_config") != "K10-A" or ck.get("algorithm") != algorithm:
                raise SystemExit("checkpoint is not K10-A matching algorithm")
            if int(ck.get("state_dim", -1)) != 159:
                raise SystemExit("K10-A checkpoint state_dim != 159")
        else:
            if not ck.get("k11") or ck.get("k11_variant") != variant or ck.get("k10") is True:
                raise SystemExit(f"checkpoint not valid K11 {variant} checkpoint")
            if ck.get("k11a_extension") is not True:
                raise SystemExit("K11-A extension worker requires k11a_extension=True checkpoint")
            if ck.get("algorithm") != algorithm:
                raise SystemExit("K11 checkpoint algorithm mismatch")
            if int(ck.get("state_dim", -1)) != kc.state_dim_for(variant):
                raise SystemExit("K11 checkpoint state_dim mismatch")
            if ck.get("state_mode") != "pred":
                raise SystemExit("K11 checkpoint state_mode must be pred")
        if ck.get("predictor_sha") and ck.get("predictor_sha") != pred_sha:
            raise SystemExit(f"predictor SHA mismatch: {ck.get('predictor_sha')} vs {pred_sha}")
        ag = build_agent(algorithm, ck, args.device)
        del ck
        torch.cuda.empty_cache()
    else:
        prior_values = {kk: float(v) for kk, v in zip(kc.EXPERT_ORDER, q_sr)}

    reward = kc.make_k11_reward()
    reward.hist.clear(); reward.hist.extend(list(hist))
    print(f"WORKER_START job={args.job_id} split={split} kind={args.kind} variant={variant} "
          f"strategy={strategy_name} ep={ep} alpha={alpha} start={start}/{len(tasks)} "
          f"device={args.device} load_sec={time.time()-t0:.1f}", flush=True)
    tloop = time.time(); n_new = 0
    for oi in range(start, len(tasks)):
        task = tasks[oi]
        if is_weighted:
            res = eval_one_task_weighted(env, env_cfg, reward, alpha, prior_values, task, seed_for_tie)
        elif is_raga:
            res = eval_one_task_raga(env, env_cfg, reward, prior_values, task, seed=args.seed)
        else:
            res = eval_one_task_drl(env, env_cfg, reward, ctx, ag, algorithm, variant, args.device, task, rng, q_sr, q_f1)
        row = {
            "split": split, "kind": args.kind, "variant": variant,
            "algorithm": algorithm or "", "strategy": strategy, "strategy_name": strategy_name,
            "checkpoint_episode": ep, "checkpoint_sha256": ck_sha, "alpha": alpha,
            "task_index": int(task["index"]), "task_id": task["episode_id"], "order_idx": int(oi),
            "map": task["map"], **res,
            "result_source": ("k11d_new_continuous_weighted_alpha" if is_weighted else
                              ("k11a_extension_raga_new_continuous" if is_raga else
                               ("k11c_new_continuous_closed_loop" if variant == "K10-A" else
                                f"k11a_extension_{variant.lower()}_{algorithm}_new_continuous"))),
            "reused_from": None, "timestamp": time.time(),
        }
        required = ["split", "task_index", "task_id", "order_idx", "success", "termination_reason",
                    "navigation_steps", "valid_mec_service_count", "cumulative_e2e_ms",
                    "avg_single_step_latency_ms", "actual_episode_reward", "formula_episode_reward",
                    "sum_step_rewards", "reward_identity_error", "history_sr_before", "history_sr_after",
                    "no_feasible_mec_count", "expert_selection_counts", "variant", "strategy"]
        miss = [k for k in required if k not in row]
        if miss:
            raise RuntimeError(f"missing required fields: {miss}")
        append_row_fsync(jp, row)
        rows.append(row); n_new += 1
        state_obj = {
            "job_id": args.job_id, "split": split, "kind": args.kind, "variant": variant,
            "strategy": strategy, "strategy_name": strategy_name, "algorithm": algorithm or None,
            "checkpoint_episode": ep, "checkpoint_sha256": ck_sha, "alpha": alpha,
            "completed_tasks": len(rows),
            "next_task_index": int(tasks[oi + 1]["index"]) if oi + 1 < len(tasks) else None,
            "next_task_id": tasks[oi + 1]["episode_id"] if oi + 1 < len(tasks) else None,
            "history_len": int(len(reward.hist)),
            "history_sr_next_raw": float(sr_estimate(reward.hist)[0]),
            "rng_state": _jsonable(rng.bit_generator.state),
            "task_order_manifest_sha256": manifest_sha, "task_ids_sha256": ids_sha,
            "last_completed_task_id": task["episode_id"], "last_update_time": time.time(),
            "updated_at": now_bjt(), "done": len(rows) == len(tasks),
        }
        write_json_atomic(state_p, state_obj)
        if n_new % 10 == 0 or oi + 1 == len(tasks):
            elapsed = time.time() - tloop
            rate = n_new / max(elapsed, 1e-9)
            eta = (len(tasks) - oi - 1) / max(rate, 1e-9)
            print(f"[{split}/{strategy_name}/{variant}/ep{ep}/a{alpha}] {oi+1}/{len(tasks)} "
                  f"rate={rate*60:.2f}/min eta={eta/60:.1f}min last={task['episode_id']}", flush=True)

    aud = audit_journal(rows, tasks, split, expect_checkpoint_episode=ep, expect_checkpoint_sha256=ck_sha)
    if not aud["audit_pass"]:
        raise SystemExit(f"final journal audit FAILED: {aud['errors'][:10]}")
    boundary_totals = {}
    if is_weighted or is_raga:
        for r in rows:
            ba = r.get("boundary_audit") or {}
            for kk, vv in ba.items():
                if isinstance(vv, (int, float)):
                    boundary_totals[kk] = boundary_totals.get(kk, 0) + vv
    comp = {
        "job_id": args.job_id, "split": split, "kind": args.kind, "variant": variant,
        "strategy": strategy, "strategy_name": strategy_name, "algorithm": algorithm or None,
        "checkpoint_episode": ep, "checkpoint_sha256": ck_sha, "alpha": alpha,
        "n_rows": len(rows), "audit_pass": True, "metrics": aud["metrics"],
        "boundary_audit_totals": boundary_totals,
        "max_reward_error": aud["max_reward_error"], "max_step_reward_error": aud["max_step_reward_error"],
        "max_history_before_error": aud["max_history_before_error"],
        "max_history_after_error": aud["max_history_after_error"],
        "finished_at": now_bjt(), "elapsed_sec": time.time() - tloop,
    }
    write_json_atomic(out / "complete.json", comp)
    done_p.write_text("ok\n")
    print(f"DONE_EVAL job={args.job_id} n={len(rows)} metrics={json.dumps(aud['metrics'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
