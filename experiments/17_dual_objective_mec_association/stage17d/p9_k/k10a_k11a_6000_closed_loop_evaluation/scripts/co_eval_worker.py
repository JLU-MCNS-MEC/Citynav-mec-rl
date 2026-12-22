#!/usr/bin/env python3
"""Unified continuous non-sharded closed-loop evaluation worker for the
K10-A / K11-A seven-algorithm 6000-Episode re-screening.

Supports:
  * DRL jobs (7 strategies x 2 experiments): DQN (new Standard QNet17),
    DDQN (historical original DQN, reused unchanged), Dueling DQN (new
    DuelingQNet17), PPO, SAC, TD3, DDPG;
  * RAGA-F1 fixed greedy policy (new Val-Seen run), identical to RAGA-SR except
    Q vector is raw expert Macro-F1 from the original stage14r pool config.

One process = one job = tasks 0..N-1 in exact manifest order. No task
sharding. Reward is the original K10-A reward (0.1*S + 0.9*(1-L/400)).
Actions are deterministic (exploration off), per-step re-selection from all
feasible MEC candidates. Journal is fsynced per task; resume is strict and
validates task identity, checkpoint SHA, history-SR sequence and reward.
"""
from __future__ import annotations

import argparse
import fcntl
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
from co_common import *  # noqa: E402,F403
from co_common import _jsonable  # noqa: E402
import k10_common  # noqa: E402
import k_common as kcenv  # noqa: E402
import k11_common as k11c  # noqa: E402
import train17c as base  # noqa: E402
from pool17 import load_pool  # noqa: E402
from updates_p9 import act_p9, make_agents_p9  # noqa: E402
import dqn_nets as dn  # noqa: E402
import ext_common as ec  # noqa: E402

os.environ["MEC_POSITIONS_FILE"] = str(DEPLOYMENT_FILE)


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32), np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def make_env(experiment, device):
    if experiment == "K10-A":
        pool = load_pool(POOL_VERSION, device)
    elif experiment == "K11-A":
        pool = k11c.load_pool_k11(POOL_VERSION, device)
    elif experiment == "SHARED":
        # Fixed policies: identical env/pool/tasks for both groups.
        pool = load_pool(POOL_VERSION, device)
    else:
        raise ValueError(experiment)
    env_cfg = base.load_config(str(ENV_CONFIG_PATH))
    env = kcenv.K2Env(base.build_deployment_by_map(), device, pool.models,
                      load_norm_file(NORM_FILE), env_cfg, flops_map=pool.flops,
                      state_e2e_from_pool=True, step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ctx = kcenv.PredictorCtx(device, pool)
    return pool, env_cfg, env, ctx


def expert_counts(env):
    ex = {k: 0 for k in kcenv.TYPES}
    for i, v in enumerate(env.model_selection):
        ex[env.nodes[i]["model_type"]] += int(v)
    return ex


def selected_mec_counts(env):
    return {str(i): int(v) for i, v in enumerate(env.model_selection)}


def make_state(experiment, env, env_cfg, reward, percept, ctx, q_sr, q_f1):
    if experiment == "K10-A":
        s, meta = kcenv.build_state(env, env_cfg, reward, percept, ctx, "pred")
    elif experiment == "K11-A":
        s, meta = k11c.build_state_k11(env, env_cfg, reward, percept, ctx, "K11-A",
                                      q_sr, q_f1=q_f1)
    else:
        raise ValueError(experiment)
    if s.shape[0] != 159:
        raise RuntimeError(f"expected 159-d state, got {s.shape}")
    return s, meta


def validate_checkpoint(ck, experiment, strategy, ep, ctx):
    """Strict checkpoint identity validation; no cross-experiment weight reuse."""
    if not isinstance(ck, dict) or "policy" not in ck or "config" not in ck:
        raise ValueError("checkpoint missing policy/config")
    if int(ck.get("episode", -1)) != int(ep):
        raise ValueError(f"checkpoint episode {ck.get('episode')} != requested {ep}")
    if ck.get("state_mode") != "pred":
        raise ValueError(f"checkpoint state_mode {ck.get('state_mode')} != pred")
    if int(ck.get("state_dim", -1)) != 159:
        raise ValueError(f"checkpoint state_dim {ck.get('state_dim')} != 159")
    pred_sha = ck.get("predictor_sha")
    if pred_sha is not None and dict(pred_sha) != dict(ctx.sha):
        raise ValueError(f"predictor SHA mismatch: {pred_sha} vs {ctx.sha}")
    # Reward metadata must confirm original K10-A reward, no modified reward.
    for k, want in (("alpha", 0.1), ("beta", 0.9), ("d_ref_ms", 400.0), ("gamma", 1.0)):
        if k in ck and abs(float(ck[k]) - want) > 1e-12:
            raise ValueError(f"checkpoint reward {k}={ck[k]} != {want}")
    if "lambda_hist" in ck and abs(float(ck["lambda_hist"])) > 1e-12:
        raise ValueError(f"checkpoint lambda_hist={ck['lambda_hist']} != 0")
    if ck.get("reward_family") not in (None, "K10"):
        raise ValueError(f"reward_family {ck.get('reward_family')} != K10")
    if experiment == "K10-A":
        if strategy in ("dqn", "dueling_dqn"):
            if ck.get("dqn_comparison") is not True or ck.get("variant") != "K10-A":
                raise ValueError("new Standard/Dueling DQN checkpoint is not K10-A comparison")
            want_variant = "standard" if strategy == "dqn" else "dueling"
            want_net = "QNet17" if strategy == "dqn" else "DuelingQNet17"
            if ck.get("dqn_variant") != want_variant or ck.get("network") != want_net:
                raise ValueError(f"DQN variant/network mismatch: {ck.get('dqn_variant')}/{ck.get('network')}")
            if ck.get("target_mode") != "standard" or ck.get("dueling_double") is not False:
                raise ValueError("new Standard/Dueling DQN must use Standard target, Dueling not Double")
            if ck.get("algorithm") != "dqn":
                raise ValueError("new DQN checkpoint algorithm != dqn")
        elif strategy == "ddqn":
            if ck.get("k10") is not True or ck.get("algorithm") != "dqn":
                raise ValueError("historical K10-A DDQN checkpoint identity mismatch")
            if ck.get("k10_config") not in (None, "K10-A"):
                raise ValueError("historical K10-A DDQN k10_config mismatch")
            if ck.get("experiment") != "K10-A":
                raise ValueError("historical K10-A DDQN experiment mismatch")
        else:
            if ck.get("k10") is not True or ck.get("algorithm") != strategy:
                raise ValueError(f"K10-A historical checkpoint mismatch for {strategy}")
            if ck.get("experiment") != "K10-A":
                raise ValueError("K10-A checkpoint experiment mismatch")
            if ck.get("dqn_comparison") is True:
                raise ValueError("K10-A old algorithm cannot use new DQN comparison checkpoint")
    elif experiment == "K11-A":
        if strategy in ("dqn", "dueling_dqn"):
            if ck.get("dqn_comparison") is not True or ck.get("variant") != "K11-A":
                raise ValueError("new Standard/Dueling DQN checkpoint is not K11-A comparison")
            want_variant = "standard" if strategy == "dqn" else "dueling"
            want_net = "QNet17" if strategy == "dqn" else "DuelingQNet17"
            if ck.get("dqn_variant") != want_variant or ck.get("network") != want_net:
                raise ValueError(f"DQN variant/network mismatch: {ck.get('dqn_variant')}/{ck.get('network')}")
            if ck.get("target_mode") != "standard" or ck.get("dueling_double") is not False:
                raise ValueError("new Standard/Dueling DQN must use Standard target, Dueling not Double")
            if ck.get("algorithm") != "dqn":
                raise ValueError("new DQN checkpoint algorithm != dqn")
        else:
            if ck.get("k11") is not True or ck.get("k11_variant") != "K11-A":
                raise ValueError(f"K11-A checkpoint mismatch for {strategy}")
            if ck.get("k10") is True:
                raise ValueError("K11-A checkpoint must not be K10")
            want_algo = "dqn" if strategy == "ddqn" else strategy
            if ck.get("algorithm") != want_algo:
                raise ValueError(f"K11-A checkpoint algorithm {ck.get('algorithm')} != {want_algo}")
            if ck.get("experiment") != "K11-A":
                raise ValueError("K11-A checkpoint experiment mismatch")
            if ck.get("dqn_comparison") is True and strategy == "ddqn":
                raise ValueError("DDQN must not use new comparison checkpoint")
    else:
        raise ValueError(experiment)
    return True


def build_agent(strategy, ck, device):
    cfg = ck["config"]
    if strategy in ("dqn", "ddqn", "dueling_dqn"):
        variant = "dueling" if strategy == "dueling_dqn" else "standard"
        ag = dn.make_agent(variant, device, cfg, int(ck["state_dim"]))
        loaded = []
        for k, v in ck["policy"].items():
            if k in ag and isinstance(ag[k], torch.nn.Module):
                ag[k].load_state_dict(v)
                loaded.append(k)
        if "q" not in loaded:
            raise ValueError(f"no online q loaded for {strategy}: {list(ck['policy'].keys())}")
    else:
        algo_old = strategy
        ag = make_agents_p9(algo_old, device, cfg, int(ck["state_dim"]))
        loaded = []
        for k, v in ck["policy"].items():
            if k == "log_alpha":
                with torch.no_grad():
                    ag["log_alpha"].copy_(v.to(ag["log_alpha"].device))
                loaded.append(k)
            elif k in ag and isinstance(ag[k], torch.nn.Module):
                ag[k].load_state_dict(v)
                loaded.append(k)
            elif k in ag and k != "log_alpha":
                ag[k] = v
                loaded.append(k)
        req = {"ppo": {"ac"}, "sac": {"q1", "q2", "ac"}, "td3": {"q1", "q2", "pi"},
               "ddpg": {"q", "pi"}}[strategy]
        if not req.issubset(set(loaded)):
            raise ValueError(f"missing policy keys for {strategy}: {req - set(loaded)}")
    for v in ag.values():
        if isinstance(v, torch.nn.Module):
            v.eval()
            for p in v.parameters():
                p.requires_grad_(False)
    return ag


def _base_result(env, reward, r_lat_sum, term_sum, ep_r, T, D, success, hist_before,
                 hist_clipped_before, hist_len_before, sr_base, hist_after,
                 no_feasible_events, no_feasible_initial, no_feasible_after_action):
    avg_L = (D / T) if T > 0 else None
    ex = expert_counts(env)
    return {
        "success": bool(success), "failure": env.failure,
        "termination_reason": env.terminated_reason or env.failure or ("success" if success else "unknown"),
        "terminal_reason": env.terminated_reason or env.failure or ("success" if success else "unknown"),
        "navigation_steps": int(env.step_idx),
        "decision_steps": int(env.step_idx),
        "service_attempt_count": int(env.service_attempt_count),
        "valid_mec_service_count": int(T),
        "valid_service_steps": int(T),
        "cumulative_e2e_ms": float(D),
        "cumulative_e2e_latency_ms": float(D),
        "avg_single_step_latency_ms": avg_L,
        "actual_episode_reward": float(ep_r),
        "original_reward": float(ep_r),
        "formula_episode_reward": float(reward.components(D, T, success)["training_reward"]),
        "sum_step_rewards": float(r_lat_sum + term_sum),
        "reward_identity_error": float(abs(ep_r - k10a_reward_value(success, D, T))),
        "swse_contribution": (float(ep_r) if success else 0.0),
        "lcsr_120_contribution": (1.0 if (success and avg_L is not None and avg_L <= 120.0) else 0.0),
        "history_sr_before": float(sr_base),
        "history_sr_clipped_before": float(hist_clipped_before),
        "history_sr_after": float(hist_after),
        "history_len_before": int(hist_len_before),
        "history_len_after": int(len(reward.hist)),
        "no_feasible_mec_count": int(no_feasible_events),
        "no_feasible_initial": bool(no_feasible_initial),
        "no_feasible_after_action": bool(no_feasible_after_action),
        "expert_selection_counts": ex,
        "selected_expert_counts": ex,
        "zero_service_task": bool(T == 0),
    }


def eval_one_task_drl(env, env_cfg, reward, ctx, ag, strategy, experiment, device, task, rng,
                      q_sr, q_f1):
    env.start(task)
    env.clear_cache()
    sr_base = reward.begin_episode()
    hist_before = float(reward.history_sr_raw)
    hist_clipped_before = float(reward.history_sr_clipped)
    hist_len_before = int(reward.history_len)
    percept = env.perceive()
    s, meta = make_state(experiment, env, env_cfg, reward, percept, ctx, q_sr, q_f1)
    env.prepare(percept)
    ep_r = 0.0
    r_lat_sum = 0.0
    term_sum = 0.0
    terminal_events = 0
    n_service_events = 0
    no_feasible_events = 0
    no_feasible_initial = False
    no_feasible_after_action = False
    # All seven policies are evaluated with deterministic exploitation (no exploration noise).
    act_algo = "dqn" if strategy in ("dqn", "ddqn", "dueling_dqn") else strategy
    while True:
        fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
        if fm.any():
            a, _logp, _val = act_p9(act_algo, ag, s, meta["feasible_mec_mask"], device,
                                    rng, 1, explore=False)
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
            raise RuntimeError(f"valid MEC action did not increment service count: {prev_t}->{new_t}")
        n_service_events += 1
        r, rl, term, _c = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        ep_r += r; r_lat_sum += rl; term_sum += term
        if done_env:
            terminal_events += 1
            break
        env.clear_cache()
        percept2 = env.perceive()
        s2, meta2 = make_state(experiment, env, env_cfg, reward, percept2, ctx, q_sr, q_f1)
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
    D = float(env.cumulative_coll_latency_ms)
    T = int(env.completed_inference_count)
    success = bool(env.success)
    if T != n_service_events:
        raise RuntimeError(f"valid service count mismatch: env={T} events={n_service_events}")
    comp = reward.components(D, T, success)
    formula = float(k10a_reward_value(success, D, T))
    if abs(float(comp["training_reward"]) - formula) > 1e-12:
        raise RuntimeError(f"K10Reward.components != ref_k10a: {comp['training_reward']} vs {formula}")
    if abs(ep_r - formula) > TOL_REWARD:
        raise RuntimeError(f"episode reward identity mismatch: {ep_r} vs {formula}")
    if abs((r_lat_sum + term_sum) - ep_r) > 1e-8:
        raise RuntimeError(f"step reward sum mismatch: {r_lat_sum + term_sum} vs {ep_r}")
    if terminal_events != 1:
        raise RuntimeError(f"terminal_events != 1: {terminal_events}")
    if T == 0 and abs(ep_r) > 1e-12:
        raise RuntimeError(f"zero-service reward nonzero: {ep_r}")
    reward.end_episode(success)
    hist_after = float(sr_estimate(reward.hist)[0])
    out = _base_result(env, reward, r_lat_sum, term_sum, ep_r, T, D, success, hist_before,
                       hist_clipped_before, hist_len_before, sr_base, hist_after,
                       no_feasible_events, no_feasible_initial, no_feasible_after_action)
    out["selected_mec_counts"] = selected_mec_counts(env)
    return out


def eval_one_task_raga_f1(env, env_cfg, reward, prior_values, task, seed=42):
    """Exact RAGA-SR greedy loop with prior_values = raw expert Macro-F1 (Q_F1):
    U = 0.1*Q_F1 + 0.9*(1 - d_coll_ms/400), raw values, fixed 400 ms
    denominator, no min-max normalization, deterministic first feasible tie.
    Never uses history SR, task future success, or DRL state."""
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
             "chosen_q_f1_sum": 0.0, "chosen_d_coll_ms_sum": 0.0,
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
        elif a is not None and int(w01) == int(a):
            bstat["counterfactual_weighted01_same_action"] += 1
        elif a is not None:
            bstat["counterfactual_weighted01_diff_model_type"] += int(rows[int(w01)]["model_type"] != rows[int(a)]["model_type"])
            bstat["counterfactual_weighted01_same_model_type"] += int(rows[int(w01)]["model_type"] == rows[int(a)]["model_type"])
        if a is not None:
            chosen_models[rows[int(a)]["model_type"]] += 1
            bstat["chosen_q_f1_sum"] += float(st["chosen_q_sr"])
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
        raise RuntimeError("raga_f1 episode loop ended without env.done")
    D = float(env.cumulative_coll_latency_ms); T = int(env.completed_inference_count)
    success = bool(env.success)
    if T != n_service_events:
        raise RuntimeError(f"valid service count mismatch: {T} vs {n_service_events}")
    comp = reward.components(D, T, success)
    formula = float(k10a_reward_value(success, D, T))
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
    out = _base_result(env, reward, r_lat_sum, term_sum, ep_r, T, D, success, hist_before,
                       hist_clipped_before, hist_len_before, sr_base, hist_after,
                       no_feasible_events, bool(no_feasible_events > 0 and n_service_events == 0),
                       bool(no_feasible_events > 0 and n_service_events > 0))
    out.update({
        "selected_mec_counts": selected_mec_counts(env),
        "raga_decision_model_type_counts": chosen_models,
        "raga_decision_steps": int(bstat["n_decisions"]),
        "raga_counterfactual_weighted01_mismatch": int(bstat["mismatch_weighted01"]),
        "raga_counterfactual_weighted01_mismatch_rate": float(bstat["mismatch_weighted01"] / max(1, bstat["n_decisions"])),
        "raga_counterfactual_weighted01_same_action": int(bstat["counterfactual_weighted01_same_action"]),
        "raga_tie_utility_decisions": int(bstat["tie_utility_decisions"]),
        "boundary_audit": bstat,
    })
    return out


def normalize_existing_row(r, oi, tasks, experiment, strategy, strategy_name, kind,
                           ep, sha):
    t = tasks[oi]
    if int(r.get("order_idx", -1)) != oi:
        raise ValueError(f"journal row {oi} order_idx mismatch")
    if str(r.get("task_id")) != t["episode_id"] or int(r.get("task_index", -1)) != int(t["index"]):
        raise ValueError(f"journal row {oi} task identity mismatch")
    if r.get("strategy_key") != strategy:
        raise ValueError(f"journal row {oi} strategy_key mismatch {r.get('strategy_key')} != {strategy}")
    if r.get("kind") != kind:
        raise ValueError(f"journal row {oi} kind mismatch")
    if r.get("experiment") != experiment:
        raise ValueError(f"journal row {oi} experiment mismatch")
    if ep is not None and r.get("checkpoint_episode") != ep:
        raise ValueError(f"journal row {oi} episode mismatch")
    if sha is not None and r.get("checkpoint_sha256") != sha:
        raise ValueError(f"journal row {oi} checkpoint sha mismatch")


def _sha_or_none(path):
    return sha256_file(path) if path is not None and Path(path).exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev300", "val_seen"], required=True)
    ap.add_argument("--kind", choices=["drl", "raga_f1"], default="drl")
    ap.add_argument("--experiment", default="K10-A")
    ap.add_argument("--strategy", default="")
    ap.add_argument("--episode", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--job-id", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tasks", type=int, default=0,
                    help="smoke test only; formal jobs must leave 0 (all tasks)")
    ap.add_argument("--checkpoint-sha256", default="")
    args = ap.parse_args()

    split = args.split
    kind = args.kind
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    if kind == "drl":
        experiment = args.experiment
        strategy = args.strategy
        if experiment not in EXPERIMENTS:
            raise SystemExit(f"unknown experiment {experiment}")
        if strategy not in ALGOS:
            raise SystemExit(f"unknown strategy {strategy}")
        if args.episode is None:
            raise SystemExit("--episode required for drl")
        ep = int(args.episode)
        ck_path = checkpoint_path(experiment, strategy, ep)
        ck_sha = sha256_file(ck_path)
        if args.checkpoint_sha256 and args.checkpoint_sha256 != ck_sha:
            raise SystemExit(f"checkpoint SHA mismatch: {ck_sha} != {args.checkpoint_sha256}")
        strategy_name = ALGO_DISPLAY[strategy]
        algorithm = strategy
        alt_key = strategy
    else:
        if args.kind != "raga_f1":
            raise SystemExit("only raga_f1 fixed kind is supported by unified worker")
        experiment = "SHARED"
        strategy = "raga_f1"
        ep = None
        ck_path = None
        ck_sha = None
        strategy_name = FIXED_DISPLAY["raga_f1"]
        algorithm = ""
        alt_key = "raga_f1"

    if not args.job_id:
        if kind == "raga_f1":
            args.job_id = f"{split}:raga_f1"
        else:
            args.job_id = f"{split}:{experiment}:{strategy}:ep{ep}"

    tasks, _mpath, manifest_sha, ids_sha = load_tasks(split)
    n_expected = len(tasks)
    if args.max_tasks:
        tasks = tasks[:args.max_tasks]
        n_expected = len(tasks)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lockf = open(out / "worker.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"ANOTHER WORKER HOLDS LOCK {out}", flush=True)
        return 3

    jp = out / "journal.jsonl"
    state_p = out / "state.json"
    done_p = out / "DONE"
    if done_p.exists() and not args.max_tasks:
        rows = read_journal(jp)
        aud = audit_rows(rows, tasks, split, checkpoint_episode=ep, checkpoint_sha256=ck_sha)
        if aud["audit_pass"]:
            print(f"ALREADY_DONE {args.job_id} n={len(rows)}", flush=True)
            return 0
        done_p.unlink()

    rows = read_journal(jp, drop_partial=True)
    if len(rows) > len(tasks):
        raise SystemExit(f"journal rows {len(rows)} > tasks {len(tasks)}")
    hist = deque(maxlen=HIST_WINDOW)
    for i, r in enumerate(rows):
        normalize_existing_row(r, i, tasks, experiment, strategy, strategy_name, kind, ep, ck_sha)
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
        aud = audit_rows(rows, tasks, split, checkpoint_episode=ep, checkpoint_sha256=ck_sha)
        if not aud["audit_pass"]:
            raise SystemExit(f"complete journal failed audit: {aud['errors'][:10]}")
        write_json_atomic(out / "complete.json", {
            "job_id": args.job_id, "split": split, "kind": kind,
            "experiment": experiment, "strategy": strategy, "strategy_name": strategy_name,
            "algorithm": algorithm or None, "checkpoint_episode": ep,
            "checkpoint_path": str(ck_path) if ck_path else None,
            "checkpoint_sha256": ck_sha, "n_rows": len(rows), "audit_pass": True,
            "metrics": aud["metrics"], "max_actual_formula_error": aud["max_actual_formula_error"],
            "max_sum_step_reward_error": aud["max_sum_step_reward_error"],
            "max_history_before_error": aud["max_history_before_error"],
            "max_history_after_error": aud["max_history_after_error"],
            "finished_at": now_bjt(),
        })
        done_p.write_text("ok\n")
        print(f"ALREADY_COMPLETE {args.job_id} n={len(rows)}", flush=True)
        return 0

    env_sha = _sha_or_none(ENV_CONFIG_PATH)
    norm_sha = _sha_or_none(NORM_FILE)
    pool_cfg_sha = _sha_or_none(POOL_CONFIG_PATH)
    deploy_sha = _sha_or_none(DEPLOYMENT_FILE)
    meta = {
        "job_id": args.job_id, "split": split, "kind": kind,
        "experiment": experiment, "variant": experiment, "strategy_key": strategy,
        "strategy": strategy, "strategy_name": strategy_name, "algorithm": algorithm or None,
        "checkpoint_episode": ep,
        "checkpoint_path": str(ck_path) if ck_path else None,
        "checkpoint_sha256": ck_sha, "device": args.device, "seed": args.seed,
        "manifest_sha256": manifest_sha, "task_ids_sha256": ids_sha,
        "n_tasks_expected": len(tasks), "max_tasks_smoke": args.max_tasks or None,
        "env_config_path": str(ENV_CONFIG_PATH), "env_config_sha256": env_sha,
        "norm_file": str(NORM_FILE), "norm_file_sha256": norm_sha,
        "pool_config_path": str(POOL_CONFIG_PATH), "pool_config_sha256": pool_cfg_sha,
        "deployment_file": str(DEPLOYMENT_FILE), "deployment_sha256": deploy_sha,
        "reward": {"config_name": "K10-A", "alpha": K10A_ALPHA, "beta": K10A_BETA,
                   "lambda_hist": 0.0, "d_ref_ms": K10A_D_REF_MS, "gamma": K10A_GAMMA,
                   "implementation": "k10_common.K10Reward/ref_k10a (unchanged)"},
        "started_or_resumed_at": now_bjt(),
    }
    rmp = out / "run_meta.json"
    if not rmp.exists():
        write_json_atomic(rmp, meta)
    else:
        old = json.loads(rmp.read_text())
        for k in ("split", "kind", "experiment", "strategy_key", "checkpoint_sha256", "n_tasks_expected"):
            if str(old.get(k)) != str(meta.get(k)):
                raise SystemExit(f"run_meta mismatch {k}: {old.get(k)} vs {meta.get(k)}")

    t0 = time.time()
    env_experiment = "K10-A" if kind == "raga_f1" else experiment
    pool, env_cfg, env, ctx = make_env(env_experiment, args.device)
    qtab = k11c.load_expert_quality_tables()
    q_sr = np.asarray(qtab["q_sr"], np.float32)
    q_f1 = np.asarray(qtab["q_f1"], np.float32)
    if kind == "raga_f1":
        # Read exact raw Macro-F1 doubles from the original frozen pool config;
        # do not use float32-truncated values for the RAGA-F1 prior.
        pool_cfg_raw = json.loads(POOL_CONFIG_PATH.read_text())
        prior_values = {k: float(pool_cfg_raw["experts"][k]["dev_macro_f1"]) for k in k11c.EXPERT_ORDER}
        if abs(prior_values["small"] - float(q_f1[0])) > 1e-6:
            raise RuntimeError("raw pool Q_F1 does not match quality table ordering/values")
        meta["quality"] = {
            "source": "original frozen stage14r pool config dev_macro_f1 exact JSON double values",
            "pool_config_path": qtab["pool_config_path"], "pool_config_sha256": qtab["pool_config_sha256"],
            "expert_order": list(k11c.EXPERT_ORDER),
            "q_f1": [float(prior_values[k]) for k in k11c.EXPERT_ORDER],
            "q_f1_float32_table_difference_max": max(abs(float(prior_values[k]) - float(q_f1[i])) for i, k in enumerate(k11c.EXPERT_ORDER)),
            "q_sr_available_but_unused": [float(x) for x in q_sr],
        }
    elif kind == "drl" and experiment == "K11-A":
        meta["quality"] = {
            "state_last5": "Q_SR from frozen prior via k11_common.load_expert_quality_tables",
            "prior_path": qtab["prior_path"], "prior_sha256": qtab["prior_sha256"],
            "expert_order": list(k11c.EXPERT_ORDER), "q_sr": [float(x) for x in q_sr],
            "q_f1_reference": [float(x) for x in q_f1],
        }
    else:
        meta["quality"] = {
            "state_last5": "pool Macro-F1 via k_common build_state (unchanged K10-A)",
            "pool_config_sha256": qtab["pool_config_sha256"],
            "q_f1": [float(x) for x in q_f1], "q_sr_reference": [float(x) for x in q_sr],
        }
    if start == 0:
        write_json_atomic(rmp, meta)

    ag = None
    ck_info = None
    if kind == "drl":
        ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
        ck_info = validate_checkpoint(ck, experiment, strategy, ep, ctx)
        ck_info = {
            "episode": int(ck.get("episode")),
            "algorithm": ck.get("algorithm"), "experiment": ck.get("experiment"),
            "network": ck.get("network"), "dqn_variant": ck.get("dqn_variant"),
            "target_mode": ck.get("target_mode"), "dueling_double": ck.get("dueling_double"),
            "policy_keys": sorted(list(ck.get("policy", {}).keys())),
            "has_predictor_sha": ck.get("predictor_sha") is not None,
            "ck10": ck.get("k10"), "ck11": ck.get("k11"), "ck11_variant": ck.get("k11_variant"),
        }
        ag = build_agent(strategy, ck, args.device)
        del ck
        torch.cuda.empty_cache()
        meta["checkpoint_validation"] = ck_info
        write_json_atomic(rmp, meta)

    reward = make_reward()
    reward.hist.clear()
    reward.hist.extend(list(hist))
    print(f"WORKER_START job={args.job_id} split={split} kind={kind} exp={experiment} "
          f"strategy={strategy_name} ep={ep} start={start}/{len(tasks)} device={args.device} "
          f"load_sec={time.time()-t0:.1f}", flush=True)
    tloop = time.time()
    n_new = 0
    with open(jp, "a", encoding="utf-8") as jf:
        for oi in range(start, len(tasks)):
            task = tasks[oi]
            if kind == "raga_f1":
                res = eval_one_task_raga_f1(env, env_cfg, reward, prior_values, task, seed=args.seed)
            else:
                res = eval_one_task_drl(env, env_cfg, reward, ctx, ag, strategy, experiment,
                                        args.device, task, rng, q_sr, q_f1)
            row = {
                "split": split, "kind": kind, "experiment": experiment, "variant": experiment,
                "strategy_key": strategy, "strategy": strategy_name,
                "algorithm": algorithm or "", "strategy_name": strategy_name,
                "checkpoint_episode": ep,
                "checkpoint_path": str(ck_path) if ck_path else None,
                "checkpoint_sha256": ck_sha,
                "task_index": int(task["index"]), "task_id": task["episode_id"],
                "order_idx": int(oi), "map": task["map"], "map_id": task["map"],
                **res,
                "result_source": "k10a_k11a_6000_unified_new_continuous_closed_loop",
                "reused_from": None, "timestamp": time.time(),
            }
            miss = [k for k in REQUIRED_TASK_COLUMNS if k not in row]
            if miss:
                raise RuntimeError(f"missing required canonical fields: {miss}")
            append_journal_row(jp, row, fsync=True)
            rows.append(row)
            n_new += 1
            state_obj = {
                "job_id": args.job_id, "split": split, "kind": kind,
                "experiment": experiment, "strategy_key": strategy,
                "checkpoint_episode": ep, "checkpoint_sha256": ck_sha,
                "completed_tasks": len(rows),
                "next_task_index": int(tasks[oi + 1]["index"]) if oi + 1 < len(tasks) else None,
                "next_task_id": tasks[oi + 1]["episode_id"] if oi + 1 < len(tasks) else None,
                "history_sr_window": [int(x) for x in reward.hist],
                "history_len": int(len(reward.hist)),
                "history_sr_next_raw": float(sr_estimate(reward.hist)[0]),
                "rng_state": _jsonable(rng.bit_generator.state),
                "task_order_manifest_sha256": manifest_sha,
                "task_ids_sha256": ids_sha,
                "last_completed_task_id": task["episode_id"],
                "last_update_time": time.time(), "updated_at": now_bjt(),
                "done": len(rows) == len(tasks),
            }
            write_json_atomic(state_p, state_obj)
            if n_new % 10 == 0 or oi + 1 == len(tasks):
                elapsed = time.time() - tloop
                rate = n_new / max(elapsed, 1e-9)
                eta = (len(tasks) - oi - 1) / max(rate, 1e-9)
                print(f"[{split}/{experiment}/{strategy_name}/ep{ep}] {oi+1}/{len(tasks)} "
                      f"rate={rate*60:.2f}/min eta={eta/60:.1f}min last={task['episode_id']} "
                      f"sr_after={row['history_sr_after']:.4f}", flush=True)

    aud = audit_rows(rows, tasks, split, checkpoint_episode=ep, checkpoint_sha256=ck_sha)
    if not aud["audit_pass"]:
        raise SystemExit(f"final journal audit FAILED: {aud['errors'][:10]}")
    comp = {
        "job_id": args.job_id, "split": split, "kind": kind,
        "experiment": experiment, "strategy": strategy, "strategy_key": strategy,
        "strategy_name": strategy_name, "algorithm": algorithm or None,
        "checkpoint_episode": ep,
        "checkpoint_path": str(ck_path) if ck_path else None,
        "checkpoint_sha256": ck_sha, "n_rows": len(rows), "audit_pass": True,
        "metrics": aud["metrics"],
        "max_actual_formula_error": aud["max_actual_formula_error"],
        "max_logged_formula_error": aud["max_logged_formula_error"],
        "max_sum_step_reward_error": aud["max_sum_step_reward_error"],
        "max_history_before_error": aud["max_history_before_error"],
        "max_history_after_error": aud["max_history_after_error"],
        "finished_at": now_bjt(), "elapsed_sec": time.time() - tloop,
    }
    write_json_atomic(out / "complete.json", comp)
    done_p.write_text("ok\n")
    print(f"DONE_EVAL job={args.job_id} n={len(rows)} metrics={json.dumps({k: aud['metrics'].get(k) for k in ('avg_reward','sr','success_avg_single_step_latency_ms','swse','lcsr_120')})}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
