#!/usr/bin/env python3
"""Frozen PPO Dev-300 trajectory worker (deterministic / stochastic / PPO-SEML).

No training/update: only forward inference + environment steps. Supports resume
at task granularity via atomic per-task step logs and journal rows.
"""
from __future__ import annotations

import argparse
import fcntl
import gzip
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_common as dc

import numpy as np
import torch


def seml_choose(rows, raw_action):
    raw_action = int(raw_action)
    raw_row = rows[raw_action]
    expert = raw_row["model_type"]
    feas_same = [i for i, r in enumerate(rows) if r["feasible"] and r["model_type"] == expert]
    d_raw = float(raw_row["latency"]["d_coll_ms"])
    d_min = min(float(rows[i]["latency"]["d_coll_ms"]) for i in feas_same)
    if d_raw <= d_min + dc.TIE_TOL:
        return raw_action, False, int(raw_action), float(d_min)
    best = min(feas_same, key=lambda i: float(rows[i]["latency"]["d_coll_ms"]))
    return int(best), True, int(best), float(d_min)


def candidate_snapshot(rows):
    return {
        "candidate_model_type": [r["model_type"] for r in rows],
        "candidate_gbs_id": [r.get("gbs_id") for r in rows],
        "candidate_latency": [float(r["latency"]["d_coll_ms"]) for r in rows],
        "candidate_energy": [float(r["service_energy_j"]) for r in rows],
        "candidate_distance_m": [float(r["distance_m"]) for r in rows],
        "candidate_feasible": [bool(r["feasible"]) for r in rows],
        "candidate_coverage_valid": [bool(r["coverage_valid"]) for r in rows],
        "candidate_deadline_valid": [bool(r["deadline_valid"]) for r in rows],
        "candidate_energy_valid": [bool(r["energy_valid"]) for r in rows],
        "candidate_uav_ms": [float(r["latency"]["d_uav_total_ms"]) for r in rows],
        "candidate_up_ms": [float(r["latency"]["d_up_ms"]) for r in rows],
        "candidate_down_ms": [float(r["latency"].get("d_down_ms", 0.0)) for r in rows],
        "candidate_inf_ms": [float(r["latency"]["d_inf_ms"]) for r in rows],
    }


def run_task(env, env_cfg, reward, ctx, ac, device, task, order_idx, mode, rng, q_sr, q_f1, prior_values,
             checkpoint_episode, seed, store_full_state=False):
    env.start(task)
    env.clear_cache()
    sr_base = reward.begin_episode()
    hist_before = float(reward.history_sr_raw)
    hist_clipped_before = float(reward.history_sr_clipped)
    hist_len_before = int(reward.history_len)
    task_id = str(task["episode_id"])
    map_id = str(task["map"])
    task_index = int(task["index"])
    percept = env.perceive()
    s, meta = dc.kc.build_state_k11(env, env_cfg, reward, percept, ctx, "K11-A", q_sr, q_f1=q_f1)
    if s.shape != (159,):
        raise RuntimeError(f"bad state shape {s.shape}")
    env.prepare(percept)
    rows_steps = []
    ep_r = 0.0
    r_lat_sum = 0.0
    term_sum = 0.0
    n_service_events = 0
    no_feasible_events = 0
    no_feasible_initial = False
    no_feasible_after_action = False
    correction_count = 0
    raw_expert_counts = {k: 0 for k in dc.EXPERT_ORDER}
    exec_expert_counts = {k: 0 for k in dc.EXPERT_ORDER}
    raw_node_counts = {str(i): 0 for i in range(10)}
    exec_node_counts = {str(i): 0 for i in range(10)}
    step_idx = 0
    while True:
        rows = env.candidate_table()
        fm_np = np.asarray([bool(r["feasible"]) for r in rows], np.float32)
        mask = fm_np
        any_fm = bool(np.any(mask > 0.5))
        logits, probs, val = dc.policy_outputs(ac, s, mask, device)
        entropy = dc.entropy_of(probs)
        top_order = np.argsort(-probs)
        top1_prob = float(probs[top_order[0]]) if len(top_order) else 0.0
        top2_prob = float(probs[top_order[1]]) if len(top_order) > 1 else 0.0
        prior_A, prior_A_u = dc.choose_prior(rows, mask, "A", prior_values)
        prior_B, prior_B_u = dc.choose_prior(rows, mask, "B", prior_values)
        raw_action = None; executed_action = None; corrected = False
        raw_info = None; exec_info = None
        if any_fm:
            if mode in ("deterministic", "seml"):
                raw_action = dc.masked_argmax(probs)
            elif mode == "stochastic":
                u = float(rng.random())
                raw_action = dc.sample_probs(probs, u)
            else:
                raise ValueError(mode)
            if raw_action is None or not bool(mask[int(raw_action)] > 0.5):
                raise RuntimeError(f"illegal sampled action {raw_action} mask={mask.tolist()}")
            raw_action = int(raw_action)
            raw_info = dc.candidate_physical_info(rows, raw_action, mask)
            raw_expert_counts[rows[raw_action]["model_type"]] += 1
            raw_node_counts[str(raw_action)] += 1
            if mode == "seml":
                executed_action, corrected, _, _ = seml_choose(rows, raw_action)
                if corrected:
                    correction_count += 1
                if rows[executed_action]["model_type"] != rows[raw_action]["model_type"]:
                    raise RuntimeError("SEML changed expert type")
            else:
                executed_action = raw_action
                corrected = False
            exec_info = dc.candidate_physical_info(rows, executed_action, mask)
            exec_expert_counts[rows[executed_action]["model_type"]] += 1
            exec_node_counts[str(executed_action)] += 1
        else:
            no_feasible_events += 1
            if n_service_events == 0:
                no_feasible_initial = True
            else:
                no_feasible_after_action = True

        # snapshot before action state for step log
        base_row = {
            "checkpoint_episode": int(checkpoint_episode), "task_id": task_id, "task_index": task_index,
            "order_idx": int(order_idx), "map_id": map_id, "map": map_id,
            "step_id": int(step_idx), "mode": mode, "seed": int(seed),
            "raw_action": raw_action, "executed_action": executed_action, "corrected": bool(corrected),
            "selected_mec": executed_action, "raw_selected_mec": raw_action,
            "raw_selected_expert": rows[raw_action]["model_type"] if raw_action is not None else None,
            "selected_expert": rows[executed_action]["model_type"] if executed_action is not None else None,
            "feasible_mask": [int(x) for x in fm_np.astype(int).tolist()],
            "action_probability": float(probs[raw_action]) if raw_action is not None else None,
            "action_probability_executed": float(probs[executed_action]) if executed_action is not None else None,
            "action_probabilities": [float(x) for x in probs.tolist()],
            "raw_logits": [float(x) for x in logits.tolist()],
            "value_prediction": float(val),
            "entropy": float(entropy), "top1_prob": top1_prob, "top2_prob": top2_prob,
            "top1_action": int(top_order[0]) if len(top_order) else None,
            "uav_position": [float(env.pos[0]), float(env.pos[1])], "uav_heading": float(env.yaw),
            "remaining_energy": float(env.remaining_energy_j),
            "cumulative_latency_ms": float(env.cumulative_coll_latency_ms),
            "valid_service_count": int(env.completed_inference_count),
            "step_index": int(step_idx),
            "history_sr_before": hist_before, "history_sr_clipped_before": hist_clipped_before,
            "history_len_before": hist_len_before,
            "prior_A_action": prior_A, "prior_A_utility": prior_A_u,
            "prior_B_action": prior_B, "prior_B_utility": prior_B_u,
            "prior_A_agreement": (int(raw_action == prior_A) if raw_action is not None and prior_A is not None else None),
            "prior_B_agreement": (int(raw_action == prior_B) if raw_action is not None and prior_B is not None else None),
            "prior_A_executed_agreement": (int(executed_action == prior_A) if executed_action is not None and prior_A is not None else None),
            "prior_B_executed_agreement": (int(executed_action == prior_B) if executed_action is not None and prior_B is not None else None),
            "same_expert_comparable": raw_info["same_expert_comparable"] if raw_info else False,
            "same_expert_feasible_count": raw_info["same_expert_feasible_count"] if raw_info else 0,
            "same_expert_min_mec": raw_info["same_expert_min_mec"] if raw_info else None,
            "same_expert_min_latency_ms": raw_info["same_expert_min_latency_ms"] if raw_info else None,
            "same_expert_regret": raw_info["same_expert_regret_ms"] if raw_info else None,
            "same_expert_hit_min": raw_info["same_expert_hit_min"] if raw_info else None,
            "same_expert_regret_executed": exec_info["same_expert_regret_ms"] if exec_info else None,
            "dominated_feasible_count": raw_info["dominated_feasible_count"] if raw_info else 0,
            "selected_is_dominated": raw_info["selected_is_dominated"] if raw_info else False,
            "dominated_extra_latency_ms": raw_info["dominated_extra_latency_ms"] if raw_info else None,
            "dominated_extra_energy_j": raw_info["dominated_extra_energy_j"] if raw_info else None,
            "selected_same_expert_rank": raw_info["selected_same_expert_rank"] if raw_info else None,
        }
        base_row.update(candidate_snapshot(rows))
        if store_full_state:
            base_row["state_159"] = [float(x) for x in np.asarray(s, np.float32).tolist()]
            base_row["state_sha256"] = dc.sha256_text(json.dumps([round(float(x), 7) for x in s.tolist()]))

        if executed_action is None:
            # no feasible MEC at this decision: env.step(None), reward.step terminal zero-service
            t_b = int(env.completed_inference_count)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms); new_t = int(env.completed_inference_count)
            if new_t != t_b:
                raise RuntimeError("service count changed on None step")
            r, rl, term, c_new = reward.step(new_d, new_t, True, bool(env.success))
            ep_r += r; r_lat_sum += rl; term_sum += term
            decomp = dc.decomp_step(True, bool(env.success), new_t, rl, term, r)
            row = dict(base_row)
            row.update({
                "terminal": True, "truncation": False, "success": bool(env.success),
                "failure_reason": env.terminated_reason or env.failure or "no_feasible_mec",
                "termination_reason": env.terminated_reason or env.failure or "no_feasible_mec",
                "step_reward": float(r), "original_reward": float(r), "r_latency_weighted": float(rl),
                "terminal_comp": float(term), "cumulative_latency_ms_after": float(new_d),
                "valid_service_count_after": int(new_t), "step_energy_j": 0.0,
                "q_services_delta": 0, "done_env_step": True,
                "policy_called": any_fm, **decomp,
                "next_feasible": [], "zero_service_terminal": bool(new_t == 0),
                "no_feasible_event": True,
            })
            rows_steps.append(row)
            step_idx += 1
            break

        # execute chosen MEC node
        prev_d = float(env.cumulative_coll_latency_ms); prev_t = int(env.completed_inference_count)
        prev_energy = float(env.cumulative_energy_j)
        env.prepare(percept)
        _rew_env, done_env, _info = env.step(int(executed_action))
        new_d = float(env.cumulative_coll_latency_ms); new_t = int(env.completed_inference_count)
        if new_t != prev_t + 1:
            raise RuntimeError(f"valid action did not increment service count: {prev_t}->{new_t}")
        step_energy = float(env.cumulative_energy_j - prev_energy)
        n_service_events += 1
        r, rl, term, c_new = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        ep_r += r; r_lat_sum += rl; term_sum += term
        terminated = bool(done_env)
        truncation = bool(done_env and (env.terminated_reason == "step_cap" or env.failure == "step_cap"))
        failure_reason = env.terminated_reason or env.failure
        success_flag = bool(env.success) if done_env else False
        combined_second_r = 0.0
        post_none = False
        if not done_env:
            env.clear_cache()
            percept2 = env.perceive()
            s2, meta2 = dc.kc.build_state_k11(env, env_cfg, reward, percept2, ctx, "K11-A", q_sr, q_f1=q_f1)
            if not bool(np.any(np.asarray(meta2["feasible_mec_mask"]) > 0.5)):
                # mirror run_episode_k10_ext: execute env.step(None), merge terminal compensation into same transition
                no_feasible_events += 1
                no_feasible_after_action = True
                post_none = True
                t_b = int(env.completed_inference_count)
                env.step(None)
                new_d2 = float(env.cumulative_coll_latency_ms); n2 = int(env.completed_inference_count)
                if n2 != t_b:
                    raise RuntimeError("service count changed on after-action None")
                r2, rl2, term2, c2 = reward.step(new_d2, n2, True, bool(env.success))
                ep_r += r2; r_lat_sum += rl2; term_sum += term2
                combined_second_r = float(r2)
                r = r + r2; rl = rl + rl2; term = term + term2
                new_d = new_d2; new_t = n2
                terminated = True
                done_env = True
                success_flag = bool(env.success)
                failure_reason = env.terminated_reason or env.failure or "no_feasible_mec"
                truncation = False
                terminated_reason = failure_reason
                percept_next = None; s_next = None; meta_next = None
            else:
                percept_next = percept2; s_next = s2; meta_next = meta2
                terminated_reason = ""
        else:
            percept_next = None; s_next = None; meta_next = None
            terminated_reason = failure_reason
        decomp = dc.decomp_step(terminated, success_flag, new_t, rl, term, r)
        row = dict(base_row)
        row.update({
            "terminal": bool(terminated), "truncation": truncation, "success": bool(success_flag),
            "failure_reason": failure_reason, "termination_reason": terminated_reason or failure_reason,
            "step_reward": float(r), "original_reward": float(r), "r_latency_weighted": float(rl),
            "terminal_comp": float(term), "cumulative_latency_ms_after": float(new_d),
            "valid_service_count_after": int(new_t), "step_energy_j": float(step_energy),
            "q_services_delta": 1, "done_env_step": bool(done_env), "post_action_no_feasible_none_step": post_none,
            "second_step_reward_merged": float(combined_second_r),
            "policy_called": True, **decomp,
            "next_feasible": ([int(x) for x in np.asarray(meta_next["feasible_mec_mask"]).astype(int).tolist()] if meta_next is not None else []),
            "zero_service_terminal": bool(terminated and new_t == 0),
            "no_feasible_event": bool(post_none),
        })
        rows_steps.append(row)
        step_idx += 1
        if done_env:
            break
        s, meta, percept = s_next, meta_next, percept_next

    if not bool(env.done):
        raise RuntimeError("episode loop ended without env.done")
    D = float(env.cumulative_coll_latency_ms); T = int(env.completed_inference_count)
    success = bool(env.success)
    if T != n_service_events:
        raise RuntimeError(f"T != n_service_events: {T} vs {n_service_events}")
    comp_formula = float(dc.ref_k10a(success, D, T))
    if abs(ep_r - comp_formula) > 1e-7:
        raise RuntimeError(f"episode reward identity mismatch: {ep_r} vs {comp_formula}")
    if abs((r_lat_sum + term_sum) - ep_r) > 1e-7:
        raise RuntimeError("step reward sum mismatch")
    # reverse remaining returns and decomposition checks
    G_S = 0.0; G_L = 0.0; G_tot = 0.0; G_orig = 0.0
    for row in reversed(rows_steps):
        G_S += float(row["r_S"]); G_L += float(row["r_L"]); G_tot += 0.1 * float(row["r_S"]) + 0.9 * float(row["r_L"])
        G_orig += float(row["original_reward"])
        row["G_S_remaining"] = float(G_S)
        row["G_L_remaining"] = float(G_L)
        row["remaining_return"] = float(G_orig)
        row["remaining_return_decomp"] = float(G_tot)
    ep_GS = float(sum(float(r["r_S"]) for r in rows_steps))
    ep_GL = float(sum(float(r["r_L"]) for r in rows_steps))
    if abs(ep_GS - (1.0 if success else 0.0)) > 1e-9:
        raise RuntimeError(f"G_S mismatch {ep_GS} success={success}")
    if T > 0:
        exp_GL = 1.0 - (D / T) / 400.0
    else:
        exp_GL = 0.0
    if abs(ep_GL - exp_GL) > 1e-7:
        raise RuntimeError(f"G_L mismatch {ep_GL} expected {exp_GL}")
    if abs((0.1 * ep_GS + 0.9 * ep_GL) - ep_r) > 1e-7:
        raise RuntimeError("episode decomposition identity mismatch")
    # per-episode GAE with frozen critic values, lambda=0.99 gamma=1 (standard per-transition; mimics ppo_update_p9 chunks)
    lam = float(dc.CONFIG["ppo_expected_reference"]["gae_lambda"])
    gamma = 1.0
    n = len(rows_steps)
    for t in range(n):
        row = rows_steps[t]
        row["value_prediction"] = float(row["value_prediction"])
    last_gae = 0.0
    for t in range(n - 1, -1, -1):
        row = rows_steps[t]
        term_b = bool(row["terminal"])
        if term_b:
            v_next = 0.0
        elif t + 1 < n:
            v_next = float(rows_steps[t + 1]["value_prediction"])
        else:
            raise RuntimeError("nonterminal last transition without bootstrap state")
        delta = float(row["original_reward"]) + gamma * (0.0 if term_b else 1.0) * v_next - float(row["value_prediction"])
        last_gae = delta + gamma * lam * (0.0 if term_b else 1.0) * last_gae
        row["td_residual"] = float(delta)
        row["gae"] = float(last_gae)
        row["ppo_value_target"] = float(last_gae + float(row["value_prediction"]))
    # episode-level standardized/clipped diagnostic advantage (clearly labeled not global rollout buffer normalization)
    adv = np.asarray([float(r["gae"]) for r in rows_steps], np.float64)
    if len(adv) > 0:
        mu = float(adv.mean()); sd = float(adv.std(ddof=0))
        an = (adv - mu) / (sd + 1e-8)
        ac = np.clip(an, -10.0, 10.0)
        for i, row in enumerate(rows_steps):
            row["gae_std_episode"] = float(an[i])
            row["gae_std_episode_clipped"] = float(ac[i])
            row["gae_mean_episode"] = mu; row["gae_std_value_episode"] = sd
    # task-level row
    L = (D / T) if T > 0 else None
    task_row = {
        "split": "dev300", "kind": "diagnostic_traj", "experiment": "K11-A-PPO-Diagnostic",
        "strategy_key": "ppo_seml" if mode == "seml" else ("ppo_stochastic" if mode == "stochastic" else "ppo"),
        "mode": mode, "algorithm": "ppo", "variant": "K11-A", "checkpoint_episode": int(checkpoint_episode),
        "seed": int(seed), "order_idx": int(order_idx), "task_id": task_id, "task_index": task_index,
        "map": map_id, "map_id": map_id, "success": bool(success), "failure": (not success),
        "termination_reason": env.terminated_reason or env.failure or ("success" if success else "unknown"),
        "truncation": bool((env.terminated_reason == "step_cap") or (env.failure == "step_cap")),
        "decision_steps": int(step_idx), "navigation_steps": int(env.step_idx), "steps": int(step_idx),
        "service_attempt_count": int(env.service_attempt_count),
        "valid_mec_service_count": int(T), "valid_service_steps": int(T),
        "cumulative_e2e_ms": float(D), "cumulative_e2e_latency_ms": float(D),
        "avg_single_step_latency_ms": float(L) if L is not None else None,
        "actual_episode_reward": float(ep_r), "original_reward": float(ep_r),
        "formula_episode_reward": float(comp_formula), "sum_step_rewards": float(r_lat_sum + term_sum),
        "G_S": float(ep_GS), "G_L": float(ep_GL), "G_total_decomp": float(0.1 * ep_GS + 0.9 * ep_GL),
        "reward_identity_error": float(ep_r - comp_formula),
        "step_sum_identity_error": float((r_lat_sum + term_sum) - ep_r),
        "decomp_identity_error": float((0.1 * ep_GS + 0.9 * ep_GL) - ep_r),
        "energy_j": float(env.cumulative_energy_j), "remaining_energy": float(env.remaining_energy_j),
        "no_feasible_mec_count": int(no_feasible_events), "no_feasible_initial": bool(no_feasible_initial),
        "no_feasible_after_action": bool(no_feasible_after_action),
        "zero_service_task": bool(T == 0),
        "history_sr_before": float(hist_before), "history_sr_after": float(reward.history_sr_raw),
        "history_sr_clipped_before": float(hist_clipped_before),
        "history_sr_clipped_after": float(reward.history_sr_clipped),
        "history_len_before": int(hist_len_before), "history_len_after": int(len(reward.hist)),
        "correction_count": int(correction_count),
        "raw_expert_counts": raw_expert_counts, "executed_expert_counts": exec_expert_counts,
        "selected_expert_counts": exec_expert_counts,
        "raw_selected_mec_counts": raw_node_counts, "selected_mec_counts": exec_node_counts,
        "n_step_rows": int(len(rows_steps)),
        "max_step_decomp_error": float(max([abs(float(r["reconstructed_reward"]) - float(r["original_reward"])) for r in rows_steps], default=0.0)),
        "max_value_finite": bool(np.all(np.isfinite([float(r["value_prediction"]) for r in rows_steps]))),
        "step_energy_sum": float(sum(float(r["step_energy_j"]) for r in rows_steps)),
        "timestamp": dc.now_epoch(),
    }
    reward.end_episode(success)
    return task_row, rows_steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["deterministic", "stochastic", "seml"], required=True)
    ap.add_argument("--checkpoint", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="")
    ap.add_argument("--job-id", default="")
    ap.add_argument("--max-tasks", type=int, default=300)
    ap.add_argument("--store-state-full", action="store_true")
    args = ap.parse_args()
    job_id = args.job_id or f"{args.mode}_ep{args.checkpoint}_seed{args.seed}"
    out = Path(args.out) if args.out else (dc.JOBS / job_id)
    out.mkdir(parents=True, exist_ok=True)
    (out / "steps").mkdir(exist_ok=True)
    lockf = open(out / "worker.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"another worker holds lock {out}", flush=True)
        return 3
    if (out / "DONE").exists():
        print(f"already DONE {out}", flush=True)
        return 0
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    # frozen checkpoint (no optimizer, no updates)
    ck, ck_meta = dc.load_checkpoint(args.checkpoint)
    ac = dc.build_actor_critic(ck, device=args.device, requires_grad=False)
    pool, env_cfg, env, ctx = dc.build_env(args.device)
    qt, q_sr, q_f1, prior_values = dc.load_quality()
    tasks, mpath, msha = dc.load_tasks()
    if args.max_tasks > len(tasks):
        raise SystemExit("max-tasks > 300")
    tasks = tasks[: args.max_tasks]
    reward = dc.new_reward()
    # per-task deterministic RNG for stochastic mode: reproducible across resume and task-granularity skipping
    base_seed = int(args.seed)
    journal_p = out / "journal.jsonl"
    existing = dc.read_jsonl(journal_p) if journal_p.exists() else []
    done_by_order = {}
    for r in existing:
        oi = int(r["order_idx"])
        if oi >= len(tasks):
            continue
        t = tasks[oi]
        if str(r.get("task_id")) != str(t["episode_id"]) or int(r.get("task_index", -1)) != int(t["index"]):
            raise RuntimeError(f"resume task mismatch at order {oi}")
        if int(r.get("checkpoint_episode", -1)) != int(args.checkpoint) or r.get("mode") != args.mode or int(r.get("seed", -1)) != int(args.seed):
            raise RuntimeError("resume metadata mismatch")
        sf = out / "steps" / r.get("step_file", "")
        if not sf.exists():
            raise RuntimeError(f"journal row without step file {sf}")
        done_by_order[oi] = r
    run_meta = {
        "schema": "k11a_ppo_diag_traj_job_v1", "job_id": job_id, "mode": args.mode,
        "checkpoint_episode": args.checkpoint, "checkpoint_meta": ck_meta, "seed": args.seed,
        "device": args.device, "max_tasks": args.max_tasks, "n_tasks_manifest": 300,
        "dev300_manifest": str(mpath), "dev300_manifest_sha256": msha,
        "env_config_path": str(dc.kc.ENV_CONFIG_PATH), "env_config_sha256": dc.CONFIG["env500_config_sha256"],
        "pool_config_sha256": dc.CONFIG["expert_pool_config_sha256"],
        "quality_prior_path": qt["prior_path"], "quality_prior_sha256": qt["prior_sha256"],
        "store_state_full": bool(args.store_state_full),
        "training_updates_disabled": True, "optimizer_present": False,
        "history_sr_policy": "independent sequence starts empty; Beta prior mean .5 weight20; window100; updated after task",
        "started_at": dc.now_bjt(), "started_epoch": dc.now_epoch(),
    }
    if not existing:
        dc.write_json_atomic(out / "run_meta.json", run_meta)
    dc.update_progress(job_id, {"status": "running", "completed": len(done_by_order), "total": len(tasks),
                                "mode": args.mode, "checkpoint_episode": args.checkpoint, "seed": args.seed,
                                "device": args.device, "pid": os.getpid(), "updated_at": dc.now_bjt()})
    t0 = time.time()
    # NOTE resume with reward history: reconstruct reward history for skipped tasks to preserve state
    # by replaying task outcomes recorded in journal (success flags) since each task only affects reward.hist via success.
    for oi in range(len(tasks)):
        if oi in done_by_order:
            reward.hist.append(1 if bool(done_by_order[oi]["success"]) else 0)
    processed = 0
    for oi, task in enumerate(tasks):
        if oi in done_by_order:
            continue
        task_rng = np.random.default_rng([base_seed, int(oi), 20261225])
        jr, steps = run_task(env, env_cfg, reward, ctx, ac, args.device, task, oi, args.mode, task_rng,
                             q_sr, q_f1, prior_values, args.checkpoint, args.seed, store_full_state=args.store_state_full)
        step_fname = f"{oi:03d}_{int(task['index'])}.jsonl.gz"
        step_path = out / "steps" / step_fname
        tmp = step_path.with_suffix(step_path.suffix + f".tmp.{os.getpid()}")
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=5) as f:
            for r in steps:
                f.write(json.dumps(dc.to_jsonable(r), ensure_ascii=False) + "\n")
        os.replace(tmp, step_path)
        jr["step_file"] = step_fname
        jr["step_file_sha256"] = dc.sha256_file(step_path)
        jr["step_file_bytes"] = step_path.stat().st_size
        dc.append_jsonl(journal_p, jr, fsync=True)
        done_by_order[oi] = jr
        processed += 1
        elapsed = time.time() - t0
        rate = processed / elapsed * 60.0 if elapsed > 0 else 0.0
        if processed % 5 == 0 or processed == len(tasks) - len(existing):
            st = {"completed": len(done_by_order), "total": len(tasks), "processed_this_run": processed,
                  "elapsed_sec": elapsed, "seconds_per_task": elapsed / max(processed, 1),
                  "tasks_per_min": rate, "updated_at": dc.now_bjt(), "updated_epoch": dc.now_epoch(),
                  "pid": os.getpid(), "device": args.device, "mode": args.mode}
            dc.write_json_atomic(out / "state.json", st)
            dc.update_progress(job_id, {"status": "running", **st})
        if processed % 10 == 0:
            print(f"[{job_id}] {len(done_by_order)}/{len(tasks)} sec/task={elapsed/max(processed,1):.3f} rate={rate:.2f}/min", flush=True)
    rows = dc.read_jsonl(journal_p)
    if len(rows) != len(tasks):
        raise RuntimeError(f"journal incomplete {len(rows)} != {len(tasks)}")
    for i, r in enumerate(rows):
        if int(r["order_idx"]) != i:
            raise RuntimeError(f"journal order mismatch row {i}: {r['order_idx']}")
    metrics = dc.task_metrics(rows)
    audit = {
        "n": len(rows), "expected": len(tasks), "order_exact": all(int(r["order_idx"]) == i for i, r in enumerate(rows)),
        "task_ids_unique": len({r["task_id"] for r in rows}) == len(rows),
        "max_reward_identity_error": float(max(abs(float(r["reward_identity_error"])) for r in rows)),
        "max_step_identity_error": float(max(abs(float(r["step_sum_identity_error"])) for r in rows)),
        "max_decomp_identity_error": float(max(abs(float(r["decomp_identity_error"])) for r in rows)),
        "all_values_finite": bool(all(bool(r["max_value_finite"]) for r in rows)),
        "zero_service_tasks": int(sum(1 for r in rows if r["zero_service_task"])),
        "pass": bool(len(rows) == len(tasks)
                     and max(abs(float(r["reward_identity_error"])) for r in rows) < 1e-6
                     and max(abs(float(r["decomp_identity_error"])) for r in rows) < 1e-6
                     and max(abs(float(r["step_sum_identity_error"])) for r in rows) < 1e-6),
    }
    complete = {
        "job_id": job_id, "mode": args.mode, "checkpoint_episode": args.checkpoint, "seed": args.seed,
        "n": len(rows), "metrics": metrics, "audit": audit,
        "elapsed_sec": time.time() - t0, "finished_at": dc.now_bjt(),
        "checkpoint_sha256": ck_meta["sha256"],
        "optimizer_never_used": True,
    }
    dc.write_json_atomic(out / "complete.json", complete)
    dc.write_text_atomic(out / "DONE", dc.now_bjt() + " ok\n")
    dc.update_progress(job_id, {"status": "completed", "completed": len(rows), "total": len(tasks),
                                "updated_at": dc.now_bjt(), "metrics": metrics, "audit_pass": audit["pass"]})
    print(json.dumps(dc.to_jsonable({"job_id": job_id, "n": len(rows), "metrics": metrics, "audit": audit}), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
