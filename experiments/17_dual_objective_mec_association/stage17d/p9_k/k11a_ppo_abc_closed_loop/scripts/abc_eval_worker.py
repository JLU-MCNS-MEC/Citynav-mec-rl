#!/usr/bin/env python3
"""Closed-loop deterministic evaluation worker for K11-A PPO improvements A/B/C.

Uses exact original K10-A reward, K11-A 159-d state, frozen expert pool and
predictors, original task manifests, and original formal closed-loop metric
formulas (co_common.compute_extended_metrics; LCSR uses task mean step latency).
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
import abc_common as ic
import k10_common as k10c
import k11_common as k11c


def expert_counts(env):
    ex = {k: 0 for k in ic.EXPERT_ORDER}
    for i, v in enumerate(env.model_selection):
        ex[env.nodes[i]["model_type"]] += int(v)
    return ex


def selected_mec_counts(env):
    return {str(i): int(v) for i, v in enumerate(env.model_selection)}


def _new_task_diag():
    return {
        "n_decision_steps": 0, "n_feasible_sum": 0,
        "same_expert_comparable_steps": 0, "same_expert_min_hit_count": 0,
        "same_expert_regret_sum_ms": 0.0, "same_expert_regret_max_ms": 0.0,
        "dominance_violation_count": 0, "dominated_feasible_actions_total": 0,
        "dominated_probability_mass_sum": 0.0, "dominated_probability_mass_steps": 0,
        "dominated_extra_latency_sum_ms": 0.0, "dominated_extra_energy_sum_j": 0.0,
        "valid_pair_count_sum": 0,
        # B
        "prior_total_steps": 0, "prior_agree_count": 0, "prior_expert_agree_count": 0,
        "correction_count": 0, "correction_latency_diff_sum_ms": 0.0,
        "correction_quality_diff_sum": 0.0,
        "correction_lower_latency_count": 0, "correction_higher_quality_count": 0,
        "all_latency_diff_vs_prior_sum_ms": 0.0, "all_quality_diff_vs_prior_sum": 0.0,
        "prior_entropy_sum": 0.0, "fused_entropy_sum": 0.0,
        "kl_fused_prior_sum": 0.0, "kl_prior_fused_sum": 0.0,
        "residual_logit_mean_sum": 0.0, "residual_logit_std_sum": 0.0,
        "residual_logit_norm_sum": 0.0, "centered_residual_logit_norm_sum": 0.0,
        "prior_logit_range_sum": 0.0,
        "entropy_sum": 0.0, "entropy_steps": 0,
    }


def _finalize_diag(d):
    n = d["n_decision_steps"]
    comp = d["same_expert_comparable_steps"]
    out = {
        "eval_n_decision_steps": n,
        "eval_same_expert_comparable_steps": comp,
        "eval_same_expert_min_latency_hit_rate": (d["same_expert_min_hit_count"] / comp) if comp > 0 else None,
        "eval_same_expert_latency_regret_ms": (d["same_expert_regret_sum_ms"] / comp) if comp > 0 else None,
        "eval_same_expert_latency_regret_max_ms": (d["same_expert_regret_max_ms"] if comp > 0 else None),
        "eval_dominance_violation_rate": (d["dominance_violation_count"] / n) if n > 0 else None,
        "eval_dominated_feasible_actions_total": d["dominated_feasible_actions_total"],
        "eval_dominated_probability_mass_mean": (d["dominated_probability_mass_sum"] / d["dominated_probability_mass_steps"]) if d["dominated_probability_mass_steps"] > 0 else None,
        "eval_dominated_extra_latency_ms_sum": d["dominated_extra_latency_sum_ms"],
        "eval_dominated_extra_energy_j_sum": d["dominated_extra_energy_sum_j"],
        "eval_valid_pair_count_mean": (d["valid_pair_count_sum"] / n) if n > 0 else None,
        "eval_policy_entropy": (d["entropy_sum"] / d["entropy_steps"]) if d["entropy_steps"] > 0 else None,
    }
    nt = d["prior_total_steps"]
    if nt > 0:
        nc = d["correction_count"]
        out.update({
            "eval_prior_total_steps": int(nt),
            "eval_prior_agree_count": int(d["prior_agree_count"]),
            "eval_prior_expert_agree_count": int(d["prior_expert_agree_count"]),
            "eval_prior_correction_count": int(nc),
            "eval_prior_action_agreement_rate": d["prior_agree_count"] / nt,
            "eval_prior_expert_agreement_rate": d["prior_expert_agree_count"] / nt,
            "eval_prior_correction_rate": nc / nt,
            "eval_correction_latency_diff_ms_mean": (d["correction_latency_diff_sum_ms"] / nc) if nc > 0 else 0.0,
            "eval_correction_quality_diff_mean": (d["correction_quality_diff_sum"] / nc) if nc > 0 else 0.0,
            "eval_correction_lower_latency_count": int(d["correction_lower_latency_count"]),
            "eval_correction_higher_quality_count": int(d["correction_higher_quality_count"]),
            "eval_correction_lower_latency_rate_given_correction": (d["correction_lower_latency_count"] / nc) if nc > 0 else None,
            "eval_correction_higher_quality_rate_given_correction": (d["correction_higher_quality_count"] / nc) if nc > 0 else None,
            "eval_all_latency_diff_vs_prior_ms_mean": d["all_latency_diff_vs_prior_sum_ms"] / nt,
            "eval_all_quality_diff_vs_prior_mean": d["all_quality_diff_vs_prior_sum"] / nt,
            "eval_prior_policy_entropy": d["prior_entropy_sum"] / nt,
            "eval_fused_policy_entropy": d["fused_entropy_sum"] / nt,
            "eval_kl_fused_prior": d["kl_fused_prior_sum"] / nt,
            "eval_kl_prior_fused": d["kl_prior_fused_sum"] / nt,
            "eval_residual_logit_mean": d["residual_logit_mean_sum"] / nt,
            "eval_residual_logit_std": d["residual_logit_std_sum"] / nt,
            "eval_residual_logit_norm": d["residual_logit_norm_sum"] / nt,
            "eval_centered_residual_logit_norm": d["centered_residual_logit_norm_sum"] / nt,
            "eval_prior_logit_range": d["prior_logit_range_sum"] / nt,
        })
    return out


def eval_one_task(env, env_cfg, reward, ctx, ag, variant, q_sr, q_f1, q_sr64, device, task,
                  q_map, step_log=None):
    env.start(task)
    env.clear_cache()
    sr_base = reward.begin_episode()
    hist_before = float(reward.history_sr_raw)
    hist_clipped_before = float(reward.history_sr_clipped)
    hist_len_before = int(reward.history_len)
    percept = env.perceive()
    s, meta = ic.build_state(env, env_cfg, reward, percept, ctx, q_sr, q_f1)
    env.prepare(percept)
    ep_r = 0.0; r_lat_sum = 0.0; term_sum = 0.0
    terminal_events = 0; n_service_events = 0
    no_feasible_events = 0; no_feasible_initial = False; no_feasible_after_action = False
    diag = _new_task_diag()
    step_rows = []
    step_idx = 0
    while True:
        fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
        rows_c, lats, ens, mts, fm_c = ic.candidate_arrays(env, meta)
        if not np.array_equal(fm.astype(bool), fm_c.astype(bool)):
            raise RuntimeError("feasible mask mismatch eval")
        a, _logp, val, extras = ic.policy_step(variant, ag, s, meta, lats, ens, mts, fm, q_sr64,
                                               device, explore=False)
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
        probs = extras.get("probs_np")
        pinfo = ic.physical_step_info(lats, ens, mts, fm, a, probs)
        # accumulate diagnostics
        diag["n_decision_steps"] += 1; diag["n_feasible_sum"] += int(fm.sum())
        diag["valid_pair_count_sum"] += int(pinfo["valid_pair_count"])
        if pinfo["same_expert_comparable"]:
            diag["same_expert_comparable_steps"] += 1
            diag["same_expert_min_hit_count"] += int(bool(pinfo["same_expert_hit_min"]))
            reg = float(pinfo["same_expert_regret_ms"])
            diag["same_expert_regret_sum_ms"] += reg
            diag["same_expert_regret_max_ms"] = max(diag["same_expert_regret_max_ms"], reg)
        if pinfo["selected_is_dominated"]:
            diag["dominance_violation_count"] += 1
            diag["dominated_extra_latency_sum_ms"] += float(pinfo["dominated_extra_latency_ms"])
            diag["dominated_extra_energy_sum_j"] += float(pinfo["dominated_extra_energy_j"])
        diag["dominated_feasible_actions_total"] += int(pinfo["dominated_feasible_count"])
        if pinfo["policy_prob_mass_on_dominated"] is not None:
            diag["dominated_probability_mass_sum"] += float(pinfo["policy_prob_mass_on_dominated"])
            diag["dominated_probability_mass_steps"] += 1
        if variant == "B":
            pa = int(extras["prior_action"]); pe = int(extras["prior_expert"]); se = int(mts[a])
            diag["prior_total_steps"] += 1
            diag["prior_agree_count"] += int(a == pa)
            diag["prior_expert_agree_count"] += int(se == pe)
            if a != pa:
                diag["correction_count"] += 1
                diag["correction_latency_diff_sum_ms"] += float(lats[a] - lats[pa])
                diag["correction_quality_diff_sum"] += float(q_sr64[se] - q_sr64[pe])
                if float(lats[a]) < float(lats[pa]) - 1e-12:
                    diag["correction_lower_latency_count"] += 1
                if float(q_sr64[se]) > float(q_sr64[pe]) + 1e-12:
                    diag["correction_higher_quality_count"] += 1
            diag["all_latency_diff_vs_prior_sum_ms"] += float(lats[a] - lats[pa])
            diag["all_quality_diff_vs_prior_sum"] += float(q_sr64[se] - q_sr64[pe])
            diag["prior_entropy_sum"] += float(extras["prior_policy_entropy"])
            diag["fused_entropy_sum"] += float(extras["fused_policy_entropy"])
            diag["kl_fused_prior_sum"] += float(extras["kl_fused_prior"])
            diag["kl_prior_fused_sum"] += float(extras["kl_prior_fused"])
            diag["residual_logit_mean_sum"] += float(extras["residual_logit_mean"])
            diag["residual_logit_std_sum"] += float(extras["residual_logit_std"])
            diag["residual_logit_norm_sum"] += float(extras["residual_logit_norm"])
            diag["centered_residual_logit_norm_sum"] += float(extras["centered_residual_logit_norm"])
            diag["prior_logit_range_sum"] += float(extras["prior_logit_range"])
        if probs is not None:
            pp = np.asarray(probs, np.float64)
            ent_p = float(-np.sum(pp * np.log(np.clip(pp, 1e-12, 1.0))))
            diag["entropy_sum"] += ent_p; diag["entropy_steps"] += 1
        if variant == "C":
            step_rows.append({"step": step_idx, "action": int(a), "val_s": float(extras["val_s"]),
                              "val_l": float(extras["val_l"]),
                              "val_total": float(0.1 * extras["val_s"] + 0.9 * extras["val_l"])})
        else:
            step_rows.append({"step": step_idx, "action": int(a), "val_total": float(val)})
        env.prepare(percept)
        prev_d = float(env.cumulative_coll_latency_ms); prev_t = int(env.completed_inference_count)
        _rew, done_env, _info = env.step(int(a))
        new_d = float(env.cumulative_coll_latency_ms); new_t = int(env.completed_inference_count)
        if new_t != prev_t + 1:
            raise RuntimeError(f"service count did not increment: {prev_t}->{new_t}")
        n_service_events += 1
        r, rl, term, _c = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        ep_r += r; r_lat_sum += rl; term_sum += term
        step_rows[-1]["r_s"] = 1.0 if (done_env and env.success) else 0.0
        step_rows[-1]["r_l"] = (rl / ic.BETA + (1.0 if (done_env and new_t > 0) else 0.0))
        step_rows[-1]["T"] = int(new_t)
        if done_env:
            terminal_events += 1
            break
        env.clear_cache(); percept2 = env.perceive()
        s2, meta2 = ic.build_state(env, env_cfg, reward, percept2, ctx, q_sr, q_f1)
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
            if step_rows:
                step_rows[-1]["r_s"] = 1.0 if env.success else 0.0
                step_rows[-1]["r_l"] = ((rl + rl2) / ic.BETA + (1.0 if n2 > 0 else 0.0))
                step_rows[-1]["T"] = int(n2)
            break
        s, meta, percept = s2, meta2, percept2
        step_idx += 1
    if not bool(env.done):
        raise RuntimeError("episode loop ended without env.done")
    D = float(env.cumulative_coll_latency_ms); T = int(env.completed_inference_count)
    success = bool(env.success)
    if T != n_service_events:
        raise RuntimeError(f"valid service count mismatch: env={T} events={n_service_events}")
    comp = reward.components(D, T, success)
    formula = float(k10c.ref_k10a(success, D, T))
    if abs(float(comp["training_reward"]) - formula) > 1e-12:
        raise RuntimeError("K10Reward.components != ref_k10a")
    if abs(ep_r - formula) > 1e-8:
        raise RuntimeError(f"episode reward identity mismatch: {ep_r} vs {formula}")
    if abs((r_lat_sum + term_sum) - ep_r) > 1e-8:
        raise RuntimeError("step reward sum mismatch")
    if terminal_events != 1:
        raise RuntimeError(f"terminal_events != 1: {terminal_events}")
    if T == 0 and abs(ep_r) > 1e-12:
        raise RuntimeError(f"zero-service reward nonzero: {ep_r}")
    reward.end_episode(success)
    hist_after = float(k10c.sr_estimate(reward.hist)[0])
    avg_L = (D / T) if T > 0 else None
    ex = expert_counts(env)
    out = {
        "success": bool(success), "failure": env.failure,
        "termination_reason": env.terminated_reason or env.failure or ("success" if success else "unknown"),
        "terminal_reason": env.terminated_reason or env.failure or ("success" if success else "unknown"),
        "navigation_steps": int(env.step_idx), "decision_steps": int(env.step_idx),
        "service_attempt_count": int(env.service_attempt_count),
        "valid_mec_service_count": int(T), "valid_service_steps": int(T),
        "cumulative_e2e_ms": float(D), "cumulative_e2e_latency_ms": float(D),
        "avg_single_step_latency_ms": avg_L,
        "actual_episode_reward": float(ep_r), "original_reward": float(ep_r),
        "episode_reward": float(ep_r), "cumulative_latency_ms": float(D),
        "reward_success_component": float(comp["success_reward_component"]),
        "reward_latency_component": float(comp["latency_reward_component"]),
        "formula_episode_reward": float(comp["training_reward"]),
        "sum_step_rewards": float(r_lat_sum + term_sum),
        "reward_identity_error": float(abs(ep_r - formula)),
        "swse_contribution": (float(ep_r) if success else 0.0),
        "lcsr_120_contribution": (1.0 if (success and avg_L is not None and avg_L <= 120.0) else 0.0),
        "history_sr_before": float(sr_base),
        "history_sr_clipped_before": float(hist_clipped_before),
        "history_sr_after": float(hist_after),
        "history_len_before": int(hist_len_before), "history_len_after": int(len(reward.hist)),
        "no_feasible_mec_count": int(no_feasible_events),
        "no_feasible_initial": bool(no_feasible_initial),
        "no_feasible_after_action": bool(no_feasible_after_action),
        "expert_selection_counts": ex, "selected_expert_counts": ex,
        "selected_mec_counts": selected_mec_counts(env),
        "energy_j": float(env.cumulative_energy_j),
        "remaining_energy_j": float(env.remaining_energy_j),
        "zero_service_task": bool(T == 0),
        "mean_forward_m": float(env.step_idx) * 5.0,
        "unique_nav_actions": None,
    }
    out.update(_finalize_diag(diag))
    # remaining returns and critic prediction error statistics (always computed)
    gs = 0.0; gl = 0.0; gt = 0.0
    c_sse = c_sae = c_sy = c_sy2 = c_spred = 0.0
    s_sse = s_sae = s_sy = s_sy2 = s_spred = 0.0
    l_sse = l_sae = l_sy = l_sy2 = l_spred = 0.0
    for row in reversed(step_rows):
        rs = float(row.pop("r_s", 0.0)); rl = float(row.pop("r_l", 0.0))
        row.pop("T", None)
        gs += rs; gl += rl; gt += 0.1 * rs + 0.9 * rl
        row["G_S_remaining"] = gs; row["G_L_remaining"] = gl; row["G_total_remaining"] = gt
        pt = float(row["val_total"])
        c_sse += (pt - gt) ** 2; c_sae += abs(pt - gt); c_sy += gt; c_sy2 += gt * gt; c_spred += pt
        if variant == "C":
            ps = float(row["val_s"]); pl = float(row["val_l"])
            s_sse += (ps - gs) ** 2; s_sae += abs(ps - gs); s_sy += gs; s_sy2 += gs * gs; s_spred += ps
            l_sse += (pl - gl) ** 2; l_sae += abs(pl - gl); l_sy += gl; l_sy2 += gl * gl; l_spred += pl
    for row in step_rows:
        row.pop("action", None)
    ncrit = len(step_rows)
    out.update({
        "critic_n_steps": ncrit,
        "critic_total_sse": float(c_sse), "critic_total_sae": float(c_sae),
        "critic_total_sum_y": float(c_sy), "critic_total_sum_y2": float(c_sy2),
        "critic_total_sum_pred": float(c_spred),
        "critic_success_sse": float(s_sse), "critic_success_sae": float(s_sae),
        "critic_success_sum_y": float(s_sy), "critic_success_sum_y2": float(s_sy2),
        "critic_success_sum_pred": float(s_spred),
        "critic_latency_sse": float(l_sse), "critic_latency_sae": float(l_sae),
        "critic_latency_sum_y": float(l_sy), "critic_latency_sum_y2": float(l_sy2),
        "critic_latency_sum_pred": float(l_spred),
    })
    if step_log is not None and step_rows:
        out["_step_rows"] = step_rows
    return out


def audit_rows(rows, tasks, variant, ep, ck_sha):
    errs = []
    if len(rows) != len(tasks):
        errs.append(f"row count {len(rows)} != {len(tasks)}")
    seen = set(); hist = deque(maxlen=k10c.HIST_WINDOW)
    max_rew_err = 0.0; max_step_err = 0.0; max_hist_err = 0.0
    for i, r in enumerate(rows):
        t = tasks[i] if i < len(tasks) else None
        tid = str(r.get("task_id", ""))
        if tid in seen:
            errs.append(f"duplicate task_id {tid}")
        seen.add(tid)
        if t is not None:
            if tid != str(t["episode_id"]):
                errs.append(f"task_id/order mismatch row {i}: {tid} vs {t['episode_id']}")
            if int(r.get("task_index", -999)) != int(t["index"]):
                errs.append(f"task_index mismatch row {i}")
            if str(r.get("map_id", r.get("map"))) != str(t["map"]):
                errs.append(f"map mismatch row {i}")
        if r.get("variant_key") != variant:
            errs.append(f"variant mismatch row {i}")
        if r.get("checkpoint_episode") != ep:
            errs.append(f"episode mismatch row {i}")
        if str(r.get("checkpoint_sha256")) != str(ck_sha):
            errs.append(f"checkpoint sha mismatch row {i}")
        S = bool(r.get("success"))
        T = int(r.get("valid_mec_service_count", -1))
        D = float(r.get("cumulative_e2e_ms", float("nan")))
        if not math.isfinite(D) or D < -1e-9:
            errs.append(f"bad D row {i}")
        if T < 0:
            errs.append(f"negative T row {i}")
        if S and T <= 0:
            errs.append(f"success T<=0 row {i}")
        if T <= 0:
            if abs(float(r.get("actual_episode_reward", 0.0))) > 1e-10:
                errs.append(f"zero-service reward nonzero row {i}")
            if r.get("avg_single_step_latency_ms") is not None:
                errs.append(f"zero-service latency nonnull row {i}")
        else:
            L = D / T
            logged = r.get("avg_single_step_latency_ms")
            if logged is None or abs(float(logged) - L) > 1e-7:
                errs.append(f"avg latency mismatch row {i}")
        formula = float(k10c.ref_k10a(S, D, T))
        actual = float(r.get("actual_episode_reward", float("nan")))
        max_rew_err = max(max_rew_err, abs(actual - formula))
        if abs(actual - formula) > 1e-7:
            errs.append(f"reward formula mismatch row {i}: {actual} vs {formula}")
        if abs(float(r.get("sum_step_rewards", formula)) - actual) > 1e-7:
            errs.append(f"step sum mismatch row {i}")
        exp_before = float(k10c.sr_estimate(hist)[0])
        if abs(float(r.get("history_sr_before", exp_before)) - exp_before) > 1e-9:
            errs.append(f"history_sr_before mismatch row {i}")
        hist.append(1 if S else 0)
        exp_after = float(k10c.sr_estimate(hist)[0])
        if abs(float(r.get("history_sr_after", exp_after)) - exp_after) > 1e-9:
            errs.append(f"history_sr_after mismatch row {i}")
    return {"audit_pass": len(errs) == 0, "errors": errs[:50],
            "max_reward_formula_error": max_rew_err}


def aggregate_eval_diag(rows):
    keys = [
        "eval_n_decision_steps", "eval_same_expert_comparable_steps",
        "eval_same_expert_min_latency_hit_rate", "eval_same_expert_latency_regret_ms",
        "eval_dominance_violation_rate", "eval_dominated_probability_mass_mean",
        "eval_dominated_feasible_actions_total", "eval_dominated_extra_latency_ms_sum",
        "eval_dominated_extra_energy_j_sum", "eval_valid_pair_count_mean",
        "eval_prior_action_agreement_rate", "eval_prior_expert_agreement_rate",
        "eval_prior_correction_rate", "eval_correction_latency_diff_ms_mean",
        "eval_correction_quality_diff_mean", "eval_all_latency_diff_vs_prior_ms_mean",
        "eval_all_quality_diff_vs_prior_mean", "eval_prior_policy_entropy",
        "eval_fused_policy_entropy", "eval_kl_fused_prior", "eval_kl_prior_fused",
        "eval_residual_logit_mean", "eval_residual_logit_std", "eval_residual_logit_norm",
        "eval_centered_residual_logit_norm", "eval_prior_logit_range",
    ]
    out = {}
    n_steps = sum(int(r.get("eval_n_decision_steps", 0)) for r in rows)
    comp = sum(int(r.get("eval_same_expert_comparable_steps", 0)) for r in rows)
    out["n_decision_steps_total"] = n_steps
    out["same_expert_comparable_steps_total"] = comp
    if comp > 0:
        hit_sum = sum(float(r.get("eval_same_expert_min_latency_hit_rate") or 0.0) * int(r.get("eval_same_expert_comparable_steps", 0)) for r in rows)
        out["same_expert_min_latency_hit_rate"] = hit_sum / comp
        reg_sum = sum(float(r.get("eval_same_expert_latency_regret_ms") or 0.0) * int(r.get("eval_same_expert_comparable_steps", 0)) for r in rows)
        out["same_expert_latency_regret_ms_mean"] = reg_sum / comp
    else:
        out["same_expert_min_latency_hit_rate"] = None
        out["same_expert_latency_regret_ms_mean"] = None
    if n_steps > 0:
        out["dominance_violation_rate"] = sum(
            float(r.get("eval_dominance_violation_rate") or 0.0) * int(r.get("eval_n_decision_steps", 0)) for r in rows) / n_steps
        out["dominated_probability_mass_mean"] = sum(
            float(r.get("eval_dominated_probability_mass_mean") or 0.0) * int(r.get("eval_n_decision_steps", 0)) for r in rows) / n_steps
        out["valid_pair_count_mean"] = sum(
            float(r.get("eval_valid_pair_count_mean") or 0.0) * int(r.get("eval_n_decision_steps", 0)) for r in rows) / n_steps
    out["dominated_feasible_actions_total"] = sum(int(r.get("eval_dominated_feasible_actions_total", 0)) for r in rows)
    out["dominated_extra_latency_ms_sum"] = sum(float(r.get("eval_dominated_extra_latency_ms_sum") or 0.0) for r in rows)
    out["dominated_extra_energy_j_sum"] = sum(float(r.get("eval_dominated_extra_energy_j_sum") or 0.0) for r in rows)
    # B aggregates weighted by decision steps
    prior_steps = sum(int(r.get("eval_n_decision_steps", 0)) for r in rows if r.get("eval_prior_action_agreement_rate") is not None)
    if prior_steps > 0:
        out["prior_action_agreement_rate"] = sum(
            float(r["eval_prior_action_agreement_rate"]) * int(r["eval_n_decision_steps"]) for r in rows if r.get("eval_prior_action_agreement_rate") is not None) / prior_steps
        out["prior_expert_agreement_rate"] = sum(
            float(r["eval_prior_expert_agreement_rate"]) * int(r["eval_n_decision_steps"]) for r in rows if r.get("eval_prior_expert_agreement_rate") is not None) / prior_steps
        out["prior_correction_rate"] = sum(
            float(r["eval_prior_correction_rate"]) * int(r["eval_n_decision_steps"]) for r in rows if r.get("eval_prior_correction_rate") is not None) / prior_steps
        corr_steps = sum(int(r.get("eval_prior_correction_rate", 0.0) * int(r.get("eval_n_decision_steps", 0))) for r in rows)
        out["prior_total_steps"] = int(prior_steps)
        out["prior_correction_count"] = int(sum(int(r.get("eval_prior_correction_count", 0)) for r in rows))
        out["prior_agree_count"] = int(sum(int(r.get("eval_prior_agree_count", 0)) for r in rows))
        out["prior_expert_agree_count"] = int(sum(int(r.get("eval_prior_expert_agree_count", 0)) for r in rows))
        out["correction_lower_latency_count"] = int(sum(int(r.get("eval_correction_lower_latency_count", 0)) for r in rows))
        out["correction_higher_quality_count"] = int(sum(int(r.get("eval_correction_higher_quality_count", 0)) for r in rows))
        out["correction_lower_latency_rate_given_correction"] = (out["correction_lower_latency_count"] / corr_steps) if corr_steps > 0 else None
        out["correction_higher_quality_rate_given_correction"] = (out["correction_higher_quality_count"] / corr_steps) if corr_steps > 0 else None
        for k in ("eval_correction_latency_diff_ms_mean", "eval_correction_quality_diff_mean"):
            if corr_steps > 0:
                out[k.replace("eval_", "")] = sum(float(r.get(k) or 0.0) * float(r.get("eval_prior_correction_rate", 0.0)) * int(r.get("eval_n_decision_steps", 0)) for r in rows) / corr_steps
        for k in ("eval_all_latency_diff_vs_prior_ms_mean", "eval_all_quality_diff_vs_prior_mean",
                  "eval_prior_policy_entropy", "eval_fused_policy_entropy", "eval_kl_fused_prior",
                  "eval_kl_prior_fused", "eval_residual_logit_mean", "eval_residual_logit_std",
                  "eval_residual_logit_norm", "eval_centered_residual_logit_norm", "eval_prior_logit_range"):
            out[k.replace("eval_", "")] = sum(float(r.get(k) or 0.0) * int(r.get("eval_n_decision_steps", 0)) for r in rows) / prior_steps
    # policy entropy and critic prediction error aggregates
    if n_steps > 0:
        out["policy_entropy_mean"] = sum(float(r.get("eval_policy_entropy") or 0.0) * int(r.get("eval_n_decision_steps", 0)) for r in rows) / n_steps
    total_n = sum(int(r.get("critic_n_steps", 0)) for r in rows)
    if total_n > 0:
        sse = sum(float(r.get("critic_total_sse", 0.0)) for r in rows)
        sae = sum(float(r.get("critic_total_sae", 0.0)) for r in rows)
        sy = sum(float(r.get("critic_total_sum_y", 0.0)) for r in rows)
        sy2 = sum(float(r.get("critic_total_sum_y2", 0.0)) for r in rows)
        sp = sum(float(r.get("critic_total_sum_pred", 0.0)) for r in rows)
        var_y = sy2 - sy * sy / total_n
        out["critic_value_n"] = total_n
        out["critic_value_mae"] = sae / total_n
        out["critic_value_rmse"] = math.sqrt(sse / total_n)
        out["critic_value_bias"] = (sp - sy) / total_n
        out["critic_explained_variance"] = (1.0 - sse / var_y) if var_y > 1e-15 else None
        out["critic_pearson"] = None
        if any("critic_success_sse" in r for r in rows) and sum(float(r.get("critic_success_sse", 0.0)) for r in rows) >= 0:
            sse_s = sum(float(r.get("critic_success_sse", 0.0)) for r in rows)
            sae_s = sum(float(r.get("critic_success_sae", 0.0)) for r in rows)
            sy_s = sum(float(r.get("critic_success_sum_y", 0.0)) for r in rows)
            sy2_s = sum(float(r.get("critic_success_sum_y2", 0.0)) for r in rows)
            vars_ = sy2_s - sy_s * sy_s / total_n
            out["success_value_n"] = total_n
            out["success_value_mae"] = sae_s / total_n
            out["success_value_rmse"] = math.sqrt(sse_s / total_n)
            out["success_explained_variance"] = (1.0 - sse_s / vars_) if vars_ > 1e-15 else None
            sse_l = sum(float(r.get("critic_latency_sse", 0.0)) for r in rows)
            sae_l = sum(float(r.get("critic_latency_sae", 0.0)) for r in rows)
            sy_l = sum(float(r.get("critic_latency_sum_y", 0.0)) for r in rows)
            sy2_l = sum(float(r.get("critic_latency_sum_y2", 0.0)) for r in rows)
            varl = sy2_l - sy_l * sy_l / total_n
            out["latency_value_n"] = total_n
            out["latency_value_mae"] = sae_l / total_n
            out["latency_value_rmse"] = math.sqrt(sse_l / total_n)
            out["latency_explained_variance"] = (1.0 - sse_l / varl) if varl > 1e-15 else None
    return out


def normalize_rows_prior(rows, tasks, variant, ep, ck_sha, ck_path):
    for i, r in enumerate(rows):
        if int(r.get("order_idx", -1)) != i:
            raise SystemExit(f"journal order_idx mismatch row {i}")
        t = tasks[i]
        if str(r.get("task_id")) != str(t["episode_id"]) or int(r.get("task_index", -1)) != int(t["index"]):
            raise SystemExit(f"journal task identity mismatch row {i}")
        if r.get("variant_key") != variant or r.get("checkpoint_episode") != ep or str(r.get("checkpoint_sha256")) != str(ck_sha):
            raise SystemExit(f"journal meta mismatch row {i}")


def archive_invalid_output(out, reason):
    """Archive invalid partial/complete journal so job can rerun cleanly from task 0."""
    import shutil
    out = Path(out)
    ts = time.strftime("%Y%m%d_%H%M%S")
    bak = out / f"_invalid_backup_{ts}"
    bak.mkdir(parents=True, exist_ok=True)
    moved = []
    for name in ("journal.jsonl", "state.json", "complete.json", "DONE", "step_values.csv.gz"):
        src = out / name
        if src.exists():
            try:
                shutil.move(str(src), str(bak / name))
                moved.append(name)
            except Exception:
                pass
    with open(out / "RECOVERY_LOG.md", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} ARCHIVED_INVALID reason={reason} moved={moved} backup={bak.name}\n")
    print(f"[RECOVERY] archived invalid outputs ({reason}) -> {bak}", flush=True)
    return bak


def load_journal_rows(jp):
    p = Path(jp)
    if not p.exists():
        return []
    data = p.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n")
        with open(p, "r+b") as f:
            f.truncate(cut + 1 if cut >= 0 else 0)
        data = data[:cut + 1 if cut >= 0 else 0]
    return [json.loads(ln) for ln in data.decode("utf-8").splitlines() if ln.strip()]


def append_row(jp, row):
    p = Path(jp)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=ic._json_default) + "\n")
        f.flush(); os.fsync(f.fileno())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev300", "val_seen"], required=True)
    ap.add_argument("--variant", choices=["A", "B", "C", "K11-A-PPO-A", "K11-A-PPO-B", "K11-A-PPO-C"], required=True)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--checkpoint-sha256", default="")
    ap.add_argument("--log-steps", action="store_true")
    args = ap.parse_args()
    variant = args.variant if args.variant in ("A", "B", "C") else ic.VARIANT_REV[args.variant]
    variant_name = ic.VARIANT_MAP[variant]
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "2")))
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    ck_path = Path(args.checkpoint)
    if not ck_path.exists():
        raise SystemExit(f"checkpoint missing: {ck_path}")
    ck_sha = ic.sha256_file(ck_path)
    if args.checkpoint_sha256 and args.checkpoint_sha256 != ck_sha:
        raise SystemExit("checkpoint SHA mismatch")
    tasks, mpath, msha = ic.load_tasks(args.split)
    if args.max_tasks:
        tasks = tasks[:args.max_tasks]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lockf = open(out / "worker.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER WORKER HOLDS LOCK", out, flush=True); return 3
    jp = out / "journal.jsonl"; done_p = out / "DONE"; done_meta_p = out / "complete.json"
    rows = []
    hist = deque(maxlen=k10c.HIST_WINDOW)
    if done_p.exists() and not args.max_tasks:
        try:
            rows0 = load_journal_rows(jp)
            aud0 = audit_rows(rows0, tasks, variant, args.episode, ck_sha)
            if aud0["audit_pass"]:
                print(f"ALREADY_DONE {variant_name} {args.split} n={len(rows0)}", flush=True); return 0
            archive_invalid_output(out, "existing DONE journal failed audit")
            rows = []
        except Exception as e:
            archive_invalid_output(out, f"existing DONE journal unreadable: {type(e).__name__}: {e}")
            rows = []
    else:
        try:
            rows = load_journal_rows(jp)
            if len(rows) > len(tasks):
                raise RuntimeError(f"journal rows {len(rows)} > tasks {len(tasks)}")
            normalize_rows_prior(rows, tasks, variant, args.episode, ck_sha, ck_path)
            for i, r in enumerate(rows):
                exp_before = float(k10c.sr_estimate(hist)[0])
                if abs(float(r.get("history_sr_before", exp_before)) - exp_before) > 1e-9:
                    raise RuntimeError(f"history_sr_before mismatch row {i}")
                hist.append(1 if bool(r.get("success")) else 0)
                exp_after = float(k10c.sr_estimate(hist)[0])
                if abs(float(r.get("history_sr_after", exp_after)) - exp_after) > 1e-9:
                    raise RuntimeError(f"history_sr_after mismatch row {i}")
        except Exception as e:
            reason = f"{type(e).__name__}: {e}"
            archive_invalid_output(out, reason)
            rows = []; hist = deque(maxlen=k10c.HIST_WINDOW)
    start = len(rows)
    if start == len(tasks) and not args.max_tasks:
        aud = audit_rows(rows, tasks, variant, args.episode, ck_sha)
        if not aud["audit_pass"]:
            archive_invalid_output(out, f"complete journal audit failed: {aud['errors'][:3]}")
            rows = []; hist = deque(maxlen=k10c.HIST_WINDOW); start = 0
        else:
            met = ic.compute_metrics(rows)
            comp = {"job_id": f"{args.split}:{variant_name}:ep{args.episode}", "split": args.split,
                    "variant_key": variant, "variant": variant_name, "checkpoint_episode": args.episode,
                    "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha, "n_rows": len(rows),
                    "audit_pass": True, "metrics": met, "extra_diag": aggregate_eval_diag(rows),
                    "finished_at": ic.now_bjt()}
            ic.write_json_atomic(done_meta_p, comp); done_p.write_text("done\n")
            print(f"ALREADY_COMPLETE {variant_name} {args.split} n={len(rows)}", flush=True); return 0
    ck, ag = ic.load_policy_for_eval(ck_path, variant, args.device)
    if int(ck.get("episode", -1)) != int(args.episode):
        raise SystemExit(f"checkpoint episode {ck.get('episode')} != requested {args.episode}")
    qt, q_sr, q_f1, q_sr64, q_map = ic.load_quality_tables()
    pool, env_cfg, env, ctx = ic.make_env(args.device)
    if dict(ck.get("predictor_sha", {})) != dict(ctx.sha):
        raise SystemExit("predictor SHA mismatch checkpoint vs eval")
    reward = ic.make_reward(); reward.hist.clear(); reward.hist.extend(list(hist))
    meta = {
        "job_id": f"{args.split}:{variant_name}:ep{args.episode}", "split": args.split,
        "variant_key": variant, "variant": variant_name, "checkpoint_episode": args.episode,
        "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
        "device": args.device, "seed": args.seed, "manifest_sha256": msha,
        "n_tasks_expected": len(tasks), "max_tasks_smoke": args.max_tasks or None,
        "reward": {"config_name": "K10-A", "alpha": ic.ALPHA, "beta": ic.BETA, "lambda_hist": 0.0,
                   "d_ref_ms": ic.D_REF, "gamma": ic.GAMMA},
        "quality": {"q_sr": q_sr.tolist(), "expert_order": ic.EXPERT_ORDER,
                    "prior_path": qt["prior_path"], "prior_sha256": qt["prior_sha256"]},
        "started_or_resumed_at": ic.now_bjt(),
    }
    rmp = out / "run_meta.json"
    if not rmp.exists():
        ic.write_json_atomic(rmp, meta)
    else:
        old = json.loads(rmp.read_text())
        for k in ("split", "variant_key", "checkpoint_episode", "checkpoint_sha256", "n_tasks_expected"):
            if str(old.get(k)) != str(meta.get(k)):
                raise SystemExit(f"run_meta mismatch {k}")
    step_files = []
    if args.log_steps:
        import gzip
        gz_path = out / "step_values.csv.gz"
        new_gz = (not gz_path.exists()) or gz_path.stat().st_size == 0
        step_files.append(gzip.open(gz_path, "at", encoding="utf-8"))
        if new_gz:
            step_files[0].write("task_index,task_id,step,action,val_s,val_l,val_total,val,G_S_remaining,G_L_remaining,G_total_remaining\n")
    t0 = time.time(); n_new = 0
    print(f"EVAL_START {variant_name} {args.split} ep={args.episode} start={start}/{len(tasks)} device={args.device}", flush=True)
    with open(jp, "a", encoding="utf-8") as jf:
        for oi in range(start, len(tasks)):
            task = tasks[oi]
            step_log_enabled = args.log_steps
            res = eval_one_task(env, env_cfg, reward, ctx, ag, variant, q_sr, q_f1, q_sr64,
                                args.device, task, q_map, step_log=True if step_log_enabled else None)
            step_rows = res.pop("_step_rows", [])
            if args.log_steps:
                for sr in step_rows:
                    step_files[0].write(",".join(str(x) for x in [
                        int(task["index"]), task["episode_id"], sr.get("step"), sr.get("action"),
                        sr.get("val_s", ""), sr.get("val_l", ""), sr.get("val_total", ""), sr.get("val", ""),
                        sr.get("G_S_remaining"), sr.get("G_L_remaining"), sr.get("G_total_remaining")]) + "\n")
            row = {
                "split": args.split, "variant_key": variant, "variant": variant_name,
                "experiment": variant_name, "strategy_key": variant_name,
                "algorithm": "ppo", "strategy_name": variant_name,
                "checkpoint_episode": args.episode, "checkpoint_path": str(ck_path),
                "checkpoint_sha256": ck_sha, "task_index": int(task["index"]),
                "task_id": task["episode_id"], "order_idx": int(oi),
                "map": task["map"], "map_id": task["map"], **res, "timestamp": time.time(),
            }
            jf.write(json.dumps(row, ensure_ascii=False, default=ic._json_default) + "\n")
            jf.flush(); os.fsync(jf.fileno())
            rows.append(row); n_new += 1
            state_obj = {
                "job_id": meta["job_id"], "split": args.split, "variant_key": variant,
                "variant": variant_name, "checkpoint_episode": args.episode,
                "checkpoint_sha256": ck_sha, "completed_tasks": len(rows),
                "last_completed_task_id": task["episode_id"], "last_update_time": time.time(),
                "history_sr_next_raw": float(k10c.sr_estimate(reward.hist)[0]),
                "history_len": int(len(reward.hist)), "done": len(rows) == len(tasks),
                "updated_at": ic.now_bjt(),
            }
            ic.write_json_atomic(out / "state.json", state_obj)
            if n_new % 10 == 0 or oi + 1 == len(tasks):
                elapsed = time.time() - t0
                rate = n_new / max(elapsed, 1e-9)
                eta = (len(tasks) - oi - 1) / max(rate, 1e-9)
                print(f"[{args.split}/{variant_name}/ep{args.episode}] {oi+1}/{len(tasks)} rate={rate*60:.2f}/min eta={eta/60:.1f}min", flush=True)
    if args.log_steps:
        for f in step_files: f.close()
    aud = audit_rows(rows, tasks, variant, args.episode, ck_sha)
    if not aud["audit_pass"]:
        raise SystemExit(f"final journal audit FAILED: {aud['errors'][:10]}")
    met = ic.compute_metrics(rows)
    extra = aggregate_eval_diag(rows)
    comp = {"job_id": meta["job_id"], "split": args.split, "variant_key": variant,
            "variant": variant_name, "checkpoint_episode": args.episode,
            "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
            "n_rows": len(rows), "audit_pass": True, "metrics": met,
            "extra_diag": extra, "audit": aud, "finished_at": ic.now_bjt(),
            "elapsed_sec": time.time() - t0}
    ic.write_json_atomic(done_meta_p, comp)
    done_p.write_text("done\n")
    print(f"DONE_EVAL {variant_name} {args.split} n={len(rows)} metrics={json.dumps({k: met.get(k) for k in ('avg_reward','sr','success_avg_single_step_latency_ms','swse','lcsr_120')})}", flush=True)


if __name__ == "__main__":
    main()
