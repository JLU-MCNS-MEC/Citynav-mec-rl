#!/usr/bin/env python3
"""K11-A PPO Improvement trainer for variants A/B/C.

Single-factor ablation relative to original K11-A PPO:
  A: + eta_phy * physical dominance ranking auxiliary loss on raw Actor logits
  B: prior-guided residual Actor logits = beta_prior*U_prior(RAGA-SR) + Delta_theta(s)
  C: dual-critic (shared body, pi + V_S + V_L), decomposed reward/GAE, combined advantage

Environment, 159-d state, 10-d actions, reward, tasks, task order, seed,
frozen experts/predictors, PPO base hyperparameters, LR schedule and episode
boundary/buffer update mechanics are unchanged. No historical DRL weights are
loaded for initialization. All weights start from Episode 0 random init.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import imp_common as ic
k10c = ic.k10c

BASE_STATE = None


def prepare_history_resume(hist_p: Path, start_ep: int, fresh: bool):
    if fresh:
        if hist_p.exists() and hist_p.stat().st_size > 0:
            raise SystemExit(f"fresh run but {hist_p} non-empty; refusing duplicate logs")
        return [], hist_p
    if not hist_p.exists():
        if start_ep == 0:
            return [], hist_p
        raise SystemExit(f"resume ep={start_ep} but history.jsonl missing")
    rows = ic.read_jsonl(hist_p)
    eps = [int(r["episode"]) for r in rows]
    if len(set(eps)) != len(eps):
        raise SystemExit("duplicate episodes in history before resume")
    if any(e > start_ep for e in eps):
        bak = hist_p.with_name(hist_p.name + f".truncated_bak_{time.strftime('%Y%m%d_%H%M%S')}")
        shutil.copy2(hist_p, bak)
        kept = sorted([r for r in rows if int(r["episode"]) <= start_ep], key=lambda r: int(r["episode"]))
        hist_p.write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
        rows = kept; eps = [int(r["episode"]) for r in rows]
    if eps != list(range(1, start_ep + 1)):
        raise SystemExit(f"resume history episodes not contiguous 1..{start_ep}: n={len(eps)}")
    return rows, hist_p


def shares(env):
    ex = {k: 0 for k in ic.EXPERT_ORDER}
    for i, v in enumerate(env.model_selection):
        ex[env.nodes[i]["model_type"]] += int(v)
    return ex, env.model_selection.astype(int).tolist()


def new_diag():
    return {
        "n_action_steps": 0, "same_expert_comparable_steps": 0,
        "same_expert_min_hit_count": 0, "same_expert_regret_sum_ms": 0.0,
        "same_expert_regret_max_ms": 0.0,
        "dominance_violation_count": 0, "dominated_feasible_actions_total": 0,
        "dominated_probability_mass_sum": 0.0, "dominated_probability_mass_steps": 0,
        "dominated_extra_latency_sum_ms": 0.0, "dominated_extra_energy_sum_j": 0.0,
        "valid_pair_count_sum": 0, "valid_pair_count_steps": 0,
        # B-specific
        "prior_total_steps": 0, "prior_agree_count": 0, "prior_expert_agree_count": 0,
        "det_prior_agree_count": 0, "det_prior_expert_agree_count": 0,
        "correction_count": 0, "correction_latency_diff_sum_ms": 0.0,
        "correction_quality_diff_sum": 0.0,
        "all_latency_diff_vs_prior_sum_ms": 0.0, "all_quality_diff_vs_prior_sum": 0.0,
        "prior_entropy_sum": 0.0, "fused_entropy_sum": 0.0,
        "kl_fused_prior_sum": 0.0, "kl_prior_fused_sum": 0.0,
        "residual_logit_mean_sum": 0.0, "residual_logit_std_sum": 0.0,
        "residual_logit_norm_sum": 0.0, "centered_residual_logit_norm_sum": 0.0,
        "prior_logit_range_sum": 0.0,
    }


def run_episode_imp(env, reward, variant, ag, s, meta, percept, ctx, env_cfg, q_sr, q_f1,
                    q_sr64, device, explore, ppo_buf, on_transition):
    v = variant if variant in ("A", "B", "C") else ic.VARIANT_REV[variant]
    ep_r = 0.0; r_lat_sum = 0.0; term_sum = 0.0
    terminal_events = 0; term_nonzero_events = 0
    feas_counts = []; cov_counts = []; regret_list = []; min_list = []
    buffered_reward_sum = 0.0; n_transitions = 0; n_buffer_terminal = 0
    no_feasible_events = 0; no_feasible_initial = False; no_feasible_after_action = False
    per_step_latency_sum = 0.0; n_service_events = 0
    diag = new_diag()

    def add_row(s_cur, meta_cur, a, logp, val, extras, lats, ens, mts, fm, s2, m2,
                delay_ms, r_lat, term_comp, success_term, terminal, reward_v,
                d_cum, n_service, r_s, r_l):
        row = {
            "s": s_cur, "m": np.asarray(meta_cur["feasible_mec_mask"], np.float32),
            "a": int(a), "reward": float(reward_v), "terminal": bool(terminal),
            "success": bool(success_term), "r_latency": float(r_lat),
            "terminal_comp": float(term_comp), "delay_ms": float(delay_ms),
            "d_cum_ms": float(d_cum), "n_service": int(n_service),
            "denominator": float(ic.D_REF), "logp": float(logp), "val": float(val),
            "s2": np.asarray(s2, np.float32), "m2": np.asarray(m2, np.float32),
        }
        if v == "A":
            pv, pw, _ = ic.build_physical_pairs(lats, ens, mts, fm)
            row.update({"pair_valid": pv, "pair_weight": pw, "cand_latency": lats,
                        "cand_energy": ens, "expert_idx": mts, "feasible": fm.astype(np.float32)})
        elif v == "B":
            row.update({"prior_logits": extras["prior_logits"], "prior_u": extras["prior_u"],
                        "prior_action": int(extras["prior_action"]),
                        "cand_latency": lats, "cand_energy": ens,
                        "expert_idx": mts, "feasible": fm.astype(np.float32)})
        elif v == "C":
            row.update({"r_s": float(r_s), "r_l": float(r_l),
                        "val_s": float(extras["val_s"]), "val_l": float(extras["val_l"])})
        ppo_buf.add(row)

    while True:
        fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
        feas_counts.append(int(fm.sum()))
        cov_counts.append(int(np.asarray(meta["coverage_valid_mask"]).sum()))
        rows_c, lats, ens, mts, fm_c = ic.candidate_arrays(env, meta)
        if not np.array_equal(fm.astype(bool), fm_c.astype(bool)):
            raise RuntimeError("feasible mask mismatch between state meta and candidate table")
        a, logp, val, extras = ic.policy_step(v, ag, s, meta, lats, ens, mts, fm, q_sr64,
                                              device, explore=explore)
        if a is None:
            t_before = int(env.completed_inference_count); d_before = float(env.cumulative_coll_latency_ms)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms); n_svc = int(env.completed_inference_count)
            if n_svc != t_before:
                raise RuntimeError("env completed_inference_count changed on None step")
            r, rl, term, c_new = reward.step(new_d, n_svc, True, bool(env.success))
            ep_r += r; r_lat_sum += rl; term_sum += term; terminal_events += 1
            if term > 0: term_nonzero_events += 1
            d_step = max(new_d - d_before, 0.0); per_step_latency_sum += d_step
            if n_transitions == 0:
                no_feasible_initial = True
            else:
                no_feasible_after_action = True
            no_feasible_events += 1
            break
        # physical + prior diagnostics on decision state
        probs = extras.get("probs_np")
        pinfo = ic.physical_step_info(lats, ens, mts, fm, a, probs)
        diag["n_action_steps"] += 1
        diag["valid_pair_count_sum"] += int(pinfo["valid_pair_count"]); diag["valid_pair_count_steps"] += 1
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
        if v == "B":
            pa = int(extras["prior_action"]); pe = int(extras["prior_expert"])
            se = int(mts[a]); det_a = int(extras["det_action"]); det_e = int(mts[det_a])
            diag["prior_total_steps"] += 1
            diag["prior_agree_count"] += int(a == pa)
            diag["prior_expert_agree_count"] += int(se == pe)
            diag["det_prior_agree_count"] += int(det_a == pa)
            diag["det_prior_expert_agree_count"] += int(det_e == pe)
            if a != pa:
                diag["correction_count"] += 1
                diag["correction_latency_diff_sum_ms"] += float(lats[a] - lats[pa])
                diag["correction_quality_diff_sum"] += float(q_sr64[se] - q_sr64[pe])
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

        env.prepare(percept)
        prev_d = float(env.cumulative_coll_latency_ms); prev_t = int(env.completed_inference_count)
        _, done_env, _ = env.step(int(a))
        new_d = float(env.cumulative_coll_latency_ms); new_t = int(env.completed_inference_count)
        if new_t != prev_t + 1:
            raise RuntimeError(f"valid MEC action did not increment completed_inference_count by 1: {prev_t}->{new_t}")
        d_step = max(new_d - prev_d, 0.0); per_step_latency_sum += d_step; n_service_events += 1
        r, rl, term, c_new = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        ep_r += r; r_lat_sum += rl; term_sum += term
        if done_env:
            terminal_events += 1
            if term > 0: term_nonzero_events += 1
            success = bool(env.success)
            rs = 1.0 if success else 0.0
            rl_unw = (rl / ic.BETA + (1.0 if new_t > 0 else 0.0))
            s2 = np.zeros_like(s); m2 = np.zeros(ic.N_ACT, np.float32)
            add_row(s, meta, a, logp, val, extras, lats, ens, mts, fm, s2, m2,
                    d_step, rl, term, success, True, r, new_d, new_t, rs, rl_unw)
            buffered_reward_sum += r; n_transitions += 1; n_buffer_terminal += 1
            if on_transition is not None: on_transition()
            break
        env.clear_cache(); percept2 = env.perceive()
        s2, meta2 = ic.build_state(env, env_cfg, reward, percept2, ctx, q_sr, q_f1)
        if not bool(np.any(np.asarray(meta2["feasible_mec_mask"]) > 0.5)):
            prev_d2 = float(env.cumulative_coll_latency_ms); prev_t2 = int(env.completed_inference_count)
            env.step(None)
            new_d2 = float(env.cumulative_coll_latency_ms); n2 = int(env.completed_inference_count)
            if n2 != prev_t2:
                raise RuntimeError("completed_inference_count changed on after-action None step")
            r2, rl2, term2, c2 = reward.step(new_d2, n2, True, bool(env.success))
            ep_r += r2; r_lat_sum += rl2; term_sum += term2; terminal_events += 1
            if term2 > 0: term_nonzero_events += 1
            d_step2 = max(new_d2 - prev_d2, 0.0); per_step_latency_sum += d_step2
            no_feasible_after_action = True; no_feasible_events += 1
            success = bool(env.success)
            r_trans = r + r2; rl_trans = rl + rl2; term_trans = term + term2
            rs = 1.0 if success else 0.0
            rl_unw = rl_trans / ic.BETA + (1.0 if n2 > 0 else 0.0)
            s2_t = np.zeros_like(s); m2_t = np.zeros(ic.N_ACT, np.float32)
            add_row(s, meta, a, logp, val, extras, lats, ens, mts, fm, s2_t, m2_t,
                    d_step + d_step2, rl_trans, term_trans, success, True, r_trans,
                    new_d2, n2, rs, rl_unw)
            buffered_reward_sum += r_trans; n_transitions += 1; n_buffer_terminal += 1
            if on_transition is not None: on_transition()
            break
        # nonterminal transition
        rs = 0.0; rl_unw = rl / ic.BETA
        add_row(s, meta, a, logp, val, extras, lats, ens, mts, fm, s2,
                np.asarray(meta2["feasible_mec_mask"], np.float32),
                d_step, rl, 0.0, False, False, r, new_d, new_t, rs, rl_unw)
        buffered_reward_sum += r; n_transitions += 1
        if on_transition is not None: on_transition()
        s, meta, percept = s2, meta2, percept2
    return {
        "ep_r": float(ep_r), "r_lat_sum": float(r_lat_sum), "terminal_reward_sum": float(term_sum),
        "terminal_events": int(terminal_events), "terminal_nonzero_events": int(term_nonzero_events),
        "per_step_latency_sum": float(per_step_latency_sum), "n_service_events": int(n_service_events),
        "regret": regret_list, "mins": min_list, "feas_counts": feas_counts, "cov_counts": cov_counts,
        "buffered_reward_sum": float(buffered_reward_sum), "n_transitions": int(n_transitions),
        "n_buffer_terminal": int(n_buffer_terminal),
        "no_feasible_initial": bool(no_feasible_initial),
        "no_feasible_after_action": bool(no_feasible_after_action),
        "no_feasible_events": int(no_feasible_events), "diag": diag,
    }


def diag_episode_fields(diag, variant, last_update):
    d = {}
    n = diag["n_action_steps"]
    d["n_action_steps"] = n
    comp = diag["same_expert_comparable_steps"]
    d["same_expert_comparable_steps"] = comp
    d["same_expert_min_latency_hit_rate"] = (diag["same_expert_min_hit_count"] / comp) if comp > 0 else None
    d["same_expert_latency_regret"] = (diag["same_expert_regret_sum_ms"] / comp) if comp > 0 else None
    d["same_expert_latency_regret_max"] = diag["same_expert_regret_max_ms"] if comp > 0 else None
    d["instantaneous_dominance_violation_rate"] = (diag["dominance_violation_count"] / n) if n > 0 else None
    d["dominated_feasible_actions_total"] = diag["dominated_feasible_actions_total"]
    d["dominated_probability_mass"] = (diag["dominated_probability_mass_sum"] / diag["dominated_probability_mass_steps"]) if diag["dominated_probability_mass_steps"] > 0 else None
    d["dominated_extra_latency_ms_sum"] = diag["dominated_extra_latency_sum_ms"]
    d["dominated_extra_energy_j_sum"] = diag["dominated_extra_energy_sum_j"]
    d["valid_pair_count"] = (diag["valid_pair_count_sum"] / diag["valid_pair_count_steps"]) if diag["valid_pair_count_steps"] > 0 else None
    d["total_valid_pairs"] = diag["valid_pair_count_sum"]
    if variant == "B":
        nt = diag["prior_total_steps"]
        d["ppo_raga_action_agreement_rate"] = (diag["prior_agree_count"] / nt) if nt > 0 else None
        d["ppo_raga_expert_agreement_rate"] = (diag["prior_expert_agree_count"] / nt) if nt > 0 else None
        d["deterministic_fused_prior_action_agreement_rate"] = (diag["det_prior_agree_count"] / nt) if nt > 0 else None
        d["deterministic_fused_prior_expert_agreement_rate"] = (diag["det_prior_expert_agree_count"] / nt) if nt > 0 else None
        d["prior_correction_rate"] = (diag["correction_count"] / nt) if nt > 0 else None
        nc = diag["correction_count"]
        d["correction_latency_diff_ms_mean"] = (diag["correction_latency_diff_sum_ms"] / nc) if nc > 0 else 0.0
        d["correction_quality_diff_mean"] = (diag["correction_quality_diff_sum"] / nc) if nc > 0 else 0.0
        d["all_latency_diff_vs_prior_ms_mean"] = (diag["all_latency_diff_vs_prior_sum_ms"] / nt) if nt > 0 else None
        d["all_quality_diff_vs_prior_mean"] = (diag["all_quality_diff_vs_prior_sum"] / nt) if nt > 0 else None
        d["prior_policy_entropy"] = (diag["prior_entropy_sum"] / nt) if nt > 0 else None
        d["fused_policy_entropy"] = (diag["fused_entropy_sum"] / nt) if nt > 0 else None
        d["kl_fused_prior"] = (diag["kl_fused_prior_sum"] / nt) if nt > 0 else None
        d["kl_prior_fused"] = (diag["kl_prior_fused_sum"] / nt) if nt > 0 else None
        d["residual_logit_mean"] = (diag["residual_logit_mean_sum"] / nt) if nt > 0 else None
        d["residual_logit_std"] = (diag["residual_logit_std_sum"] / nt) if nt > 0 else None
        d["residual_logit_norm"] = (diag["residual_logit_norm_sum"] / nt) if nt > 0 else None
        d["centered_residual_logit_norm"] = (diag["centered_residual_logit_norm_sum"] / nt) if nt > 0 else None
        d["prior_logit_range"] = (diag["prior_logit_range_sum"] / nt) if nt > 0 else None
    elif variant == "A":
        d["physical_ranking_loss"] = last_update.get("mb_mean_physical_ranking_loss", last_update.get("physical_ranking_loss"))
        d["weighted_physical_loss"] = last_update.get("mb_mean_weighted_physical_loss", last_update.get("weighted_physical_loss"))
        d["auxiliary_gradient_norm"] = last_update.get("mb_mean_auxiliary_gradient_norm", last_update.get("auxiliary_gradient_norm"))
        d["policy_gradient_norm"] = last_update.get("mb_mean_policy_gradient_norm", last_update.get("policy_gradient_norm"))
        d["physical_pair_count_minibatch_mean"] = last_update.get("mb_mean_physical_pair_count_minibatch_mean",
                                                                  last_update.get("physical_pair_count_minibatch_mean"))
    return d


def stage_stats(rows, variant, algo):
    def agg(sub):
        if not sub:
            return None
        n = len(sub)
        succ = [r for r in sub if r["success"]]
        fail = [r for r in sub if not r["success"]]
        valid = [r for r in sub if int(r.get("valid_service_count", 0)) > 0]
        Lsucc = [float(r["avg_single_step_latency_ms"]) for r in succ if r.get("avg_single_step_latency_ms") is not None]
        Lall = [float(r["avg_single_step_latency_ms"]) for r in valid if r.get("avg_single_step_latency_ms") is not None]
        return {
            "n": n, "n_success": len(succ), "n_failure": len(fail),
            "sr": len(succ) / n if n else 0.0,
            "avg_reward": float(np.mean([float(r["actual_episode_reward"]) for r in sub])),
            "success_single_step_latency_ms": float(np.mean(Lsucc)) if succ and len(Lsucc) == len(succ) else None,
            "all_task_single_step_latency_ms": float(np.mean(Lall)) if valid and len(Lall) == len(valid) else None,
            "mean_steps": float(np.mean([float(r["navigation_steps"]) for r in sub])),
        }
    return {"episode": len(rows), "variant": variant, "algorithm": algo,
            "first500": agg(rows[:500]), "last500": agg(rows[-500:]),
            "last1000": agg(rows[-1000:]), "last100": agg(rows[-100:])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["A", "B", "C", "K11-A-PPO-A", "K11-A-PPO-B", "K11-A-PPO-C"], required=True)
    ap.add_argument("--episodes", type=int, default=ic.EPISODES)
    ap.add_argument("--seed", type=int, default=ic.SEED)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default="")
    ap.add_argument("--save-every", type=int, default=100)
    args = ap.parse_args()
    variant = args.variant if args.variant in ("A", "B", "C") else ic.VARIANT_REV[args.variant]
    variant_name = ic.VARIANT_MAP[variant]
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    out = Path(args.out)
    if not args.resume:
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"fresh run requires empty out dir: {out}")
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    qt, q_sr, q_f1, q_sr64, q_map = ic.load_quality_tables()
    pool, env_cfg, env, ctx = ic.make_env(args.device)
    pred_sha = dict(ctx.sha)
    expected_pred = ic.CONFIG["training_data"]["predictor_sha"]
    for k, v in expected_pred.items():
        if pred_sha.get(k) != v:
            raise SystemExit(f"predictor SHA mismatch {k}: {pred_sha.get(k)} != {v}")
    train_tasks, orders, tasks_path, orders_path = ic.load_train_data()
    round_size = len(orders[0])
    if len(train_tasks) != round_size:
        raise SystemExit(f"train tasks {len(train_tasks)} != round size {round_size}")
    tasks_sha = ic.sha256_file(tasks_path); orders_sha = ic.sha256_file(orders_path)
    cfg = {
        "gamma": ic.GAMMA, "episodes": args.episodes, "seed": args.seed,
        "batch": 128, "warmup": 0, "replay_cap": 50000, "hidden": 256,
        "lr_dqn": 1e-4, "lr_actor": ic.LR_START, "tau": 0.005,
        "target_sync_steps": 200, "ppo_epochs": ic.PPO_EPOCHS,
        "ppo_clip": ic.CLIP, "gae_lambda": 0.95, "eval_every": 500,
        "sac_eta": 0.5, "policy_delay": 2, "sac_critic_clip": 1.0,
        "lambda_quality": 1.0, "lambda_latency": 0.5,
        "ppo_minibatch": ic.MINIBATCH, "ppo_entropy": ic.ENTROPY_COEF,
        "ppo_target_kl": ic.TARGET_KL, "ppo_gae_lambda": ic.GAE_LAMBDA,
        "sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5, "sac_alpha_max": 1e-3,
        "sac_auto_alpha": True, "update_every": 4,
        "gradient_clip": ic.GRAD_CLIP, "value_loss_coef": ic.VALUE_COEF,
        "lr_schedule_episodes": ic.LR_SCHEDULE, "lr_final": ic.LR_END,
        "_pool": {"version": pool.version, "sha256": dict(pool.sha256), "checkpoints": dict(pool.checkpoints)},
        "improvement_variant": variant_name,
    }
    reward = ic.make_reward()
    ag = ic.make_agent(variant, args.device, cfg)
    ppo_buf = ic.ImpPpoBuffer(variant)
    q_meta = {"order": ic.EXPERT_ORDER, "q_sr": q_sr.tolist(), "q_f1": q_f1.tolist(),
              "prior_path": qt["prior_path"], "prior_sha256": qt["prior_sha256"]}
    global_step = 0; updates = 0; start_ep = 0
    if args.resume:
        ck = ic.load_checkpoint_for_resume(args.resume, variant, ag, args.device)
        if ck.get("predictor_sha") and dict(ck["predictor_sha"]) != pred_sha:
            raise SystemExit("resume predictor SHA mismatch")
        if ck.get("config", {}).get("seed") != args.seed:
            raise SystemExit("resume seed mismatch")
        if ck.get("config", {}).get("tasks_sha256") not in (None, tasks_sha) and ck.get("config", {}).get("p9d", {}).get("tasks_sha256") not in (None, tasks_sha):
            raise SystemExit("resume tasks SHA mismatch")
        if ck.get("config", {}).get("orders_sha256") not in (None, orders_sha) and ck.get("config", {}).get("p9d", {}).get("orders_sha256") not in (None, orders_sha):
            raise SystemExit("resume orders SHA mismatch")
        rs = ck.get("rng_state", {})
        if rs:
            torch.set_rng_state(rs["torch"])
            if rs.get("cuda"):
                torch.cuda.set_rng_state_all(rs["cuda"])
            np.random.set_state(rs["numpy"])
            random.setstate(rs["python"])
        global_step = int(ck.get("global_step", 0)); start_ep = int(ck.get("episode", 0))
        updates = int(ck.get("updates", 0))
        reward.hist.clear(); reward.hist.extend(ck.get("hist_sr", []))
        if ck.get("ppo_buf") is not None:
            ppo_buf.load_state_dict(ck["ppo_buf"])
        print(f"[resume] {variant_name} ep={start_ep} step={global_step} updates={updates} buf={len(ppo_buf)}", flush=True)
    rows_prev, hist_p = prepare_history_resume(out / "history.jsonl", start_ep, args.resume == "")
    eff = {
        "experiment": variant_name, "variant": variant_name, "variant_key": variant,
        "algorithm": "ppo", "state_mode": "pred", "state_dim": ic.STATE_DIM,
        "action_dim": ic.N_ACT, "episodes": args.episodes, "schedule": ic.LR_SCHEDULE,
        "seed": args.seed, "reward_family": "K10", "k10_config": "K10-A",
        "alpha": ic.ALPHA, "beta": ic.BETA, "lambda_hist": 0.0, "d_ref_ms": ic.D_REF,
        "gamma": ic.GAMMA, "state_mechanism": "K11-A closed-loop SR replaces Macro-F1 at indices 154:159",
        "tasks_file": str(tasks_path), "orders_file": str(orders_path),
        "tasks_sha256": tasks_sha, "orders_sha256": orders_sha,
        "predictor_sha": pred_sha, "config": cfg,
        "ppo_rollout": ic.ROLLOUT,
        "method": {
            "A": {"eta_phy": ic.ETA_PHY, "latency_tie_tol_ms": ic.LAT_TOL, "energy_tie_tol_j": ic.EN_TOL},
            "B": {"beta_prior": ic.BETA_PRIOR, "prior": "RAGA-SR U=0.1*Q_SR+0.9*(1-d/400); zero residual pi init"},
            "C": {"dual_critic": True, "reward_decomposition": "r_S=1{terminal success}; r_L=r_lat/0.9+1{terminal and T>0}",
                  "gae_lambda": ic.GAE_LAMBDA, "value_loss": "0.5*(MSE_VS+MSE_VL); total value coef 0.5"},
        }[variant],
        "q_meta": q_meta,
    }
    ic.write_json_atomic(out / "effective_config.json", eff)
    hist_f = (out / "history.jsonl").open("a", encoding="utf-8")
    upd_f = (out / "ppo_updates.jsonl").open("a", encoding="utf-8")
    max_identity_err = 0.0; max_step_identity_err = 0.0; zero_service_count = 0
    max_decomp_err = 0.0; max_gae_ident_err = 0.0
    last_update = {}
    update_idx = updates
    t_start = time.time()

    def save_all(ep, tag="last"):
        rs = {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy": np.random.get_state(), "python": random.getstate(),
        }
        ck_path = out / f"{tag}.pt" if tag == "last" else out / tag
        ic.save_checkpoint(ck_path, variant, ag, cfg, ep, global_step, updates, rs, ppo_buf,
                           list(reward.hist), {"tasks_sha256": tasks_sha, "orders_sha256": orders_sha},
                           pred_sha, q_meta)
        ic.write_json_atomic(out / "training_state.json", {
            "experiment": variant_name, "variant_key": variant, "algorithm": "ppo",
            "episode": int(ep), "global_step": int(global_step), "updates": int(updates),
            "critic_updates": int(ag.get("critic_updates", 0)),
            "sr_window": (float(np.mean(reward.hist)) if len(reward.hist) else None),
            "max_reward_identity_diff": float(max_identity_err),
            "max_step_sum_identity_diff": float(max_step_identity_err),
            "max_reward_decomposition_error": float(max_decomp_err),
            "max_gae_identity_error": float(max_gae_ident_err),
            "zero_service_count": int(zero_service_count),
            "elapsed_sec": float(time.time() - t_start),
            "last_history_episode": int(ep),
        })

    for ep in range(start_ep + 1, args.episodes + 1):
        ic.set_lr(ag, ep)
        round_cycle = (ep - 1) // round_size
        round_idx = round_cycle % len(orders)
        round_pos = (ep - 1) % round_size
        order_pos = int(orders[round_idx][round_pos])
        task = train_tasks[order_pos]
        env.start(task)
        sr_base = reward.begin_episode()
        hist_raw = float(reward.history_sr_raw); hist_clipped = float(reward.history_sr_clipped)
        hist_len_before = int(reward.history_len)
        hist_eff = float(reward.history_sr_effective); B_i = float(reward.latency_denominator_ms)
        percept = env.perceive()
        s, meta = ic.build_state(env, env_cfg, reward, percept, ctx, q_sr, q_f1)
        if s.shape != (ic.STATE_DIM,):
            raise RuntimeError(f"bad state shape {s.shape}")
        env.prepare(percept)
        ep_t0 = time.time()
        last = {}

        def on_transition():
            nonlocal global_step, updates, last_update, update_idx, max_gae_ident_err
            global_step += 1
            if len(ppo_buf) >= ic.ROLLOUT:
                upd = ic.ppo_update_imp(ag, ppo_buf, args.device, cfg, variant, episode=ep, update_idx=update_idx)
                if upd and not upd.get("empty_buffer"):
                    updates += 1; update_idx += 1
                    upd_rec = {"update_index": update_idx, "episode": ep, "global_step": global_step,
                               "variant": variant_name, **upd}
                    upd_f.write(json.dumps(upd_rec, ensure_ascii=False, default=ic._json_default) + "\n")
                    upd_f.flush()
                    last_update = dict(upd)
                    if variant == "C":
                        max_gae_ident_err = max(max_gae_ident_err, float(upd.get("gae_identity_error", 0.0)))
                    # nonfinite check on update numeric fields
                    bad = {k: str(v) for k, v in upd.items() if isinstance(v, (int, float)) and not math.isfinite(float(v))}
                    if bad:
                        ic.write_json_atomic(out / "NUMERIC_FAILURE.json", {"episode": ep, "step": global_step,
                                                                             "bad_update_metrics": bad})
                        raise SystemExit("non-finite PPO update metrics")
                    last.clear(); last.update(upd)

        stats = run_episode_imp(env, reward, variant, ag, s, meta, percept, ctx, env_cfg,
                                q_sr, q_f1, q_sr64, args.device, True, ppo_buf, on_transition)
        ep_elapsed = time.time() - ep_t0
        ep_r = stats["ep_r"]; r_lat_sum = stats["r_lat_sum"]; term_sum = stats["terminal_reward_sum"]
        D_now = float(env.cumulative_coll_latency_ms); T_now = int(env.completed_inference_count)
        success_now = bool(env.success); failure_now = env.failure
        L_now = (D_now / T_now) if T_now > 0 else None
        c_now = (D_now / (T_now * B_i)) if T_now > 0 else 0.0
        if T_now == 0 and success_now:
            raise SystemExit("success with T=0 invalid")
        if T_now != stats["n_service_events"]:
            raise SystemExit(f"MEC service count mismatch ep={ep}: env={T_now} events={stats['n_service_events']}")
        if T_now != stats["n_transitions"] - (0 if not stats["no_feasible_initial"] else 0):
            raise SystemExit(f"transition/service count mismatch ep={ep}: T={T_now} trans={stats['n_transitions']}")
        comp = reward.components(D_now, T_now, success_now)
        expected = comp["training_reward"]
        ref_a_val = k10c.ref_k10a(success_now, D_now, T_now)
        if abs(ref_a_val - comp["r_ref_A"]) > 1e-12:
            raise SystemExit("K10 reference formula mismatch")
        if abs(ep_r - expected) > 1e-6:
            raise SystemExit(f"episode reward identity mismatch ep={ep}: {ep_r} vs {expected}")
        if T_now == 0 and abs(ep_r) > 1e-12:
            raise SystemExit(f"zero-service reward nonzero ep={ep}: {ep_r}")
        if abs((r_lat_sum + term_sum) - ep_r) > 1e-8:
            raise SystemExit(f"step-sum identity mismatch ep={ep}")
        if stats["terminal_events"] != 1:
            raise SystemExit(f"terminal events != 1 ep={ep}: {stats['terminal_events']}")
        if abs(term_sum - comp["terminal_reward_component"]) > 1e-8:
            raise SystemExit("terminal reward mismatch")
        if abs(r_lat_sum - comp["step_latency_feedback_sum"]) > 1e-8:
            raise SystemExit("latency feedback sum mismatch")
        if stats["n_transitions"] > 0:
            buf_ok = abs(stats["buffered_reward_sum"] - ep_r) < 1e-6
        else:
            buf_ok = bool(stats["no_feasible_initial"] and abs(ep_r) < 1e-10)
        if not buf_ok:
            raise SystemExit(f"buffer reward consistency failed ep={ep}")
        id_err = abs(ep_r - expected); max_identity_err = max(max_identity_err, id_err)
        step_id_err = abs((r_lat_sum + term_sum) - ep_r); max_step_identity_err = max(max_step_identity_err, step_id_err)
        recs = list(getattr(env, "step_records", []) or [])
        sum_d_coll = sum(float(x.get("d_coll_ms", 0.0)) for x in recs)
        comm_ms = sum(float(x.get("d_up_ms", 0.0)) + float(x.get("d_down_ms", 0.0)) for x in recs if float(x.get("d_coll_ms", 0.0)) > 0)
        inf_ms = sum(float(x.get("d_inf_ms", 0.0)) for x in recs if float(x.get("d_coll_ms", 0.0)) > 0)
        uav_ms = sum(float(x.get("d_uav_total_ms", 0.0)) for x in recs if float(x.get("d_coll_ms", 0.0)) > 0)
        if T_now > 0 and abs(sum_d_coll - D_now) > 1e-4:
            raise SystemExit(f"latency breakdown mismatch ep={ep}")
        if T_now == 0:
            zero_service_count += 1
        reward.end_episode(success_now)
        sr_m100 = float(np.mean(reward.hist)) if len(reward.hist) else None
        ex, node_list = shares(env); tot_ex = sum(ex.values()) or 1; ex_ratio = {k: v / tot_ex for k, v in ex.items()}
        task_id = f"{task.get('map', 'unknown')}:{int(task['index'])}"
        diag_fields = diag_episode_fields(stats["diag"], variant, last_update)
        update_fields = {k: v for k, v in last_update.items() if isinstance(v, (int, float, str, bool)) or v is None}
        rec = {
            "experiment": variant_name, "variant": variant_name, "variant_key": variant,
            "episode": ep, "algorithm": "ppo", "seed": args.seed,
            "task_id": task_id, "task_index": int(task["index"]), "task_order": order_pos,
            "round": int(round_cycle + 1), "order_round": int(round_idx + 1), "round_pos": int(round_pos),
            "success": success_now, "failure": failure_now,
            "termination_reason": env.terminated_reason or failure_now or ("success" if success_now else "unknown"),
            "episode_reward": float(ep_r), "reward": float(ep_r), "actual_episode_reward": float(ep_r),
            "navigation_steps": int(env.step_idx), "decision_steps": int(env.step_idx),
            "completed_inference_count": int(T_now), "valid_service_count": int(T_now),
            "valid_mec_service_count": int(T_now), "T_i": int(T_now),
            "service_attempt_count": int(env.service_attempt_count),
            "no_feasible_mec_count": int(stats["no_feasible_events"]),
            "no_feasible_initial": bool(stats["no_feasible_initial"]),
            "no_feasible_after_action": bool(stats["no_feasible_after_action"]),
            "cumulative_e2e_ms": float(D_now), "D_i_ms": float(D_now),
            "avg_single_step_latency_ms": L_now, "L_i_ms": L_now,
            "success_single_step_latency_ms": (float(L_now) if success_now and L_now is not None else None),
            "success_cumulative_e2e_ms": (float(D_now) if success_now else None),
            "remaining_energy": float(env.remaining_energy_j),
            "episode_energy_j": float(env.cumulative_energy_j),
            "c_i": float(c_now),
            "communication_latency_ms": float(comm_ms), "inference_latency_ms": float(inf_ms),
            "uav_compute_latency_ms": float(uav_ms),
            "training_reward": float(ep_r), "sum_step_rewards": float(r_lat_sum + term_sum),
            "formula_episode_reward": float(expected),
            "reward_consistency_error": float(ep_r - expected),
            "step_sum_identity_diff": float(step_id_err),
            "success_reward_component": float(comp["success_reward_component"]),
            "latency_reward_component": float(comp["latency_reward_component"]),
            "terminal_reward": float(term_sum),
            "step_latency_feedback_sum": float(r_lat_sum),
            "terminal_events": int(stats["terminal_events"]),
            "history_sr_raw": hist_raw, "history_sr_clipped": hist_clipped,
            "history_sr_effective": hist_eff, "latency_denominator_ms": float(B_i),
            "sr_base": float(sr_base), "history_len_before": int(hist_len_before),
            "alpha": ic.ALPHA, "beta": ic.BETA, "lambda_hist": 0.0, "d_ref_ms": ic.D_REF, "gamma": ic.GAMMA,
            "zero_service_task": bool(T_now == 0), "zero_service_reason": (env.terminated_reason or failure_now) if T_now == 0 else None,
            "learning_rate": float(next(v for k, v in ag.items() if k.startswith("opt") and k != "opt_alpha").param_groups[0]["lr"]),
            "rollout_buffer_size": int(len(ppo_buf)), "update_count": int(updates), "updates": int(updates),
            "elapsed_time": float(ep_elapsed), "episode_time_sec": float(ep_elapsed),
            "global_step": int(global_step), "gpu": str(args.device),
            "expert_selection": ex, "expert_selection_counts": ex, "expert_selection_ratio": ex_ratio,
            "selected_expert_counts": ex, "model_selection": node_list,
            "feasible_mean": float(np.mean(stats["feas_counts"])) if stats["feas_counts"] else None,
            "feasible_min": int(min(stats["feas_counts"])) if stats["feas_counts"] else None,
            "coverage_mean": float(np.mean(stats["cov_counts"])) if stats["cov_counts"] else None,
            "energy_j": float(env.cumulative_energy_j),
            "buffered_reward_sum": float(stats["buffered_reward_sum"]),
            "n_learning_transitions": int(stats["n_transitions"]),
            "n_buffer_terminal": int(stats["n_buffer_terminal"]),
            "buffer_reward_matches_log": bool(buf_ok),
            "sr_m100": sr_m100, "m100_window_len": int(len(reward.hist)),
            "state_dim": ic.STATE_DIM, "variant": variant_name,
            "expert_quality_vector": q_sr.tolist(),
            "ppo_clip": ic.CLIP, "ppo_entropy": ic.ENTROPY_COEF, "ppo_target_kl": ic.TARGET_KL,
            "ppo_gae_lambda": ic.GAE_LAMBDA,
        }
        # canonical monitoring metrics from last/mean update
        def pick(*keys):
            for k in keys:
                if k in update_fields and update_fields[k] is not None:
                    return update_fields[k]
            return None
        rec.update({
            "actor_loss": pick("mb_mean_loss_pi", "loss_pi"),
            "critic_loss": pick("mb_mean_loss_v", "loss_v"),
            "entropy": pick("mb_mean_policy_entropy", "policy_entropy"),
            "approx_kl": pick("mb_mean_approx_kl", "approx_kl"),
            "clip_fraction": pick("mb_mean_clip_frac", "clip_frac"),
            "gradient_norm": pick("mb_mean_grad_pi", "grad_pi"),
            "advantage_mean": update_fields.get("advantage_mean_raw", update_fields.get("combined_advantage_mean")),
            "advantage_std": update_fields.get("advantage_std_raw", update_fields.get("combined_advantage_std")),
            "critic_explained_variance": update_fields.get("combined_explained_variance", update_fields.get("critic_explained_variance")),
            "critic_value_mae": update_fields.get("combined_return_mae", update_fields.get("critic_value_mae")),
            "success_critic_explained_variance": update_fields.get("success_explained_variance"),
            "latency_critic_explained_variance": update_fields.get("latency_explained_variance"),
            "success_value_loss": update_fields.get("mb_mean_loss_vs", update_fields.get("loss_vs")),
            "latency_value_loss": update_fields.get("mb_mean_loss_vl", update_fields.get("loss_vl")),
            "combined_value_loss": pick("mb_mean_loss_v", "loss_v"),
        })
        if variant == "C":
            rec.update({
                "V_S_mean": update_fields.get("v_s_mean"), "V_L_mean": update_fields.get("v_l_mean"),
                "V_total_mean": update_fields.get("v_total_mean"),
                "success_advantage_mean": update_fields.get("success_advantage_mean"),
                "success_advantage_std": update_fields.get("success_advantage_std"),
                "latency_advantage_mean": update_fields.get("latency_advantage_mean"),
                "latency_advantage_std": update_fields.get("latency_advantage_std"),
                "combined_advantage_mean": update_fields.get("combined_advantage_mean"),
                "combined_advantage_std": update_fields.get("combined_advantage_std"),
                "success_explained_variance": update_fields.get("success_explained_variance"),
                "latency_explained_variance": update_fields.get("latency_explained_variance"),
                "combined_explained_variance": update_fields.get("combined_explained_variance"),
                "success_return_mae": update_fields.get("success_return_mae"),
                "latency_return_mae": update_fields.get("latency_return_mae"),
                "combined_return_mae": update_fields.get("combined_return_mae"),
                "reward_decomposition_error": update_fields.get("reward_decomposition_error"),
                "gae_identity_error": update_fields.get("gae_identity_error"),
                "return_identity_error": update_fields.get("return_identity_error"),
                "success_value_loss": update_fields.get("mb_mean_loss_vs", update_fields.get("loss_vs")),
                "latency_value_loss": update_fields.get("mb_mean_loss_vl", update_fields.get("loss_vl")),
                "combined_value_loss": update_fields.get("mb_mean_loss_v", update_fields.get("loss_v")),
            })
        rec.update(diag_fields)
        # include update extras with prefix for full audit, without clobbering canonical keys
        for k, v in update_fields.items():
            if k not in rec:
                rec["upd_" + k] = v
        # B rollout canonical names already in diag_fields; update-only fields also present via upd_
        if variant == "C" and "combined_value_loss" in update_fields:
            rec["combined_value_loss"] = update_fields["combined_value_loss"]
        hist_f.write(json.dumps(rec, ensure_ascii=False, default=ic._json_default) + "\n")
        hist_f.flush()
        # save checkpoints
        if ep % args.save_every == 0 or ep == args.episodes:
            save_all(ep, "last.pt")
            if ep % 500 == 0:
                prev = out / "prev.pt"
                if prev.exists():
                    prev.unlink()
                shutil.copy2(out / "last.pt", out / "prev.pt")
                shutil.copy2(out / "last.pt", out / f"stage_{ep}.pt")
            if ep % 1000 == 0:
                mdir = out / "checkpoints"; mdir.mkdir(exist_ok=True)
                shutil.copy2(out / "last.pt", mdir / f"milestone_{ep}.pt")
                try:
                    all_rows = ic.read_jsonl(out / "history.jsonl")
                    ic.write_json_atomic(out / f"stage_stats_ep{ep}.json", stage_stats(all_rows, variant_name, "ppo"))
                except Exception as e:
                    print(f"[stage_stats warning] {type(e).__name__}: {e}", flush=True)
        if ep % 10 == 0 or ep == args.episodes or ep <= 5:
            recent = ic.read_jsonl(out / "history.jsonl")[-100:]
            rmean = float(np.mean([r["actual_episode_reward"] for r in recent])) if recent else None
            srmean = float(np.mean([1.0 if r["success"] else 0.0 for r in recent])) if recent else None
            lsucc = [float(r["avg_single_step_latency_ms"]) for r in recent if r["success"] and r["avg_single_step_latency_ms"] is not None]
            elapsed = time.time() - t_start
            rate = (ep - start_ep) / max(elapsed, 1e-9)
            eta = (args.episodes - ep) / max(rate, 1e-9)
            ic.write_json_atomic(out / "progress.json", {
                "variant": variant_name, "variant_key": variant, "status": "running",
                "episode": ep, "total_episodes": args.episodes, "global_step": global_step,
                "updates": updates, "elapsed_sec": elapsed, "episodes_per_min": rate * 60.0,
                "eta_sec": eta, "reward_m100": rmean, "sr_m100": srmean,
                "success_latency_m100_ms": (float(np.mean(lsucc)) if lsucc else None),
                "last_episode_reward": float(ep_r), "last_success": bool(success_now),
                "last_success_latency_ms": (float(L_now) if success_now and L_now is not None else None),
                "actor_loss": rec.get("actor_loss"), "critic_loss": rec.get("critic_loss"),
                "entropy": rec.get("entropy"), "approx_kl": rec.get("approx_kl"),
                "clip_fraction": rec.get("clip_fraction"),
                "same_expert_min_latency_hit_rate": rec.get("same_expert_min_latency_hit_rate"),
                "same_expert_latency_regret": rec.get("same_expert_latency_regret"),
                "instantaneous_dominance_violation_rate": rec.get("instantaneous_dominance_violation_rate"),
                "physical_ranking_loss": rec.get("physical_ranking_loss"),
                "weighted_physical_loss": rec.get("weighted_physical_loss"),
                "prior_agreement_rate": rec.get("ppo_raga_action_agreement_rate"),
                "prior_correction_rate": rec.get("prior_correction_rate"),
                "residual_logit_norm": rec.get("residual_logit_norm"),
                "success_critic_explained_variance": rec.get("success_critic_explained_variance"),
                "latency_critic_explained_variance": rec.get("latency_critic_explained_variance"),
                "combined_critic_explained_variance": rec.get("critic_explained_variance"),
                "updated_at": ic.now_bjt(),
            })
        if ep % 500 == 0:
            print(f"[{ic.now_bjt()}] {variant_name} ep={ep}/{args.episodes} eps/min={(ep-start_ep)/max(time.time()-t_start,1e-9)*60:.2f}", flush=True)

    # final residual PPO update if buffer non-empty (same as original K11-A)
    if len(ppo_buf) > 0:
        upd = ic.ppo_update_imp(ag, ppo_buf, args.device, cfg, variant, episode=args.episodes, update_idx=update_idx)
        updates += 1; update_idx += 1
        upd_rec = {"update_index": update_idx, "episode": args.episodes, "global_step": global_step,
                   "variant": variant_name, "final_residual_update": True, **upd}
        upd_f.write(json.dumps(upd_rec, ensure_ascii=False, default=ic._json_default) + "\n")
        upd_f.flush()
        if variant == "C":
            max_gae_ident_err = max(max_gae_ident_err, float(upd.get("gae_identity_error", 0.0)))
        ic.write_json_atomic(out / "final_residual_update.json", {"episode": args.episodes, **{k: str(v) for k, v in upd.items()}})
        save_all(args.episodes, "last.pt")
        if (out / f"stage_{args.episodes}.pt").exists():
            shutil.copy2(out / "last.pt", out / f"stage_{args.episodes}.pt")
        if (out / "checkpoints" / f"milestone_{args.episodes}.pt").exists():
            shutil.copy2(out / "last.pt", out / "checkpoints" / f"milestone_{args.episodes}.pt")
    hist_f.close(); upd_f.close()
    final_audit = ppo_buf.audit()
    ic.write_json_atomic(out / "final_buffer_audit.json", final_audit)
    ic.write_json_atomic(out / "DONE", {"ok": True, "finished_at": ic.now_bjt(), "episode": args.episodes,
                                        "global_step": global_step, "updates": updates})
    ic.write_json_atomic(out / "training_summary.json", {
        "experiment": variant_name, "variant_key": variant, "algorithm": "ppo",
        "episodes": args.episodes, "final_episode": args.episodes,
        "reward_family": "K10", "alpha": ic.ALPHA, "beta": ic.BETA, "lambda_hist": 0.0,
        "d_ref_ms": ic.D_REF, "gamma": ic.GAMMA, "state_dim": ic.STATE_DIM,
        "seed": args.seed, "n_updates": int(updates), "global_step": int(global_step),
        "max_reward_identity_diff": float(max_identity_err),
        "max_step_sum_identity_diff": float(max_step_identity_err),
        "max_reward_decomposition_error": float(max_decomp_err),
        "max_gae_identity_error": float(max_gae_ident_err),
        "zero_service_count": int(zero_service_count),
        "final_buffer_audit": final_audit,
        "elapsed_sec": float(time.time() - t_start),
        "finished_at": ic.now_bjt(),
    })
    print(f"DONE {variant_name} eps={args.episodes} updates={updates} max_identity_diff={max_identity_err} zero_service={zero_service_count}", flush=True)


if __name__ == "__main__":
    main()
