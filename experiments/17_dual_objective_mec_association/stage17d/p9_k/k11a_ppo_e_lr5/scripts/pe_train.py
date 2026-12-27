#!/usr/bin/env python3
"""Trainer for K11-A-PPO-E / PPO-LR5-Decay / PPO-LR5-Fixed.

All three tasks: fresh Episode 0 seed=42 -> 6000 episodes, original K11-A PPO
architecture/rollout/minibatch/epochs/clip/entropy/value/GAE/gamma/optimizer/
reward/env/state/action; original historical weights never loaded. PPO-E adds
only the physical-dominance-aware action mask (10-dim action space unchanged,
mask_final stored in rollout buffer and used for sampling + new log-prob).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pe_common as pc
import pe_ppo as core
import k11_common as kc
import k_common as kcenv
import train17c as base
import train_p9k11 as tp
from updates_p9 import act_p9
from k10_common import K10_ALPHA, K10_BETA, D_REF_MS
from k10_ext_common import K10PpoBuffer

TARGET_EP = 6000
FORMAL_EPOCHS = 6000


def shares(env):
    ex = {k: 0 for k in kcenv.TYPES}
    for i, v in enumerate(env.model_selection):
        ex[env.nodes[i]["model_type"]] += int(v)
    return ex, env.model_selection.astype(int).tolist()


def record_expert_ratios(ex):
    tot = sum(ex.values()) or 1
    return {k: v / tot for k, v in ex.items()}


def num_or_none(x):
    return float(x) if isinstance(x, (int, float, np.floating)) and math.isfinite(float(x)) else None


def save_ckpt(path, task, ag, cfg, ep, global_step, updates, perm, ptr, rng, perm_rng,
              ppo_buf, hist_sr, state_mode, state_dim, pred_sha, q_meta, diag_meta, lr_meta, args):
    d = {
        "p9": True, "p9k": True, "k11": True, "k11_variant": "K11-A",
        "k10": False, "k10_ext": False,
        "experiment": pc.EXP, "experiment_name": pc.EXP,
        "task_name": task["task_name"], "task_key": task["id"], "variant_key": task["variant_key"],
        "config_name": "K11-A", "variant": "K11-A", "algorithm": "ppo",
        "reward_family": "K10", "reward_config_name": "K10-A",
        "reward_mechanism": "K10-A-Fixed-Additive-Single-Step-Latency (unchanged in K11)",
        "k10_config": "K10-A", "alpha": float(K10_ALPHA), "beta": float(K10_BETA), "lambda_hist": 0.0,
        "d_ref_ms": D_REF_MS, "gamma": 1.0, "episode": int(ep), "global_step": int(global_step),
        "updates": int(updates), "config": cfg,
        "policy": base.policy_state("ppo", ag), "optimizers": base.optimizer_state("ppo", ag),
        "state": {"perm": np.asarray(perm).tolist(), "ptr": int(ptr),
                  "np_rng": rng.bit_generator.state, "perm_rng": perm_rng.bit_generator.state},
        "rng": {"torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                "numpy": np.random.get_state(), "python": random.getstate()},
        "hist_sr": list(hist_sr), "state_mode": state_mode, "state_dim": int(state_dim),
        "action_dim": pc.N_ACT, "predictor_sha": pred_sha, "q_meta": q_meta, "replay": None,
        "ppo_buf": (ppo_buf.state_dict() if ppo_buf is not None else None),
        "diag_meta": diag_meta, "lr_meta": lr_meta,
        "k11_ppo_e_lr5": True,
        "hidden_dims": [256, 256], "dominance_mask": bool(task["dominance_mask"]),
        "dominance_mechanism": pc.CONFIG["ppo_e_dominance"]["name"] if task["dominance_mask"] else None,
        "lr_mode": task["lr_mode"], "lr_start": float(task["lr_start"]), "lr_end": float(task["lr_end"]),
        "fixed_lr": task.get("fixed_lr"), "seed": int(args.seed),
        "fresh_episode0_seed42": True, "smoke": bool(args.smoke),
        "batch_size_unchanged_ppo": True,
    }
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    torch.save(d, tmp)
    os.replace(tmp, path)


def load_ckpt(path, task, ag, state_dim, ppo_buf, args):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not ck.get("k11_ppo_e_lr5") or ck.get("task_key") != task["id"]:
        raise SystemExit(f"resume requires own task checkpoint {task['id']}, got {ck.get('task_key')}")
    if ck.get("algorithm") != "ppo" or ck.get("k11_variant") != "K11-A":
        raise SystemExit("checkpoint algorithm/variant mismatch")
    if int(ck.get("state_dim", -1)) != int(state_dim):
        raise SystemExit("state_dim mismatch")
    if list(ck.get("hidden_dims", [])) != [256, 256]:
        raise SystemExit(f"hidden_dims mismatch {ck.get('hidden_dims')}")
    if ck.get("state_mode") != "pred":
        raise SystemExit("state_mode mismatch")
    if ck.get("lr_mode") != task["lr_mode"] or bool(ck.get("dominance_mask")) != bool(task["dominance_mask"]):
        raise SystemExit("lr_mode/dominance_mask mismatch on resume")
    for k, v in ck["policy"].items():
        if k in ag:
            ag[k].load_state_dict(v)
    for k, v in ck["optimizers"].items():
        if k in ag:
            ag[k].load_state_dict(v)
    if ck.get("ppo_buf") is None:
        raise SystemExit("resume missing ppo_buf")
    ppo_buf.load_state_dict(ck["ppo_buf"])
    return ck


def run_episode(env, reward, task, ag, s, meta, percept, device, rng, ep, next_state_fn,
                on_transition, ppo_buf):
    """Original K10-A episode loop; PPO-E adds dominance mask hook."""
    dominance = bool(task["dominance_mask"])
    diag = pc.new_pe_diag() if dominance else None
    ep_r = 0.0; r_lat_sum = 0.0; term_sum = 0.0; terminal_events = 0; term_nonzero_events = 0
    regret = []; mins = []; feas_counts = []; cov_counts = []
    buf_reward_sum = 0.0; n_transitions = 0; n_buffer_terminal = 0
    no_feasible_initial = False; no_feasible_after_action = False; no_feasible_events = 0
    per_step_latency_sum = 0.0; n_service_events = 0
    denom = float(reward.latency_denominator_ms)
    dominance_assert_ok = True
    while True:
        lats, ens, mts, fm = pc.candidate_arrays(env, meta)
        if dominance:
            mask_final, dominated, dominators = pc.compute_dominance_mask(lats, ens, mts, fm)
            if fm.any() and not mask_final.any():
                raise RuntimeError("dominance mask deleted all feasible actions")
            if not np.all(mask_final <= fm):
                raise RuntimeError("mask_final not subset of feasible mask")
        else:
            mask_final = fm
        feas_counts.append(int(fm.sum())); cov_counts.append(int(np.asarray(meta["coverage_valid_mask"]).sum()))
        a, logp, val = act_p9("ppo", ag, s, mask_final.astype(np.float32), device, rng, ep, explore=True)
        if a is None:
            if fm.any():
                raise RuntimeError("policy returned None with nonempty feasible/final mask")
            t_before = int(env.completed_inference_count); d_before = float(env.cumulative_coll_latency_ms)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms); n_svc = int(env.completed_inference_count)
            if n_svc != t_before: raise RuntimeError("env completed_inference_count changed on None step")
            r, rl, term, _c = reward.step(new_d, n_svc, True, bool(env.success))
            ep_r += r; r_lat_sum += rl; term_sum += term; terminal_events += 1
            if term > 0: term_nonzero_events += 1
            d_step = max(new_d - d_before, 0.0); per_step_latency_sum += d_step
            if n_transitions == 0: no_feasible_initial = True
            else: no_feasible_after_action = True
            no_feasible_events += 1
            break
        a = int(a)
        if not bool(fm[a]) or not bool(mask_final[a]):
            raise RuntimeError(f"sampled action {a} not in final feasible mask")
        if dominance:
            info = pc.dominance_step_info(lats, ens, mts, fm, mask_final, a)
            if info.get("selected_is_dominated_pre_mask"):
                raise RuntimeError(f"PPO-E sampled dominated action {a}")
            pc.accumulate_pe_diag(diag, info)
        if fm.any():
            mn = float(lats[fm].min()); mins.append(mn); regret.append(float(lats[a] - mn))
        env.prepare(percept)
        prev_d = float(env.cumulative_coll_latency_ms); prev_t = int(env.completed_inference_count)
        _, done_env, _ = env.step(a)
        new_d = float(env.cumulative_coll_latency_ms); new_t = int(env.completed_inference_count)
        if new_t != prev_t + 1:
            raise RuntimeError(f"valid MEC action did not increment completed_inference_count by 1: {prev_t}->{new_t}")
        d_step = max(new_d - prev_d, 0.0); per_step_latency_sum += d_step; n_service_events += 1
        r, rl, term, _c = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        ep_r += r; r_lat_sum += rl; term_sum += term
        if done_env:
            terminal_events += 1
            if term > 0: term_nonzero_events += 1
            success = bool(env.success); succ_term = 1 if success else 0
            s2 = np.zeros_like(s); m2 = np.zeros(10, np.float32)
            ppo_buf.add(s, mask_final.astype(np.float32), a, d_step, rl, term, succ_term, True,
                        r, logp, val, s2, m2, d_cum_ms=new_d, n_service=new_t, denominator=denom)
            buf_reward_sum += r; n_transitions += 1; n_buffer_terminal += 1
            if on_transition is not None: on_transition()
            break
        env.clear_cache(); percept2 = env.perceive(); s2, meta2 = next_state_fn(env, percept2)
        if not bool(np.any(np.asarray(meta2["feasible_mec_mask"]) > 0.5)):
            prev_d2 = float(env.cumulative_coll_latency_ms); prev_t2 = int(env.completed_inference_count)
            env.step(None)
            new_d2 = float(env.cumulative_coll_latency_ms); n2 = int(env.completed_inference_count)
            if n2 != prev_t2: raise RuntimeError("env completed_inference_count changed on no-feasible None step")
            r2, rl2, term2, _c2 = reward.step(new_d2, n2, True, bool(env.success))
            ep_r += r2; r_lat_sum += rl2; term_sum += term2; terminal_events += 1
            if term2 > 0: term_nonzero_events += 1
            d_step2 = max(new_d2 - prev_d2, 0.0); per_step_latency_sum += d_step2
            success = bool(env.success); succ_term = 1 if success else 0
            r_trans = r + r2; rl_trans = rl + rl2; term_trans = term + term2
            s2_t = np.zeros_like(s); m2_t = np.zeros(10, np.float32)
            ppo_buf.add(s, mask_final.astype(np.float32), a, d_step + d_step2, rl_trans, term_trans,
                        succ_term, True, r_trans, logp, val, s2_t, m2_t,
                        d_cum_ms=new_d2, n_service=n2, denominator=denom)
            buf_reward_sum += r_trans; n_transitions += 1; n_buffer_terminal += 1
            no_feasible_after_action = True; no_feasible_events += 1
            if on_transition is not None: on_transition()
            break
        # next state mask_final for m2 provenance (not used by PPO loss but stored consistently)
        if dominance:
            l2, e2, mt2, fm2 = pc.candidate_arrays(env, meta2)
            mf2, _, _ = pc.compute_dominance_mask(l2, e2, mt2, fm2)
        else:
            mf2 = np.asarray(meta2["feasible_mec_mask"]) > 0.5
        ppo_buf.add(s, mask_final.astype(np.float32), a, d_step, rl, 0.0, 0, False,
                    r, logp, val, s2, mf2.astype(np.float32), d_cum_ms=new_d, n_service=new_t, denominator=denom)
        buf_reward_sum += r; n_transitions += 1
        if on_transition is not None: on_transition()
        s, meta, percept = s2, meta2, percept2
    out = {"ep_r": float(ep_r), "r_lat_sum": float(r_lat_sum), "terminal_reward_sum": float(term_sum),
           "terminal_events": int(terminal_events), "terminal_nonzero_events": int(term_nonzero_events),
           "per_step_latency_sum": float(per_step_latency_sum), "n_service_events": int(n_service_events),
           "regret": regret, "mins": mins, "feas_counts": feas_counts, "cov_counts": cov_counts,
           "buffered_reward_sum": float(buf_reward_sum), "n_transitions": int(n_transitions),
           "n_buffer_terminal": int(n_buffer_terminal), "no_feasible_initial": bool(no_feasible_initial),
           "no_feasible_after_action": bool(no_feasible_after_action),
           "no_feasible_events": int(no_feasible_events), "dominance_diag": diag}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["ppo_e", "ppo_lr5_decay", "ppo_lr5_fixed"], required=True)
    ap.add_argument("--episodes", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu-idx", type=int, default=-1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--resume", default="")
    ap.add_argument("--state-mode", choices=["pred"], default="pred")
    ap.add_argument("--pool-version", default="stage14r")
    ap.add_argument("--norm-file", default=str(kc.NORM_FILE))
    ap.add_argument("--schedule", type=int, default=4000)
    ap.add_argument("--ppo-rollout", type=int, default=2048)
    ap.add_argument("--tasks-file", default="")
    ap.add_argument("--orders-file", default="")
    ap.add_argument("--run-tag", default="formal")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    task = pc.task_by_id(args.task)
    if args.smoke:
        args.run_tag = "smoke"
        if not str(Path(args.out).resolve()).startswith(str((pc.SERVER_ROOT / "smoke").resolve())):
            raise SystemExit("smoke out must be under server smoke root")
        if args.episodes > 20:
            raise SystemExit("smoke episodes must be <=20")
    else:
        if args.episodes != FORMAL_EPOCHS:
            raise SystemExit("formal training must use episodes=6000")
        if args.schedule != 4000:
            raise SystemExit("formal training must use original schedule reference 4000")
        if args.ppo_rollout != 2048:
            raise SystemExit("formal training must use original ppo_rollout=2048")
        if args.seed != 42:
            raise SystemExit("formal training must use seed=42")
        if str(Path(args.out).resolve()).startswith(str((pc.SERVER_ROOT / "smoke").resolve())):
            raise SystemExit("formal out cannot be under smoke root")
    if args.seed != 42:
        raise SystemExit("seed must be 42")
    state_dim = pc.STATE_DIM
    if state_dim != 159:
        raise SystemExit("state_dim must be 159")
    if int(task["hidden_dims"][0]) != 256 or list(task["hidden_dims"]) != [256, 256]:
        raise SystemExit("hidden_dims must be [256,256]")
    # exact original PPO config; only LR mode differs across tasks
    cfg = base.resolve_config({"episodes": args.episodes, "seed": args.seed, "eval_every": 500}, kc.TRAIN_CONFIG)
    lr_init = float(task["lr_start"])
    cfg.update({"ppo_minibatch": 128, "ppo_entropy": 0.001, "ppo_target_kl": 0.02,
                "ppo_gae_lambda": 0.99, "ppo_clip": 0.2, "ppo_epochs": 4,
                "value_loss_coef": 0.5, "grad_clip_norm": 1.0,
                "sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5,
                "sac_alpha_max": 1e-3, "sac_eta": 0.5, "sac_auto_alpha": True,
                "target_sync_steps": 200, "update_every": 4, "policy_delay": 2,
                "hidden_dims": [256, 256], "hidden": 256,
                "lr_mode": task["lr_mode"], "lr_actor": lr_init,
                "lr_start": float(task["lr_start"]), "lr_end": float(task["lr_end"]),
                "lr_schedule": (None if task["lr_mode"] == "fixed_5e-4" else task["lr_mode"]),
                "lr_schedule_episodes": 4000,
                "dominance_mask": bool(task["dominance_mask"]),
                "task_key": task["id"], "task_name": task["task_name"]})
    if task["lr_mode"] == "fixed_5e-4":
        cfg["fixed_lr"] = 5e-4
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    out = Path(args.out)
    if not args.resume:
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"fresh run requires empty out dir; {out} non-empty")
    out.mkdir(parents=True, exist_ok=True)
    qt, q_sr, q_f1, q_sr64, q_map = pc.load_quality_tables()
    pool, env_cfg, env, ctxenv = pc.make_env(args.device)
    if str(args.device).startswith("cuda"):
        torch.cuda.empty_cache()
    # verify frozen expert/predictor identity (read-only)
    pool_q = np.asarray([pool.quality[k] for k in kc.EXPERT_ORDER], np.float32)
    if not np.allclose(pool_q, q_f1, atol=1e-7, rtol=0):
        raise SystemExit("pool quality vs q_f1 mismatch")
    for k in kc.EXPERT_ORDER:
        if getattr(pool, "sha256", {}).get(k) and pool.sha256[k] != qt["expert_checks"][k]["checkpoint_sha256"]:
            raise SystemExit(f"expert SHA mismatch {k}")
    for name, want in pc.CONFIG["training_data"]["predictor_sha"].items():
        if ctxenv.sha.get(name) != want:
            raise SystemExit(f"predictor SHA mismatch {name}")
    pred_sha = dict(ctxenv.sha)
    train_tasks, orders, tasks_path, orders_path = pc.load_train_data()
    round_size = len(orders[0]); assert len(train_tasks) == round_size
    tasks_sha = pc.sha256_file(tasks_path); orders_sha = pc.sha256_file(orders_path)
    ag = pc.make_ppo_agent(args.device, lr_init)
    reward = pc.make_reward()
    ppo_buf = K10PpoBuffer("K10-A", K10_ALPHA, K10_BETA, 0.0, D_REF_MS)
    rng = np.random.default_rng(args.seed); perm_rng = np.random.default_rng(args.seed)
    perm = np.zeros(round_size, dtype=np.int64); ptr = 0; global_step = 0; updates = 0; start_ep = 0
    ppo_transition_episodes = []
    formula = ("K10-A fixed additive single-step latency reward: G_i=0.1*S_i+0.9*(1-L_i/400), L_i=D_i/T_i, T_i>0; "
               "zero-service T_i=0 failure -> G_i=0; c_t=C_t/(N_t*400); r_latency,t=-0.9*(c_t-c_{t-1}); "
               "nonterminal r_t=r_latency,t; terminal(T>0) r_t=r_latency,t+0.9+0.1*S_i; gamma=1; unchanged")
    p11 = {
        "variant": "K11-A", "algorithm": "ppo", "state_mechanism": "K11-A closed-loop SR replaces Macro-F1 at indices 154:159",
        "base_experiment": "K10-A", "reward_formula": formula, "reward_family": "K10", "k10_config": "K10-A",
        "k10_reward_unchanged": True, "alpha": K10_ALPHA, "beta": K10_BETA, "lambda_hist": 0.0,
        "d_ref_ms": D_REF_MS, "gamma": 1.0, "state_dim": state_dim, "action_dim": 10,
        "state_mode": args.state_mode, "predictor_sha": pred_sha, "expert_pool": "stage14r",
        "expert_order": kc.EXPERT_ORDER,
        "expert_closed_loop_sr_prior": {"path": qt["prior_path"], "sha256": qt["prior_sha256"],
                                        "frozen": True, "no_val_seen_or_val_unseen_used": True,
                                        "values": {k: float(v) for k, v in zip(kc.EXPERT_ORDER, q_sr)}},
        "expert_macro_f1_values": {k: float(v) for k, v in zip(kc.EXPERT_ORDER, q_f1)},
        "expert_checks": qt["expert_checks"],
        "history_sr_feature_in_state": "reward.sr_base = H_raw (unclipped, identical K10-A state index 128; independent of expert SR)",
        "history_sr_window": 100, "history_sr_prior_mean": 0.5, "history_sr_prior_weight": 20.0,
        "zero_service_rule": "T_i=0 failure -> G_i=0, L_i=null; included in mean reward/SR; excluded from avg single-step latency",
        "schedule": args.schedule, "extra_uav_ms": kcenv.EXTRA_UAV_MS, "extra_energy_j": kcenv.EXTRA_ENERGY_J,
        "initialization": "fresh random initialization at Episode 0; no historical weights/optimizer/rollout buffer loaded",
        "save_frequency": {"last_every": args.save_every, "stage_every": 500, "milestone_every": 1000},
        "seed": args.seed,
        "lr_mode": task["lr_mode"], "lr_start": float(task["lr_start"]), "lr_end": float(task["lr_end"]),
        "lr_schedule_episodes": 4000,
        "ppo_architecture": "ActorCritic17 hidden [256,256] ReLU shared trunk; pi 10; v 1",
        "dominance_mask": bool(task["dominance_mask"]),
        "dominance_definition": pc.CONFIG["ppo_e_dominance"]["definition"] if task["dominance_mask"] else None,
        "research_task": task["name"], "experiment_name": pc.EXP,
    }
    cfg["p11"] = p11
    cfg["p9d"] = {"state_dim": state_dim, "train_tasks": len(train_tasks), "rounds": len(orders),
                  "round_size": round_size, "tasks_file": str(tasks_path), "orders_file": str(orders_path),
                  "tasks_sha256": tasks_sha, "orders_sha256": orders_sha}
    resume_events = []
    if args.resume:
        ck = load_ckpt(args.resume, task, ag, state_dim, ppo_buf, args)
        if ck.get("predictor_sha") and pred_sha and ck["predictor_sha"] != pred_sha:
            raise SystemExit("predictor SHA mismatch")
        if ck.get("config", {}).get("seed") != args.seed:
            raise SystemExit("seed mismatch")
        if ck.get("config", {}).get("p9d", {}).get("tasks_sha256") not in (None, tasks_sha):
            raise SystemExit("tasks SHA mismatch")
        if ck.get("config", {}).get("p9d", {}).get("orders_sha256") not in (None, orders_sha):
            raise SystemExit("orders SHA mismatch")
        st = ck["state"]; perm = np.asarray(st["perm"], np.int64); ptr = int(st["ptr"])
        rng.bit_generator.state = st["np_rng"]; perm_rng.bit_generator.state = st["perm_rng"]
        torch.set_rng_state(ck["rng"]["torch"])
        if ck["rng"].get("cuda"): torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        np.random.set_state(ck["rng"]["numpy"]); random.setstate(ck["rng"]["python"])
        global_step = int(ck.get("global_step", 0)); start_ep = int(ck.get("episode", 0)); updates = int(ck.get("updates", 0))
        reward.hist.clear(); reward.hist.extend(ck.get("hist_sr", []))
        # reconstruct transition episode labels for buffered rows (for logging only)
        ppo_transition_episodes = [int(start_ep)] * len(ppo_buf)
        rm = pc.read_json(out / "run_meta.json", {}) or {}
        rm.update({"pid": os.getpid(), "resume": True, "status": "running", "resumed_at": pc.now_bjt(),
                   "resumed_from_episode": int(start_ep)})
        pc.write_json_atomic(out / "run_meta.json", rm)
        resume_events.append({"time": pc.now_bjt(), "from_episode": int(start_ep), "updates": int(updates),
                              "optimizer_lrs": [float(g["lr"]) for g in ag["opt"].param_groups]})
        print(f"[resume] {task['name']} ep={start_ep} step={global_step} updates={updates}", flush=True)
    else:
        pc.write_json_atomic(out / "fresh_origin.json", {
            "time": pc.now_bjt(), "task_key": task["id"], "task_name": task["task_name"],
            "variant_key": task["variant_key"], "algorithm": "ppo", "episodes": args.episodes,
            "seed": args.seed, "initialization": "fresh random initialization at Episode 0; no historical weights/optimizer/rollout buffer loaded",
            "torch_seed": args.seed, "numpy_seed": args.seed, "python_seed": args.seed,
            "hidden_dims": [256, 256], "dominance_mask": bool(task["dominance_mask"]),
            "lr_mode": task["lr_mode"], "lr_start": float(task["lr_start"]), "lr_end": float(task["lr_end"]),
            "smoke": bool(args.smoke), "argv": sys.argv})
        pc.write_json_atomic(out / "run_meta.json", {
            "time": pc.now_bjt(), "pid": os.getpid(), "status": "running", "run_tag": args.run_tag,
            "experiment": pc.EXP, "task_key": task["id"], "task_name": task["task_name"],
            "variant_key": task["variant_key"], "episodes": args.episodes, "schedule": args.schedule,
            "algorithm": "ppo", "seed": args.seed, "device": args.device, "gpu_idx": args.gpu_idx,
            "gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES"), "hidden_dims": [256, 256],
            "dominance_mask": bool(task["dominance_mask"]), "lr_mode": task["lr_mode"],
            "state_dim": state_dim, "out": str(out), "resume": False, "smoke": bool(args.smoke)})
        if args.run_tag == "formal":
            pc.write_json_atomic(pc.OPS / f"start_{task['id']}.json", {
                "started_at": pc.now_bjt(), "started_epoch": time.time(), "pid": os.getpid(),
                "out": str(out), "task_key": task["id"], "task_name": task["task_name"],
                "gpu_idx": args.gpu_idx, "lr_mode": task["lr_mode"], "dominance_mask": bool(task["dominance_mask"])})
    rows_prev, hist_p = tp.prepare_history_resume(out, start_ep, args.resume == "")
    eff = {
        "experiment": pc.EXP, "experiment_name": pc.EXP, "task_key": task["id"], "task_name": task["task_name"],
        "variant_key": task["variant_key"], "config_name": "K11-A", "algorithm": "ppo",
        "state_mode": args.state_mode, "state_dim": state_dim, "action_dim": 10,
        "episodes": args.episodes, "schedule": args.schedule, "seed": args.seed,
        "reward_family": "K10", "k10_config": "K10-A", "alpha": K10_ALPHA, "beta": K10_BETA,
        "lambda_hist": 0.0, "d_ref_ms": D_REF_MS, "gamma": 1.0, "reward_formula": formula,
        "state_mechanism": p11["state_mechanism"], "expert_sr_prior": p11["expert_closed_loop_sr_prior"],
        "expert_macro_f1": p11["expert_macro_f1_values"], "predictor_sha": pred_sha,
        "tasks_file": str(tasks_path), "orders_file": str(orders_path),
        "tasks_sha256": tasks_sha, "orders_sha256": orders_sha,
        "extra_uav_ms": kcenv.EXTRA_UAV_MS, "extra_energy_j": kcenv.EXTRA_ENERGY_J,
        "env_d_max_ms": env_cfg.d_max_ms, "config": cfg, "ppo_rollout": args.ppo_rollout,
        "hidden_dims": [256, 256], "hidden": 256,
        "lr_mode": task["lr_mode"], "lr_start": float(task["lr_start"]), "lr_end": float(task["lr_end"]),
        "fixed_lr": task.get("fixed_lr"), "dominance_mask": bool(task["dominance_mask"]),
        "dominance": pc.CONFIG["ppo_e_dominance"] if task["dominance_mask"] else None,
        "q_meta": {"order": kc.EXPERT_ORDER, "q_sr": q_sr.tolist(), "q_f1": q_f1.tolist(),
                   "prior_path": qt["prior_path"], "prior_sha256": qt["prior_sha256"]},
        "fresh_episode0_random_init": True, "scope": pc.CONFIG.get("scope"),
        "resume_history": resume_events, "smoke": bool(args.smoke),
    }
    (out / "effective_config.json").write_text(json.dumps(eff, indent=2, default=str))
    (out / "training_command.txt").write_text(" ".join(sys.argv) + "\n")
    hist = hist_p.open("a")
    max_identity_err = 0.0; max_step_identity_err = 0.0; zero_service_count = 0
    run_start_epoch = time.time()
    lr_history_anomalies = []
    cum_before = 0.0
    if args.resume:
        try:
            cum_before = float((pc.read_json(out / "training_summary.json", {}) or {}).get("elapsed_sec", 0.0) or 0.0)
        except Exception:
            cum_before = 0.0
    device = args.device
    last_update_persist = {}
    last_update_ep = None
    for ep in range(start_ep + 1, args.episodes + 1):
        expected_lr = pc.lr_for_task(task, ep)
        for key, opt in ag.items():
            if key.startswith("opt") and key != "opt_alpha":
                for g in opt.param_groups:
                    g["lr"] = expected_lr
        lr_now = float(ag["opt"].param_groups[0]["lr"])
        actual_lrs = [float(g["lr"]) for g in ag["opt"].param_groups]
        if any(abs(x - expected_lr) > 1e-15 for x in actual_lrs) or abs(lr_now - expected_lr) > 1e-15:
            lr_history_anomalies.append({"episode": ep, "actual": actual_lrs, "expected": expected_lr, "mode": task["lr_mode"]})
            raise SystemExit(f"LR violation ep{ep}: {actual_lrs} vs {expected_lr} ({task['lr_mode']})")
        round_cycle = (ep - 1) // round_size; round_idx = round_cycle % len(orders); round_pos = (ep - 1) % round_size
        order_pos = int(orders[round_idx][round_pos]); t_item = train_tasks[order_pos]; ptr = round_pos + 1
        env.start(t_item)
        sr_base = reward.begin_episode()
        hist_raw = float(reward.history_sr_raw); hist_clipped = float(reward.history_sr_clipped)
        hist_eff = float(reward.history_sr_effective); B_i = float(reward.latency_denominator_ms)
        percept = env.perceive()
        s, meta = pc.build_state(env, env_cfg, reward, percept, ctxenv, q_sr, q_f1)
        if s.shape[0] != state_dim:
            raise RuntimeError(f"state shape {s.shape}")
        env.prepare(percept)
        task_id = f"{t_item.get('map', 'unknown')}:{int(t_item['index'])}"
        ep_t0 = time.time(); last = {}
        ep_update_metrics = []

        def _next_state(env_, percept_):
            return pc.build_state(env_, env_cfg, reward, percept_, ctxenv, q_sr, q_f1)

        def _on_transition():
            nonlocal global_step, updates, last
            global_step += 1
            ppo_transition_episodes.append(int(ep))
            if len(ppo_buf) >= args.ppo_rollout:
                uid = updates + 1
                eps_m = ppo_transition_episodes[-len(ppo_buf):] if ppo_transition_episodes else [ep]
                ctxd = {"update_id": uid, "rollout_id": uid, "global_env_step": global_step,
                        "episode_start": min(eps_m) if eps_m else -1,
                        "episode_end": max(eps_m) if eps_m else -1, "ep": int(ep)}
                last = core.ppo_update_fixedlr(ag, ppo_buf, device, cfg, 1.0,
                                               float(cfg.get("ppo_gae_lambda", 0.99)), None, ctxd)
                updates += 1
                ppo_transition_episodes.clear()
                ep_update_metrics.append(dict(last))
            if last and any(isinstance(v, (int, float, np.floating)) and not math.isfinite(float(v)) for v in last.values()):
                (out / "NUMERIC_FAILURE.json").write_text(json.dumps({"episode": ep, "step": global_step,
                                                                      "metrics": {k: str(v) for k, v in last.items()}}, indent=2))
                raise SystemExit("non-finite update; failure saved")

        stats = run_episode(env, reward, task, ag, s, meta, percept, device, rng, ep, _next_state, _on_transition, ppo_buf)
        ep_elapsed = time.time() - ep_t0
        if last:
            last_update_persist = dict(last)
            last_update_ep = int(ep)
        last_for_rec = last if last else last_update_persist
        ep_r = stats["ep_r"]; r_lat_sum = stats["r_lat_sum"]; term_sum = stats["terminal_reward_sum"]
        D_now = float(env.cumulative_coll_latency_ms); T_now = int(env.completed_inference_count)
        success_now = bool(env.success); failure_now = env.failure
        L_now = (D_now / T_now) if T_now > 0 else None
        c_now = (D_now / (T_now * B_i)) if T_now > 0 else 0.0
        if T_now == 0 and success_now:
            raise SystemExit("success with T=0 invalid")
        if T_now != stats["n_service_events"]:
            raise SystemExit(f"MEC service count mismatch ep={ep}")
        if T_now != stats["n_transitions"] - (0 if not stats["no_feasible_initial"] else 0):
            raise SystemExit(f"transition/service count mismatch ep={ep}")
        comp = reward.components(D_now, T_now, success_now)
        expected = comp["training_reward"]
        if abs(ep_r - expected) > 1e-6:
            raise SystemExit(f"K10 episode reward identity mismatch ep={ep}: {ep_r} vs {expected}")
        if T_now == 0 and abs(ep_r) > 1e-12:
            raise SystemExit(f"K10 zero-service reward nonzero ep={ep}")
        if abs((r_lat_sum + term_sum) - ep_r) > 1e-8:
            raise SystemExit(f"K10 step-sum identity mismatch ep={ep}")
        if stats["terminal_events"] != 1:
            raise SystemExit(f"K10 terminal events !=1 ep={ep}")
        if abs(term_sum - comp["terminal_reward_component"]) > 1e-8:
            raise SystemExit("K10 terminal reward mismatch")
        if abs(r_lat_sum - comp["step_latency_feedback_sum"]) > 1e-8:
            raise SystemExit("K10 latency feedback sum mismatch")
        if stats["n_transitions"] > 0:
            buf_ok = abs(stats["buffered_reward_sum"] - ep_r) < 1e-6
        else:
            buf_ok = bool(stats["no_feasible_initial"] and abs(ep_r) < 1e-10)
        if not buf_ok:
            raise SystemExit(f"K10 buffer reward consistency failed ep={ep}")
        id_err = abs(ep_r - expected); max_identity_err = max(max_identity_err, id_err)
        step_id_err = abs((r_lat_sum + term_sum) - ep_r); max_step_identity_err = max(max_step_identity_err, step_id_err)
        if T_now == 0:
            zero_service_count += 1
        reward.end_episode(success_now)
        sr_m100 = float(np.mean(reward.hist)) if len(reward.hist) else None
        ex, node_counts_list = shares(env); tot_ex = sum(ex.values()) or 1
        ex_ratio = {k: (v / tot_ex) for k, v in ex.items()}
        node_counts = {str(i): int(v) for i, v in enumerate(node_counts_list)}
        node_total = sum(node_counts_list)
        max_node_share = (max(node_counts_list) / node_total) if node_total > 0 else None
        last_stats = {("update_" + k if k == "alpha" else k): v for k, v in last_for_rec.items()}
        critic_loss = last_for_rec.get("loss_v") if last_for_rec else None
        actor_loss = last_for_rec.get("loss_pi") if last_for_rec else None
        entropy_v = last_for_rec.get("policy_entropy") if last_for_rec else None
        approx_kl = last_for_rec.get("approx_kl") if last_for_rec else None
        clip_frac = last_for_rec.get("clip_frac") if last_for_rec else None
        grad_norm = (last_for_rec.get("grad_norm_before_clip") if last_for_rec.get("grad_norm_before_clip") is not None else last_for_rec.get("grad_pi")) if last_for_rec else None
        success_single_latency = float(L_now) if success_now and L_now is not None else None
        success_cum_latency = float(D_now) if success_now else None
        wall = time.time() - run_start_epoch
        eps_done_total = ep - start_ep
        speed = eps_done_total / wall * 60.0 if wall > 0 else None
        # action entropy / concentration per episode from node counts
        if node_total > 0:
            p = np.asarray(node_counts_list, np.float64) / node_total
            pnz = p[p > 0]
            # normalized to 10 actions to match llm metric convention
            action_entropy_norm = float(-(pnz * np.log(pnz)).sum() / math.log(10.0))
            action_entropy_raw = float(-(pnz * np.log(pnz)).sum())
            hhi = float((p ** 2).sum())
        else:
            action_entropy_norm = None; action_entropy_raw = None; hhi = None
        rec = {
            "experiment": pc.EXP, "experiment_name": pc.EXP, "task_key": task["id"], "task_name": task["task_name"],
            "variant_key": task["variant_key"], "episode": ep, "algorithm": "ppo", "config_name": "K11-A",
            "variant": "K11-A", "seed": args.seed, "task_id": task_id, "task_index": int(t_item["index"]),
            "task_order": order_pos, "round": int(round_cycle + 1), "order_round": int(round_idx + 1),
            "round_pos": int(round_pos), "success": success_now, "failure": failure_now,
            "failure_reason": (env.terminated_reason or "failure") if failure_now else None,
            "termination_reason": env.terminated_reason or failure_now or ("success" if success_now else "unknown"),
            "episode_reward": float(ep_r), "reward": float(ep_r), "actual_episode_reward": float(ep_r),
            "success_reward_component": float(comp["success_reward_component"]),
            "latency_reward_component": float(comp["latency_reward_component"]),
            "navigation_steps": int(env.step_idx), "nav_steps": int(env.step_idx), "steps": int(env.step_idx),
            "completed_inference_count": int(T_now), "valid_service_count": int(T_now), "T_i": int(T_now),
            "effective_mec_service_count": int(T_now), "service_count": int(T_now),
            "valid_mec_service_count": int(T_now), "service_attempt_count": int(env.service_attempt_count),
            "no_feasible_mec_count": int(stats["no_feasible_events"]),
            "no_available_mec_count": int(stats["no_feasible_events"]),
            "no_feasible_initial": bool(stats["no_feasible_initial"]),
            "no_feasible_after_action": bool(stats["no_feasible_after_action"]),
            "cumulative_e2e_ms": float(D_now), "D_i_ms": float(D_now), "d_sum_ms": float(D_now),
            "avg_single_step_latency_ms": L_now, "L_i_ms": L_now, "mean_step_latency_ms": L_now,
            "success_single_step_latency_ms": success_single_latency,
            "success_cumulative_e2e_ms": success_cum_latency,
            "remaining_energy": float(env.remaining_energy_j), "c_i": float(c_now),
            "latency_regret_mean": float(np.mean(stats["regret"])) if stats["regret"] else None,
            "latency_min_mean": float(np.mean(stats["mins"])) if stats["mins"] else None,
            "training_reward": float(ep_r), "sum_step_rewards": float(r_lat_sum + term_sum),
            "step_reward_sum": float(r_lat_sum + term_sum), "formula_episode_reward": float(expected),
            "reward_consistency_error": float(ep_r - expected), "reward_identity_error": float(ep_r - expected),
            "reward_identity_expected": float(expected), "reward_identity_diff": float(ep_r - expected),
            "reward_identity_abs_err": float(id_err), "step_sum_identity_diff": float(step_id_err),
            "terminal_reward": float(term_sum), "terminal_reward_component": float(comp["terminal_reward_component"]),
            "step_latency_feedback_sum": float(r_lat_sum), "terminal_events": int(stats["terminal_events"]),
            "terminal_compensation_nonzero_count": int(stats["terminal_nonzero_events"]),
            "history_sr_raw": hist_raw, "history_sr_clipped": hist_clipped,
            "history_sr_effective": hist_eff, "latency_denominator_ms": float(B_i),
            "sr_base": float(sr_base), "sr_est_start": float(reward.sr_est), "historical_sr": float(sr_base),
            "history_len_before": int(reward.history_len),
            "alpha": float(K10_ALPHA), "beta": float(K10_BETA), "lambda_hist": 0.0,
            "d_ref_ms": D_REF_MS, "gamma": 1.0,
            "r_ref_A": float(comp["r_ref_A"]), "r_ref_9A": float(comp["r_ref_9A"]), "r_ref_9C": float(comp["r_ref_9C"]),
            "zero_service_task": bool(T_now == 0),
            "zero_service_reason": (env.terminated_reason or failure_now) if T_now == 0 else None,
            "zero_service_latency_excluded": bool(T_now == 0),
            "learning_rate": lr_now, "actual_learning_rate": lr_now, "lr": lr_now,
            "expected_learning_rate": float(expected_lr), "lr_mode": task["lr_mode"],
            "lr_param_groups": actual_lrs, "lr_check_ok": True,
            "lr_start": float(task["lr_start"]), "lr_end": float(task["lr_end"]), "fixed_lr": task.get("fixed_lr"),
            "epsilon": None, "exploration_rate": None,
            "exploration_params": {"type": "stochastic_categorical_policy",
                                   "ppo_clip": 0.2, "ppo_entropy": 0.001, "ppo_epochs": 4,
                                   "ppo_rollout": args.ppo_rollout, "hidden_dims": [256, 256],
                                   "lr_mode": task["lr_mode"], "dominance_mask": bool(task["dominance_mask"]),
                                   "dominance_rule": pc.CONFIG["ppo_e_dominance"]["name"] if task["dominance_mask"] else None},
            "sac_alpha": None, "temperature": None,
            "actor_loss": num_or_none(actor_loss), "critic_loss": num_or_none(critic_loss),
            "policy_loss": num_or_none(actor_loss), "value_loss": num_or_none(critic_loss),
            "entropy": num_or_none(entropy_v), "entropy_alpha": None,
            "approx_kl": num_or_none(approx_kl), "clip_fraction": num_or_none(clip_frac),
            "gradient_norm": num_or_none(grad_norm),
            "gradient_norm_before_clip": num_or_none(last_for_rec.get("grad_norm_before_clip") if last_for_rec else None),
            "gradient_norm_after_clip": num_or_none(last_for_rec.get("grad_norm_after_clip") if last_for_rec else None),
            "gradient_clipping_triggered": bool(last_for_rec.get("gradient_clipping_triggered")) if last_for_rec else None,
            "explained_variance": num_or_none(last_for_rec.get("explained_variance") if last_for_rec else None),
            "ppo_epochs_done": last_for_rec.get("ppo_epochs_done") if last_for_rec else None,
            "target_kl_early_stop": bool(last_for_rec.get("target_kl_early_stop")) if last_for_rec else None,
            "per_episode_ppo_updates": len(ep_update_metrics),
            "ppo_update_this_episode": bool(last),
            "last_ppo_update_episode": last_update_ep,
            "diagnostics_are_last_available_ppo_update": bool(not last and last_for_rec),
            "replay_size": 0, "rollout_buffer_size": int(len(ppo_buf)),
            "update_count": int(updates), "updates": int(updates),
            "elapsed_time": float(ep_elapsed), "episode_time_sec": float(ep_elapsed),
            "cumulative_elapsed_sec": float(cum_before + wall), "global_step": int(global_step),
            "gpu": str(args.gpu_idx if args.gpu_idx >= 0 else os.environ.get("CUDA_VISIBLE_DEVICES", args.device)),
            "gpu_idx": int(args.gpu_idx), "gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "expert_selection": ex, "expert_selection_counts": ex, "expert_selection_ratio": ex_ratio,
            "mec_node_selection_counts": node_counts, "model_selection": node_counts_list,
            "max_node_share": max_node_share, "action_entropy": action_entropy_norm,
            "action_entropy_raw": action_entropy_raw, "action_hhi": hhi,
            "feasible_mean": float(np.mean(stats["feas_counts"])) if stats["feas_counts"] else None,
            "feasible_min": int(min(stats["feas_counts"])) if stats["feas_counts"] else None,
            "coverage_mean": float(np.mean(stats["cov_counts"])) if stats["cov_counts"] else None,
            "energy_j": float(env.cumulative_energy_j), "buffered_reward_sum": float(stats["buffered_reward_sum"]),
            "n_learning_transitions": int(stats["n_transitions"]), "n_buffer_terminal": int(stats["n_buffer_terminal"]),
            "buffer_reward_matches_log": bool(buf_ok), "buffer_reward_consistency": bool(buf_ok),
            "buffer_reward_diff": float(stats["buffered_reward_sum"] - ep_r),
            "sr_m100": sr_m100, "m100_window_len": int(len(reward.hist)),
            "reward_mechanism": p11["reward_formula"], "state_mechanism": p11["state_mechanism"],
            "state_dim": state_dim, "variant": "K11-A", "expert_quality_vector": q_sr.tolist(),
            "ppo_clip": 0.2, "ppo_entropy": 0.001, "ppo_target_kl": 0.02,
            "ppo_gae_lambda": 0.99, "tau": float(cfg.get("tau", 0.005)),
            "hidden_dims": [256, 256], "dominance_mask": bool(task["dominance_mask"]),
            "throughput_ep_per_min": float(speed) if speed else None,
            **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in last_stats.items()},
        }
        if task["dominance_mask"]:
            ddiag = stats["dominance_diag"]
            dsumm = pc.finalize_pe_diag(ddiag)
            rec.update({
                "pe_mask_triggered_steps": dsumm["eval_mask_triggered_steps"],
                "pe_mask_trigger_rate_feasible_steps": dsumm["eval_mask_trigger_rate_feasible_steps"],
                "pe_mask_trigger_rate_all_steps": dsumm["eval_mask_trigger_rate_all_steps"],
                "pe_n_feasible_steps": dsumm["eval_n_feasible_steps"],
                "pe_n_decision_steps": dsumm["eval_n_decision_steps"],
                "pe_multi_same_expert_feasible_steps": dsumm["eval_multi_same_expert_feasible_steps"],
                "pe_deleted_actions_total": dsumm["eval_deleted_actions_total"],
                "pe_deleted_actions_mean_per_step": dsumm["eval_deleted_actions_mean_per_step"],
                "pe_deleted_actions_mean_per_triggered_step": dsumm["eval_deleted_actions_mean_per_triggered_step"],
                "pe_feasible_before_mean": dsumm["eval_feasible_count_before_mean"],
                "pe_feasible_after_mean": dsumm["eval_feasible_count_after_mean"],
                "pe_same_expert_comparable_steps": dsumm["eval_same_expert_comparable_steps"],
                "pe_same_expert_min_hit_count": dsumm["eval_same_expert_min_latency_hit_count"],
                "pe_same_expert_non_min_count": dsumm["eval_same_expert_non_min_count"],
                "pe_same_expert_min_hit_rate": dsumm["eval_same_expert_min_latency_hit_rate"],
                "pe_same_expert_non_min_selection_rate": dsumm["eval_same_expert_non_min_selection_rate"],
                "pe_same_expert_regret_ms_mean": dsumm["eval_same_expert_latency_regret_ms_mean"],
                "pe_same_expert_regret_ms_p50": dsumm["eval_same_expert_latency_regret_ms_p50"],
                "pe_same_expert_regret_ms_p90": dsumm["eval_same_expert_latency_regret_ms_p90"],
                "pe_same_expert_regret_ms_p95": dsumm["eval_same_expert_latency_regret_ms_p95"],
                "pe_same_expert_regret_ms_max": dsumm["eval_same_expert_latency_regret_ms_max"],
                "pe_energy_tradeoff_retained_candidates": dsumm["eval_energy_tradeoff_retained_candidates"],
                "pe_energy_tradeoff_retained_steps": dsumm["eval_energy_tradeoff_retained_steps"],
                "pe_equal_latency_retained_candidates": dsumm["eval_equal_latency_retained_candidates"],
                "pe_equal_latency_retained_steps": dsumm["eval_equal_latency_retained_steps"],
                **{k: v for k, v in dsumm.items() if k.startswith("eval_expert_feasible_")},
            })
        hist.write(json.dumps(rec, default=str) + "\n"); hist.flush()
        status = {"time": pc.now_bjt(), "epoch": time.time(), "pid": os.getpid(), "status": "running",
                  "experiment": pc.EXP, "task_key": task["id"], "task_name": task["task_name"],
                  "episode": int(ep), "episodes": int(args.episodes), "percent": float(ep / args.episodes * 100),
                  "updates": int(updates), "global_step": int(global_step), "rollout_buffer_size": int(len(ppo_buf)),
                  "last_reward": float(ep_r), "last_success": bool(success_now),
                  "last_L_ms": float(L_now) if L_now is not None else None,
                  "learning_rate": float(lr_now), "expected_learning_rate": float(expected_lr),
                  "lr_mode": task["lr_mode"], "lr_param_groups": actual_lrs,
                  "last_episode_time_sec": float(ep_elapsed), "recent_elapsed": float(wall),
                  "ep_per_min": float(speed) if speed else None,
                  "episodes_since_resume": int(eps_done_total),
                  "eta_sec": (float((args.episodes - ep) * (wall / max(1, eps_done_total))) if eps_done_total > 0 else None),
                  "gpu_idx": int(args.gpu_idx), "gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                  "mask_trigger_rate_last_ep": rec.get("pe_mask_trigger_rate_feasible_steps") if task["dominance_mask"] else None}
        pc.write_json_atomic(out / "status_runtime.json", status)
        if args.run_tag == "formal":
            pc.write_json_atomic(pc.OPS / f"status_runtime_{task['id']}.json", status)
        diag_meta_save = {"updates_logged": int(updates), "run_tag": args.run_tag,
                          "ppo_transition_episodes": list(ppo_transition_episodes), "task_key": task["id"],
                          "dominance_mask": bool(task["dominance_mask"])}
        lr_meta = {"lr_mode": task["lr_mode"], "lr_start": float(task["lr_start"]),
                   "lr_end": float(task["lr_end"]), "fixed_lr": task.get("fixed_lr"),
                   "lr_now": float(lr_now), "expected_lr": float(expected_lr), "lr_param_groups": actual_lrs,
                   "lr_schedule_episodes": 4000, "scheduler": None,
                   "lr_anomalies": lr_history_anomalies[:10]}
        if ep % args.save_every == 0 or ep == args.episodes:
            save_ckpt(out / "last.pt", task, ag, cfg, ep, global_step, updates, perm, ptr,
                      rng, perm_rng, ppo_buf, reward.hist, args.state_mode, state_dim, pred_sha,
                      {"order": kc.EXPERT_ORDER, "q_sr": q_sr.tolist(), "q_f1": q_f1.tolist(),
                       "prior_path": qt["prior_path"], "prior_sha256": qt["prior_sha256"]},
                      diag_meta_save, lr_meta, args)
            tmp_st = out / "training_state.json.tmp"
            tmp_st.write_text(json.dumps({
                "task_key": task["id"], "task_name": task["task_name"], "algorithm": "ppo", "episode": ep,
                "global_step": global_step, "updates": updates,
                "sr_window": (float(np.mean(reward.hist)) if len(reward.hist) else None),
                "max_reward_identity_diff": float(max_identity_err),
                "max_step_sum_identity_diff": float(max_step_identity_err),
                "zero_service_count": int(zero_service_count),
                "learning_rate": float(lr_now), "expected_learning_rate": float(expected_lr),
                "lr_mode": task["lr_mode"], "lr_param_groups": actual_lrs,
                "dominance_mask": bool(task["dominance_mask"])}, indent=2))
            os.replace(tmp_st, out / "training_state.json")
            def _acopy(srcp, dstp):
                dstp = Path(dstp); tmp = dstp.with_name(dstp.name + f".tmp.{os.getpid()}")
                shutil.copy2(srcp, tmp); os.replace(tmp, dstp)
            if ep % 500 == 0:
                prev = out / "prev.pt"
                if prev.exists(): prev.unlink()
                _acopy(out / "last.pt", prev)
                _acopy(out / "last.pt", out / f"stage_{ep}.pt")
            if ep % 1000 == 0:
                mdir = out / "checkpoints"; mdir.mkdir(exist_ok=True)
                _acopy(out / "last.pt", mdir / f"milestone_{ep}.pt")
                try:
                    all_rows = [json.loads(ln) for ln in hist_p.read_text().splitlines() if ln.strip()]
                    (out / f"stage_stats_ep{ep}.json").write_text(json.dumps(tp.stage_stats(all_rows, "K11-A", "ppo"), indent=2))
                except Exception as e:
                    print(f"[stage_stats warning] {type(e).__name__}: {e}", flush=True)
    if len(ppo_buf) > 0:
        uid = updates + 1
        eps_m = ppo_transition_episodes[-len(ppo_buf):] if ppo_transition_episodes else [args.episodes]
        ctxd = {"update_id": uid, "rollout_id": uid, "global_env_step": global_step,
                "episode_start": min(eps_m) if eps_m else -1, "episode_end": max(eps_m) if eps_m else -1,
                "ep": int(args.episodes), "done_flag": True}
        last = core.ppo_update_fixedlr(ag, ppo_buf, device, cfg, 1.0, float(cfg.get("ppo_gae_lambda", 0.99)), None, ctxd)
        updates += 1
        (out / "final_residual_update.json").write_text(json.dumps({"episode": args.episodes,
            **{k: str(v) for k, v in last.items()}}, indent=2, default=str))
        lr_now = float(ag["opt"].param_groups[0]["lr"])
        lr_meta = {"lr_mode": task["lr_mode"], "lr_start": float(task["lr_start"]), "lr_end": float(task["lr_end"]),
                   "fixed_lr": task.get("fixed_lr"), "lr_now": lr_now,
                   "expected_lr": pc.lr_for_task(task, args.episodes),
                   "lr_param_groups": [float(g["lr"]) for g in ag["opt"].param_groups],
                   "lr_schedule_episodes": 4000, "scheduler": None, "lr_anomalies": lr_history_anomalies[:10]}
        diag_meta_save = {"updates_logged": int(updates), "run_tag": args.run_tag,
                          "ppo_transition_episodes": [], "task_key": task["id"], "dominance_mask": bool(task["dominance_mask"])}
        save_ckpt(out / "last.pt", task, ag, cfg, args.episodes, global_step, updates, perm, ptr,
                  rng, perm_rng, ppo_buf, reward.hist, args.state_mode, state_dim, pred_sha,
                  {"order": kc.EXPERT_ORDER, "q_sr": q_sr.tolist(), "q_f1": q_f1.tolist(),
                   "prior_path": qt["prior_path"], "prior_sha256": qt["prior_sha256"]},
                  diag_meta_save, lr_meta, args)
        for pth in [out / f"stage_{args.episodes}.pt", out / "checkpoints" / f"milestone_{args.episodes}.pt"]:
            if pth.exists():
                shutil.copy2(out / "last.pt", pth)
        tmp_st = out / "training_state.json.tmp"
        tmp_st.write_text(json.dumps({
            "task_key": task["id"], "task_name": task["task_name"], "algorithm": "ppo",
            "episode": args.episodes, "global_step": global_step, "updates": updates,
            "sr_window": (float(np.mean(reward.hist)) if len(reward.hist) else None),
            "max_reward_identity_diff": float(max_identity_err),
            "max_step_sum_identity_diff": float(max_step_identity_err),
            "zero_service_count": int(zero_service_count), "final_residual_update": True,
            "learning_rate": float(lr_now), "expected_learning_rate": pc.lr_for_task(task, args.episodes),
            "lr_mode": task["lr_mode"], "lr_param_groups": [float(g["lr"]) for g in ag["opt"].param_groups],
            "dominance_mask": bool(task["dominance_mask"])}, indent=2))
        os.replace(tmp_st, out / "training_state.json")
    hist.close()
    final_audit = ppo_buf.audit()
    (out / "final_buffer_audit.json").write_text(json.dumps(final_audit, indent=2))
    wall = time.time() - run_start_epoch
    training_summary = {
        "experiment": pc.EXP, "task_key": task["id"], "task_name": task["task_name"],
        "variant_key": task["variant_key"], "algorithm": "ppo", "episodes": args.episodes,
        "final_episode": args.episodes, "state_dim": state_dim, "hidden_dims": [256, 256],
        "lr_mode": task["lr_mode"], "lr_start": float(task["lr_start"]), "lr_end": float(task["lr_end"]),
        "fixed_lr": task.get("fixed_lr"), "dominance_mask": bool(task["dominance_mask"]),
        "reward_family": "K10", "alpha": K10_ALPHA, "beta": K10_BETA, "lambda_hist": 0.0,
        "d_ref_ms": D_REF_MS, "gamma": 1.0, "seed": args.seed,
        "max_reward_identity_diff": float(max_identity_err),
        "max_step_sum_identity_diff": float(max_step_identity_err),
        "zero_service_count": int(zero_service_count), "n_updates": int(updates),
        "final_buffer_audit": final_audit, "elapsed_sec": float(wall + cum_before),
        "elapsed_this_process_sec": float(wall),
        "ep_per_min": float((args.episodes - start_ep) / wall * 60.0) if wall > 0 else None,
        "lr_anomalies": lr_history_anomalies, "lr_consistency_ok": len(lr_history_anomalies) == 0,
        "smoke": bool(args.smoke),
    }
    (out / "training_summary.json").write_text(json.dumps(training_summary, indent=2))
    rm = pc.read_json(out / "run_meta.json", {}) or {}
    rm.update({"status": "done", "finished_at": pc.now_bjt(), "finished_epoch": time.time(),
               "updates": int(updates), "global_step": int(global_step), "elapsed_sec": float(wall + cum_before)})
    pc.write_json_atomic(out / "run_meta.json", rm)
    st = pc.read_json(out / "status_runtime.json", {}) or {}
    st.update({"time": pc.now_bjt(), "epoch": time.time(), "status": "done", "percent": 100.0,
               "eta_sec": 0.0, "episode": int(args.episodes)
               , "learning_rate": pc.lr_for_task(task, args.episodes)})
    pc.write_json_atomic(out / "status_runtime.json", st)
    if args.run_tag == "formal":
        pc.write_json_atomic(pc.OPS / f"status_runtime_{task['id']}.json", st)
    (out / "DONE").write_text("ok\n")
    print(f"DONE {task['task_name']} eps={args.episodes} updates={updates} elapsed={wall:.1f}s lr_mode={task['lr_mode']} dominance={task['dominance_mask']}", flush=True)


if __name__ == "__main__":
    main()
