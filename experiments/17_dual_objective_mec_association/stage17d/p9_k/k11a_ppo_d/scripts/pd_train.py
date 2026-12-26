#!/usr/bin/env python3
"""Formal trainer for K11-A-PPO-D (three independent PPO variants).

Variants:
  netdepth_fixedlr : 3 hidden layers [256,256,256] ReLU, all optimizer LR fixed 1e-4.
  d1               : original 2-hidden ActorCritic17, original LR schedule, real
                     asymmetric success-protective two-objective gradient projection.
  d3               : original 2-hidden ActorCritic17, original LR schedule, real
                     differential actor-only GAE (lambda_S=1.0, lambda_L=0.99),
                     unchanged original critic target (lambda=0.99 total return).

All begin from Episode 0 random initialization (seed 42); no historical weights,
optimizer, replay or progress are loaded. Environment/reward/state/action/PPO
hyperparameters are inherited unchanged from Original K11-A PPO.
"""
from __future__ import annotations

import argparse
import gzip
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
import pd_common as pd
import pd_core as core
import pd_nets as nets
import k11_common as kc
import k_common as kcenv
import train17c as base
import train_p9k11 as tp
from updates_p9 import act_p9
from k10_common import K10_ALPHA, K10_BETA, D_REF_MS
from k10_ext_common import run_episode_k10_ext
import gd_core as gdc


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32), np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def shares(env):
    ex = {k: 0 for k in kcenv.TYPES}
    for i, v in enumerate(env.model_selection):
        ex[env.nodes[i]["model_type"]] += int(v)
    return ex, env.model_selection.astype(int).tolist()


def save_ckpt(path, variant, ag, cfg, ep, global_step, updates, perm, ptr, rng, perm_rng,
              ppo_buf, hist_sr, state_mode, state_dim, pred_sha, q_meta, value_proxy, diag_meta,
              lr_meta):
    d = {
        "p9": True, "p9k": True, "k11": True, "k11_variant": "K11-A",
        "k10": False, "k10_ext": False, "k9c": False, "k9": False, "k8c": False, "k8b": False, "k8a": False,
        "experiment": "K11-A-PPO-D", "experiment_name": variant,
        "task_name": {"netdepth_fixedlr": "K11-A-PPO-NetDepth-FixedLR",
                      "d1": "K11-A-PPO-D1", "d3": "K11-A-PPO-D3"}[variant],
        "config_name": "K11-A", "variant": variant, "algorithm": "ppo",
        "reward_family": "K10",
        "reward_mechanism": "K10-A-Fixed-Additive-Single-Step-Latency (unchanged in K11)",
        "k10_config": "K10-A",
        "alpha": float(K10_ALPHA), "beta": float(K10_BETA), "lambda_hist": 0.0,
        "d_ref_ms": D_REF_MS, "gamma": 1.0, "episode": int(ep),
        "global_step": int(global_step), "updates": int(updates),
        "config": cfg, "policy": base.policy_state("ppo", ag),
        "optimizers": base.optimizer_state("ppo", ag),
        "state": {"perm": perm.tolist(), "ptr": int(ptr), "np_rng": rng.bit_generator.state,
                  "perm_rng": perm_rng.bit_generator.state},
        "rng": {"torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                "numpy": np.random.get_state(), "python": random.getstate()},
        "hist_sr": list(hist_sr), "state_mode": state_mode, "state_dim": int(state_dim),
        "predictor_sha": pred_sha, "q_meta": q_meta,
        "replay": None,
        "ppo_buf": (ppo_buf.state_dict() if ppo_buf is not None else None),
        "diag_value_proxy": (value_proxy.state_dict() if value_proxy is not None else None),
        "diag_meta": diag_meta, "lr_meta": lr_meta,
        "k11_ppo_d": True,
        "hidden_dims": list(cfg.get("hidden_dims", [])),
        "fixed_lr_experiment": bool(variant == "netdepth_fixedlr"),
        "proactive_d1": bool(variant == "d1"),
        "d3_lambda_S": float(cfg.get("d3_lambda_S", 0.99)) if variant == "d3" else None,
        "d3_lambda_L": float(cfg.get("d3_lambda_L", 0.99)) if variant == "d3" else None,
    }
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    torch.save(d, tmp)
    os.replace(tmp, path)


def load_ckpt(path, variant, ag, state_dim, ppo_buf, value_proxy):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not ck.get("k11") or ck.get("k11_variant") != "K11-A":
        raise SystemExit("resume requires K11-A variant checkpoint")
    if ck.get("algorithm") != "ppo":
        raise SystemExit("checkpoint algorithm mismatch")
    if not ck.get("k11_ppo_d") or ck.get("variant") != variant:
        raise SystemExit(f"checkpoint variant mismatch: expected {variant}, got {ck.get('variant')}")
    if int(ck.get("state_dim", -1)) != int(state_dim):
        raise SystemExit("state_dim mismatch")
    if ck.get("state_mode") != "pred":
        raise SystemExit("state_mode mismatch")
    if list(ck.get("hidden_dims", [])) != list(ag["ac"].hidden_dims if hasattr(ag["ac"], "hidden_dims") else
                                                 (nets.hidden_dims_of(ag["ac"]))):
        raise SystemExit(f"hidden dims mismatch in checkpoint: {ck.get('hidden_dims')}")
    for k, v in ck["policy"].items():
        if k in ag:
            ag[k].load_state_dict(v)
    for k, v in ck["optimizers"].items():
        if k in ag:
            ag[k].load_state_dict(v)
    if ck.get("ppo_buf") is None:
        raise SystemExit("resume missing ppo_buf")
    ppo_buf.load_state_dict(ck["ppo_buf"])
    if value_proxy is not None and ck.get("diag_value_proxy"):
        value_proxy.load_state_dict(ck["diag_value_proxy"])
    return ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["netdepth_fixedlr", "d1", "d3"], required=True)
    ap.add_argument("--episodes", type=int, default=5000)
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
    ap.add_argument("--projection-enabled", type=int, default=1)
    ap.add_argument("--lambda-s", type=float, default=None)
    ap.add_argument("--lambda-l", type=float, default=None)
    ap.add_argument("--log-dir", default="")
    args = ap.parse_args()
    variant = args.variant
    task_def = [t for t in pd.TASKS if t["variant"] == variant][0]
    if args.run_tag == "formal":
        if args.episodes != 5000:
            raise SystemExit("formal run must use --episodes 5000")
        if args.schedule != 4000:
            raise SystemExit("formal run must use --schedule 4000")
        if args.ppo_rollout != 2048:
            raise SystemExit("formal run must use --ppo-rollout 2048")
        if args.seed != 42:
            raise SystemExit("formal run must use --seed 42")
        if variant == "d1" and not args.projection_enabled:
            raise SystemExit("formal D1 run requires projection enabled")
        if variant == "d3":
            ls = 1.0 if args.lambda_s is None else float(args.lambda_s)
            ll = 0.99 if args.lambda_l is None else float(args.lambda_l)
            if abs(ls - 1.0) > 1e-12 or abs(ll - 0.99) > 1e-12:
                raise SystemExit("formal D3 must use lambda_S=1.0, lambda_L=0.99")
    state_dim = kc.state_dim_for("K11-A")
    if state_dim != 159:
        raise SystemExit("state dimension must be 159")
    cfg = base.resolve_config({"episodes": args.episodes, "seed": args.seed, "eval_every": 500}, kc.TRAIN_CONFIG)
    cfg.update({"ppo_minibatch": 128, "ppo_entropy": 0.001, "ppo_target_kl": 0.02,
                "ppo_gae_lambda": 0.99, "sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5,
                "sac_alpha_max": 1e-3, "sac_eta": 0.5, "sac_auto_alpha": True,
                "target_sync_steps": 200, "update_every": 4, "policy_delay": 2,
                "hidden_dims": task_def["hidden_dims"], "variant": variant,
                "fixed_lr_experiment": bool(variant == "netdepth_fixedlr"),
                "lr_mode": task_def["lr_mode"]})
    if variant == "netdepth_fixedlr":
        cfg["lr_actor"] = float(pd.CONFIG["training"]["fixed_lr"])
        cfg["lr_fixed"] = float(pd.CONFIG["training"]["fixed_lr"])
    else:
        cfg["lr_actor"] = float(pd.CONFIG["training"]["lr_actor_original"])
    cfg["d3_lambda_S"] = 1.0 if args.lambda_s is None else float(args.lambda_s)
    cfg["d3_lambda_L"] = 0.99 if args.lambda_l is None else float(args.lambda_l)
    cfg["d1_projection_enabled"] = bool(args.projection_enabled)
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    out = Path(args.out)
    if not args.resume:
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"fresh run requires empty out dir; {out} non-empty")
    out.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir) if args.log_dir else (out / "gradient_logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    # frozen historical components, identical to original K11-A PPO
    qt = kc.load_expert_quality_tables()
    q_sr = qt["q_sr"]; q_f1 = qt["q_f1"]
    pool = kc.load_pool_k11(args.pool_version, args.device)
    if str(args.device).startswith("cuda"):
        torch.cuda.empty_cache()
    pool_q = np.asarray([pool.quality[k] for k in kc.EXPERT_ORDER], np.float32)
    if not np.allclose(pool_q, q_f1, atol=1e-7, rtol=0):
        raise SystemExit(f"pool quality vs K11 q_f1 mismatch: {pool_q} vs {q_f1}")
    for k in kc.EXPERT_ORDER:
        if getattr(pool, "sha256", {}).get(k) and pool.sha256[k] != qt["expert_checks"][k]["checkpoint_sha256"]:
            raise SystemExit(f"loaded expert SHA mismatch for {k}")
    cfg["_pool"] = {"version": pool.version, "sha256": dict(pool.sha256), "checkpoints": dict(pool.checkpoints)}
    env_cfg = base.load_config(str(kc.ENV_CONFIG_PATH))
    tasks_path = Path(args.tasks_file) if args.tasks_file else kc.TRAIN_TASKS
    orders_path = Path(args.orders_file) if args.orders_file else kc.ROUND_ORDERS
    train_tasks = json.load(open(tasks_path))
    orders = json.load(open(orders_path))["orders"]
    round_size = len(orders[0]); assert len(train_tasks) == round_size
    tasks_sha = hashlib.sha256(tasks_path.read_bytes()).hexdigest()
    orders_sha = hashlib.sha256(orders_path.read_bytes()).hexdigest()
    ctxenv = kcenv.PredictorCtx(args.device, pool)
    env = kcenv.K2Env(base.build_deployment_by_map(), args.device, pool.models,
                      load_norm_file(args.norm_file), env_cfg, flops_map=pool.flops,
                      state_e2e_from_pool=True, step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ag = nets.make_ppo_agent(variant, args.device, state_dim, cfg)
    ac = ag["ac"]
    reward = kc.make_k11_reward()
    value_proxy = None
    if variant in ("d1", "d3"):
        value_proxy = gdc.SuccessValueProxy(state_dim=state_dim, n_folds=5, lam=10.0, min_samples=100,
                                            clip_unit=True, order=kc.EXPERT_ORDER)
    ppo_buf = gdc.DiagPpoBuffer("K10-A", K10_ALPHA, K10_BETA, 0.0, D_REF_MS)
    logger = core.PpoLogger(log_dir, value_proxy=value_proxy, write_transitions=(variant == "d3"))
    rng = np.random.default_rng(args.seed); perm_rng = np.random.default_rng(args.seed)
    perm = np.zeros(round_size, dtype=np.int64); ptr = 0; global_step = 0; start_ep = 0; updates = 0
    pred_sha = dict(ctxenv.sha)
    formula = ("K10-A fixed additive single-step latency reward: G_i=0.1*S_i+0.9*(1-L_i/400), L_i=D_i/T_i, T_i>0; "
               "zero-service T_i=0 failure -> G_i=0; c_t=C_t/(N_t*400); r_latency,t=-0.9*(c_t-c_{t-1}); "
               "nonterminal r_t=r_latency,t; terminal(T>0) r_t=r_latency,t+0.9+0.1*S_i; gamma=1; unchanged in K11")
    p11 = {
        "variant": "K11-A",
        "state_mechanism": "K11-A closed-loop SR replaces Macro-F1 at indices 154:159",
        "base_experiment": "K10-A", "reward_formula": formula, "reward_family": "K10",
        "k10_reward_unchanged": True, "alpha": K10_ALPHA, "beta": K10_BETA, "lambda_hist": 0.0,
        "d_ref_ms": D_REF_MS, "gamma": 1.0, "state_dim": state_dim, "state_mode": args.state_mode,
        "predictor_sha": pred_sha, "expert_pool": "stage14r",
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
        "initialization": "from Episode 0 random initialization; no K10/K11/historical weights loaded",
        "save_frequency": {"last_every": args.save_every, "stage_every": 500, "milestone_every": 1000},
        "seed": args.seed,
    }
    cfg["p11"] = p11
    cfg["p9d"] = {"state_dim": state_dim, "train_tasks": len(train_tasks), "rounds": len(orders),
                  "round_size": round_size, "tasks_file": str(tasks_path), "orders_file": str(orders_path),
                  "tasks_sha256": tasks_sha, "orders_sha256": orders_sha}
    diag_state = {"updates_logged": 0, "log_dir": str(log_dir), "run_tag": args.run_tag,
                  "projection_enabled": bool(args.projection_enabled),
                  "lambda_S": cfg["d3_lambda_S"], "lambda_L": cfg["d3_lambda_L"]}
    if args.resume:
        ck = load_ckpt(args.resume, variant, ag, state_dim, ppo_buf, value_proxy)
        if ck.get("predictor_sha") and pred_sha and ck["predictor_sha"] != pred_sha:
            raise SystemExit("predictor SHA mismatch")
        if ck.get("config", {}).get("seed") != args.seed:
            raise SystemExit("seed mismatch")
        if ck.get("config", {}).get("p9d", {}).get("tasks_sha256") not in (None, tasks_sha):
            raise SystemExit("tasks SHA mismatch")
        if ck.get("config", {}).get("p9d", {}).get("orders_sha256") not in (None, orders_sha):
            raise SystemExit("orders SHA mismatch")
        if ck.get("config", {}).get("lr_mode") != task_def["lr_mode"]:
            raise SystemExit(f"LR mode mismatch: {ck.get('config', {}).get('lr_mode')} vs {task_def['lr_mode']}")
        st = ck["state"]; perm = np.asarray(st["perm"], np.int64); ptr = int(st["ptr"])
        rng.bit_generator.state = st["np_rng"]; perm_rng.bit_generator.state = st["perm_rng"]
        torch.set_rng_state(ck["rng"]["torch"])
        if ck["rng"].get("cuda"):
            torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        np.random.set_state(ck["rng"]["numpy"]); random.setstate(ck["rng"]["python"])
        global_step = int(ck.get("global_step", 0)); start_ep = int(ck.get("episode", 0)); updates = int(ck.get("updates", 0))
        reward.hist.clear(); reward.hist.extend(ck.get("hist_sr", []))
        diag_state = dict(ck.get("diag_meta") or diag_state)
        removed = logger.truncate_after_update(updates)
        rm = pd.read_json(out / "run_meta.json", {}) or {}
        rm.update({"pid": os.getpid(), "resume": True, "episodes": int(args.episodes),
                   "schedule": int(args.schedule), "status": "running",
                   "resumed_at": pd.now_bjt(), "resumed_from_episode": int(start_ep)})
        pd.write_json_atomic(out / "run_meta.json", rm)
        print(f"[resume] variant={variant} ep={start_ep} step={global_step} updates={updates} logs_removed={len(removed)}", flush=True)
    else:
        pd.write_json_atomic(out / "fresh_origin.json", {
            "time": pd.now_bjt(), "variant": variant, "task_name": task_def["task_name"],
            "algorithm": "ppo", "episodes": args.episodes, "seed": args.seed,
            "initialization": "fresh random initialization at Episode 0; no historical weights/optimizer/rollout buffer loaded",
            "torch_seed": args.seed, "numpy_seed": args.seed, "python_seed": args.seed,
            "hidden_dims": task_def["hidden_dims"], "lr_mode": task_def["lr_mode"],
        })
        pd.write_json_atomic(out / "run_meta.json", {
            "time": pd.now_bjt(), "pid": os.getpid(), "status": "running", "run_tag": args.run_tag,
            "experiment": "K11-A-PPO-D", "task_name": task_def["task_name"], "variant": variant,
            "episodes": args.episodes, "schedule": args.schedule, "algorithm": "ppo", "seed": args.seed,
            "device": args.device, "gpu_idx": args.gpu_idx,
            "gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "hidden_dims": task_def["hidden_dims"], "lr_mode": task_def["lr_mode"],
            "state_dim": state_dim, "out": str(out), "log_dir": str(log_dir),
            "resume": bool(args.resume),
        })
        if args.run_tag == "formal":
            pd.write_json_atomic(pd.OPS / f"start_{variant}.json", {
                "started_at": pd.now_bjt(), "started_epoch": time.time(), "pid": os.getpid(),
                "out": str(out), "variant": variant, "gpu_idx": args.gpu_idx})

    rows_prev, hist_p = tp.prepare_history_resume(out, start_ep, args.resume == "")
    eff = {
        "experiment": "K11-A-PPO-D", "task_name": task_def["task_name"], "variant": variant,
        "config_name": "K11-A", "algorithm": "ppo", "state_mode": args.state_mode,
        "state_dim": state_dim, "action_dim": 10, "episodes": args.episodes,
        "schedule": args.schedule, "seed": args.seed, "reward_family": "K10", "k10_config": "K10-A",
        "alpha": K10_ALPHA, "beta": K10_BETA, "lambda_hist": 0.0, "d_ref_ms": D_REF_MS, "gamma": 1.0,
        "reward_formula": formula, "state_mechanism": p11["state_mechanism"],
        "expert_sr_prior": p11["expert_closed_loop_sr_prior"], "expert_macro_f1": p11["expert_macro_f1_values"],
        "predictor_sha": pred_sha, "tasks_file": str(tasks_path), "orders_file": str(orders_path),
        "tasks_sha256": tasks_sha, "orders_sha256": orders_sha,
        "extra_uav_ms": kcenv.EXTRA_UAV_MS, "extra_energy_j": kcenv.EXTRA_ENERGY_J,
        "env_d_max_ms": env_cfg.d_max_ms, "config": cfg,
        "ppo_rollout": args.ppo_rollout, "hidden_dims": task_def["hidden_dims"],
        "lr_mode": task_def["lr_mode"], "lr_schedule_episodes": args.schedule,
        "fixed_lr": cfg.get("lr_fixed") if variant == "netdepth_fixedlr" else None,
        "d1_projection_enabled": bool(args.projection_enabled) if variant == "d1" else None,
        "d1_config": pd.CONFIG.get("d1") if variant == "d1" else None,
        "d3_lambda_S": cfg.get("d3_lambda_S") if variant == "d3" else None,
        "d3_lambda_L": cfg.get("d3_lambda_L") if variant == "d3" else None,
        "d3_critic_gae_lambda": 0.99 if variant == "d3" else None,
        "d3_value_proxy_config": pd.CONFIG.get("diagnostics", {}).get("value_proxy") if variant == "d3" else None,
        "q_meta": {"order": kc.EXPERT_ORDER, "q_sr": q_sr.tolist(), "q_f1": q_f1.tolist(),
                   "prior_path": qt["prior_path"], "prior_sha256": qt["prior_sha256"]},
        "fresh_episode0_random_init": True,
        "scope": pd.CONFIG.get("scope"),
    }
    (out / "effective_config.json").write_text(json.dumps(eff, indent=2, default=str))
    (out / "training_command.txt").write_text(" ".join(sys.argv) + "\n")
    hist = hist_p.open("a")
    max_identity_err = 0.0; max_step_identity_err = 0.0; zero_service_count = 0
    run_start_epoch = time.time()
    lr_anomalies = []
    device = args.device
    for ep in range(start_ep + 1, args.episodes + 1):
        if variant == "netdepth_fixedlr":
            for key, opt in ag.items():
                if key.startswith("opt"):
                    for g in opt.param_groups:
                        g["lr"] = float(pd.CONFIG["training"]["fixed_lr"])
        else:
            frac = min((ep - 1) / (args.schedule - 1), 1.0)
            lo = float(pd.CONFIG["training"]["lr_actor_original"])
            hi = float(pd.CONFIG["training"]["lr_final"])
            for key, opt in ag.items():
                if key.startswith("opt") and key != "opt_alpha":
                    for g in opt.param_groups:
                        g["lr"] = lo + (hi - lo) * frac
        lr_now = float(ag["opt"].param_groups[0]["lr"])
        actual_lrs = [float(g["lr"]) for g in ag["opt"].param_groups]
        if variant == "netdepth_fixedlr":
            if any(abs(x - 1e-4) > 1e-15 for x in actual_lrs):
                lr_anomalies.append({"episode": ep, "lrs": actual_lrs})
                raise SystemExit(f"NetDepth fixed LR violation at ep {ep}: {actual_lrs}")
        expected_lr = 1e-4 if variant == "netdepth_fixedlr" else (
            float(pd.CONFIG["training"]["lr_actor_original"]) +
            (float(pd.CONFIG["training"]["lr_final"]) - float(pd.CONFIG["training"]["lr_actor_original"])) *
            min((ep - 1) / (args.schedule - 1), 1.0))
        if abs(lr_now - expected_lr) > 1e-12:
            raise SystemExit(f"LR schedule mismatch at ep {ep}: {lr_now} vs {expected_lr}")
        round_cycle = (ep - 1) // round_size; round_idx = round_cycle % len(orders); round_pos = (ep - 1) % round_size
        order_pos = int(orders[round_idx][round_pos]); task = train_tasks[order_pos]; ptr = round_pos + 1
        env.start(task)
        sr_base = reward.begin_episode()
        hist_raw = float(reward.history_sr_raw); hist_clipped = float(reward.history_sr_clipped)
        hist_eff = float(reward.history_sr_effective); B_i = float(reward.latency_denominator_ms)
        percept = env.perceive()
        s, meta = kc.build_state_k11(env, env_cfg, reward, percept, ctxenv, "K11-A", q_sr, q_f1=q_f1)
        if s.shape[0] != state_dim:
            raise RuntimeError(f"expected {state_dim}-d state, got {s.shape}")
        env.prepare(percept)
        task_id = f"{task.get('map', 'unknown')}:{int(task['index'])}"
        ep_trace_states = []
        decision_counter = [0]

        def _agent_fn(s_cur, meta_cur):
            a, logp, val = act_p9("ppo", ag, s_cur, meta_cur["feasible_mec_mask"], device, rng, ep, explore=True)
            if a is not None:
                decision_counter[0] += 1
                ep_trace_states.append(np.asarray(s_cur, np.float32).copy())
                ppo_buf.ctx = {"episode": int(ep), "task_index": int(task["index"]), "task_id": task_id,
                               "decision_step": int(decision_counter[0]), "nav_step": int(env.step_idx),
                               "global_step": int(global_step + 1)}
            return a, logp, val

        def _next_state(env_, percept_):
            return kc.build_state_k11(env_, env_cfg, reward, percept_, ctxenv, "K11-A", q_sr, q_f1=q_f1)

        ep_t0 = time.time(); last = {}

        def _on_transition():
            nonlocal global_step, updates, last
            global_step += 1
            if len(ppo_buf) >= args.ppo_rollout:
                uid = updates + 1
                eps_m = [int(m.get("episode", -1)) for m in ppo_buf.meta if int(m.get("episode", -1)) >= 0]
                ctxd = {"update_id": uid, "rollout_id": uid, "global_env_step": global_step,
                        "episode_start": min(eps_m) if eps_m else -1,
                        "episode_end": max(eps_m) if eps_m else -1, "ep": int(ep)}
                if variant == "netdepth_fixedlr":
                    last = core.ppo_update_netdepth(ag, ppo_buf, device, cfg, 1.0,
                                                    float(cfg.get("ppo_gae_lambda", 0.99)), logger, ctxd)
                elif variant == "d1":
                    last = core.ppo_update_d1(ag, ppo_buf, device, cfg, 1.0,
                                              float(cfg.get("ppo_gae_lambda", 0.99)), logger, ctxd,
                                              projection_enabled=bool(args.projection_enabled))
                else:
                    last = core.ppo_update_d3(ag, ppo_buf, device, cfg, 1.0,
                                              float(cfg.get("ppo_gae_lambda", 0.99)), logger, ctxd,
                                              lambda_S=cfg["d3_lambda_S"], lambda_L=cfg["d3_lambda_L"],
                                              write_transitions=bool(logger.write_transitions))
                updates += 1
                diag_state["updates_logged"] = int(updates)
            if last and any(isinstance(v, (int, float, np.floating)) and not math.isfinite(float(v))
                            for v in last.values()):
                (out / "NUMERIC_FAILURE.json").write_text(json.dumps({
                    "episode": ep, "step": global_step,
                    "metrics": {k: str(v) for k, v in last.items()}}, indent=2))
                raise SystemExit("non-finite update; failure saved")

        stats = run_episode_k10_ext(env, reward, "ppo", s, meta, percept, _agent_fn, _next_state,
                                    on_transition=_on_transition, replay=None, ppo_buf=ppo_buf)
        ep_elapsed = time.time() - ep_t0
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
        if len(ep_trace_states) != stats["n_transitions"]:
            (out / "TRACE_MISMATCH.json").write_text(json.dumps({
                "episode": ep, "trace_len": len(ep_trace_states),
                "n_transitions": stats["n_transitions"]}, indent=2))
            raise SystemExit("episode state trace length mismatch")
        if value_proxy is not None:
            value_proxy.add_episode(ep_trace_states, success_now, int(task["index"]))
        reward.end_episode(success_now)
        sr_m100 = float(np.mean(reward.hist)) if len(reward.hist) else None
        ex, node_list = shares(env); tot_ex = sum(ex.values()) or 1
        ex_ratio = {k: (v / tot_ex) for k, v in ex.items()}
        node_counts = {str(i): int(v) for i, v in enumerate(node_list)}
        last_stats = {("update_" + k if k == "alpha" else k): v for k, v in last.items()}
        critic_loss = last.get("loss_v") if last else None
        actor_loss = last.get("loss_pi") if last else None
        entropy_v = last.get("policy_entropy") if last else None
        success_single_latency = float(L_now) if success_now and L_now is not None else None
        success_cum_latency = float(D_now) if success_now else None
        rec = {
            "experiment": "K11-A-PPO-D", "task_name": task_def["task_name"], "experiment_id": variant,
            "episode": ep, "algorithm": "ppo", "config_name": "K11-A", "variant": variant, "seed": args.seed,
            "task_id": task_id, "task_index": int(task["index"]), "task_order": order_pos,
            "round": int(round_cycle + 1), "order_round": int(round_idx + 1), "round_pos": int(round_pos),
            "success": success_now, "failure": failure_now,
            "failure_reason": (env.terminated_reason or "failure") if failure_now else None,
            "termination_reason": env.terminated_reason or failure_now or ("success" if success_now else "unknown"),
            "episode_reward": float(ep_r), "reward": float(ep_r), "actual_episode_reward": float(ep_r),
            "success_reward_component": float(comp["success_reward_component"]),
            "reward_original_success_component": float(comp["success_reward_component"]),
            "latency_reward_component": float(comp["latency_reward_component"]),
            "reward_original_latency_component": float(comp["latency_reward_component"]),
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
            "training_reward": float(ep_r),
            "sum_step_rewards": float(r_lat_sum + term_sum), "step_reward_sum": float(r_lat_sum + term_sum),
            "formula_episode_reward": float(expected),
            "reward_consistency_error": float(ep_r - expected), "reward_identity_error": float(ep_r - expected),
            "reward_identity_expected": float(expected), "reward_identity_diff": float(ep_r - expected),
            "reward_identity_abs_err": float(id_err), "step_sum_identity_diff": float(step_id_err),
            "terminal_reward": float(term_sum), "terminal_reward_component": float(comp["terminal_reward_component"]),
            "step_latency_feedback_sum": float(r_lat_sum),
            "terminal_events": int(stats["terminal_events"]),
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
            "learning_rate": lr_now, "lr": lr_now,
            "epsilon": None, "exploration_rate": None,
            "exploration_params": {"type": "stochastic_categorical_policy", "ppo_clip": float(cfg.get("ppo_clip", 0.2)),
                                   "ppo_entropy_coef": float(cfg.get("ppo_entropy", 0.001)),
                                   "ppo_epochs": int(cfg.get("ppo_epochs", 4)), "ppo_rollout": args.ppo_rollout,
                                   "hidden_dims": task_def["hidden_dims"], "lr_mode": task_def["lr_mode"]},
            "sac_alpha": None, "temperature": None,
            "critic_loss": pd.num_or_none(critic_loss), "actor_loss": pd.num_or_none(actor_loss),
            "entropy": pd.num_or_none(entropy_v), "entropy_alpha": None,
            "replay_size": 0, "rollout_buffer_size": int(len(ppo_buf)),
            "update_count": int(updates), "updates": int(updates),
            "elapsed_time": float(ep_elapsed), "episode_time_sec": float(ep_elapsed),
            "global_step": int(global_step), "gpu": str(args.gpu_idx if args.gpu_idx >= 0 else os.environ.get("CUDA_VISIBLE_DEVICES", args.device)),
            "gpu_idx": int(args.gpu_idx),
            "expert_selection": ex, "expert_selection_counts": ex,
            "expert_selection_ratio": ex_ratio,
            "mec_node_selection_counts": node_counts,
            "model_selection": node_list,
            "feasible_mean": float(np.mean(stats["feas_counts"])) if stats["feas_counts"] else None,
            "feasible_min": int(min(stats["feas_counts"])) if stats["feas_counts"] else None,
            "coverage_mean": float(np.mean(stats["cov_counts"])) if stats["cov_counts"] else None,
            "energy_j": float(env.cumulative_energy_j),
            "buffered_reward_sum": float(stats["buffered_reward_sum"]),
            "n_learning_transitions": int(stats["n_transitions"]),
            "n_buffer_terminal": int(stats["n_buffer_terminal"]),
            "buffer_reward_matches_log": bool(buf_ok), "buffer_reward_consistency": bool(buf_ok),
            "buffer_reward_diff": float(stats["buffered_reward_sum"] - ep_r),
            "sr_m100": sr_m100, "m100_window_len": int(len(reward.hist)),
            "reward_mechanism": p11["reward_formula"], "state_mechanism": p11["state_mechanism"],
            "state_dim": state_dim, "variant": variant,
            "expert_quality_vector": q_sr.tolist(),
            "ppo_clip": float(cfg.get("ppo_clip", 0.2)), "ppo_entropy": float(cfg.get("ppo_entropy", 0.001)),
            "ppo_target_kl": float(cfg.get("ppo_target_kl", 0.02)),
            "ppo_gae_lambda": float(cfg.get("ppo_gae_lambda", 0.99)),
            "tau": float(cfg.get("tau", 0.005)),
            "hidden_dims": task_def["hidden_dims"], "lr_mode": task_def["lr_mode"],
            "d3_lambda_S": cfg.get("d3_lambda_S") if variant == "d3" else None,
            "d3_lambda_L": cfg.get("d3_lambda_L") if variant == "d3" else None,
            **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in last_stats.items()},
        }
        hist.write(json.dumps(rec, default=str) + "\n"); hist.flush()
        wall = time.time() - run_start_epoch
        eps_done_total = ep - start_ep
        speed = eps_done_total / wall * 60.0 if wall > 0 else None
        status = {"time": pd.now_bjt(), "epoch": time.time(), "pid": os.getpid(), "status": "running",
                  "experiment": "K11-A-PPO-D", "task_name": task_def["task_name"], "variant": variant,
                  "episode": int(ep), "episodes": int(args.episodes), "percent": float(ep / args.episodes * 100),
                  "updates": int(updates), "global_step": int(global_step), "rollout_buffer_size": int(len(ppo_buf)),
                  "last_reward": float(ep_r), "last_success": bool(success_now),
                  "last_L_ms": float(L_now) if L_now is not None else None,
                  "learning_rate": float(lr_now), "last_episode_time_sec": float(ep_elapsed),
                  "recent_elapsed": float(wall), "ep_per_min": float(speed) if speed else None,
                  "episodes_since_resume": int(eps_done_total),
                  "eta_sec": (float((args.episodes - ep) * (wall / max(1, eps_done_total))) if eps_done_total > 0 else None),
                  "gpu_idx": int(args.gpu_idx), "gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES")}
        pd.write_json_atomic(out / "status_runtime.json", status)
        if args.run_tag == "formal":
            pd.write_json_atomic(pd.OPS / f"status_runtime_{variant}.json", status)
        diag_meta_save = {"updates_logged": int(updates), "log_dir": str(log_dir), "run_tag": args.run_tag,
                          "value_proxy_total_episodes": int(value_proxy.total_episodes) if value_proxy is not None else 0,
                          "buffer_identity_max_err": float(ppo_buf.identity_max_err),
                          "projection_enabled": bool(args.projection_enabled),
                          "lambda_S": cfg.get("d3_lambda_S"), "lambda_L": cfg.get("d3_lambda_L")}
        lr_meta = {"lr_now": float(lr_now), "lr_mode": task_def["lr_mode"], "lr_param_groups": actual_lrs,
                   "expected_lr": float(expected_lr), "lr_anomalies": lr_anomalies[:10]}
        if ep % args.save_every == 0 or ep == args.episodes:
            save_ckpt(out / "last.pt", variant, ag, cfg, ep, global_step, updates, perm, ptr,
                      rng, perm_rng, ppo_buf, reward.hist, args.state_mode, state_dim, pred_sha,
                      {"order": kc.EXPERT_ORDER, "q_sr": q_sr.tolist(), "q_f1": q_f1.tolist(),
                       "prior_path": qt["prior_path"], "prior_sha256": qt["prior_sha256"]},
                      value_proxy, diag_meta_save, lr_meta)
            tmp_st = out / "training_state.json.tmp"
            tmp_st.write_text(json.dumps({
                "task_name": task_def["task_name"], "variant": variant, "algorithm": "ppo",
                "episode": ep, "global_step": global_step, "updates": updates,
                "sr_window": (float(np.mean(reward.hist)) if len(reward.hist) else None),
                "max_reward_identity_diff": float(max_identity_err),
                "max_step_sum_identity_diff": float(max_step_identity_err),
                "zero_service_count": int(zero_service_count),
                "learning_rate": float(lr_now), "lr_mode": task_def["lr_mode"]}, indent=2))
            os.replace(tmp_st, out / "training_state.json")
            if ep % 500 == 0:
                prev = out / "prev.pt"
                if prev.exists():
                    prev.unlink()
                shutil.copy2(out / "last.pt", prev)
                shutil.copy2(out / "last.pt", out / f"stage_{ep}.pt")
            if ep % 1000 == 0:
                mdir = out / "checkpoints"; mdir.mkdir(exist_ok=True)
                shutil.copy2(out / "last.pt", mdir / f"milestone_{ep}.pt")
                try:
                    all_rows = [json.loads(ln) for ln in hist_p.read_text().splitlines() if ln.strip()]
                    (out / f"stage_stats_ep{ep}.json").write_text(json.dumps(tp.stage_stats(all_rows, "K11-A", "ppo"), indent=2))
                except Exception as e:
                    print(f"[stage_stats warning] {type(e).__name__}: {e}", flush=True)
    # final residual buffer update, exactly as original / GD
    if len(ppo_buf) > 0:
        uid = updates + 1
        eps_m = [int(m.get("episode", -1)) for m in ppo_buf.meta if int(m.get("episode", -1)) >= 0]
        ctxd = {"update_id": uid, "rollout_id": uid, "global_env_step": global_step,
                "episode_start": min(eps_m) if eps_m else -1,
                "episode_end": max(eps_m) if eps_m else -1, "ep": int(args.episodes), "done_flag": True}
        if variant == "netdepth_fixedlr":
            last = core.ppo_update_netdepth(ag, ppo_buf, device, cfg, 1.0,
                                            float(cfg.get("ppo_gae_lambda", 0.99)), logger, ctxd)
        elif variant == "d1":
            last = core.ppo_update_d1(ag, ppo_buf, device, cfg, 1.0,
                                      float(cfg.get("ppo_gae_lambda", 0.99)), logger, ctxd,
                                      projection_enabled=bool(args.projection_enabled))
        else:
            last = core.ppo_update_d3(ag, ppo_buf, device, cfg, 1.0,
                                      float(cfg.get("ppo_gae_lambda", 0.99)), logger, ctxd,
                                      lambda_S=cfg["d3_lambda_S"], lambda_L=cfg["d3_lambda_L"],
                                      write_transitions=bool(logger.write_transitions))
        updates += 1
        (out / "final_residual_update.json").write_text(json.dumps({
            "episode": args.episodes, **{k: str(v) for k, v in last.items()}}, indent=2, default=str))
        diag_meta_save = {"updates_logged": int(updates), "log_dir": str(log_dir), "run_tag": args.run_tag,
                          "value_proxy_total_episodes": int(value_proxy.total_episodes) if value_proxy is not None else 0,
                          "buffer_identity_max_err": float(ppo_buf.identity_max_err),
                          "projection_enabled": bool(args.projection_enabled),
                          "lambda_S": cfg.get("d3_lambda_S"), "lambda_L": cfg.get("d3_lambda_L")}
        lr_now = float(ag["opt"].param_groups[0]["lr"])
        lr_meta = {"lr_now": lr_now, "lr_mode": task_def["lr_mode"],
                   "lr_param_groups": [float(g["lr"]) for g in ag["opt"].param_groups],
                   "lr_anomalies": lr_anomalies[:10]}
        save_ckpt(out / "last.pt", variant, ag, cfg, args.episodes, global_step, updates, perm, ptr,
                  rng, perm_rng, ppo_buf, reward.hist, args.state_mode, state_dim, pred_sha,
                  {"order": kc.EXPERT_ORDER, "q_sr": q_sr.tolist(), "q_f1": q_f1.tolist(),
                   "prior_path": qt["prior_path"], "prior_sha256": qt["prior_sha256"]},
                  value_proxy, diag_meta_save, lr_meta)
        for pth in [out / f"stage_{args.episodes}.pt", out / "checkpoints" / f"milestone_{args.episodes}.pt"]:
            if pth.exists():
                shutil.copy2(out / "last.pt", pth)
        tmp_st = out / "training_state.json.tmp"
        tmp_st.write_text(json.dumps({
            "task_name": task_def["task_name"], "variant": variant, "algorithm": "ppo",
            "episode": args.episodes, "global_step": global_step, "updates": updates,
            "sr_window": (float(np.mean(reward.hist)) if len(reward.hist) else None),
            "max_reward_identity_diff": float(max_identity_err),
            "max_step_sum_identity_diff": float(max_step_identity_err),
            "zero_service_count": int(zero_service_count), "final_residual_update": True,
            "learning_rate": float(lr_now), "lr_mode": task_def["lr_mode"]}, indent=2))
        os.replace(tmp_st, out / "training_state.json")
    hist.close()
    final_audit = ppo_buf.audit()
    (out / "final_buffer_audit.json").write_text(json.dumps(final_audit, indent=2))
    (out / "DONE").write_text("ok\n")
    wall = time.time() - run_start_epoch
    training_summary = {
        "experiment": "K11-A-PPO-D", "task_name": task_def["task_name"], "variant": variant,
        "algorithm": "ppo", "episodes": args.episodes, "final_episode": args.episodes,
        "state_dim": state_dim, "hidden_dims": task_def["hidden_dims"], "lr_mode": task_def["lr_mode"],
        "reward_family": "K10", "alpha": K10_ALPHA, "beta": K10_BETA, "lambda_hist": 0.0,
        "d_ref_ms": D_REF_MS, "gamma": 1.0, "seed": args.seed,
        "max_reward_identity_diff": float(max_identity_err),
        "max_step_sum_identity_diff": float(max_step_identity_err),
        "zero_service_count": int(zero_service_count), "n_updates": int(updates),
        "final_buffer_audit": final_audit, "elapsed_sec": float(wall),
        "ep_per_min": float((args.episodes - start_ep) / wall * 60.0) if wall > 0 else None,
        "value_proxy_total_episodes": int(value_proxy.total_episodes) if value_proxy is not None else 0,
        "log_dir": str(log_dir), "lr_anomalies": lr_anomalies,
    }
    (out / "training_summary.json").write_text(json.dumps(training_summary, indent=2))
    rm = pd.read_json(out / "run_meta.json", {}) or {}
    rm.update({"status": "done", "finished_at": pd.now_bjt(), "finished_epoch": time.time(),
               "updates": int(updates), "global_step": int(global_step), "elapsed_sec": float(wall)})
    pd.write_json_atomic(out / "run_meta.json", rm)
    st = pd.read_json(out / "status_runtime.json", {}) or {}
    st.update({"time": pd.now_bjt(), "epoch": time.time(), "status": "done", "percent": 100.0,
               "eta_sec": 0.0, "episode": int(args.episodes)})
    pd.write_json_atomic(out / "status_runtime.json", st)
    if args.run_tag == "formal":
        pd.write_json_atomic(pd.OPS / f"status_runtime_{variant}.json", st)
    print(f"DONE {task_def['task_name']} variant={variant} eps={args.episodes} updates={updates} elapsed={wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
