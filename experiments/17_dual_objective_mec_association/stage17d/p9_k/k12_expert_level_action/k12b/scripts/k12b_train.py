#!/usr/bin/env python3
"""Stage17D-P9-K12-B trainer: 5-dim expert-level action DRL for DQN/DDPG/TD3/SAC/PPO with
deterministic minimum-latency feasible MEC execution inside selected expert; 159-d K12-B
unified-latency state, unchanged K10-A reward, Episode 0->5000 random initialization only.

Reward is strictly the unchanged K10-A reward implementation (K10Reward).
Networks always initialize from scratch at Episode 0; K10/K11 checkpoints are
never loaded for initialization (resume only accepts same K12-B checkpoint).
"""
from __future__ import annotations

import argparse, hashlib, json, math, os, random, shutil, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from k12b_common import *  # noqa: E402,F403
from k11_common import *  # noqa: E402,F403
import k12b_common as k12b  # noqa: E402
import k_common as kc
import train17c as base
from pool17 import load_pool
from train_p6 import epsilon
from updates_p9 import act_p9, dqn_update_p9, ppo_update_p9, sac_update_p9
from k10_common import K10Replay, K10NStep, K10_ALPHA, K10_BETA, ref_k10a, ref_k9a, ref_k9c, D_REF_MS
from k10_ext_common import K10PpoBuffer

SCHEDULE = 4000
UPDATE_EVERY = 4
TYPES = kc.TYPES


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32), np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def shares(env):
    ex = {k: 0 for k in TYPES}
    for i, v in enumerate(env.model_selection):
        ex[env.nodes[i]["model_type"]] += int(v)
    return ex, env.model_selection.astype(int).tolist()


def save_ckpt(path, algo, variant, ag, cfg, ep, global_step, updates, perm, ptr, rng, perm_rng,
              replay, ppo_buf, hist_sr, state_mode, state_dim, pred_sha, q_meta):
    d = {
        "p9": True, "p9k": True, "k11": False, "k11_variant": None,
        "k11a_extension": False, "k12a": False, "k12a_variant": None,
        "k12b": True, "k12b_variant": "K12-B", "action_dim": 5,
        "expert_action_order": list(EXPERT_ORDER),
        "state_space_version": "K12-B",
        "k10": False, "k10_ext": False, "k9c": False, "k9": False, "k8c": False, "k8b": False, "k8a": False,
        "experiment": "K12-B", "config_name": "K12-B", "reward_family": "K10",
        "reward_mechanism": "K10-A-Fixed-Additive-Single-Step-Latency (unchanged in K12-B)",
        "k10_config": "K10-A",
        "alpha": float(K10_ALPHA), "beta": float(K10_BETA), "lambda_hist": 0.0,
        "d_ref_ms": D_REF_MS, "gamma": 1.0, "algorithm": algo, "episode": int(ep),
        "global_step": int(global_step), "updates": int(updates),
        "critic_updates": int(ag.get("critic_updates", 0)),
        "config": cfg, "policy": base.policy_state(algo, ag), "optimizers": base.optimizer_state(algo, ag),
        "state": {"perm": perm.tolist(), "ptr": int(ptr), "np_rng": rng.bit_generator.state,
                  "perm_rng": perm_rng.bit_generator.state},
        "rng": {"torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                "numpy": np.random.get_state(), "python": random.getstate()},
        "hist_sr": list(hist_sr), "state_mode": state_mode, "state_dim": int(state_dim),
        "predictor_sha": pred_sha,
        "q_meta": q_meta,
        "replay": (replay.state_dict() if replay is not None else None),
        "ppo_buf": (ppo_buf.state_dict() if ppo_buf is not None else None),
    }
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(d, tmp)
    os.replace(tmp, path)


def load_ckpt(path, algo, variant, ag, state_dim):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("k12b") is not True or ck.get("k12b_variant") != "K12-B":
        raise SystemExit("K12-B resume requires same K12-B checkpoint; historical/K10/K11/K12-B weights forbidden")
    if int(ck.get("action_dim", -1)) != 5:
        raise SystemExit(f"K12-B action_dim mismatch {ck.get('action_dim')} != 5")
    if ck.get("k10") is True:
        raise SystemExit("refusing K10 checkpoint in K11 training")
    if ck.get("algorithm") != algo:
        raise SystemExit("checkpoint algorithm mismatch")
    if int(ck.get("state_dim", -1)) != int(state_dim):
        raise SystemExit(f"state_dim mismatch {ck.get('state_dim')} vs {state_dim}")
    if ck.get("state_mode") != "pred":
        raise SystemExit("state_mode mismatch")
    for k, v in ck["policy"].items():
        if k == "log_alpha" and "log_alpha" in ag:
            with torch.no_grad():
                ag["log_alpha"].copy_(v.to(ag["log_alpha"].device))
        elif k in ag:
            ag[k].load_state_dict(v)
    for k, v in ck["optimizers"].items():
        if k in ag:
            ag[k].load_state_dict(v)
    ag["critic_updates"] = int(ck.get("critic_updates", 0))
    return ck


def prepare_history_resume(out, start_ep, starting_fresh):
    hist_p = out / "history.jsonl"
    if starting_fresh:
        if hist_p.exists() and hist_p.stat().st_size > 0:
            raise SystemExit(f"fresh K11 run but {hist_p} exists non-empty; refusing duplicate logs")
        return [], hist_p
    if not hist_p.exists():
        if start_ep == 0:
            return [], hist_p
        raise SystemExit(f"resume ep={start_ep} but history.jsonl missing")
    rows = [json.loads(ln) for ln in hist_p.read_text().splitlines() if ln.strip()]
    eps = [int(r["episode"]) for r in rows]
    if len(set(eps)) != len(eps):
        raise SystemExit("duplicate episodes in history before resume")
    if any(e > start_ep for e in eps):
        bak = out / f"history.jsonl.truncated_bak_{time.strftime('%Y%m%d_%H%M%S')}"
        shutil.copy2(hist_p, bak)
        kept = sorted([r for r in rows if int(r["episode"]) <= start_ep], key=lambda r: int(r["episode"]))
        hist_p.write_text("".join(json.dumps(r) + "\n" for r in kept))
        rows = kept
        eps = [int(r["episode"]) for r in rows]
        print(f"[resume] backed up and truncated history to {len(rows)} rows (<= {start_ep})", flush=True)
    if eps != list(range(1, start_ep + 1)):
        raise SystemExit(f"resume history episodes not contiguous 1..{start_ep}: n={len(eps)}")
    return rows, hist_p


def stage_stats(rows, variant, algo):
    def agg(sub):
        if not sub:
            return None
        n = len(sub)
        succ = [r for r in sub if r["success"]]
        fail = [r for r in sub if not r["success"]]
        valid = [r for r in sub if int(r.get("valid_mec_service_count", r.get("T_i", 0))) > 0]
        Lsucc = [float(r["avg_single_step_latency_ms"]) for r in succ if r.get("avg_single_step_latency_ms") is not None]
        Lall = [float(r["avg_single_step_latency_ms"]) for r in valid if r.get("avg_single_step_latency_ms") is not None]
        Lfail = [float(r["avg_single_step_latency_ms"]) for r in fail if r.get("avg_single_step_latency_ms") is not None]
        nzero = sum(1 for r in sub if int(r.get("valid_mec_service_count", r.get("T_i", 0))) == 0)
        return {
            "n": n, "n_success": len(succ), "n_failure": len(fail),
            "sr": len(succ) / n if n else 0.0,
            "actual_reward_mean": float(np.mean([float(r["actual_episode_reward"]) for r in sub])),
            "success_single_step_avg_ms": float(np.mean(Lsucc)) if len(Lsucc) == len(succ) and succ else None,
            "success_D_avg_ms": float(np.mean([float(r["cumulative_e2e_ms"]) for r in succ])) if succ else None,
            "failure_single_step_avg_ms": float(np.mean(Lfail)) if len(Lfail) == len(fail) and fail else None,
            "all_task_single_step_avg_ms": float(np.mean(Lall)) if len(Lall) == len(valid) and valid else None,
            "zero_service_count": nzero,
        }
    return {"episode": len(rows), "variant": variant, "algorithm": algo,
            "first500": agg(rows[:500]), "last500": agg(rows[-500:]),
            "last1000": agg(rows[-1000:]), "last100": agg(rows[-100:]),
            "first1000": agg(rows[:1000]), "all_to_date": agg(rows)}


def num_or_none(x):
    return float(x) if isinstance(x, (int, float, np.floating)) and math.isfinite(float(x)) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["K12-B"], default="K12-B")
    ap.add_argument("--algorithm", choices=k12b.ALGOS, required=True)
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--resume", default="")
    ap.add_argument("--state-mode", choices=["pred"], default="pred")
    ap.add_argument("--pool-version", default="stage14r")
    ap.add_argument("--norm-file", default=str(NORM_FILE))
    ap.add_argument("--schedule", type=int, default=SCHEDULE)
    ap.add_argument("--ppo-rollout", type=int, default=2048)
    ap.add_argument("--tasks-file", default="")
    ap.add_argument("--orders-file", default="")
    ap.add_argument("--warmup", type=int, default=0, help="smoke override only")
    ap.add_argument("--batch", type=int, default=0, help="smoke override only")
    args = ap.parse_args()
    variant = "K12-B"
    algo = args.algorithm
    state_dim = k12b.STATE_DIM
    gpu_phys = os.environ.get("CUDA_VISIBLE_DEVICES", "unknown")
    # Config identical to the corresponding K10-A algorithm configuration.
    cfg = base.resolve_config({"episodes": args.episodes, "seed": args.seed, "eval_every": 500}, k12b.k11c.TRAIN_CONFIG)
    if algo == "ppo":
        cfg.update({"ppo_minibatch": 128, "ppo_entropy": 0.001, "ppo_target_kl": 0.02,
                    "ppo_gae_lambda": 0.99, "sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5,
                    "sac_alpha_max": 1e-3, "sac_eta": 0.5, "sac_auto_alpha": True,
                    "target_sync_steps": 200, "update_every": UPDATE_EVERY, "policy_delay": 2})
    else:
        cfg.update({"sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5, "sac_alpha_max": 1e-3,
                    "sac_eta": 0.5, "sac_auto_alpha": True, "target_sync_steps": 200,
                    "update_every": UPDATE_EVERY})
        if algo == "td3":
            # K10-A D_td3 effective_config includes the extension PPO defaults too; keep exact parity.
            cfg.update({"ppo_minibatch": 128, "ppo_entropy": 0.001, "ppo_target_kl": 0.02,
                        "ppo_gae_lambda": 0.99, "policy_delay": 2})
    if args.warmup:
        cfg["warmup"] = args.warmup
    if args.batch:
        cfg["batch"] = args.batch
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    out = Path(args.out)
    if not args.resume:
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"fresh K11 run requires empty out dir; {out} non-empty")
    out.mkdir(parents=True, exist_ok=True)
    qt = load_expert_quality_tables()
    q_sr = qt["q_sr"]; q_f1 = qt["q_f1"]
    pool = load_pool_k11(args.pool_version, args.device)
    if str(args.device).startswith("cuda"):
        torch.cuda.empty_cache()
    # Verify pool quality matches Macro-F1 table and prior expert checkpoint SHAs match loaded pool.
    pool_q = np.asarray([pool.quality[k] for k in EXPERT_ORDER], np.float32)
    if not np.allclose(pool_q, q_f1, atol=1e-7, rtol=0):
        raise SystemExit(f"pool quality vs K11 q_f1 mismatch: {pool_q} vs {q_f1}")
    for k in EXPERT_ORDER:
        if getattr(pool, "sha256", {}).get(k) and pool.sha256[k] != qt["expert_checks"][k]["checkpoint_sha256"]:
            raise SystemExit(f"loaded expert SHA mismatch for {k}")
    cfg["_pool"] = {"version": pool.version, "sha256": dict(pool.sha256), "checkpoints": dict(pool.checkpoints)}
    env_cfg = base.load_config(str(ENV_CONFIG_PATH))
    tasks_path = Path(args.tasks_file) if args.tasks_file else TRAIN_TASKS
    orders_path = Path(args.orders_file) if args.orders_file else ROUND_ORDERS
    train_tasks = json.load(open(tasks_path))
    orders = json.load(open(orders_path))["orders"]
    round_size = len(orders[0]); assert len(train_tasks) == round_size
    tasks_sha = hashlib.sha256(tasks_path.read_bytes()).hexdigest()
    orders_sha = hashlib.sha256(orders_path.read_bytes()).hexdigest()
    ctx = kc.PredictorCtx(args.device, pool)
    env = kc.K2Env(base.build_deployment_by_map(), args.device, pool.models,
                   load_norm_file(args.norm_file), env_cfg, flops_map=pool.flops,
                   state_e2e_from_pool=True, step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ag = k12b.make_agents_k12b(algo, args.device, cfg, state_dim)
    reward = make_k11_reward()
    replay = K10Replay(state_dim, k12b.N_ACT, int(cfg["replay_cap"]), args.seed,
                       alpha=K10_ALPHA, beta=K10_BETA, d_ref=D_REF_MS, lambda_hist=0.0) if algo in ("dqn", "ddpg", "sac", "td3") else None
    nstep = K10NStep(5, replay) if algo == "dqn" else None
    ppo_buf = K10PpoBuffer("K10-A", K10_ALPHA, K10_BETA, 0.0, D_REF_MS) if algo == "ppo" else None
    rng = np.random.default_rng(args.seed); perm_rng = np.random.default_rng(args.seed)
    perm = np.zeros(round_size, dtype=np.int64); ptr = 0; global_step = 0; start_ep = 0; updates = 0
    pred_sha = dict(ctx.sha)
    formula = ("K10-A fixed additive single-step latency reward: G_i=0.1*S_i+0.9*(1-L_i/400), L_i=D_i/T_i, T_i>0; "
               "zero-service T_i=0 failure -> G_i=0; c_t=C_t/(N_t*400); r_latency,t=-0.9*(c_t-c_{t-1}); "
               "nonterminal r_t=r_latency,t; terminal(T>0) r_t=r_latency,t+0.9+0.1*S_i; gamma=1; unchanged in K11")
    p11 = {
        "variant": "K12-B", "state_mechanism": k12b.STATE_MECHANISM,
        "base_experiment": "K12-A", "reward_formula": formula, "reward_family": "K10",
        "k12b_action_space": "5 expert actions: 0 small, 1 medium, 2 ts, 3 tm, 4 large; mask = expert has >=1 feasible MEC; executed MEC = deterministic argmin(d_coll_ms, lower node index) among feasible MEC of chosen expert",
        "k12a_state_branches": "predictor branch = legacy K11-A state129 (unchanged); DRL branch state129 unified base comm/inf/e2e from same current env.candidate_table snapshot",
        "k10_reward_unchanged": True, "alpha": K10_ALPHA, "beta": K10_BETA, "lambda_hist": 0.0,
        "d_ref_ms": D_REF_MS, "gamma": 1.0, "state_dim": state_dim, "state_mode": args.state_mode,
        "predictor_sha": pred_sha, "expert_pool": "stage14r",
        "expert_order": EXPERT_ORDER,
        "expert_closed_loop_sr_prior": {"path": qt["prior_path"], "sha256": qt["prior_sha256"],
                                        "frozen": True, "no_val_seen_or_val_unseen_used": True,
                                        "values": {k: float(v) for k, v in zip(EXPERT_ORDER, q_sr)}},
        "expert_macro_f1_values": {k: float(v) for k, v in zip(EXPERT_ORDER, q_f1)},
        "expert_checks": qt["expert_checks"],
        "history_sr_feature_in_state": "reward.sr_base = H_raw (unclipped, identical K10-A state index 128; independent of expert SR)",
        "history_sr_window": 100, "history_sr_prior_mean": 0.5, "history_sr_prior_weight": 20.0,
        "zero_service_rule": "T_i=0 failure -> G_i=0, L_i=null; included in mean reward/SR; excluded from avg single-step latency",
        "schedule": args.schedule, "extra_uav_ms": kc.EXTRA_UAV_MS, "extra_energy_j": kc.EXTRA_ENERGY_J,
        "initialization": "from Episode 0 random initialization; no K10/K11/K11-A/K11-B/historical weights loaded",
        "save_frequency": {"last_every": args.save_every, "stage_every": 500, "milestone_every": 1000},
        "seed": args.seed,
        "k12b": True, "action_dim": 5, "state_space_version": "K12-B",
    }
    cfg["p11"] = p11
    cfg["p9d"] = {"state_dim": state_dim, "train_tasks": len(train_tasks), "rounds": len(orders), "round_size": round_size,
                  "tasks_file": str(tasks_path), "orders_file": str(orders_path),
                  "tasks_sha256": tasks_sha, "orders_sha256": orders_sha}
    if args.resume:
        ck = load_ckpt(args.resume, algo, variant, ag, state_dim)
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
        if replay is not None: replay.load_state_dict(ck["replay"])
        if ppo_buf is not None:
            if ck.get("ppo_buf") is None:
                raise SystemExit("PPO resume missing ppo_buf")
            ppo_buf.load_state_dict(ck["ppo_buf"])
        print(f"[resume] variant={variant} algo={algo} ep={start_ep} step={global_step} updates={updates} hist_len={len(reward.hist)}", flush=True)
    rows_prev, hist_p = prepare_history_resume(out, start_ep, args.resume == "")
    eff = {
        "k11a_extension": False, "k12a": False, "k12b": True, "state_space_version": "K12-B",
        "action_space": {"dim": 5, "order": list(EXPERT_ORDER), "mask": "expert has feasible MEC", "execution": "min-latency feasible MEC in chosen expert, tie lower node index"},
        "experiment": "K12-B", "variant": "K12-B", "algorithm": algo, "config_name": "K12-B",
        "state_mode": args.state_mode, "state_dim": state_dim, "episodes": args.episodes,
        "schedule": args.schedule, "seed": args.seed, "reward_family": "K10", "k10_config": "K10-A",
        "alpha": K10_ALPHA, "beta": K10_BETA, "lambda_hist": 0.0, "d_ref_ms": D_REF_MS, "gamma": 1.0,
        "reward_formula": formula, "state_mechanism": p11["state_mechanism"],
        "expert_sr_prior": p11["expert_closed_loop_sr_prior"], "expert_macro_f1": p11["expert_macro_f1_values"],
        "predictor_sha": pred_sha, "tasks_file": str(tasks_path), "orders_file": str(orders_path),
        "tasks_sha256": tasks_sha, "orders_sha256": orders_sha,
        "extra_uav_ms": kc.EXTRA_UAV_MS, "extra_energy_j": kc.EXTRA_ENERGY_J,
        "env_d_max_ms": env_cfg.d_max_ms, "config": cfg,
        "ppo_rollout": args.ppo_rollout if algo == "ppo" else None,
        "q_meta": {"order": EXPERT_ORDER, "q_sr": q_sr.tolist(), "q_f1": q_f1.tolist(),
                   "prior_path": qt["prior_path"], "prior_sha256": qt["prior_sha256"]},
        "k11a_extension": False, "k12a": False, "k12b": True, "state_space_version": "K12-B",
        "historical_checkpoint_forbidden_for_init": "K10/K11/K11-A/K11-B/K12-A",
    }
    (out / "effective_config.json").write_text(json.dumps(eff, indent=2, default=str))
    hist = hist_p.open("a")
    max_identity_err = 0.0; max_step_identity_err = 0.0; zero_service_count = 0
    last_actor_loss_seen = None
    for ep in range(start_ep + 1, args.episodes + 1):
        frac = min((ep - 1) / (args.schedule - 1), 1.0)
        lo = 1e-4 if algo == "dqn" else 3e-4
        hi = 3e-5 if algo == "dqn" else 1e-4
        for key, opt in ag.items():
            if key.startswith("opt") and key != "opt_alpha":
                for g in opt.param_groups:
                    g["lr"] = lo + (hi - lo) * frac
        round_cycle = (ep - 1) // round_size; round_idx = round_cycle % len(orders); round_pos = (ep - 1) % round_size
        order_pos = int(orders[round_idx][round_pos]); task = train_tasks[order_pos]; ptr = round_pos + 1
        env.start(task)
        sr_base = reward.begin_episode()
        hist_raw = float(reward.history_sr_raw); hist_clipped = float(reward.history_sr_clipped)
        hist_eff = float(reward.history_sr_effective); B_i = float(reward.latency_denominator_ms)
        percept = env.perceive()
        s, meta = k12b.build_state_k12b(env, env_cfg, reward, percept, ctx, q_sr)
        if s.shape[0] != state_dim:
            raise RuntimeError(f"expected {state_dim}-d state, got {s.shape}")
        env.prepare(percept)
        tracker = k12b.K12BDiagnostics()
        def _agent_fn(s_cur, meta_cur):
            tracker.pre_step(s_cur, meta_cur)
            a, logp, val = act_p9(algo, ag, s_cur, meta_cur["feasible_expert_mask"], args.device, rng, ep, explore=True)
            if a is None:
                if bool(np.any(np.asarray(meta_cur["feasible_expert_mask"], np.float32) > 0.5)):
                    raise RuntimeError("K12-B agent returned None while feasible experts exist")
                return a, logp, val
            tracker.post_action(meta_cur, a)
            return a, logp, val
        def _next_state(env_, percept_):
            return k12b.build_state_k12b(env_, env_cfg, reward, percept_, ctx, q_sr)
        ep_t0 = time.time(); last = {}
        def _on_transition():
            nonlocal global_step, updates, last
            global_step += 1
            if replay is not None and replay.size >= int(cfg["warmup"]) and global_step % UPDATE_EVERY == 0:
                if algo == "sac":
                    last = sac_update_p9(ag, replay, args.device, 1.0, cfg)
                    updates += 1
                elif algo == "td3":
                    last = base.update_offpolicy("td3", ag, replay, args.device, 1.0, global_step, cfg)
                    updates += 1
                elif algo == "dqn":
                    last = dqn_update_p9(ag, replay, args.device, 1.0, cfg)
                    updates += 1
                elif algo == "ddpg":
                    last = base.update_offpolicy("ddpg", ag, replay, args.device, 1.0, global_step, cfg)
                    updates += 1
            elif algo == "ppo" and ppo_buf is not None and len(ppo_buf) >= args.ppo_rollout:
                last = ppo_update_p9(ag, ppo_buf, args.device, cfg, 1.0, float(cfg.get("ppo_gae_lambda", 0.99)))
                updates += 1
            if last and any(isinstance(v, (int, float, np.floating)) and not math.isfinite(float(v)) for v in last.values()):
                (out / "NUMERIC_FAILURE.json").write_text(json.dumps({"episode": ep, "step": global_step, "metrics": {k: str(v) for k, v in last.items()}}, indent=2))
                raise SystemExit("non-finite update; diagnostic saved")
        stats = k12b.run_episode_k12b(env, reward, algo, s, meta, percept, _agent_fn, _next_state,
                                      on_transition=_on_transition,
                                      nstep=(nstep if algo == "dqn" else None),
                                      replay=(replay if algo in ("ddpg", "sac", "td3") else None),
                                      ppo_buf=(ppo_buf if algo == "ppo" else None))
        ep_elapsed = time.time() - ep_t0
        if algo == "dqn" and len(nstep.buf) > 0:
            raise RuntimeError("n-step buffer not empty after episode terminal")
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
        ref_a_val = ref_k10a(success_now, D_now, T_now)
        ref_9a_val = ref_k9a(success_now, D_now, T_now)
        ref_9c_val = ref_k9c(success_now, D_now, T_now)
        if abs(ref_a_val - comp["r_ref_A"]) > 1e-12 or abs(ref_9a_val - comp["r_ref_9A"]) > 1e-12 or abs(ref_9c_val - comp["r_ref_9C"]) > 1e-12:
            raise SystemExit("K10 reference formula mismatch")
        if abs(ep_r - expected) > 1e-6:
            raise SystemExit(f"K10 episode reward identity mismatch ep={ep}: {ep_r} vs {expected} (diff {ep_r-expected})")
        if T_now == 0 and abs(ep_r) > 1e-12:
            raise SystemExit(f"K10 zero-service reward nonzero ep={ep}: {ep_r}")
        if abs((r_lat_sum + term_sum) - ep_r) > 1e-8:
            raise SystemExit(f"K10 step-sum identity mismatch ep={ep}: {r_lat_sum}+{term_sum} vs {ep_r}")
        if stats["terminal_events"] != 1:
            raise SystemExit(f"K10 terminal events !=1 ep={ep}: {stats['terminal_events']}")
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
        recs = list(getattr(env, "step_records", []) or [])
        sum_d_coll = sum(float(x.get("d_coll_ms", 0.0)) for x in recs)
        comm_ms = sum(float(x.get("d_up_ms", 0.0)) + float(x.get("d_down_ms", 0.0)) for x in recs if float(x.get("d_coll_ms", 0.0)) > 0)
        inf_ms = sum(float(x.get("d_inf_ms", 0.0)) for x in recs if float(x.get("d_coll_ms", 0.0)) > 0)
        uav_ms = sum(float(x.get("d_uav_total_ms", 0.0)) for x in recs if float(x.get("d_coll_ms", 0.0)) > 0)
        if T_now > 0 and abs(sum_d_coll - D_now) > 1e-4:
            raise SystemExit(f"latency breakdown mismatch ep={ep}: sum_records={sum_d_coll} env={D_now}")
        if T_now == 0:
            zero_service_count += 1
        reward.end_episode(success_now)
        sr_m100 = float(np.mean(reward.hist)) if len(reward.hist) else None
        ex, node_list = shares(env); tot_ex = sum(ex.values()) or 1; ex_ratio = {k: (v / tot_ex) for k, v in ex.items()}
        tr = tracker.summary()
        if tr["infeasible_selection_count"] != 0 or tr["mapping_mismatch_count"] != 0 or tr["same_expert_slower_selections"] != 0:
            raise SystemExit(f"K12-B action mapping/selection invariant failed ep={ep}: {tr['infeasible_selection_count']}/{tr['mapping_mismatch_count']}/{tr['same_expert_slower_selections']}")
        if node_list != tr["executed_mec_counts"]:
            raise SystemExit(f"K12-B executed MEC counts mismatch ep={ep}: env={node_list} tracker={tr['executed_mec_counts']}")
        tr_exp = {k: int(tr["expert_action_counts"][k]) for k in EXPERT_ORDER}
        if {k: int(ex.get(k, 0)) for k in EXPERT_ORDER} != tr_exp:
            raise SystemExit(f"K12-B expert action counts mismatch ep={ep}: env={ex} tracker={tr_exp}")
        task_id = f"{task.get('map','unknown')}:{int(task['index'])}"
        last_stats = {("update_" + k if k == "alpha" else k): v for k, v in last.items()}
        critic_loss = last.get("loss_q", last.get("critic_td_error", last.get("loss_critic", last.get("loss_v")))) if last else None
        if last and last.get("loss_pi") is not None:
            last_actor_loss_seen = last.get("loss_pi")
        actor_loss = last.get("loss_pi", last.get("actor_loss", last.get("loss_actor"))) if last else None
        if actor_loss is None:
            actor_loss = last_actor_loss_seen
        entropy_v = last.get("policy_entropy", last.get("entropy", last.get("mean_entropy_bonus"))) if last else None
        temp_v = last.get("alpha")
        exploration_rate = (float(epsilon(ep, args.schedule)) if algo in ("dqn", "ddpg", "td3")
                            else (float(ag["log_alpha"].detach().exp()) if algo == "sac" else None))
        exploration_noise = float(epsilon(ep, args.schedule)) if algo in ("dqn", "ddpg", "td3") else None
        success_single_latency = float(L_now) if success_now and L_now is not None else None
        success_cum_latency = float(D_now) if success_now else None
        rec = {
            "experiment": "K12-B", "experiment_id": "K12-B", "episode": ep, "algorithm": algo,
            "config_name": "K12-B", "variant": "K12-B", "seed": args.seed,
            "task_id": task_id, "task_index": int(task["index"]), "task_order": order_pos,
            "round": int(round_cycle + 1), "order_round": int(round_idx + 1), "round_pos": int(round_pos),
            "success": success_now, "failure": failure_now,
            "termination_reason": env.terminated_reason or failure_now or ("success" if success_now else "unknown"),
            "episode_reward": float(ep_r), "reward": float(ep_r), "actual_episode_reward": float(ep_r),
            "navigation_steps": int(env.step_idx), "nav_steps": int(env.step_idx), "steps": int(env.step_idx),
            "completed_inference_count": int(T_now), "valid_service_count": int(T_now), "T_i": int(T_now),
            "effective_mec_service_count": int(T_now), "service_count": int(T_now),
            "valid_mec_service_count": int(T_now), "valid_service_steps": int(T_now),
            "service_attempt_count": int(env.service_attempt_count),
            "no_feasible_mec_count": int(stats["no_feasible_events"]),
            "no_feasible_initial": bool(stats["no_feasible_initial"]),
            "no_feasible_after_action": bool(stats["no_feasible_after_action"]),
            "cumulative_e2e_ms": float(D_now), "cumulative_latency_ms": float(D_now), "D_i_ms": float(D_now), "d_sum_ms": float(D_now),
            "avg_single_step_latency_ms": L_now, "L_i_ms": L_now, "mean_step_latency_ms": L_now,
            "success_single_step_latency_ms": success_single_latency,
            "success_cumulative_e2e_ms": success_cum_latency,
            "remaining_energy": float(env.remaining_energy_j),
            "c_i": float(c_now),
            "communication_latency_ms": float(comm_ms), "inference_latency_ms": float(inf_ms),
            "uav_compute_latency_ms": float(uav_ms),
            "latency_regret_mean": float(np.mean(stats["regret"])) if stats["regret"] else None,
            "latency_min_mean": float(np.mean(stats["mins"])) if stats["mins"] else None,
            "same_expert_comparable_steps": int(tr["same_expert_comparable_steps"]),
            "same_expert_min_latency_selections": int(tr["same_expert_min_latency_selections"]),
            "same_expert_slower_selections": int(tr["same_expert_slower_selections"]),
            "same_expert_min_selection_rate": tr["same_expert_min_selection_rate"],
            "same_expert_regret": tr["same_expert_regret_mean_ms"],
            "same_expert_regret_sum": float(tr["same_expert_regret_sum_ms"]),
            "same_expert_regret_mean": tr["same_expert_regret_mean_ms"],
            "same_expert_regret_max": float(tr["same_expert_regret_max_ms"]),
            "state_latency_identity_max_error": float(tr["state_latency_identity_max_error_ms"]),
            "state_latency_identity_mean_error": tr["state_latency_identity_mean_error_ms"],
            "state_min_node_agreement_rate": tr["state_min_node_agreement_rate"],
            "state_pairwise_reversal_rate": tr["state_pairwise_reversal_rate"],
            "state_latency_anomaly_steps": int(tr["state_latency_anomaly_steps"]),
            "expert_action_counts": tr["expert_action_counts"],
            "expert_action_counts_list": tr["expert_action_counts_list"],
            "expert_feasible_step_counts": tr["expert_feasible_step_counts"],
            "expert_feasible_step_counts_list": tr["expert_feasible_step_counts_list"],
            "all5_feasible_steps": int(tr["all5_feasible_steps"]),
            "all5_expert_action_counts": tr["all5_expert_action_counts"],
            "all5_expert_action_counts_list": tr["all5_expert_action_counts_list"],
            "executed_mec_counts": tr["executed_mec_counts"],
            "mec_feasible_step_counts": tr["mec_feasible_step_counts"],
            "expert_action_entropy": tr["expert_action_entropy"],
            "expert_action_entropy_norm": tr["expert_action_entropy_norm"],
            "expert_effective_actions": tr["expert_effective_actions"],
            "expert_action_HHI": tr["expert_action_HHI"],
            "mapping_mismatch_count": int(tr["mapping_mismatch_count"]),
            "infeasible_selection_count": int(tr["infeasible_selection_count"]),
            "chosen_latency_mean_ms": tr["chosen_latency_mean_ms"],
            "expert_min_latency_mean_ms": tr["expert_min_latency_mean_ms"],
            "node_selection_counts": node_list,
            "training_reward": float(ep_r),
            "sum_step_rewards": float(r_lat_sum + term_sum), "step_reward_sum": float(r_lat_sum + term_sum),
            "formula_episode_reward": float(expected),
            "reward_consistency_error": float(ep_r - expected),
            "reward_identity_error": float(ep_r - expected),
            "reward_identity_expected": float(expected), "reward_identity_diff": float(ep_r - expected),
            "reward_identity_abs_err": float(id_err), "step_sum_identity_diff": float(step_id_err),
            "success_reward_component": float(comp["success_reward_component"]),
            "latency_reward_component": float(comp["latency_reward_component"]),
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
            "r_ref_A": float(ref_a_val), "r_ref_9A": float(ref_9a_val), "r_ref_9C": float(ref_9c_val),
            "k10_reference_reward": float(ref_a_val), "reference_k10a": float(ref_a_val),
            "r_ref_9A_k9a": float(ref_9a_val), "r_ref_9C_k9c": float(ref_9c_val),
            "zero_service_task": bool(T_now == 0),
            "zero_service_reason": (env.terminated_reason or failure_now) if T_now == 0 else None,
            "zero_service_latency_excluded": bool(T_now == 0),
            "learning_rate": float(next(v for k, v in ag.items() if k.startswith("opt") and k != "opt_alpha").param_groups[0]["lr"]),
            "lr": float(next(v for k, v in ag.items() if k.startswith("opt") and k != "opt_alpha").param_groups[0]["lr"]),
            "epsilon": float(epsilon(ep, args.schedule)) if algo in ("dqn", "ddpg", "td3") else None,
            "exploration_rate": exploration_rate,
            "exploration_noise": exploration_noise,
            "exploration_params": ({"type": "epsilon_greedy", "epsilon_schedule": f"linear 1.0->0.05 over {args.schedule} (train_p6.epsilon)"}
                                   if algo in ("dqn", "ddpg", "td3") else
                                   ({"type": "stochastic_categorical_policy", "algorithm": "sac",
                                     "sac_eta": float(cfg.get("sac_eta", 0.5)), "sac_auto_alpha": bool(cfg.get("sac_auto_alpha", True)),
                                     "update_every": UPDATE_EVERY} if algo == "sac" else
                                    {"type": "stochastic_categorical_policy", "ppo_clip": float(cfg.get("ppo_clip", 0.2)),
                                     "ppo_entropy_coef": float(cfg.get("ppo_entropy", 0.001)), "ppo_epochs": int(cfg.get("ppo_epochs", 4)),
                                     "ppo_rollout": args.ppo_rollout})),
            "sac_alpha": (float(ag["log_alpha"].detach().exp()) if algo == "sac" else None),
            "temperature": (float(ag["log_alpha"].detach().exp()) if algo == "sac" else None),
            "q_value": (last.get("mean_q1", last.get("mean_q")) if last else None),
            "actor_loss_value": num_or_none(actor_loss),
            "critic_loss_value": num_or_none(critic_loss),
            "entropy_value": num_or_none(entropy_v),
            "critic_loss": num_or_none(critic_loss), "actor_loss": num_or_none(actor_loss),
            "entropy": num_or_none(entropy_v), "entropy_alpha": num_or_none(temp_v),
            "replay_size": int(replay.size) if replay is not None else 0,
            "rollout_buffer_size": int(len(ppo_buf)) if ppo_buf is not None else 0,
            "update_count": int(updates), "updates": int(updates),
            "elapsed_time": float(ep_elapsed), "episode_time_sec": float(ep_elapsed),
            "global_step": int(global_step), "gpu": str(gpu_phys), "gpu_device_arg": str(args.device),
            "expert_selection": ex, "expert_selection_counts": ex,
            "expert_selection_ratio": ex_ratio, "model_selection": node_list,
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
            "state_dim": state_dim, "variant": "K12-B",
            "expert_quality_vector": q_sr.tolist(),
            "ppo_clip": float(cfg.get("ppo_clip", 0.2)), "ppo_entropy": float(cfg.get("ppo_entropy", 0.001)) if algo == "ppo" else None,
            "ppo_target_kl": float(cfg.get("ppo_target_kl", 0.02)) if algo == "ppo" else None,
            "ppo_gae_lambda": float(cfg.get("ppo_gae_lambda", 0.99)) if algo == "ppo" else None,
            "policy_delay": int(cfg.get("policy_delay", 2)) if algo in ("ppo", "td3", "sac") else None,
            "target_sync_steps": int(cfg.get("target_sync_steps", 200)),
            "k11a_extension": False, "k12a": False, "k12b": True, "state_space_version": "K12-B",
            "action_dim": 5, "expert_action_order": list(EXPERT_ORDER),
            "raw_policy_action_space": "5-dim expert action id 0..4",
            "selected_expert_id": "argmax/sample expert action id (0..4) = raw_policy_action",
            "executed_mec_id": "deterministic argmin actual d_coll_ms among feasible MEC of selected expert, tie lower node index",
            "wall_clock_time": float(time.time()),
            "checkpoint_saved_this_episode": bool(ep % args.save_every == 0 or ep == args.episodes),
            "checkpoint_episode_if_saved": (int(ep) if (ep % args.save_every == 0 or ep == args.episodes) else None),
            "checkpoint_path_if_saved": (str(out / "last.pt") if (ep % args.save_every == 0 or ep == args.episodes) else None),
            "tau": float(cfg.get("tau", 0.005)),
            **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in last_stats.items()},
        }
        hist.write(json.dumps(rec, default=str) + "\n"); hist.flush()
        if ep % args.save_every == 0 or ep == args.episodes:
            save_ckpt(out / "last.pt", algo, variant, ag, cfg, ep, global_step, updates, perm, ptr,
                      rng, perm_rng, replay, ppo_buf, reward.hist, args.state_mode, state_dim, pred_sha,
                      {"order": EXPERT_ORDER, "q_sr": q_sr.tolist(), "q_f1": q_f1.tolist(),
                       "prior_path": qt["prior_path"], "prior_sha256": qt["prior_sha256"]})
            tmp_st = out / "training_state.json.tmp"
            tmp_st.write_text(json.dumps({
                "experiment": "K12-B", "config_name": "K12-B", "state_space_version": "K12-B", "algorithm": algo,
                "episode": ep, "global_step": global_step, "updates": updates,
                "critic_updates": int(ag.get("critic_updates", 0)),
                "sr_window": (float(np.mean(reward.hist)) if len(reward.hist) else None),
                "max_reward_identity_diff": float(max_identity_err),
                "max_step_sum_identity_diff": float(max_step_identity_err),
                "zero_service_count": int(zero_service_count)}, indent=2))
            os.replace(tmp_st, out / "training_state.json")
            def _atomic_copy(srcp, dstp):
                dstp = Path(dstp); tmp = dstp.with_name(dstp.name + f".tmp.{os.getpid()}")
                shutil.copy2(srcp, tmp); os.replace(tmp, dstp)
            if ep % 500 == 0:
                prev = out / "prev.pt"
                if prev.exists():
                    prev.unlink()
                _atomic_copy(out / "last.pt", prev)
                _atomic_copy(out / "last.pt", out / f"stage_{ep}.pt")
            if ep % 1000 == 0:
                mdir = out / "checkpoints"; mdir.mkdir(exist_ok=True)
                _atomic_copy(out / "last.pt", mdir / f"milestone_{ep}.pt")
                try:
                    all_rows = [json.loads(ln) for ln in hist_p.read_text().splitlines() if ln.strip()]
                    (out / f"stage_stats_ep{ep}.json").write_text(json.dumps(stage_stats(all_rows, variant, algo), indent=2) + "\n")
                except Exception as e:
                    print(f"[stage_stats warning] {type(e).__name__}: {e}", flush=True)
    if algo == "ppo" and ppo_buf is not None and len(ppo_buf) > 0:
        last = ppo_update_p9(ag, ppo_buf, args.device, cfg, 1.0, float(cfg.get("ppo_gae_lambda", 0.99)))
        updates += 1
        (out / "final_residual_update.json").write_text(json.dumps({"episode": args.episodes, **{k: str(v) for k, v in last.items()}}, indent=2, default=str))
        save_ckpt(out / "last.pt", algo, variant, ag, cfg, args.episodes, global_step, updates, perm, ptr,
                  rng, perm_rng, replay, ppo_buf, reward.hist, args.state_mode, state_dim, pred_sha,
                  {"order": EXPERT_ORDER, "q_sr": q_sr.tolist(), "q_f1": q_f1.tolist(),
                   "prior_path": qt["prior_path"], "prior_sha256": qt["prior_sha256"]})
        if (out / f"stage_{args.episodes}.pt").exists():
            shutil.copy2(out / "last.pt", out / f"stage_{args.episodes}.pt")
        if (out / "checkpoints" / f"milestone_{args.episodes}.pt").exists():
            shutil.copy2(out / "last.pt", out / "checkpoints" / f"milestone_{args.episodes}.pt")
        tmp_st = out / "training_state.json.tmp"
        tmp_st.write_text(json.dumps({
            "experiment": "K12-B", "config_name": "K12-B", "state_space_version": "K12-B", "algorithm": algo,
            "episode": args.episodes, "global_step": global_step, "updates": updates,
            "critic_updates": int(ag.get("critic_updates", 0)),
            "sr_window": (float(np.mean(reward.hist)) if len(reward.hist) else None),
            "max_reward_identity_diff": float(max_identity_err),
            "max_step_sum_identity_diff": float(max_step_identity_err),
            "zero_service_count": int(zero_service_count), "final_residual_update": True}, indent=2))
        os.replace(tmp_st, out / "training_state.json")
    hist.close()
    final_audit = replay.audit() if replay is not None else ppo_buf.audit()
    (out / "final_buffer_audit.json").write_text(json.dumps(final_audit, indent=2))
    (out / "DONE").write_text("ok\n")
    (out / "training_summary.json").write_text(json.dumps({
        "experiment": "K12-B", "config_name": "K12-B", "variant": "K12-B", "state_space_version": "K12-B", "algorithm": algo,
        "episodes": args.episodes, "final_episode": args.episodes, "reward_family": "K10",
        "alpha": K10_ALPHA, "beta": K10_BETA, "lambda_hist": 0.0, "d_ref_ms": D_REF_MS, "gamma": 1.0,
        "state_dim": state_dim, "state_mechanism": p11["state_mechanism"],
        "max_reward_identity_diff": float(max_identity_err),
        "max_step_sum_identity_diff": float(max_step_identity_err),
        "zero_service_count": int(zero_service_count), "seed": args.seed,
        "n_updates": int(updates), "final_buffer_audit": final_audit}, indent=2))
    print(f"DONE K12-B {algo} eps={args.episodes} max_identity_diff={max_identity_err} zero_service={zero_service_count}", flush=True)


if __name__ == "__main__":
    main()
