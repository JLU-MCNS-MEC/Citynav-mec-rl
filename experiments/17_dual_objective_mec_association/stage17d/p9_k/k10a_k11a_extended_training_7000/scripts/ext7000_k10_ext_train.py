#!/usr/bin/env python3
"""P9-K10 extension trainer: TD3 / PPO with the exact same K10-A/K10-B additive
single-step latency rewards, 159-d state, environment, tasks/order, seed=42,
networks/lr/updates/rollout settings as verified K8-C/K9-A K10 protocols.
Runs from Episode 0 random initialization; refuses historical/non-K10 checkpoints."""
from __future__ import annotations
import argparse, hashlib, json, math, os, random, shutil, sys, time
from pathlib import Path
import numpy as np
import torch

ORIG_DIR = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts")
K10_ROOT = ORIG_DIR.parent; P9K = K10_ROOT.parent; REPO = K10_ROOT.parents[4]
for p in [ORIG_DIR, P9K / "scripts", REPO / "experiments/17_dual_objective_mec_association/stage17c"]:
    if str(p) not in sys.path: sys.path.insert(0, str(p))
import k_common as kc
import train17c as base
from pool17 import load_pool
from train_p6 import epsilon
from updates_p9 import act_p9, make_agents_p9, ppo_update_p9
from k10_common import (K10Reward, K10Replay, ref_k10a, ref_k9a, ref_k9c, D_REF_MS, K10_ALPHA, K10_BETA, CONFIGS)
from k10_ext_common import K10PpoBuffer, run_episode_k10_ext

SCHEDULE = 4000; UPDATE_EVERY = 4
ALGOS = ["td3", "ppo"]; CONFIG_NAMES = ["K10-A", "K10-B"]
TYPES = kc.TYPES

def _restore_cuda_rng_7000(states):
    """Resume compatibility: original K10 checkpoints saved CUDA RNG states for all
    three visible GPUs; this extension runs one visible logical GPU. If saved list
    is longer than visible device count, restore the state of the original training
    device index (EXT7000_ORIG_DEVICE_INDEX) onto logical device 0. No RNG sampling
    occurs here; state is restored exactly."""
    if not states:
        return
    n = torch.cuda.device_count()
    if len(states) <= n:
        torch.cuda.set_rng_state_all(states)
    else:
        idx = int(os.environ.get("EXT7000_ORIG_DEVICE_INDEX", "0"))
        st = states[idx] if 0 <= idx < len(states) else states[0]
        torch.cuda.set_rng_state(st, 0)

def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32), np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}

def shares(env):
    ex = {k: 0 for k in TYPES}
    for i, v in enumerate(env.model_selection): ex[env.nodes[i]["model_type"]] += int(v)
    return ex, env.model_selection.astype(int).tolist()

def save_ckpt(path, algo, config_name, ag, cfg, ep, global_step, updates, perm, ptr, rng, perm_rng,
              replay, ppo_buf, hist_sr, state_mode, state_dim, pred_sha):
    c = CONFIGS[config_name]
    d = {"p9": True, "p9k": True, "k10": True, "k10_ext": True, "k9c": False, "k9": False, "k8c": False, "k8b": False, "k8a": False,
         "experiment": config_name, "reward_family": "K10", "k10_config": config_name, "config_name": config_name,
         "reward_mechanism": ("K10-A-Fixed-Additive-Single-Step-Latency" if config_name == "K10-A"
                              else "K10-B-Moderated-Historical-SR-Additive-Single-Step-Latency"),
         "alpha": float(c["alpha"]), "beta": float(c["beta"]), "lambda_hist": float(c["lambda_hist"]),
         "d_ref_ms": D_REF_MS, "gamma": 1.0, "algorithm": algo, "episode": ep,
         "global_step": global_step, "updates": updates, "critic_updates": int(ag.get("critic_updates", 0)),
         "config": cfg, "policy": base.policy_state(algo, ag), "optimizers": base.optimizer_state(algo, ag),
         "state": {"perm": perm.tolist(), "ptr": ptr, "np_rng": rng.bit_generator.state,
                   "perm_rng": perm_rng.bit_generator.state},
         "rng": {"torch": torch.get_rng_state(),
                 "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                 "numpy": np.random.get_state(), "python": random.getstate()},
         "hist_sr": list(hist_sr), "state_mode": state_mode, "state_dim": int(state_dim),
         "predictor_sha": pred_sha,
         "replay": (replay.state_dict() if replay is not None else None),
         "ppo_buf": (ppo_buf.state_dict() if ppo_buf is not None else None)}
    tmp = path.with_name(path.name + ".tmp"); torch.save(d, tmp); os.replace(tmp, path)

def load_ckpt(path, algo, ag, config_name):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not ck.get("k10") or not ck.get("k10_ext"):
        raise SystemExit("K10 extension resume requires a K10 extension checkpoint (k10=True,k10_ext=True); historical/other K10 checkpoints forbidden")
    if ck.get("k10_config") != config_name or ck.get("config_name") != config_name:
        raise SystemExit(f"K10 extension config mismatch: {ck.get('k10_config')}/{ck.get('config_name')} vs {config_name}")
    if ck.get("algorithm") != algo: raise SystemExit("checkpoint algorithm mismatch")
    if abs(float(ck.get("d_ref_ms", -1)) - D_REF_MS) > 1e-9: raise SystemExit("d_ref mismatch")
    c = CONFIGS[config_name]
    if abs(float(ck.get("alpha", -1)) - c["alpha"]) > 1e-12 or abs(float(ck.get("beta", -1)) - c["beta"]) > 1e-12:
        raise SystemExit("K10 alpha/beta mismatch")
    if abs(float(ck.get("lambda_hist", -1)) - c["lambda_hist"]) > 1e-12:
        raise SystemExit("K10 lambda_hist mismatch")
    for k, v in ck["policy"].items():
        if k == "log_alpha":
            with torch.no_grad(): ag["log_alpha"].copy_(v.to(ag["log_alpha"].device))
        elif k in ag: ag[k].load_state_dict(v)
    for k, v in ck["optimizers"].items():
        if k in ag: ag[k].load_state_dict(v)
    ag["critic_updates"] = int(ck.get("critic_updates", 0))
    return ck

def prepare_history_resume(out, start_ep, starting_fresh):
    hist_p = out / "history.jsonl"
    if starting_fresh:
        if hist_p.exists() and hist_p.stat().st_size > 0:
            raise SystemExit(f"fresh run but {hist_p} exists non-empty; refusing duplicate logs")
        return [], hist_p
    if not hist_p.exists():
        if start_ep == 0: return [], hist_p
        raise SystemExit(f"resume ep={start_ep} but history.jsonl missing")
    rows = [json.loads(ln) for ln in hist_p.read_text().splitlines() if ln.strip()]
    eps = [int(r["episode"]) for r in rows]
    if len(set(eps)) != len(eps): raise SystemExit("duplicate episodes in history before resume")
    if any(e > start_ep for e in eps):
        bak = out / f"history.jsonl.truncated_bak_{time.strftime('%Y%m%d_%H%M%S')}"
        shutil.copy2(hist_p, bak)
        kept = sorted([r for r in rows if int(r["episode"]) <= start_ep], key=lambda r: int(r["episode"]))
        hist_p.write_text("".join(json.dumps(r) + "\n" for r in kept)); rows = kept
        eps = [int(r["episode"]) for r in rows]
        print(f"[resume] backed up and truncated history to {len(rows)} rows (<= {start_ep})", flush=True)
    if eps != list(range(1, start_ep + 1)):
        raise SystemExit(f"resume history episodes not contiguous 1..{start_ep}: n={len(eps)}")
    return rows, hist_p

def stage_stats(rows, config_name, algo):
    def agg(sub):
        if not sub: return None
        n = len(sub); succ = [r for r in sub if r["success"]]; fail = [r for r in sub if not r["success"]]
        valid = [r for r in sub if int(r.get("valid_service_count", r.get("T_i", 0))) > 0]
        Lsucc = [float(r["avg_single_step_latency_ms"]) for r in succ if r.get("avg_single_step_latency_ms") is not None]
        Lall = [float(r["avg_single_step_latency_ms"]) for r in valid if r.get("avg_single_step_latency_ms") is not None]
        Lfail = [float(r["avg_single_step_latency_ms"]) for r in fail if r.get("avg_single_step_latency_ms") is not None]
        nzero = sum(1 for r in sub if int(r.get("valid_service_count", r.get("T_i", 0))) == 0)
        return {"n": n, "n_success": len(succ), "n_failure": len(fail), "sr": len(succ) / n if n else 0.0,
                "actual_reward_mean": float(np.mean([float(r["actual_episode_reward"]) for r in sub])),
                "r_ref_A_mean": float(np.mean([float(r["r_ref_A"]) for r in sub])),
                "r_ref_9A_mean": float(np.mean([float(r["r_ref_9A"]) for r in sub])),
                "r_ref_9C_mean": float(np.mean([float(r["r_ref_9C"]) for r in sub])),
                "all_task_single_step_avg_ms": float(np.mean(Lall)) if len(Lall) == len(valid) and valid else None,
                "success_single_step_avg_ms": float(np.mean(Lsucc)) if len(Lsucc) == len(succ) and succ else None,
                "failure_single_step_avg_ms": float(np.mean(Lfail)) if len(Lfail) == len(fail) and fail else None,
                "success_D_avg_ms": float(np.mean([float(r["cumulative_e2e_ms"]) for r in succ])) if succ else None,
                "failure_D_avg_ms": float(np.mean([float(r["cumulative_e2e_ms"]) for r in fail])) if fail else None,
                "success_steps_mean": float(np.mean([float(r["navigation_steps"]) for r in succ])) if succ else None,
                "failure_steps_mean": float(np.mean([float(r["navigation_steps"]) for r in fail])) if fail else None,
                "success_reward_mean": float(np.mean([float(r["actual_episode_reward"]) for r in succ])) if succ else None,
                "failure_reward_mean": float(np.mean([float(r["actual_episode_reward"]) for r in fail])) if fail else None,
                "zero_service_count": nzero, "zero_service_ratio": nzero / n if n else 0.0,
                "history_sr_clipped_mean": float(np.mean([float(r["history_sr_clipped"]) for r in sub])),
                "latency_denominator_mean": float(np.mean([float(r["latency_denominator_ms"]) for r in sub]))}
    n = len(rows)
    return {"episode": n, "config_name": config_name, "algorithm": algo,
            "first500": agg(rows[:500]), "last500": agg(rows[-500:]),
            "last1000": agg(rows[-1000:]), "last100": agg(rows[-100:]),
            "first1000": agg(rows[:1000]), "all_to_date": agg(rows)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", choices=ALGOS, required=True)
    ap.add_argument("--config-name", choices=CONFIG_NAMES, required=True)
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--resume", default="")
    ap.add_argument("--state-mode", choices=["pred"], default="pred")
    ap.add_argument("--pool-version", default="stage14r")
    ap.add_argument("--norm-file", default="/data/citynav_mec/features/normalization_statistics_stage14_retrain.json")
    ap.add_argument("--sac-alpha-init", type=float, default=3e-4)
    ap.add_argument("--sac-alpha-max", type=float, default=1e-3)
    ap.add_argument("--schedule", type=int, default=SCHEDULE)
    ap.add_argument("--ppo-rollout", type=int, default=2048)
    ap.add_argument("--tasks-file", default="")
    ap.add_argument("--orders-file", default="")
    ap.add_argument("--warmup", type=int, default=0, help="smoke override only")
    ap.add_argument("--batch", type=int, default=0, help="smoke override only")
    args = ap.parse_args()
    config_name = args.config_name; cmeta = CONFIGS[config_name]
    cfg = base.resolve_config({"episodes": args.episodes, "seed": args.seed, "eval_every": 500},
        Path(REPO / "experiments/17_dual_objective_mec_association/stage17c/train_config.json"))
    cfg.update({"ppo_minibatch": 128, "ppo_entropy": 0.001,
                "ppo_target_kl": 0.02, "ppo_gae_lambda": 0.99,
                "sac_alpha_init": args.sac_alpha_init, "sac_alpha_min": 1e-5,
                "sac_alpha_max": args.sac_alpha_max, "sac_eta": 0.5, "sac_auto_alpha": True,
                "target_sync_steps": 200, "update_every": UPDATE_EVERY, "policy_delay": 2})
    if args.warmup: cfg["warmup"] = args.warmup
    if args.batch: cfg["batch"] = args.batch
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pool = load_pool(args.pool_version, args.device)
    cfg["_pool"] = {"version": pool.version, "sha256": dict(pool.sha256), "checkpoints": dict(pool.checkpoints)}
    env_cfg = base.load_config(str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/env500.json"))
    ddir = REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward"
    tasks_path = Path(args.tasks_file) if args.tasks_file else ddir / "configs/train1000_tasks.json"
    orders_path = Path(args.orders_file) if args.orders_file else ddir / "configs/round_orders.json"
    train_tasks = json.load(open(tasks_path)); orders = json.load(open(orders_path))["orders"]
    round_size = len(orders[0]); assert len(train_tasks) == round_size
    tasks_sha = hashlib.sha256(tasks_path.read_bytes()).hexdigest(); orders_sha = hashlib.sha256(orders_path.read_bytes()).hexdigest()
    state_dim = 159
    ctx = kc.PredictorCtx(args.device, pool)
    env = kc.K2Env(base.build_deployment_by_map(), args.device, pool.models, load_norm_file(args.norm_file), env_cfg,
                   flops_map=pool.flops, state_e2e_from_pool=True, step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ag = make_agents_p9(args.algorithm, args.device, cfg, state_dim)
    reward = K10Reward(config_name, cmeta["alpha"], cmeta["beta"], cmeta["lambda_hist"], D_REF_MS, window=100, prior=20.0)
    replay = K10Replay(state_dim, base.N_ACT, int(cfg["replay_cap"]), args.seed,
                       alpha=cmeta["alpha"], beta=cmeta["beta"], d_ref=D_REF_MS, lambda_hist=cmeta["lambda_hist"]) if args.algorithm == "td3" else None
    ppo_buf = K10PpoBuffer(config_name, cmeta["alpha"], cmeta["beta"], cmeta["lambda_hist"], D_REF_MS) if args.algorithm == "ppo" else None
    rng = np.random.default_rng(args.seed); perm_rng = np.random.default_rng(args.seed)
    perm = np.zeros(round_size, dtype=np.int64); ptr = 0; global_step = 0; start_ep = 0; updates = 0
    pred_sha = dict(ctx.sha)
    if config_name == "K10-A":
        formula = ("K10-A fixed additive single-step latency reward: G_i=0.1*S_i+0.9*(1-L_i/400), L_i=D_i/T_i, T_i>0; "
                   "zero-service T_i=0 failure -> G_i=0; c_t=C_t/(N_t*400); r_latency,t=-0.9*(c_t-c_{t-1}); "
                   "nonterminal r_t=r_latency,t; terminal(T>0) r_t=r_latency,t+0.9+0.1*S_i; gamma=1; "
                   "no success gating, no failure refund, no clipping, no history SR denominator")
        denominator_rule = "B_i=400 ms fixed"
    else:
        formula = ("K10-B moderated historical-SR additive single-step latency reward: G_i=0.1*S_i+0.9*(1-L_i/B_i), "
                   "B_i=400*((1-0.5)+0.5*H_i)=200*(1+H_i), H_i=clip(H_raw,0.2,1.0), "
                   "H_raw=(sum(last<=100 previous success flags)+10)/(n+20) fixed during episode; T_i>0; "
                   "zero-service T_i=0 failure -> G_i=0; c_t=C_t/(N_t*B_i); r_latency,t=-0.9*(c_t-c_{t-1}); "
                   "nonterminal r_t=r_latency,t; terminal(T>0) r_t=r_latency,t+0.9+0.1*S_i; gamma=1; "
                   "no success gating, no failure refund, no clipping, no extra history-SR reward term")
        denominator_rule = "B_i=200*(1+H_i)=400*(0.5+0.5*clip(H_raw,0.2,1.0)) fixed per episode"
    p9k_cfg = {
        "base_reward": cmeta["name"], "mechanism": ("K10-A-Fixed-Additive-Single-Step-Latency" if config_name == "K10-A" else "K10-B-Moderated-Historical-SR-Additive-Single-Step-Latency"),
        "reward_family": "K10", "config_name": config_name, "alpha": cmeta["alpha"], "beta": cmeta["beta"],
        "lambda_hist": cmeta["lambda_hist"], "d_ref_ms": D_REF_MS, "gamma": 1.0,
        "reward_formula": formula, "denominator_rule": denominator_rule,
        "extension_algorithm": args.algorithm, "extension_note": "TD3/PPO added after base DQN/DDPG/SAC; same K10 reward/state/env/hyperparameters",
        "history_sr_feature_in_state": "reward.sr_base = H_raw (unclipped, identical K9-A 159-d state)",
        "history_sr_window": 100, "history_sr_prior_mean": 0.5, "history_sr_prior_weight": 20.0,
        "zero_service_rule": "T_i=0 failure -> G_i=0, L_i=null, c=0; no fabricated service; no division; included in SR/mean reward, excluded from avg single-step latency",
        "unified_references": ["R_ref_A=0.1*S+0.9*(1-L/400)", "R_ref_9A=S*(0.3+0.7*(1-L/400))", "R_ref_9C=S*(1-L/400)"],
        "schedule": args.schedule, "state_mode": args.state_mode, "state_dim": state_dim,
        "predictor_sha": pred_sha, "extra_uav_ms": kc.EXTRA_UAV_MS, "extra_energy_j": kc.EXTRA_ENERGY_J,
        "ppo_rollout": args.ppo_rollout, "ppo_minibatch": int(cfg.get("ppo_minibatch", 128)),
        "ppo_entropy": float(cfg.get("ppo_entropy", 0.001)), "ppo_target_kl": float(cfg.get("ppo_target_kl", 0.02)),
        "ppo_gae_lambda": float(cfg.get("ppo_gae_lambda", 0.99)), "policy_delay": int(cfg.get("policy_delay", 2)),
    }
    cfg["p9k"] = p9k_cfg
    cfg["p9d"] = {"state_dim": state_dim, "train_tasks": len(train_tasks), "rounds": len(orders), "round_size": round_size,
                  "tasks_file": str(tasks_path), "orders_file": str(orders_path),
                  "tasks_sha256": tasks_sha, "orders_sha256": orders_sha}
    if args.resume:
        ck = load_ckpt(args.resume, args.algorithm, ag, config_name)
        if ck.get("state_mode") != args.state_mode or int(ck.get("state_dim", 0)) != state_dim: raise SystemExit("state_mode/dim mismatch")
        if ck.get("predictor_sha") and pred_sha and ck["predictor_sha"] != pred_sha: raise SystemExit("predictor SHA mismatch")
        if ck.get("config", {}).get("seed") != args.seed: raise SystemExit("seed mismatch")
        if ck.get("config", {}).get("p9d", {}).get("tasks_sha256") not in (None, tasks_sha): raise SystemExit("tasks SHA mismatch")
        if ck.get("config", {}).get("p9d", {}).get("orders_sha256") not in (None, orders_sha): raise SystemExit("orders SHA mismatch")
        st = ck["state"]; perm = np.asarray(st["perm"], np.int64); ptr = int(st["ptr"])
        rng.bit_generator.state = st["np_rng"]; perm_rng.bit_generator.state = st["perm_rng"]
        torch.set_rng_state(ck["rng"]["torch"])
        if ck["rng"].get("cuda"): _restore_cuda_rng_7000(ck["rng"]["cuda"])
        np.random.set_state(ck["rng"]["numpy"]); random.setstate(ck["rng"]["python"])
        global_step = int(ck.get("global_step", 0)); start_ep = int(ck.get("episode", 0)); updates = int(ck.get("updates", 0))
        reward.hist.clear(); reward.hist.extend(ck.get("hist_sr", []))
        if replay is not None:
            if ck.get("replay") is None: raise SystemExit("TD3 resume missing replay state")
            replay.load_state_dict(ck["replay"])
        if ppo_buf is not None:
            if ck.get("ppo_buf") is None: raise SystemExit("PPO resume missing ppo_buf state")
            ppo_buf.load_state_dict(ck["ppo_buf"])
        print(f"[resume] config={config_name} algo={args.algorithm} ep={start_ep} step={global_step} updates={updates} hist_len={len(reward.hist)}", flush=True)
    else:
        if any(out.iterdir()): raise SystemExit(f"fresh run requires empty out dir; {out} non-empty")
    rows_prev, hist_p = prepare_history_resume(out, start_ep, args.resume == "")
    (out / "effective_config.json").write_text(json.dumps({
        "experiment": config_name, "algorithm": args.algorithm, "config_name": config_name,
        "state_mode": args.state_mode, "mechanism": p9k_cfg["mechanism"], "reward_family": "K10",
        "reward_formula": formula, "alpha": cmeta["alpha"], "beta": cmeta["beta"],
        "lambda_hist": cmeta["lambda_hist"], "d_ref_ms": D_REF_MS, "gamma": 1.0,
        "denominator_rule": denominator_rule, "zero_service_rule": p9k_cfg["zero_service_rule"],
        "state_dim": state_dim, "episodes": args.episodes, "schedule": args.schedule,
        "train_tasks": len(train_tasks), "rounds": len(orders), "round_size": round_size, "seed": args.seed,
        "tasks_file": str(tasks_path), "orders_file": str(orders_path),
        "tasks_sha256": tasks_sha, "orders_sha256": orders_sha, "predictor_sha": pred_sha,
        "extra_uav_ms": kc.EXTRA_UAV_MS, "extra_energy_j": kc.EXTRA_ENERGY_J,
        "env_d_max_ms": env_cfg.d_max_ms,
        "extension": {"added_algorithm": args.algorithm, "ppo_rollout": args.ppo_rollout,
                      "policy_delay": int(cfg.get("policy_delay", 2)), "tau": float(cfg.get("tau", 0.005)),
                      "target_sync_steps": int(cfg.get("target_sync_steps", 200)),
                      "ppo_clip": float(cfg.get("ppo_clip", 0.2)), "ppo_epochs": int(cfg.get("ppo_epochs", 4))},
        "config": cfg}, indent=2, default=str))
    hist = hist_p.open("a")
    max_identity_err = 0.0; max_step_identity_err = 0.0; zero_service_count = 0
    def num_or_none(v):
        return float(v) if isinstance(v, (int, float, np.floating)) and math.isfinite(float(v)) else None
    for ep in range(start_ep + 1, args.episodes + 1):
        frac = min((ep - 1) / (args.schedule - 1), 1.0)
        lo = 3e-4; hi = 1e-4
        for key, opt in ag.items():
            if key.startswith("opt") and key != "opt_alpha":
                for g in opt.param_groups: g["lr"] = lo + (hi - lo) * frac
        round_cycle = (ep - 1) // round_size; round_idx = round_cycle % len(orders); round_pos = (ep - 1) % round_size
        order_pos = int(orders[round_idx][round_pos]); task = train_tasks[order_pos]; ptr = round_pos + 1
        env.start(task)
        sr_base = reward.begin_episode()
        hist_raw = float(reward.history_sr_raw); hist_clipped = float(reward.history_sr_clipped)
        hist_eff = float(reward.history_sr_effective); B_i = float(reward.latency_denominator_ms)
        percept = env.perceive(); s, meta = kc.build_state(env, env_cfg, reward, percept, ctx, "pred")
        if s.shape[0] != 159: raise RuntimeError(f"expected 159-d state, got {s.shape}")
        env.prepare(percept)
        def _agent_fn(s_cur, meta_cur):
            return act_p9(args.algorithm, ag, s_cur, meta_cur["feasible_mec_mask"], args.device, rng, ep, explore=True)
        def _next_state(env_, percept_):
            return kc.build_state(env_, env_cfg, reward, percept_, ctx, "pred")
        ep_t0 = time.time(); last = {}
        def _on_transition():
            nonlocal global_step, updates, last
            global_step += 1
            if args.algorithm == "td3" and replay is not None and replay.size >= int(cfg["warmup"]) and global_step % UPDATE_EVERY == 0:
                last = base.update_offpolicy("td3", ag, replay, args.device, 1.0, global_step, cfg)
                updates += 1
            elif args.algorithm == "ppo" and ppo_buf is not None and len(ppo_buf) >= args.ppo_rollout:
                last = ppo_update_p9(ag, ppo_buf, args.device, cfg, 1.0, float(cfg.get("ppo_gae_lambda", 0.99)))
                updates += 1
            if last and any(isinstance(v, (int, float, np.floating)) and not math.isfinite(float(v)) for v in last.values()):
                (out / "NUMERIC_FAILURE.json").write_text(json.dumps({"episode": ep, "step": global_step, "metrics": {k: str(v) for k, v in last.items()}}, indent=2))
                raise SystemExit("non-finite update; diagnostic saved")
        stats = run_episode_k10_ext(env, reward, args.algorithm, s, meta, percept, _agent_fn, _next_state,
                                    on_transition=_on_transition, replay=replay, ppo_buf=ppo_buf)
        ep_elapsed = time.time() - ep_t0
        ep_r = stats["ep_r"]; r_lat_sum = stats["r_lat_sum"]; term_sum = stats["terminal_reward_sum"]
        D_now = float(env.cumulative_coll_latency_ms); T_now = int(env.completed_inference_count)
        success_now = bool(env.success); failure_now = env.failure
        L_now = (D_now / T_now) if T_now > 0 else None
        c_now = (D_now / (T_now * B_i)) if T_now > 0 else 0.0
        if T_now == 0 and success_now: raise SystemExit("success with T=0 invalid")
        if T_now != stats["n_service_events"]:
            raise SystemExit(f"effective MEC service count mismatch ep={ep}: env={T_now} events={stats['n_service_events']}")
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
            raise SystemExit(f"K10 terminal reward mismatch ep={ep}: {term_sum} vs {comp['terminal_reward_component']}")
        if abs(r_lat_sum - comp["step_latency_feedback_sum"]) > 1e-8:
            raise SystemExit(f"K10 latency feedback sum mismatch ep={ep}: {r_lat_sum} vs {comp['step_latency_feedback_sum']}")
        if stats["n_transitions"] > 0:
            buf_ok = abs(stats["buffered_reward_sum"] - ep_r) < 1e-6
        else:
            buf_ok = bool(stats["no_feasible_initial"] and abs(ep_r) < 1e-10)
        if not buf_ok:
            raise SystemExit(f"K10 buffer reward consistency failed ep={ep}: {stats['buffered_reward_sum']} vs {ep_r}")
        id_err = abs(ep_r - expected); max_identity_err = max(max_identity_err, id_err)
        step_id_err = abs((r_lat_sum + term_sum) - ep_r); max_step_identity_err = max(max_step_identity_err, step_id_err)
        recs = list(getattr(env, "step_records", []) or [])
        sum_d_coll = sum(float(x.get("d_coll_ms", 0.0)) for x in recs)
        comm_ms = sum(float(x.get("d_up_ms", 0.0)) + float(x.get("d_down_ms", 0.0)) for x in recs if float(x.get("d_coll_ms", 0.0)) > 0)
        inf_ms = sum(float(x.get("d_inf_ms", 0.0)) for x in recs if float(x.get("d_coll_ms", 0.0)) > 0)
        uav_ms = sum(float(x.get("d_uav_total_ms", 0.0)) for x in recs if float(x.get("d_coll_ms", 0.0)) > 0)
        if T_now > 0 and abs(sum_d_coll - D_now) > 1e-4:
            raise SystemExit(f"latency breakdown mismatch ep={ep}: sum_records={sum_d_coll} env={D_now}")
        if T_now == 0: zero_service_count += 1
        reward.end_episode(success_now)
        sr_m100 = float(np.mean(reward.hist)) if len(reward.hist) else None
        ex, node_list = shares(env); tot_ex = sum(ex.values()) or 1; ex_ratio = {k: (v / tot_ex) for k, v in ex.items()}
        task_id = f"{task.get('map','unknown')}:{int(task['index'])}"
        last_stats = {("update_" + k if k == "alpha" else k): v for k, v in last.items()}
        critic_loss = last.get("loss_q", last.get("critic_td_error", last.get("loss_critic", last.get("loss_v"))))
        actor_loss = last.get("loss_pi", last.get("actor_loss", last.get("loss_actor")))
        entropy_v = last.get("policy_entropy", last.get("entropy", last.get("mean_entropy_bonus")))
        temp_v = last.get("alpha")
        exploration_rate = float(epsilon(ep, args.schedule)) if args.algorithm == "td3" else None
        rec = {
            "experiment": config_name, "episode": ep, "task_id": task_id, "task_index": int(task["index"]),
            "task_order": order_pos, "algorithm": args.algorithm, "config_name": config_name, "seed": args.seed,
            "extension": True,
            "round": int(round_cycle + 1), "order_round": int(round_idx + 1), "round_pos": int(round_pos),
            "success": success_now, "failure": failure_now,
            "termination_reason": env.terminated_reason or failure_now or ("success" if success_now else "unknown"),
            "navigation_steps": int(env.step_idx), "nav_steps": int(env.step_idx), "steps": int(env.step_idx),
            "completed_inference_count": int(T_now), "valid_service_count": int(T_now), "T_i": int(T_now),
            "effective_mec_service_count": int(T_now), "service_count": int(T_now),
            "service_attempt_count": int(env.service_attempt_count),
            "no_feasible_mec_count": int(stats["no_feasible_events"]),
            "no_feasible_initial": bool(stats["no_feasible_initial"]),
            "no_feasible_after_action": bool(stats["no_feasible_after_action"]),
            "cumulative_e2e_ms": float(D_now), "D_i_ms": float(D_now), "d_sum_ms": float(D_now),
            "avg_single_step_latency_ms": L_now, "L_i_ms": L_now, "mean_step_latency_ms": L_now,
            "c_i": float(c_now),
            "communication_latency_ms": float(comm_ms), "inference_latency_ms": float(inf_ms),
            "uav_compute_latency_ms": float(uav_ms),
            "latency_regret_mean": float(np.mean(stats["regret"])) if stats["regret"] else None,
            "latency_min_mean": float(np.mean(stats["mins"])) if stats["mins"] else None,
            "actual_episode_reward": float(ep_r), "reward": float(ep_r), "reward_actual": float(ep_r),
            "training_reward": float(ep_r),
            "sum_step_rewards": float(r_lat_sum + term_sum), "step_reward_sum": float(r_lat_sum + term_sum),
            "formula_episode_reward": float(expected),
            "reward_consistency_error": float(ep_r - expected),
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
            "alpha": float(cmeta["alpha"]), "beta": float(cmeta["beta"]), "lambda_hist": float(cmeta["lambda_hist"]),
            "d_ref_ms": D_REF_MS, "gamma": 1.0,
            "r_ref_A": float(ref_a_val), "r_ref_9A": float(ref_9a_val), "r_ref_9C": float(ref_9c_val),
            "k10_reference_reward": float(ref_a_val), "reference_k10a": float(ref_a_val),
            "r_ref_9A_k9a": float(ref_9a_val), "r_ref_9C_k9c": float(ref_9c_val),
            "zero_service_task": bool(T_now == 0),
            "zero_service_reason": (env.terminated_reason or failure_now) if T_now == 0 else None,
            "zero_service_latency_excluded": bool(T_now == 0),
            "learning_rate": float(next(v for k, v in ag.items() if k.startswith("opt") and k != "opt_alpha").param_groups[0]["lr"]),
            "lr": float(next(v for k, v in ag.items() if k.startswith("opt") and k != "opt_alpha").param_groups[0]["lr"]),
            "epsilon": float(epsilon(ep, args.schedule)) if args.algorithm == "td3" else None,
            "exploration_rate": exploration_rate,
            "exploration_params": ({"type": "epsilon_greedy", "epsilon_schedule": f"linear {1.0}->0.05 over {args.schedule} (train_p6.epsilon)", "policy_delay": int(cfg.get("policy_delay", 2))}
                                   if args.algorithm == "td3" else {"type": "stochastic_categorical_policy", "ppo_clip": float(cfg.get("ppo_clip", 0.2)),
                                                                    "ppo_entropy_coef": float(cfg.get("ppo_entropy", 0.001)), "ppo_epochs": int(cfg.get("ppo_epochs", 4)),
                                                                    "ppo_rollout": args.ppo_rollout}),
            "sac_alpha": None, "temperature": None,
            "critic_loss": num_or_none(critic_loss), "actor_loss": num_or_none(actor_loss),
            "entropy": num_or_none(entropy_v), "entropy_alpha": num_or_none(temp_v),
            "replay_size": int(replay.size) if replay is not None else 0,
            "rollout_buffer_size": int(len(ppo_buf)) if ppo_buf is not None else 0,
            "update_count": int(updates), "updates": int(updates),
            "elapsed_time": float(ep_elapsed), "episode_time_sec": float(ep_elapsed),
            "global_step": int(global_step), "gpu": str(args.device),
            "expert_selection": ex, "expert_selection_ratio": ex_ratio, "model_selection": node_list,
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
            "reward_mechanism": p9k_cfg["mechanism"], "reward_formula": formula,
            "state_dim": state_dim,
            "ppo_clip": float(cfg.get("ppo_clip", 0.2)), "ppo_entropy": float(cfg.get("ppo_entropy", 0.001)),
            "ppo_target_kl": float(cfg.get("ppo_target_kl", 0.02)), "ppo_gae_lambda": float(cfg.get("ppo_gae_lambda", 0.99)),
            "policy_delay": int(cfg.get("policy_delay", 2)), "tau": float(cfg.get("tau", 0.005)),
            **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in last_stats.items()},
        }
        hist.write(json.dumps(rec, default=str) + "\n"); hist.flush()
        if ep % args.save_every == 0 or ep == args.episodes:
            save_ckpt(out / "last.pt", args.algorithm, config_name, ag, cfg, ep, global_step, updates, perm, ptr,
                      rng, perm_rng, replay, ppo_buf, reward.hist, args.state_mode, state_dim, pred_sha)
            (out / "training_state.json").write_text(json.dumps({
                "experiment": config_name, "config_name": config_name, "algorithm": args.algorithm,
                "episode": ep, "global_step": global_step, "updates": updates,
                "critic_updates": int(ag.get("critic_updates", 0)),
                "sr_window": (float(np.mean(reward.hist)) if len(reward.hist) else None),
                "max_reward_identity_diff": float(max_identity_err),
                "max_step_sum_identity_diff": float(max_step_identity_err),
                "zero_service_count": int(zero_service_count)}, indent=2))
            if ep % 500 == 0:
                prev = out / "prev.pt"
                if prev.exists(): prev.unlink()
                shutil.copy2(out / "last.pt", prev); shutil.copy2(out / "last.pt", out / f"stage_{ep}.pt")
            if ep % 1000 == 0:
                mdir = out / "checkpoints"; mdir.mkdir(exist_ok=True)
                shutil.copy2(out / "last.pt", mdir / f"milestone_{ep}.pt")
                try:
                    all_rows = [json.loads(ln) for ln in hist_p.read_text().splitlines() if ln.strip()]
                    (out / f"stage_stats_ep{ep}.json").write_text(json.dumps(stage_stats(all_rows, config_name, args.algorithm), indent=2) + "\n")
                except Exception as e:
                    print(f"[stage_stats warning] {type(e).__name__}: {e}", flush=True)
    if args.algorithm == "ppo" and ppo_buf is not None and len(ppo_buf) > 0:
        last = ppo_update_p9(ag, ppo_buf, args.device, cfg, 1.0, float(cfg.get("ppo_gae_lambda", 0.99)))
        updates += 1
        (out / "final_residual_update.json").write_text(json.dumps({"episode": args.episodes, **{k: str(v) for k, v in last.items()}}, indent=2, default=str))
        save_ckpt(out / "last.pt", args.algorithm, config_name, ag, cfg, args.episodes, global_step, updates, perm, ptr,
                  rng, perm_rng, replay, ppo_buf, reward.hist, args.state_mode, state_dim, pred_sha)
        if (out / f"stage_{args.episodes}.pt").exists():
            shutil.copy2(out / "last.pt", out / f"stage_{args.episodes}.pt")
        if (out / "checkpoints" / f"milestone_{args.episodes}.pt").exists():
            shutil.copy2(out / "last.pt", out / "checkpoints" / f"milestone_{args.episodes}.pt")
        (out / "training_state.json").write_text(json.dumps({
            "experiment": config_name, "config_name": config_name, "algorithm": args.algorithm,
            "episode": args.episodes, "global_step": global_step, "updates": updates,
            "critic_updates": int(ag.get("critic_updates", 0)),
            "sr_window": (float(np.mean(reward.hist)) if len(reward.hist) else None),
            "max_reward_identity_diff": float(max_identity_err),
            "max_step_sum_identity_diff": float(max_step_identity_err),
            "zero_service_count": int(zero_service_count), "final_residual_update": True}, indent=2))
    hist.close()
    final_audit = replay.audit() if replay is not None else ppo_buf.audit()
    (out / "final_buffer_audit.json").write_text(json.dumps(final_audit, indent=2))
    (out / "DONE").write_text("ok\n")
    (out / "training_summary.json").write_text(json.dumps({
        "experiment": config_name, "config_name": config_name, "algorithm": args.algorithm,
        "episodes": args.episodes, "final_episode": args.episodes, "reward_family": "K10",
        "extension": True,
        "alpha": cmeta["alpha"], "beta": cmeta["beta"], "lambda_hist": cmeta["lambda_hist"],
        "d_ref_ms": D_REF_MS, "gamma": 1.0,
        "max_reward_identity_diff": float(max_identity_err),
        "max_step_sum_identity_diff": float(max_step_identity_err),
        "zero_service_count": int(zero_service_count), "seed": args.seed, "state_dim": state_dim,
        "n_updates": int(updates), "final_buffer_audit": final_audit}, indent=2))
    print(f"DONE {config_name} {args.algorithm} eps={args.episodes} max_identity_diff={max_identity_err} zero_service={zero_service_count}", flush=True)

if __name__ == "__main__":
    main()
