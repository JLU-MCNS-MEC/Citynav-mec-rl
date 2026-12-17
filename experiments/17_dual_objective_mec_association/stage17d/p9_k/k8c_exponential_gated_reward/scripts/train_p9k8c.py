#!/usr/bin/env python3
"""P9-K8-C trainer: Exponential success-gated reward
    G_i = S_i * [alpha + beta * exp(-D_i / D_ref)]
with alpha+beta=1, D_ref=10000 ms, and two fixed weight configs:
    K8-C1: alpha=0.3, beta=0.7
    K8-C2: alpha=0.2, beta=0.8
Step-equivalent reward (gamma=1):
    r_latency,t = beta * [exp(-C_t/D_ref) - exp(-C_{t-1}/D_ref)] <= 0
    terminal success: +1 exactly once
    terminal failure: +beta * [1 - exp(-D_i/D_ref)] exactly once
Success sum = alpha + beta*exp(-D/D_ref); failure sum strictly 0.
No historical SR denominator, no dynamic eta, no Lagrange multiplier, no extra auxiliary reward.
Supports DQN / SAC / TD3 / DDPG / PPO, all from Episode 0, 5000 episodes.
Keeps the K7-D / K8-A / K8-B environment/state/network/optimizer/exploration/
gamma=1/task-order/seed configuration unchanged except the reward mechanism.
Refuses any checkpoint that is not K8-C or belongs to the other weight config.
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
K8C_ROOT = HERE.parent
P9K = HERE.parents[1]
REPO = K8C_ROOT.parents[4]
for p in [HERE, P9K / "scripts"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import k_common as kc                                 # noqa: E402
import train17c as base                               # noqa: E402
from pool17 import load_pool                          # noqa: E402
from train_p6 import epsilon                          # noqa: E402
from updates_p9 import (act_p9, make_agents_p9, dqn_update_p9,  # noqa: E402
                        sac_update_p9, ppo_update_p9)
from k8c_common import (                                              # noqa: E402
    K8CReward, K8CReplay, K8CNStep, K8CPpoBuffer, run_episode_k8c,
    ref_c1, ref_c2, ref_k8b, D_REF_MS, WEIGHTS,
)

SCHEDULE = 4000
TYPES = kc.TYPES
UPDATE_EVERY = 4
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
CONFIG_NAMES = ["K8-C1", "K8-C2"]


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32),
                np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def ref_k7d(success, d_ms):
    """Historical unified reference reward (K7-D fixed weights 0.3/0.7, D_upper=80000)."""
    s = 1.0 if success else 0.0
    return 0.3 * s + 0.7 * (1.0 - float(d_ms) / 80000.0)


def ref_k8a_fixed(success, d_ms, eta=25000.0):
    s = 1.0 if success else 0.0
    return (float(eta) * s - float(d_ms)) / 80000.0


def shares(env):
    ex = {k: 0 for k in TYPES}
    for i, v in enumerate(env.model_selection):
        ex[env.nodes[i]["model_type"]] += int(v)
    return ex, env.model_selection.astype(int).tolist()


def save_ckpt(path, algo, ag, cfg, ep, global_step, updates, perm, ptr, rng,
              perm_rng, replay, hist_sr, state_mode, state_dim,
              pred_sha, config_name, alpha, beta, d_ref, ppo_buf=None):
    d = {"p9": True, "p9k": True, "p9k7": False, "k8a": False, "k8b": False,
         "k8c": True, "reward_family": "K8-C",
         "reward_mechanism": "K8-C-exponential-gated",
         "config_name": config_name, "alpha": float(alpha), "beta": float(beta),
         "d_ref_ms": float(d_ref),
         "algorithm": algo, "episode": ep, "global_step": global_step,
         "updates": updates, "critic_updates": int(ag.get("critic_updates", 0)),
         "config": cfg, "policy": base.policy_state(algo, ag),
         "optimizers": base.optimizer_state(algo, ag),
         "state": {"perm": perm.tolist(), "ptr": ptr,
                   "np_rng": rng.bit_generator.state,
                   "perm_rng": perm_rng.bit_generator.state},
         "rng": {"torch": torch.get_rng_state(),
                 "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                 "numpy": np.random.get_state(), "python": random.getstate()},
         "hist_sr": list(hist_sr),
         "d_ref_ms_legacy_key": float(d_ref),
         "state_mode": state_mode, "state_dim": int(state_dim),
         "predictor_sha": pred_sha,
         "replay": replay.state_dict(),
         "ppo_buf": (ppo_buf.state_dict() if ppo_buf is not None else None)}
    tmp = path.with_name(path.name + ".tmp")
    torch.save(d, tmp)
    os.replace(tmp, path)


def load_ckpt(path, algo, ag, config_name, alpha, beta, d_ref):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not ck.get("k8c"):
        raise SystemExit("K8-C resume requires a K8-C checkpoint (k8c=True); "
                         "K6/K7/K8-A/K8-B or other checkpoints cannot be used")
    if ck.get("algorithm") != algo:
        raise SystemExit("checkpoint algorithm mismatch")
    if ck.get("config_name") != config_name:
        raise SystemExit(f"checkpoint config_name mismatch: {ck.get('config_name')} vs {config_name}; "
                         "cross-resume between K8-C1 and K8-C2 is forbidden")
    for key, val in (("alpha", alpha), ("beta", beta), ("d_ref_ms", d_ref)):
        if key not in ck or abs(float(ck[key]) - float(val)) > 1e-12:
            raise SystemExit(f"checkpoint {key} mismatch: {ck.get(key)} vs {val}")
    for k, v in ck["policy"].items():
        if k == "log_alpha":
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
            raise SystemExit(f"fresh run but {hist_p} already exists non-empty; refusing duplicate logs")
        return [], hist_p
    if not hist_p.exists():
        if start_ep == 0:
            return [], hist_p
        raise SystemExit(f"resume ep={start_ep} but history.jsonl missing")
    lines = [ln for ln in hist_p.read_text().splitlines() if ln.strip()]
    rows = [json.loads(ln) for ln in lines]
    eps = [int(r["episode"]) for r in rows]
    if len(set(eps)) != len(eps):
        raise SystemExit("duplicate episodes in history before resume")
    if any(e > start_ep for e in eps):
        bak = out / f"history.jsonl.truncated_bak_{time.strftime('%Y%m%d_%H%M%S')}"
        shutil.copy2(hist_p, bak)
        kept = [r for r in rows if int(r["episode"]) <= start_ep]
        kept.sort(key=lambda r: int(r["episode"]))
        hist_p.write_text("".join(json.dumps(r) + "\n" for r in kept))
        rows = kept
        eps = [int(r["episode"]) for r in rows]
        print(f"[resume] backed up and truncated history to {len(rows)} rows (<= {start_ep})", flush=True)
    if eps != list(range(1, start_ep + 1)):
        raise SystemExit(f"resume history episodes not contiguous 1..{start_ep}: "
                         f"n={len(eps)} min={min(eps) if eps else None} max={max(eps) if eps else None}")
    return rows, hist_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", choices=ALGOS, required=True)
    ap.add_argument("--config-name", choices=CONFIG_NAMES, required=True)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--d-ref-ms", type=float, default=D_REF_MS)
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--resume", default="")
    ap.add_argument("--state-mode", choices=["pred"], default="pred")
    ap.add_argument("--pool-version", default="stage14r")
    ap.add_argument("--norm-file",
                    default="/data/citynav_mec/features/normalization_statistics_stage14_retrain.json")
    ap.add_argument("--sac-alpha-init", type=float, default=3e-4)
    ap.add_argument("--sac-alpha-max", type=float, default=1e-3)
    ap.add_argument("--schedule", type=int, default=SCHEDULE)
    ap.add_argument("--ppo-rollout", type=int, default=2048)
    ap.add_argument("--tasks-file", default="")
    ap.add_argument("--orders-file", default="")
    ap.add_argument("--warmup", type=int, default=0, help="smoke override only")
    ap.add_argument("--batch", type=int, default=0, help="smoke override only")
    args = ap.parse_args()
    cfg_alpha, cfg_beta = WEIGHTS[args.config_name]
    alpha = cfg_alpha if args.alpha is None else float(args.alpha)
    beta = cfg_beta if args.beta is None else float(args.beta)
    if abs(alpha - cfg_alpha) > 1e-12 or abs(beta - cfg_beta) > 1e-12:
        raise SystemExit(f"{args.config_name} requires alpha={cfg_alpha}, beta={cfg_beta}; "
                         f"got alpha={alpha}, beta={beta}")
    if abs(alpha + beta - 1.0) > 1e-12:
        raise SystemExit("alpha+beta must equal 1")
    if abs(args.d_ref_ms - D_REF_MS) > 1e-9:
        raise SystemExit("K8-C requires d_ref=10000 ms")
    d_ref = float(args.d_ref_ms)
    cfg = base.resolve_config(
        {"episodes": args.episodes, "seed": args.seed, "eval_every": 500},
        Path(REPO / "experiments/17_dual_objective_mec_association/stage17c/train_config.json"))
    cfg.update({"ppo_minibatch": 128, "ppo_entropy": 0.001,
                "ppo_target_kl": 0.02, "ppo_gae_lambda": 0.99,
                "sac_alpha_init": args.sac_alpha_init, "sac_alpha_min": 1e-5,
                "sac_alpha_max": args.sac_alpha_max, "sac_eta": 0.5,
                "sac_auto_alpha": True, "target_sync_steps": 200,
                "update_every": UPDATE_EVERY})
    if args.warmup:
        cfg["warmup"] = args.warmup
    if args.batch:
        cfg["batch"] = args.batch
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pool = load_pool(args.pool_version, args.device)
    cfg["_pool"] = {"version": pool.version, "sha256": dict(pool.sha256),
                    "checkpoints": dict(pool.checkpoints)}
    env_cfg = base.load_config(str(
        REPO / "experiments/17_dual_objective_mec_association/stage17d/"
        "p9_g_positive_linear_reward/configs/env500.json"))
    ddir = REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward"
    tasks_path = Path(args.tasks_file) if args.tasks_file else ddir / "configs/train1000_tasks.json"
    orders_path = Path(args.orders_file) if args.orders_file else ddir / "configs/round_orders.json"
    train_tasks = json.load(open(tasks_path))
    orders = json.load(open(orders_path))["orders"]
    round_size = len(orders[0])
    assert len(train_tasks) == round_size
    tasks_sha = hashlib.sha256(tasks_path.read_bytes()).hexdigest()
    orders_sha = hashlib.sha256(orders_path.read_bytes()).hexdigest()
    state_dim = 159
    ctx = kc.PredictorCtx(args.device, pool)
    env = kc.K2Env(base.build_deployment_by_map(), args.device, pool.models,
                   load_norm_file(args.norm_file), env_cfg,
                   flops_map=pool.flops, state_e2e_from_pool=True,
                   step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ag = make_agents_p9(args.algorithm, args.device, cfg, state_dim)
    replay = K8CReplay(state_dim, base.N_ACT, int(cfg["replay_cap"]), args.seed,
                       alpha, beta, d_ref)
    nstep = K8CNStep(5, replay) if args.algorithm == "dqn" else None
    ppo_buf = K8CPpoBuffer(alpha, beta, d_ref) if args.algorithm == "ppo" else None
    rng = np.random.default_rng(args.seed)
    perm_rng = np.random.default_rng(args.seed)
    perm = np.zeros(round_size, dtype=np.int64)
    ptr = 0; global_step = 0; start_ep = 0; updates = 0
    reward = K8CReward(alpha, beta, d_ref, window=100, prior=20.0)
    pred_sha = dict(ctx.sha)
    formula = (f"K8-C exponential success-gated reward [{args.config_name}]: "
               f"G_i = S_i*[{alpha:g} + {beta:g}*exp(-D_i/{d_ref:g})]; "
               f"r_latency,t = {beta:g}*[exp(-C_t/{d_ref:g}) - exp(-C_(t-1)/{d_ref:g})] <= 0; "
               "terminal success +1 once; terminal failure +beta*[1-exp(-D_i/D_ref)] once; "
               "gamma=1; failure total reward exactly 0; no historical-SR denominator, "
               "no dynamic eta, no Lagrange multiplier, no extra auxiliary reward")
    p9k_cfg = {
        "base_reward": "K8-C exponential success-gated reward (SR + exponential delay utility)",
        "mechanism": "K8-C-exponential-gated", "reward_family": "K8-C",
        "config_name": args.config_name, "alpha": alpha, "beta": beta,
        "d_ref_ms": d_ref,
        "reward_formula": formula,
        "success_formula": f"S_i*[{alpha:g} + {beta:g}*exp(-D_i/{d_ref:g})]",
        "failure_formula": "0 (complete episode reward regardless of steps/latency)",
        "step_latency_formula": f"{beta:g}*[exp(-C_t/{d_ref:g}) - exp(-C_(t-1)/{d_ref:g})]",
        "success_terminal_formula": "+1 exactly once",
        "failure_terminal_formula": f"{beta:g}*[1 - exp(-D_i/{d_ref:g})] exactly once",
        "gamma": 1.0,
        "schedule": args.schedule, "state_mode": args.state_mode,
        "state_dim": state_dim,
        "constraint": "none; historical SR kept only as 159-d state channel",
        "fixed_references": "C1 (0.3/0.7), C2 (0.2/0.8), K8-B S*(1-D/80000), K7-D, K8-A fixed eta",
        "offline_references": {
            "Reference-C1": "S_i*(0.3+0.7*exp(-D_i/10000))",
            "Reference-C2": "S_i*(0.2+0.8*exp(-D_i/10000))",
            "Reference-K8B": "S_i*(1-D_i/80000)",
        },
        "predictor_sha": pred_sha, "extra_uav_ms": kc.EXTRA_UAV_MS,
        "extra_energy_j": kc.EXTRA_ENERGY_J,
        "replay_recompute": "none; fixed exponential reward components stored per transition; "
                            "sampled reward is stored actual reward (no eta recomputation)",
    }
    cfg["p9k"] = p9k_cfg
    cfg["p9d"] = {"state_dim": state_dim, "train_tasks": len(train_tasks),
                  "rounds": len(orders), "round_size": round_size,
                  "tasks_file": str(tasks_path), "orders_file": str(orders_path),
                  "tasks_sha256": tasks_sha, "orders_sha256": orders_sha}
    if args.resume:
        ck = load_ckpt(args.resume, args.algorithm, ag, args.config_name, alpha, beta, d_ref)
        if ck.get("state_mode") != args.state_mode or int(ck.get("state_dim", 0)) != state_dim:
            raise SystemExit("state_mode/state_dim mismatch on resume")
        if ck.get("predictor_sha") and pred_sha and ck["predictor_sha"] != pred_sha:
            raise SystemExit("predictor SHA mismatch on resume")
        if ck.get("config", {}).get("seed") != args.seed:
            raise SystemExit("seed mismatch on resume")
        st = ck["state"]
        perm = np.asarray(st["perm"], np.int64); ptr = int(st["ptr"])
        rng.bit_generator.state = st["np_rng"]
        perm_rng.bit_generator.state = st["perm_rng"]
        torch.set_rng_state(ck["rng"]["torch"])
        if ck["rng"].get("cuda"):
            torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        np.random.set_state(ck["rng"]["numpy"]); random.setstate(ck["rng"]["python"])
        global_step = int(ck.get("global_step", 0)); start_ep = int(ck.get("episode", 0))
        updates = int(ck.get("updates", 0))
        reward.hist.clear(); reward.hist.extend(ck.get("hist_sr", []))
        replay.load_state_dict(ck["replay"])
        if ppo_buf is not None and ck.get("ppo_buf") is not None:
            ppo_buf.load_state_dict(ck["ppo_buf"])
        print(f"[resume] config={args.config_name} algo={args.algorithm} ep={start_ep} "
              f"step={global_step} alpha={alpha} beta={beta} d_ref={d_ref}", flush=True)
    else:
        if any(out.iterdir()):
            raise SystemExit(f"fresh run requires empty out dir; {out} non-empty")
    rows_prev, hist_p = prepare_history_resume(out, start_ep, args.resume == "")
    (out / "effective_config.json").write_text(json.dumps({
        "algorithm": args.algorithm, "config_name": args.config_name,
        "alpha": alpha, "beta": beta, "d_ref_ms": d_ref,
        "state_mode": args.state_mode,
        "mechanism": "K8-C-exponential-gated", "reward_family": "K8-C",
        "reward_formula": formula, "state_dim": state_dim,
        "episodes": args.episodes, "schedule": args.schedule,
        "train_tasks": len(train_tasks), "rounds": len(orders),
        "round_size": round_size, "seed": args.seed,
        "tasks_file": str(tasks_path), "orders_file": str(orders_path),
        "tasks_sha256": tasks_sha, "orders_sha256": orders_sha,
        "predictor_sha": pred_sha, "extra_uav_ms": kc.EXTRA_UAV_MS,
        "config": cfg}, indent=2, default=str))
    hist = hist_p.open("a")
    max_identity_err = 0.0
    for ep in range(start_ep + 1, args.episodes + 1):
        frac = min((ep - 1) / (args.schedule - 1), 1.0)
        lo = 1e-4 if args.algorithm == "dqn" else 3e-4
        hi = 3e-5 if args.algorithm == "dqn" else 1e-4
        for key, opt in ag.items():
            if key.startswith("opt") and key != "opt_alpha":
                for g in opt.param_groups:
                    g["lr"] = lo + (hi - lo) * frac
        round_cycle = (ep - 1) // round_size
        round_idx = round_cycle % len(orders)
        round_pos = (ep - 1) % round_size
        task = train_tasks[int(orders[round_idx][round_pos])]
        ptr = round_pos + 1
        env.start(task)
        sr_base = reward.begin_episode()
        sr_est_start = float(reward.sr_est)
        percept = env.perceive()
        s, meta = kc.build_state(env, env_cfg, reward, percept, ctx, "pred")
        if s.shape[0] != 159:
            raise RuntimeError(f"expected 159-d state, got {s.shape}")
        env.prepare(percept)

        def _agent_fn(s_cur, meta_cur):
            return act_p9(args.algorithm, ag, s_cur, meta_cur["feasible_mec_mask"],
                          args.device, rng, ep, explore=True)

        def _next_state(env_, percept_):
            return kc.build_state(env_, env_cfg, reward, percept_, ctx, "pred")

        ep_t0 = time.time()
        last = {}

        def _on_transition():
            nonlocal global_step, updates, last
            global_step += 1
            if args.algorithm in ("dqn", "sac", "td3", "ddpg") and \
                    replay.size >= int(cfg["warmup"]) and global_step % UPDATE_EVERY == 0:
                if args.algorithm == "dqn":
                    last = dqn_update_p9(ag, replay, args.device, 1.0, cfg)
                elif args.algorithm == "sac":
                    last = sac_update_p9(ag, replay, args.device, 1.0, cfg)
                else:
                    last = base.update_offpolicy(args.algorithm, ag, replay, args.device,
                                                 1.0, global_step, cfg)
                updates += 1
            elif args.algorithm == "ppo" and ppo_buf is not None and \
                    len(ppo_buf) >= args.ppo_rollout:
                last = ppo_update_p9(ag, ppo_buf, args.device, cfg, 1.0,
                                     float(cfg.get("ppo_gae_lambda", 0.99)))
                updates += 1
            if last and any(isinstance(v, (int, float)) and not math.isfinite(float(v))
                            for v in last.values()):
                (out / "NUMERIC_FAILURE.json").write_text(json.dumps(
                    {"episode": ep, "step": global_step, "metrics": last}, indent=2))
                raise SystemExit("non-finite update; diagnostic saved")

        stats = run_episode_k8c(env, reward, args.algorithm, s, meta, percept,
                                _agent_fn, _next_state, on_transition=_on_transition,
                                nstep=nstep, replay=replay, ppo_buf=ppo_buf)
        ep_elapsed = time.time() - ep_t0
        ep_r = stats["ep_r"]
        r_lat_sum = stats["r_lat_sum"]
        s_term_sum = stats["success_terminal_reward_sum"]
        f_comp_sum = stats["failure_terminal_compensation_sum"]
        t_comp_sum = stats["terminal_compensation_sum"]
        reward.end_episode(env.success)
        if args.algorithm == "dqn" and nstep is not None:
            if len(nstep.buf) > 0:
                raise RuntimeError("n-step buffer not empty after episode terminal/flush")
            nstep.flush(terminal=True)
        D_now = float(env.cumulative_coll_latency_ms)
        success_now = bool(env.success)
        expu = math.exp(-D_now / d_ref)
        expected_return = (alpha + beta * expu) if success_now else 0.0
        _comp = reward.components(D_now, success_now)
        if abs(ep_r - expected_return) > 1e-5:
            raise SystemExit(f"K8-C episode reward identity mismatch ep={ep}: "
                             f"{ep_r} vs {expected_return} (diff {ep_r-expected_return})")
        if abs(_comp["episode_return"] - expected_return) > 1e-9:
            raise SystemExit("K8-C components identity mismatch")
        if abs((r_lat_sum + s_term_sum + f_comp_sum) - ep_r) > 1e-8:
            raise SystemExit(f"K8-C step-sum identity mismatch ep={ep}: "
                             f"{r_lat_sum}+{s_term_sum}+{f_comp_sum} vs {ep_r}")
        if stats["terminal_events"] != 1:
            raise SystemExit(f"K8-C terminal event count !=1 ep={ep}: {stats['terminal_events']}")
        exp_sterm = 1.0 if success_now else 0.0
        exp_fcomp = 0.0 if success_now else beta * (1.0 - expu)
        if abs(s_term_sum - exp_sterm) > 1e-9:
            raise SystemExit(f"K8-C success terminal reward mismatch ep={ep}: {s_term_sum}")
        if abs(f_comp_sum - exp_fcomp) > 1e-8:
            raise SystemExit(f"K8-C failure terminal compensation mismatch ep={ep}: {f_comp_sum} vs {exp_fcomp}")
        if (not success_now) and abs(ep_r) > 1e-6:
            raise SystemExit(f"K8-C failure total reward not zero ep={ep}: {ep_r}")
        exp_tcomp_nonzero = 1 if (success_now or exp_fcomp > 1e-12) else 0
        if stats["terminal_comp_nonzero_events"] != exp_tcomp_nonzero:
            raise SystemExit(f"K8-C terminal comp nonzero event count mismatch ep={ep}: "
                             f"{stats['terminal_comp_nonzero_events']} vs {exp_tcomp_nonzero}")
        if stats["n_transitions"] > 0:
            buf_ok = abs(stats["buffered_reward_sum"] - ep_r) < 1e-5
        else:
            buf_ok = bool(stats["no_feasible_initial"] and abs(ep_r) < 1e-6)
        if not buf_ok:
            raise SystemExit(f"K8-C buffer reward consistency failed ep={ep}: "
                             f"buffered={stats['buffered_reward_sum']} vs ep_r={ep_r}")
        id_err = abs(ep_r - expected_return)
        max_identity_err = max(max_identity_err, id_err)
        ex, node_list = shares(env)
        svc = max(int(env.service_attempt_count), 1)
        k7d_ref = ref_k7d(success_now, D_now)
        k8a_ref = ref_k8a_fixed(success_now, D_now)
        c1_ref = ref_c1(success_now, D_now)
        c2_ref = ref_c2(success_now, D_now)
        k8b_ref = ref_k8b(success_now, D_now)
        task_id = f"{task.get('map', 'unknown')}:{int(task['index'])}"
        rec = {
            "episode": ep, "task_id": task_id, "task_index": int(task["index"]),
            "round": int(round_cycle + 1), "order_round": int(round_idx + 1),
            "round_pos": int(round_pos),
            "config_name": args.config_name, "alpha": alpha, "beta": beta, "d_ref_ms": d_ref,
            "reward": float(ep_r), "reward_actual": float(ep_r),
            "reward_k8c": float(ep_r), "g_base": float(ep_r),
            # offline references (all saved in both configs' logs)
            "k7d_reference_reward": float(k7d_ref), "reference_k7d": float(k7d_ref),
            "k8a_reference_reward": float(k8a_ref), "reference_k8a": float(k8a_ref),
            "k8b_reference_reward": float(k8b_ref), "reference_k8b": float(k8b_ref),
            "c1_reference_reward": float(c1_ref), "reference_c1": float(c1_ref),
            "c2_reference_reward": float(c2_ref), "reference_c2": float(c2_ref),
            "Reference-C1": float(c1_ref), "Reference-C2": float(c2_ref),
            "Reference-K8B": float(k8b_ref),
            "success": bool(success_now), "failure": env.failure,
            "steps": int(env.step_idx), "nav_steps": int(env.step_idx),
            "d_sum_ms": float(D_now), "D_i_ms": float(D_now),
            "mean_step_latency_ms": float(D_now) / svc,
            "service_count": int(env.service_attempt_count),
            "effective_mec_service_count": int(env.service_attempt_count),
            "sr_subreward": float(_comp["sr_subreward"]),
            "exponential_delay_subreward": float(_comp["exponential_delay_subreward"]),
            "exponential_utility": float(expu),
            "cumulative_step_latency_feedback": float(r_lat_sum),
            "delay_penalty_sum": float(r_lat_sum),
            "cumulative_latency_penalty": float(r_lat_sum),
            "success_terminal_reward": float(s_term_sum),
            "failure_terminal_compensation": float(f_comp_sum),
            "terminal_compensation": float(t_comp_sum),
            "terminal_compensation_nonzero_count": int(stats["terminal_comp_nonzero_events"]),
            "terminal_events": int(stats["terminal_events"]),
            "reward_identity_expected": float(expected_return),
            "reward_identity_diff": float(ep_r - expected_return),
            "reward_identity_abs_err": float(abs(ep_r - expected_return)),
            "step_terminal_identity_diff": float(abs((r_lat_sum + s_term_sum + f_comp_sum) - ep_r)),
            "reward_mechanism": "K8-C-exponential-gated",
            "reward_formula": formula,
            "sr_base": float(sr_base), "sr_hist_base": float(sr_base),
            "historical_sr": float(sr_base),
            "sr_est_start": float(sr_est_start),
            "sr_window": (float(np.mean(reward.hist)) if len(reward.hist) else None),
            "latency_regret_mean": float(np.mean(stats["regret"])) if stats["regret"] else None,
            "latency_min_mean": float(np.mean(stats["mins"])) if stats["mins"] else None,
            "buffered_reward_sum": float(stats["buffered_reward_sum"]),
            "n_learning_transitions": int(stats["n_transitions"]),
            "n_buffer_terminal": int(stats["n_buffer_terminal"]),
            "buffer_reward_matches_log": bool(buf_ok),
            "buffer_reward_consistency": bool(buf_ok),
            "buffer_reward_diff": float(stats["buffered_reward_sum"] - ep_r),
            "no_feasible_initial": bool(stats["no_feasible_initial"]),
            "no_feasible_after_action": bool(stats["no_feasible_after_action"]),
            "energy_j": float(env.cumulative_energy_j),
            "episode_time_sec": float(ep_elapsed),
            "feasible_mean": float(np.mean(stats["feas_counts"])) if stats["feas_counts"] else None,
            "feasible_min": int(min(stats["feas_counts"])) if stats["feas_counts"] else None,
            "coverage_mean": float(np.mean(stats["cov_counts"])) if stats["cov_counts"] else None,
            "expert_selection": ex, "model_selection": node_list,
            "lr": float(next(v for k, v in ag.items()
                             if k.startswith("opt") and k != "opt_alpha").param_groups[0]["lr"]),
            "epsilon": float(epsilon(ep, args.schedule)) if args.algorithm in ("dqn", "td3", "ddpg") else None,
            "sac_alpha": float(ag["log_alpha"].detach().exp()) if args.algorithm == "sac" else None,
            "sac_alpha_param": float(ag["log_alpha"].detach().exp()) if args.algorithm == "sac" else None,
            "effective_updates": int(updates), "global_step": int(global_step),
            "critic_updates": int(ag.get("critic_updates", 0)),
            "state_mode": args.state_mode, "state_dim": state_dim,
            "predictor_ms": kc.EXTRA_UAV_MS,
            **{("sac_entropy_alpha" if k == "alpha" else ("sac_alpha_param" if k == "alpha_param" else k)):
               (float(v) if isinstance(v, (int, float, np.floating)) else v)
               for k, v in last.items()},
        }
        hist.write(json.dumps(rec) + "\n"); hist.flush()
        if ep % args.save_every == 0 or ep == args.episodes:
            save_ckpt(out / "last.pt", args.algorithm, ag, cfg, ep, global_step,
                      updates, perm, ptr, rng, perm_rng, replay, reward.hist,
                      args.state_mode, state_dim, pred_sha, args.config_name,
                      alpha, beta, d_ref, ppo_buf=ppo_buf)
            (out / "training_state.json").write_text(json.dumps({
                "config_name": args.config_name, "alpha": alpha, "beta": beta,
                "d_ref_ms": d_ref, "episode": ep, "global_step": global_step,
                "updates": updates,
                "critic_updates": int(ag.get("critic_updates", 0)),
                "sr_window": (float(np.mean(reward.hist)) if len(reward.hist) else None),
                "alpha": float(ag["log_alpha"].detach().exp()) if args.algorithm == "sac" else None,
                "max_reward_identity_diff": float(max_identity_err),
            }, indent=2))
            if ep % 500 == 0:
                prev = out / "prev.pt"
                if prev.exists():
                    prev.unlink()
                shutil.copy2(out / "last.pt", prev)
                shutil.copy2(out / "last.pt", out / f"stage_{ep}.pt")
            if ep % 1000 == 0:
                mdir = out / "checkpoints"
                mdir.mkdir(exist_ok=True)
                shutil.copy2(out / "last.pt", mdir / f"milestone_{ep}.pt")
    if args.algorithm == "ppo" and ppo_buf is not None and len(ppo_buf) > 0:
        last = ppo_update_p9(ag, ppo_buf, args.device, cfg, 1.0,
                             float(cfg.get("ppo_gae_lambda", 0.99)))
        updates += 1
        (out / "final_residual_update.json").write_text(
            json.dumps({"episode": args.episodes, **last}, indent=2, default=str))
        save_ckpt(out / "last.pt", args.algorithm, ag, cfg, args.episodes, global_step,
                  updates, perm, ptr, rng, perm_rng, replay, reward.hist,
                  args.state_mode, state_dim, pred_sha, args.config_name,
                  alpha, beta, d_ref, ppo_buf=ppo_buf)
        if (out / f"stage_{args.episodes}.pt").exists():
            shutil.copy2(out / "last.pt", out / f"stage_{args.episodes}.pt")
    hist.close()
    final_audit = replay.audit() if args.algorithm != "ppo" else ppo_buf.audit()
    (out / "final_buffer_audit.json").write_text(json.dumps(final_audit, indent=2))
    (out / "DONE").write_text("ok\n")
    (out / "training_summary.json").write_text(json.dumps({
        "algorithm": args.algorithm, "config_name": args.config_name,
        "alpha": alpha, "beta": beta, "d_ref_ms": d_ref,
        "episodes": args.episodes, "final_episode": args.episodes,
        "max_reward_identity_diff": float(max_identity_err),
        "seed": args.seed, "state_mode": args.state_mode, "state_dim": state_dim,
        "reward_family": "K8-C", "mechanism": "K8-C-exponential-gated",
        "final_buffer_audit": final_audit,
        "n_updates": int(updates),
    }, indent=2))
    print(f"DONE {args.config_name} {args.algorithm} eps={args.episodes} "
          f"max_identity_diff={max_identity_err}", flush=True)


if __name__ == "__main__":
    main()
