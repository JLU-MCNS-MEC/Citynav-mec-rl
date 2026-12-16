#!/usr/bin/env python3
"""P9-K7-D trainer: fixed-denominator 0.3/0.7 reward + fixed no-feasible-MEC buffering."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
P9K = HERE.parents[2]
REPO = P9K.parents[3]
for p in [HERE, P9K / "scripts", HERE.parents[1] / "scripts"]:
    sys.path.insert(0, str(p))

import rewards_k7 as rk                               # noqa: E402
from k7d_utils import K7DReward, run_episode            # noqa: E402
import k_common as kc                                 # noqa: E402
import train17c as base                               # noqa: E402
from pool17 import load_pool                          # noqa: E402
from train_p6 import PPOBuffer, epsilon              # noqa: E402
from updates_p9 import (act_p9, make_agents_p9, dqn_update_p9,  # noqa: E402
                        sac_update_p9, ppo_update_p9)

SCHEDULE = 4000
TYPES = kc.TYPES
UPDATE_EVERY = 4


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32),
                np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def state_s0(env, cfg, reward):
    v, meta = base.build_state17(env, cfg)
    return np.concatenate([v, np.asarray(
        [env.cumulative_coll_latency_ms / 10000.0, reward.sr_base],
        np.float32)]).astype(np.float32), meta


def shares(env):
    ex = {k: 0 for k in TYPES}
    for i, v in enumerate(env.model_selection):
        ex[env.nodes[i]["model_type"]] += int(v)
    return ex, env.model_selection.astype(int).tolist()


def save_ckpt(path, algo, ag, cfg, ep, global_step, updates, perm, ptr, rng,
              perm_rng, replay, ppo_buf, best, hist_sr, mu_state,
              state_mode, state_dim, pred_sha, mechanism):
    d = {"p9": True, "p9k": True, "p9k7": True, "p9k7d": True,
         "reward_family": "K7-D", "reward_mechanism": mechanism,
         "algorithm": algo, "episode": ep,
         "global_step": global_step, "updates": updates,
         "critic_updates": int(ag.get("critic_updates", 0)),
         "config": cfg, "policy": base.policy_state(algo, ag),
         "optimizers": base.optimizer_state(algo, ag),
         "state": {"perm": perm.tolist(), "ptr": ptr,
                   "np_rng": rng.bit_generator.state,
                   "perm_rng": perm_rng.bit_generator.state},
         "rng": {"torch": torch.get_rng_state(),
                 "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                 "numpy": np.random.get_state(),
                 "python": random.getstate()},
         "best": best, "hist_sr": list(hist_sr),
         "state_mode": state_mode, "state_dim": int(state_dim),
         "predictor_sha": pred_sha,
         "mu": mu_state}
    if replay is not None:
        d["replay"] = {"s": replay.s[:replay.size].copy(),
                       "m": replay.m[:replay.size].copy(),
                       "a": replay.a[:replay.size].copy(),
                       "r": replay.r[:replay.size].copy(),
                       "s2": replay.s2[:replay.size].copy(),
                       "m2": replay.m2[:replay.size].copy(),
                       "d": replay.d[:replay.size].copy(),
                       "succ": replay.succ[:replay.size].copy(),
                       "size": replay.size, "ptr": replay.ptr,
                       "rng": replay.rng.bit_generator.state}
    if ppo_buf is not None:
        d["ppo_rows"] = list(ppo_buf.rows)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(d, tmp)
    os.replace(tmp, path)


def load_ckpt(path, algo, ag):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not ck.get("p9"):
        raise SystemExit("not a P9 checkpoint")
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", choices=["dqn", "ppo", "sac", "ddpg", "td3"],
                    required=True)
    ap.add_argument("--episodes", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--resume", default="")
    ap.add_argument("--state-mode", choices=["base", "pred", "suit164"], required=True)
    ap.add_argument("--mechanism", choices=["D"], default="D")
    ap.add_argument("--reward-a", type=float, default=0.30)
    ap.add_argument("--reward-b", type=float, default=0.70)
    ap.add_argument("--d-upper-ms", type=float, default=80000.0)
    ap.add_argument("--mu-init", type=float, default=0.0)
    ap.add_argument("--mu-eta", type=float, default=0.05)
    ap.add_argument("--mu-window", type=int, default=100)
    ap.add_argument("--pool-version", default="stage14r")
    ap.add_argument("--norm-file",
                    default="/data/citynav_mec/features/normalization_statistics_stage14_retrain.json")
    ap.add_argument("--sac-alpha-init", type=float, default=3e-4)
    ap.add_argument("--sac-alpha-max", type=float, default=1e-3)
    ap.add_argument("--schedule", type=int, default=SCHEDULE)
    ap.add_argument("--tasks-file", default="")
    ap.add_argument("--orders-file", default="")
    ap.add_argument("--no-final-residual", action="store_true")
    ap.add_argument("--warmup", type=int, default=0, help="smoke override")
    ap.add_argument("--batch", type=int, default=0, help="smoke override")
    ap.add_argument("--ppo-rollout", type=int, default=2048)
    args = ap.parse_args()
    cfg = base.resolve_config({"episodes": args.episodes, "seed": args.seed,
                               "eval_every": 500},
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
    if abs(args.reward_a + args.reward_b - 1.0) > 1e-9:
        raise SystemExit("reward_a + reward_b must equal 1")
    if abs(args.reward_a - 0.30) > 1e-9 or abs(args.reward_b - 0.70) > 1e-9:
        raise SystemExit("K7-D requires reward_a=0.30, reward_b=0.70")
    pool = load_pool(args.pool_version, args.device)
    cfg["_pool"] = {"version": pool.version, "sha256": dict(pool.sha256),
                    "checkpoints": dict(pool.checkpoints)}
    env_cfg = base.load_config(str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/env500.json"))
    ddir = REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward"
    tasks_path = Path(args.tasks_file) if args.tasks_file else ddir / "configs/train1000_tasks.json"
    orders_path = Path(args.orders_file) if args.orders_file else ddir / "configs/round_orders.json"
    train_tasks = json.load(open(tasks_path))
    orders = json.load(open(orders_path))["orders"]
    round_size = len(orders[0])
    assert len(train_tasks) == round_size
    tasks_sha = hashlib.sha256(tasks_path.read_bytes()).hexdigest()
    orders_sha = hashlib.sha256(orders_path.read_bytes()).hexdigest()
    if args.state_mode == "base":
        state_dim = 129
    elif args.state_mode == "pred":
        state_dim = 159
    else:
        state_dim = 164
    ctx = (kc.PredictorCtx(args.device, pool)
           if args.state_mode in ("pred", "suit164") else None)
    suit_ctx = (kc.SuitCtx(args.device)
                if args.state_mode == "suit164" else None)
    smode = "suit164" if args.state_mode == "suit164" else "pred"
    if args.state_mode in ("pred", "suit164"):
        env = kc.K2Env(base.build_deployment_by_map(), args.device, pool.models,
                       load_norm_file(args.norm_file), env_cfg,
                       flops_map=pool.flops, state_e2e_from_pool=True,
                       step_cap=env_cfg.max_steps)
    else:
        env = base.EpisodeEnv17(base.build_deployment_by_map(), args.device,
                                pool.models, load_norm_file(args.norm_file),
                                env_cfg, flops_map=pool.flops,
                                state_e2e_from_pool=True,
                                step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ag = make_agents_p9(args.algorithm, args.device, cfg, state_dim)
    replay = kc.ReplayK(state_dim, base.N_ACT, int(cfg["replay_cap"]), args.seed)
    nstep = kc.NStepK(5, replay) if args.algorithm == "dqn" else None
    ppo_buf = PPOBuffer() if args.algorithm == "ppo" else None
    mu = kc.MuController(args.mu_init, args.mu_eta, args.mu_window)
    rng = np.random.default_rng(args.seed)
    perm_rng = np.random.default_rng(args.seed)
    perm = np.zeros(round_size, dtype=np.int64)
    ptr = 0; global_step = 0; start_ep = 0; updates = 0; best = None
    reward = K7DReward(args.reward_a, args.reward_b, args.d_upper_ms, mu.window)
    pred_sha = dict(ctx.sha) if ctx is not None else {}
    if suit_ctx is not None:
        pred_sha.update(suit_ctx.sha)
    pred_sha = pred_sha or None
    formulas = {
        "D": "K7-D: G=0.3*S+0.7*(1-D/80000); r_t=-0.7*d_t/80000, terminal +0.7+0.3*S; no SR denominator",
    }
    cfg["p9k"] = {
        "base_reward": "K7-D fixed-denominator linear reward (no historical-SR denominator)",
        "mechanism": args.mechanism,
        "reward_formula": formulas[args.mechanism],
        "reward_a": args.reward_a, "reward_b": args.reward_b,
        "d_upper_ms": args.d_upper_ms, "schedule": args.schedule,
        "state_mode": args.state_mode, "state_dim": state_dim,
        "mu_init": args.mu_init, "mu_eta": args.mu_eta,
        "mu_window": args.mu_window,
        "constraint": "none; historical SR kept only as 159-d state channel",
        "predictor_sha": pred_sha,
        "extra_uav_ms": kc.EXTRA_UAV_MS if args.state_mode in ("pred", "suit164") else 0.0,
        "extra_energy_j": kc.EXTRA_ENERGY_J if args.state_mode in ("pred", "suit164") else 0.0,
    }
    cfg["p9d"] = {"state_dim": state_dim, "train_tasks": len(train_tasks),
                  "rounds": len(orders), "round_size": round_size,
                  "tasks_file": str(tasks_path), "orders_file": str(orders_path),
                  "tasks_sha256": tasks_sha, "orders_sha256": orders_sha}
    if args.resume:
        ck = load_ckpt(args.resume, args.algorithm, ag)
        oldk = ck.get("config", {}).get("p9k", {})
        if oldk.get("state_mode") not in (None, args.state_mode):
            raise SystemExit("state_mode mismatch")
        if ck.get("reward_mechanism") not in (None, args.mechanism):
            raise SystemExit("reward mechanism mismatch")
        if oldk.get("mu_eta") not in (None, args.mu_eta):
            raise SystemExit("mu_eta mismatch")
        if oldk.get("mu_window") not in (None, args.mu_window):
            raise SystemExit("mu_window mismatch")
        if oldk.get("predictor_sha") and pred_sha and oldk["predictor_sha"] != pred_sha:
            raise SystemExit("predictor SHA mismatch")
        if oldk.get("reward_a") not in (None, args.reward_a) or \
                oldk.get("reward_b") not in (None, args.reward_b):
            raise SystemExit("K7-D reward weights mismatch on resume")
        st = ck["state"]
        perm = np.asarray(st["perm"], np.int64); ptr = int(st["ptr"])
        rng.bit_generator.state = st["np_rng"]
        perm_rng.bit_generator.state = st["perm_rng"]
        torch.set_rng_state(ck["rng"]["torch"])
        if ck["rng"].get("cuda"):
            torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        np.random.set_state(ck["rng"]["numpy"]); random.setstate(ck["rng"]["python"])
        global_step = int(ck.get("global_step", 0)); start_ep = int(ck.get("episode", 0))
        updates = int(ck.get("updates", 0)); best = ck.get("best")
        mus = ck.get("mu", {})
        mu.mu = float(mus.get("mu", args.mu_init))
        mu.last_update_ep = int(mus.get("last_update_ep", 0))
        mu.win.extend(mus.get("win", []))
        mu.history = list(mus.get("history", []))
        if "replay" in ck:
            rp = ck["replay"]; n = rp["size"]
            replay.s[:n] = rp["s"]; replay.m[:n] = rp["m"]; replay.a[:n] = rp["a"]
            replay.r[:n] = rp["r"]; replay.s2[:n] = rp["s2"]; replay.m2[:n] = rp["m2"]
            replay.d[:n] = rp["d"]; replay.succ[:n] = rp.get("succ", np.zeros(n))
            replay.size = n; replay.ptr = rp["ptr"]
            replay.rng.bit_generator.state = rp["rng"]
        if ppo_buf is not None:
            ppo_buf.rows = list(ck.get("ppo_rows", []))
        reward.hist.clear(); reward.hist.extend(ck.get("hist_sr", []))
        print(f"[resume] ep={start_ep} step={global_step} mu={mu.mu}", flush=True)
    (out / "effective_config.json").write_text(json.dumps(
        {"algorithm": args.algorithm, "state_mode": args.state_mode,
         "mechanism": args.mechanism, "reward_family": "K7-D",
         "reward_formula": formulas[args.mechanism],
         "state_dim": state_dim, "reward_a": args.reward_a,
         "reward_b": args.reward_b, "d_upper_ms": args.d_upper_ms,
         "mu_init": args.mu_init, "mu_eta": args.mu_eta,
         "mu_window": args.mu_window, "episodes": args.episodes,
         "schedule": args.schedule, "train_tasks": len(train_tasks),
         "rounds": len(orders), "round_size": round_size, "seed": args.seed,
         "tasks_file": str(tasks_path), "orders_file": str(orders_path),
         "tasks_sha256": tasks_sha, "orders_sha256": orders_sha,
         "predictor_sha": pred_sha, "extra_uav_ms": kc.EXTRA_UAV_MS
         if args.state_mode in ("pred", "suit164") else 0.0, "config": cfg}, indent=2,
        default=str))
    hist = (out / "history.jsonl").open("a")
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
        env.start(task); sr_base = reward.begin_episode()
        mu_ep = mu.mu
        if args.state_mode in ("pred", "suit164"):
            percept = env.perceive()
            s, meta = kc.build_state(env, env_cfg, reward, percept, ctx, smode, suit_ctx)
            env.prepare(percept)
        else:
            percept = None
            s, meta = state_s0(env, env_cfg, reward)
        # K7-D fixed episode transition/buffer accounting
        def _agent_fn(s_cur, meta_cur):
            return act_p9(args.algorithm, ag, s_cur, meta_cur["feasible_mec_mask"],
                          args.device, rng, ep)

        if args.state_mode in ("pred", "suit164"):
            def _next_state(env_, percept_):
                return kc.build_state(env_, env_cfg, reward, percept_, ctx,
                                      smode, suit_ctx)
        else:
            def _next_state(env_, percept_):
                return state_s0(env_, env_cfg, reward)

        ep_t0 = time.time()
        last = {}

        def _on_transition():
            nonlocal global_step, updates, last
            global_step += 1
            if args.algorithm in ("dqn", "sac", "ddpg", "td3") and \
                    replay.size >= int(cfg["warmup"]) and global_step % UPDATE_EVERY == 0:
                replay.mu = mu.mu
                if args.algorithm == "dqn":
                    last = dqn_update_p9(ag, replay, args.device, 1.0, cfg)
                elif args.algorithm == "sac":
                    last = sac_update_p9(ag, replay, args.device, 1.0, cfg)
                else:
                    last = base.update_offpolicy(args.algorithm, ag, replay,
                                                 args.device, 1.0, global_step, cfg)
                updates += 1
            elif args.algorithm == "ppo" and len(ppo_buf) >= args.ppo_rollout:
                last = ppo_update_p9(ag, ppo_buf, args.device, cfg, 1.0,
                                     float(cfg.get("ppo_gae_lambda", 0.99)))
                updates += 1
                mu.maybe_update(ep, True)
            if last and any(isinstance(v, (int, float)) and not math.isfinite(float(v))
                            for v in last.values()):
                (out / "NUMERIC_FAILURE.json").write_text(json.dumps(
                    {"episode": ep, "step": global_step, "metrics": last}, indent=2))
                raise SystemExit("non-finite update; diagnostic saved")

        stats = run_episode(env, reward, args.algorithm, s, meta, percept,
                            _agent_fn, _next_state, on_transition=_on_transition,
                            nstep=nstep, replay=replay, ppo_buf=ppo_buf,
                            mu_val=mu.mu)
        ep_elapsed = time.time() - ep_t0
        ep_r = stats["ep_r"]; r_lat_sum = stats["r_lat_sum"]
        r_sr_sum = stats["r_sr_sum"]; terminal_sum = stats["terminal_sum"]
        regret = stats["regret"]; mins = stats["mins"]
        feas_counts = stats["feas_counts"]; cov_counts = stats["cov_counts"]
        reward.end_episode(env.success)
        if args.algorithm == "dqn":
            nstep.flush(terminal=True)
        mu.observe(env.success)
        mu.maybe_update(ep, args.algorithm != "ppo" or len(ppo_buf) == 0)
        g_base = float(ep_r)
        g_opt = float(ep_r + mu_ep * ((1.0 if env.success else 0.0) - 0.5))
        ex, node_list = shares(env)
        svc = max(int(env.service_attempt_count), 1)
        _comp = reward.components(env.cumulative_coll_latency_ms, env.success)
        if abs(g_base - _comp["episode_return"]) > 1e-5:
            raise SystemExit(f"K7-D reward identity mismatch ep={ep}: {g_base} vs {_comp['episode_return']}")
        _d_now = float(env.cumulative_coll_latency_ms)
        _s_now = 1.0 if env.success else 0.0
        rec = {"episode": ep, "round": int(round_cycle + 1),
               "order_round": int(round_idx + 1),
               "round_pos": int(round_pos), "task_index": int(task["index"]),
               "reward": g_base, "g_base": g_base, "g_opt": g_opt,
               "mu_sr": float(mu_ep), "mu_sr_end": float(mu.mu),
               "sr_window": mu.sr_est(),
               "constraint_violation": max(0.0, 0.5 - (mu.sr_est() or 0.5)),
               "success": bool(env.success), "failure": env.failure,
               "steps": int(env.step_idx),
               "d_sum_ms": float(env.cumulative_coll_latency_ms),
               "mean_step_latency_ms": float(env.cumulative_coll_latency_ms) / svc,
               "service_count": int(env.service_attempt_count),
               "latency_regret_mean": float(np.mean(regret)) if regret else None,
               "latency_min_mean": float(np.mean(mins)) if mins else None,
               "sr_hist_base": float(sr_base),
               "r_lat_sum": float(r_lat_sum), "r_success_sum": float(r_sr_sum),
               "success_reward": float(r_sr_sum),
               "reward_mechanism": args.mechanism,
               "actual_reward": float(g_base),
               "actual_learning_reward": float(g_base if abs(mu_ep) < 1e-12 else g_opt),
               "reference_reward": float(_comp["reward_reference"] if "reward_reference" in _comp else _comp["episode_return"]),
               "reference_reward_b": float(0.1 * _s_now + 0.9 * (1.0 - _d_now / 80000.0)),
               "delay_budget_reward": float(_comp["delay_budget_reward"]),
               "delay_sub_reward": float(_comp["delay_sub_reward"]),
               "success_sub_reward": float(_comp["success_sub_reward"]),
               "ref_reward": float(0.1 * _s_now + 0.9 * (1.0 - _d_now / 80000.0)),
               "sr_ref_reward": None,
               "e2e_ms_success": (float(env.cumulative_coll_latency_ms)
                                  if env.success else None),
               "terminal_reward": float(terminal_sum),
               "buffered_reward_sum": float(stats["buffered_reward_sum"]),
               "n_learning_transitions": int(stats["n_transitions"]),
               "n_buffer_terminal": int(stats["n_buffer_terminal"]),
               "no_feasible_initial": bool(stats["no_feasible_initial"]),
               "no_feasible_after_action": bool(stats["no_feasible_after_action"]),
               "buffer_reward_matches_log": bool(
                   abs(stats["buffered_reward_sum"] - g_base) < 1e-5
                   if stats["n_transitions"] > 0 else stats["no_feasible_initial"]),
               "reward_identity_diff": float(g_base - _comp["episode_return"]),
               "energy_j": float(env.cumulative_energy_j),
               "episode_time_sec": float(ep_elapsed),
               "d_upper_ms": float(args.d_upper_ms),
               "reward_a": float(args.reward_a), "reward_b": float(args.reward_b),
               "feasible_mean": float(np.mean(feas_counts)) if feas_counts else None,
               "feasible_min": int(min(feas_counts)) if feas_counts else None,
               "coverage_mean": float(np.mean(cov_counts)) if cov_counts else None,
               "expert_selection": ex, "model_selection": node_list,
               "lr": float(next(v for k, v in ag.items()
                                if k.startswith("opt") and k != "opt_alpha").param_groups[0]["lr"]),
               "epsilon": epsilon(ep, args.schedule) if args.algorithm in ("dqn", "ddpg", "td3") else None,
               "effective_updates": updates,
               "state_mode": args.state_mode, "state_dim": state_dim,
               "predictor_ms": kc.EXTRA_UAV_MS if args.state_mode in ("pred", "suit164") else 0.0,
               **last}
        hist.write(json.dumps(rec) + "\n"); hist.flush()
        if ep % args.save_every == 0:
            mu_state = {"mu": mu.mu, "win": list(mu.win),
                        "last_update_ep": mu.last_update_ep,
                        "history": list(mu.history)}
            save_ckpt(out / "last.pt", args.algorithm, ag, cfg, ep, global_step,
                      updates, perm, ptr, rng, perm_rng, replay, ppo_buf, best,
                      reward.hist, mu_state, args.state_mode, state_dim, pred_sha,
                      args.mechanism)
            (out / "training_state.json").write_text(json.dumps(
                {"episode": ep, "global_step": global_step, "updates": updates,
                 "critic_updates": int(ag.get("critic_updates", 0)),
                 "mu_sr": mu.mu, "sr_window": mu.sr_est(),
                 "alpha": float(ag["log_alpha"].detach().exp()) if args.algorithm == "sac" else None},
                indent=2))
            if ep % 500 == 0:
                import shutil
                prev = out / "prev.pt"
                if prev.exists():
                    prev.unlink()
                shutil.copy2(out / "last.pt", prev)
                shutil.copy2(out / "last.pt", out / f"stage_{ep}.pt")
            if ep % 1000 == 0:
                import shutil
                mdir = out / "checkpoints"
                mdir.mkdir(exist_ok=True)
                shutil.copy2(out / "last.pt", mdir / f"milestone_{ep}.pt")
        if (not args.no_final_residual and args.algorithm == "ppo"
                and ep == args.episodes and len(ppo_buf) > 0):
            last = ppo_update_p9(ag, ppo_buf, args.device, cfg, 1.0,
                                 float(cfg.get("ppo_gae_lambda", 0.99)))
            updates += 1
            mu.maybe_update(ep, True)
            (out / "final_residual_update.json").write_text(
                json.dumps({"episode": ep, **last}, indent=2))
            mu_state = {"mu": mu.mu, "win": list(mu.win),
                        "last_update_ep": mu.last_update_ep,
                        "history": list(mu.history)}
            save_ckpt(out / "last.pt", args.algorithm, ag, cfg, ep, global_step,
                      updates, perm, ptr, rng, perm_rng, replay, ppo_buf, best,
                      reward.hist, mu_state, args.state_mode, state_dim, pred_sha,
                      args.mechanism)
    print("DONE", args.algorithm, flush=True)


if __name__ == "__main__":
    main()
