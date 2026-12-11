#!/usr/bin/env python3
"""P9-G revised trainer: DQN / PPO / SAC, reward a*S + b*(1-D/80000).

Linearly weighted absolute success + positive delay budget with D_upper
80000 ms, no clipping, gamma=1, five frozen Stage-14 retrained experts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
P9 = HERE.parent
REPO = P9.parents[3]
for p in [HERE, P9 / "rewards", P9 / "../p9_c3_stepwise_inverse_historical_sr/rewards",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17c",
          REPO / "experiments/17_dual_objective_mec_association/src",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p6",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p7"]:
    sys.path.insert(0, str(p))

import train17c as base  # noqa: E402
from reward_p9g_linear import (P9GLinearBudgetReward as P9GReward,  # noqa: E402
                               P9GGatedLinearBudgetReward as P9GGatedReward,
                               g_ref as compute_g_ref)
from pool17 import load_pool  # noqa: E402
from tasks_p6 import splits  # noqa: E402
from train_p6 import PPOBuffer, NStepReplay, epsilon  # noqa: E402
from updates_p9 import (act_p9, make_agents_p9, dqn_update_p9,
                        sac_update_p9, ppo_update_p9)  # noqa: E402

SCHEDULE = 4000
TYPES = ("small", "medium", "ts", "tm", "large")
UPDATE_EVERY = 4


def load_norm_file(path):
    """Load a Stage-14 normalisation JSON into env16's norm structure."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32),
                np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def state_s0(env, cfg, reward):
    v, meta = base.build_state17(env, cfg)
    return np.concatenate([v, np.asarray([env.cumulative_coll_latency_ms/10000.0,
                                           reward.sr_base], np.float32)]).astype(np.float32), meta


def shares(env):
    ex = {k: 0 for k in TYPES}
    for i, v in enumerate(env.model_selection):
        ex[env.nodes[i]["model_type"]] += int(v)
    return ex, env.model_selection.astype(int).tolist()


def finish_eval_row(env, task, reward, regret, n_reg):
    nodes, node_list = shares(env)
    svc = max(int(env.service_attempt_count), 1)
    return {"task_index": int(task["index"]), "success": bool(env.success),
            "failure": env.failure, "reward": float(reward),
            "steps": int(env.step_idx), "d_sum_ms": float(env.cumulative_coll_latency_ms),
            "service_count": int(env.service_attempt_count),
            "mean_step_latency_ms": float(env.cumulative_coll_latency_ms) / svc,
            "latency_regret_mean": float(np.mean(regret)) if regret else None,
            "latency_min_mean": None,  # filled by caller
            "expert_selection": nodes, "model_selection": node_list}


def evaluate(algo, ag, env, tasks, cfg, device, sr_base, argz=None):
    rows = []
    for t in tasks:
        env.start(t); reward = P9GReward(argz["reward_a"], argz["reward_b"],
                                     argz["d_upper_ms"], 100)
        reward.sr_base=float(sr_base); reward.d_prev=0.0
        s, meta = state_s0(env, cfg, reward); done = False; total = 0.0
        regret, mins = [], []
        while not done:
            a, _, _ = act_p9(algo, ag, s, meta["feasible_mec_mask"], device,
                             np.random.default_rng(0), 1, explore=False)
            if a is None:
                _, done, info = env.step(None)
            else:
                lat = np.asarray(meta["candidate_service_latency_ms"], np.float64)
                mask = np.asarray(meta["feasible_mec_mask"]) > 0.5
                if mask.any():
                    mn = float(lat[mask].min()); mins.append(mn)
                    regret.append(float(lat[a] - mn))
                _, done, info = env.step(a)
            r, _, _, _ = reward.step(env.cumulative_coll_latency_ms, done, env.success)
            total += r
            if not done:
                s, meta = state_s0(env, cfg, reward)
        row = finish_eval_row(env, t, total, regret, len(regret))
        row["latency_min_mean"] = float(np.mean(mins)) if mins else None
        row["g_ref"] = compute_g_ref(env.success, env.cumulative_coll_latency_ms)
        rows.append(row)
    succ = [r for r in rows if r["success"]]
    fail = [r for r in rows if not r["success"]]
    def mean(xs, k):
        v = [x[k] for x in xs if x[k] is not None]
        return float(np.mean(v)) if v else None
    agg = {"n": len(rows), "reward": float(np.mean([r["reward"] for r in rows])),
           "g_ref": float(np.mean([r["g_ref"] for r in rows])),
           "sr": float(np.mean([r["success"] for r in rows])),
           "delay_ms": float(np.mean([r["d_sum_ms"] for r in rows])),
           "steps": float(np.mean([r["steps"] for r in rows])),
           "success_delay_ms": mean(succ, "d_sum_ms"),
           "failure_delay_ms": mean(fail, "d_sum_ms"),
           "mean_step_latency_ms": mean(rows, "mean_step_latency_ms"),
           "service_count": float(np.mean([r["service_count"] for r in rows])),
           "latency_regret_mean": mean(rows, "latency_regret_mean"),
           "latency_min_mean": mean(rows, "latency_min_mean"),
           "failure_counts": {k: int(sum(r["failure"] == k for r in rows))
                              for k in sorted({r["failure"] for r in rows})}}
    return agg, rows


def save_ckpt(path, algo, ag, cfg, ep, global_step, updates, perm, ptr, rng,
              perm_rng, replay, ppo_buf, best, hist_sr):
    d = {"p9": True, "algorithm": algo, "episode": ep,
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
         "best": best, "hist_sr": list(hist_sr)}
    if replay is not None:
        d["replay"] = {"s": replay.s[:replay.size].copy(),
                       "m": replay.m[:replay.size].copy(),
                       "a": replay.a[:replay.size].copy(),
                       "r": replay.r[:replay.size].copy(),
                       "s2": replay.s2[:replay.size].copy(),
                       "m2": replay.m2[:replay.size].copy(),
                       "d": replay.d[:replay.size].copy(),
                       "size": replay.size, "ptr": replay.ptr,
                       "rng": replay.rng.bit_generator.state}
    if ppo_buf is not None:
        d["ppo_rows"] = list(ppo_buf.rows)
    torch.save(d, path)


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
    ap.add_argument("--algorithm", choices=["dqn", "ppo", "sac", "ddpg", "td3"], required=True)
    ap.add_argument("--episodes", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--resume", default="")
    ap.add_argument("--no-final-residual", action="store_true")
    ap.add_argument("--reward-a", type=float, default=0.2,
                    help="success weight a (P9-G1-A 0.2, P9-G1-B 0.364)")
    ap.add_argument("--reward-b", type=float, default=0.8,
                    help="delay-budget weight b = 1 - a")
    ap.add_argument("--reward-mode", choices=["linear", "gated"], default="linear",
                    help="linear = original a*S+b*(1-D/U); gated = S*[a+b(1-D/U)] with failure return 0")
    ap.add_argument("--d-upper-ms", type=float, default=80000.0,
                    help="theoretical cumulative delay upper bound (200 x 400 ms)")
    ap.add_argument("--pool-version", default="stage14r",
                    help="expert pool manifest version (stage14r = 2026-12 retrain)")
    ap.add_argument("--norm-file",
                    default="/data/citynav_mec/features/normalization_statistics_stage14_retrain.json")
    ap.add_argument("--sac-alpha-init", type=float, default=3e-4)
    ap.add_argument("--sac-alpha-max", type=float, default=1e-3)
    ap.add_argument("--d0-ms", type=float, default=1000.0)
    ap.add_argument("--schedule", type=int, default=SCHEDULE,
                    help="LR/epsilon decay horizon in episodes (default 4000)")
    ap.add_argument("--tasks-file", default="",
                    help="task list JSON (default: p9_g train1000_tasks.json)")
    ap.add_argument("--orders-file", default="",
                    help="round orders JSON (default: p9_g round_orders.json, 4x1000)")
    args = ap.parse_args()
    cfg = base.resolve_config({"episodes": args.episodes, "seed": args.seed,
                               "eval_every": args.eval_every},
                              Path(REPO / "experiments/17_dual_objective_mec_association/stage17c/train_config.json"))
    cfg.update({"ppo_minibatch": 128, "ppo_entropy": 0.001,
                "ppo_target_kl": 0.02, "ppo_gae_lambda": 0.99,
                "sac_alpha_init": args.sac_alpha_init, "sac_alpha_min": 1e-5,
                "sac_alpha_max": args.sac_alpha_max, "sac_eta": 0.5, "sac_auto_alpha": True,
                "target_sync_steps": 200, "update_every": UPDATE_EVERY})
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if abs(args.reward_a + args.reward_b - 1.0) > 1e-9:
        raise SystemExit("reward_a + reward_b must equal 1")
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
    assert len(train_tasks) == round_size, (len(train_tasks), round_size)
    assert len(orders) >= 1 and all(len(o) == round_size for o in orders)
    tasks_sha = hashlib.sha256(tasks_path.read_bytes()).hexdigest()
    orders_sha = hashlib.sha256(orders_path.read_bytes()).hexdigest()
    dep_file = os.environ.get("MEC_POSITIONS_FILE", "")
    dep_sha = (hashlib.sha256(Path(dep_file).read_bytes()).hexdigest()
               if dep_file else "")
    env = base.EpisodeEnv17(base.build_deployment_by_map(), args.device,
                            pool.models, load_norm_file(args.norm_file), env_cfg,
                            flops_map=pool.flops, state_e2e_from_pool=True,
                            step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ag = make_agents_p9(args.algorithm, args.device, cfg, 129)
    replay = base.Replay17(129, base.N_ACT, int(cfg["replay_cap"]), args.seed)
    nstep = NStepReplay(5, replay) if args.algorithm == "dqn" else None
    ppo_buf = PPOBuffer() if args.algorithm == "ppo" else None
    rng = np.random.default_rng(args.seed)
    perm_rng = np.random.default_rng(args.seed)
    perm = np.zeros(round_size, dtype=np.int64)
    ptr = 0; global_step = 0; start_ep = 0; updates = 0; best = None
    cfg["p9g"] = {"reward_a": args.reward_a, "reward_b": args.reward_b,
                   "d_upper_ms": args.d_upper_ms,
                   "reward_mode": args.reward_mode, "schedule": args.schedule,
                   "formula": ("a*S + b*(1-D/D_upper)" if args.reward_mode == "linear"
                               else "S*[a + b*(1-D/D_upper)], failure=0")}
    cfg["p9d"] = {"reward_a": args.reward_a, "reward_b": args.reward_b,
                  "d_upper_ms": args.d_upper_ms, "d0_ms": args.d0_ms,
                  "state_dim": 129, "train_tasks": len(train_tasks),
                  "rounds": len(orders), "round_size": round_size,
                  "tasks_file": str(tasks_path), "orders_file": str(orders_path),
                  "tasks_sha256": tasks_sha, "orders_sha256": orders_sha,
                  "deployment_file": dep_file or None,
                  "deployment_sha256": dep_sha or None}
    RewardCls = P9GReward if args.reward_mode == "linear" else P9GGatedReward
    reward = RewardCls(args.reward_a, args.reward_b, args.d_upper_ms, 100)
    if args.resume:
        ck = load_ckpt(args.resume, args.algorithm, ag)
        old = ck.get("config", {}).get("p9g", {})
        for k, v in (("reward_a", args.reward_a), ("reward_b", args.reward_b),
                     ("d_upper_ms", args.d_upper_ms)):
            if old.get(k) is not None and abs(float(old[k]) - float(v)) > 1e-12:
                raise SystemExit(f"{k} mismatch: checkpoint {old[k]} vs {v}")
        if old.get("reward_mode") is not None and old["reward_mode"] != args.reward_mode:
            raise SystemExit(f"reward_mode mismatch: checkpoint {old['reward_mode']} vs {args.reward_mode}")
        if old.get("schedule") is not None and int(old["schedule"]) != args.schedule:
            raise SystemExit(f"schedule mismatch: checkpoint {old['schedule']} vs {args.schedule}")
        oldd = ck.get("config", {}).get("p9d", {})
        for k, v in (("tasks_sha256", tasks_sha), ("orders_sha256", orders_sha)):
            if oldd.get(k) is not None and oldd[k] != v:
                raise SystemExit(f"{k} mismatch: checkpoint {oldd[k]} vs {v}")
        if oldd.get("deployment_sha256") and dep_sha and oldd["deployment_sha256"] != dep_sha:
            raise SystemExit("deployment_sha256 mismatch: checkpoint "
                             f"{oldd['deployment_sha256']} vs {dep_sha}")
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
        if "replay" in ck:
            rp = ck["replay"]; n = rp["size"]
            replay.s[:n] = rp["s"]; replay.m[:n] = rp["m"]; replay.a[:n] = rp["a"]
            replay.r[:n] = rp["r"]; replay.s2[:n] = rp["s2"]; replay.m2[:n] = rp["m2"]
            replay.d[:n] = rp["d"]; replay.size = n; replay.ptr = rp["ptr"]
            replay.rng.bit_generator.state = rp["rng"]
        if ppo_buf is not None:
            ppo_buf.rows = list(ck.get("ppo_rows", []))
        reward.hist.clear(); reward.hist.extend(ck.get("hist_sr", []))
        print(f"[resume] ep={start_ep} step={global_step} updates={updates}", flush=True)
    (out / "effective_config.json").write_text(json.dumps(
        {"algorithm": args.algorithm, "reward_mode": "p9g_linear_budget",
         "reward_a": args.reward_a, "reward_b": args.reward_b,
         "d_upper_ms": args.d_upper_ms, "reward_mode": args.reward_mode,
         "d0_ms": args.d0_ms,
         "state_dim": 129, "coverage_m": 500.0,
         "sac_alpha_init": args.sac_alpha_init, "sac_alpha_max": args.sac_alpha_max,
         "hist_sr_window": 100,
         "episodes": args.episodes, "schedule": args.schedule,
         "train_tasks": len(train_tasks), "rounds": len(orders),
         "round_size": round_size, "seed": args.seed,
         "tasks_file": str(tasks_path), "orders_file": str(orders_path),
         "tasks_sha256": tasks_sha, "orders_sha256": orders_sha,
         "deployment_file": dep_file or None,
         "deployment_sha256": dep_sha or None,
         "save_every": args.save_every, "config": cfg}, indent=2, default=str))
    hist = (out / "history.jsonl").open("a")
    for ep in range(start_ep + 1, args.episodes + 1):
        frac = min((ep - 1) / (args.schedule - 1), 1.0)  # hold final LR after the schedule horizon
        lo = 1e-4 if args.algorithm == "dqn" else 3e-4
        hi = 3e-5 if args.algorithm == "dqn" else 1e-4
        for key, opt in ag.items():
            if key.startswith("opt") and key != "opt_alpha":
                for g in opt.param_groups:
                    g["lr"] = lo + (hi - lo) * frac
        round_cycle = (ep - 1) // round_size  # absolute round; cycles orders when extending
        round_idx = round_cycle % len(orders)
        round_pos = (ep - 1) % round_size
        task = train_tasks[int(orders[round_idx][round_pos])]
        ptr = round_pos + 1
        env.start(task); sr_base = reward.begin_episode()
        s, meta = state_s0(env, env_cfg, reward)
        done, ep_r = False, 0.0
        feas_counts, cov_counts, prev_feas = [], [], None
        feas_changes = 0
        r_lat_sum, r_sr_sum, terminal_sum = 0.0, 0.0, 0.0
        regret, mins = [], []
        last = {}
        while not done:
            fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
            fm_tuple = tuple(np.flatnonzero(fm).tolist())
            if prev_feas is not None and fm_tuple != prev_feas:
                feas_changes += 1
            prev_feas = fm_tuple
            feas_counts.append(int(fm.sum()))
            cov_counts.append(int(np.asarray(meta["coverage_valid_mask"]).sum()))
            a, logp, val = act_p9(args.algorithm, ag, s, meta["feasible_mec_mask"],
                                  args.device, rng, ep)
            if a is None:
                _, done, info = env.step(None)
                r, rl, rs, term = reward.step(env.cumulative_coll_latency_ms, done, env.success)
                ep_r += r; r_lat_sum += rl; r_sr_sum += rs; terminal_sum += term
                break
            lat = np.asarray(meta["candidate_service_latency_ms"], np.float64)
            mask = np.asarray(meta["feasible_mec_mask"]) > 0.5
            if mask.any():
                mn = float(lat[mask].min()); mins.append(mn)
                regret.append(float(lat[a] - mn))
            _, done, info = env.step(a)
            r, rl, rs, term = reward.step(env.cumulative_coll_latency_ms, done, env.success)
            ep_r += r; r_lat_sum += rl; r_sr_sum += rs; terminal_sum += term
            s2, meta2 = state_s0(env, env_cfg, reward)
            if args.algorithm == "dqn":
                nstep.add(s, meta["feasible_mec_mask"], a, r, bool(done),
                          s2, meta2["feasible_mec_mask"])
            elif args.algorithm == "ppo":
                ppo_buf.add(s, meta["feasible_mec_mask"], a, r, bool(done), False,
                            logp, val, s2, meta2["feasible_mec_mask"])
            else:
                replay.add(s, meta["feasible_mec_mask"], a, r, s2,
                           meta2["feasible_mec_mask"], 1.0 if done else 0.0)
            s, meta = s2, meta2
            global_step += 1
            if args.algorithm in ("dqn", "sac", "ddpg", "td3") and replay.size >= int(cfg["warmup"]) \
                    and global_step % UPDATE_EVERY == 0:
                if args.algorithm == "dqn":
                    last = dqn_update_p9(ag, replay, args.device, 1.0, cfg)
                elif args.algorithm == "sac":
                    last = sac_update_p9(ag, replay, args.device, 1.0, cfg)
                else:
                    last = base.update_offpolicy(args.algorithm, ag, replay, args.device,
                                                 1.0, global_step, cfg)
                updates += 1
            elif args.algorithm == "ppo" and len(ppo_buf) >= 2048:
                last = ppo_update_p9(ag, ppo_buf, args.device, cfg, 1.0,
                                     float(cfg.get("ppo_gae_lambda", 0.99)))
                updates += 1
            if last and any(isinstance(v, (int, float)) and not math.isfinite(float(v))
                            for v in last.values()):
                (out / "NUMERIC_FAILURE.json").write_text(json.dumps(
                    {"episode": ep, "step": global_step, "metrics": last}, indent=2))
                raise SystemExit("non-finite update; diagnostic saved")
        reward.end_episode(env.success)
        if args.algorithm == "dqn":
            nstep.flush(terminal=True)
        ex, node_list = shares(env)
        svc = max(int(env.service_attempt_count), 1)
        rec = {"episode": ep, "round": int(round_cycle + 1),
               "order_round": int(round_idx + 1),
               "round_pos": int(round_pos), "task_index": int(task["index"]),
               "reward": ep_r, "success": bool(env.success),
               "failure": env.failure, "steps": int(env.step_idx),
               "d_sum_ms": float(env.cumulative_coll_latency_ms),
               "mean_step_latency_ms": float(env.cumulative_coll_latency_ms) / svc,
               "service_count": int(env.service_attempt_count),
               "latency_regret_mean": float(np.mean(regret)) if regret else None,
               "latency_min_mean": float(np.mean(mins)) if mins else None,
               "sr_hist_base": float(sr_base), "r_lat_sum": float(r_lat_sum),
               "r_success_sum": float(r_sr_sum),
               "success_reward": float(r_sr_sum),
               "delay_budget_reward": float(reward.F(env.cumulative_coll_latency_ms)),
               "delay_sub_reward": float(args.reward_b * (1.0 - env.cumulative_coll_latency_ms / args.d_upper_ms)),
               "success_sub_reward": float(args.reward_a * (1.0 if env.success else 0.0)),
               "e2e_ms_success": (float(env.cumulative_coll_latency_ms) if env.success else None),
               "latency_delta_sum": float(r_lat_sum),
               "terminal_reward": float(terminal_sum),
               "d_upper_ms": float(args.d_upper_ms),
               "reward_a": float(args.reward_a),
               "reward_b": float(args.reward_b),
               "g_ref": compute_g_ref(env.success, env.cumulative_coll_latency_ms),
               "reward_ref": (1.0 if env.success else 0.0) + 10000.0/(env.cumulative_coll_latency_ms+1000.0),
               "feasible_mean": float(np.mean(feas_counts)) if feas_counts else None,
               "feasible_min": int(min(feas_counts)) if feas_counts else None,
               "coverage_mean": float(np.mean(cov_counts)) if cov_counts else None,
               "all10_frac": float(np.mean([x == 10 for x in feas_counts])) if feas_counts else None,
               "none_feasible_frac": float(np.mean([x == 0 for x in feas_counts])) if feas_counts else None,
               "feasible_set_changes": int(feas_changes),
               "expert_selection": ex, "model_selection": node_list,
               "lr": float(next(v for k, v in ag.items()
                                if k.startswith("opt") and k != "opt_alpha").param_groups[0]["lr"]),
               "epsilon": epsilon(ep, args.schedule) if args.algorithm in ("dqn","ddpg","td3") else None,
               "effective_updates": updates,
               "target_updates": int(ag.get("critic_updates", 0)) // int(cfg["target_sync_steps"])
               if args.algorithm == "dqn" else None,
               **last}
        hist.write(json.dumps(rec) + "\n"); hist.flush()
        if ep % args.save_every == 0:
            save_ckpt(out / "last.pt", args.algorithm, ag, cfg, ep, global_step,
                      updates, perm, ptr, rng, perm_rng, replay, ppo_buf, best, reward.hist)
            (out / "training_state.json").write_text(json.dumps(
                {"episode": ep, "global_step": global_step, "updates": updates,
                 "critic_updates": int(ag.get("critic_updates", 0)),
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
            (out / "final_residual_update.json").write_text(
                json.dumps({"episode": ep, **last}, indent=2))
            save_ckpt(out / "last.pt", args.algorithm, ag, cfg, ep, global_step,
                      updates, perm, ptr, rng, perm_rng, replay, ppo_buf, best, reward.hist)
    print("DONE", args.algorithm, flush=True)


if __name__ == "__main__":
    main()
