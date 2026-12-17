#!/usr/bin/env python3
"""P9-K8-B trainer: Success-Gated Latency Reward G_i = S_i*(1 - D_i/80000).

Dedicated implementation for DQN / SAC / TD3 from Episode 0, 5000 Episodes.
Keeps K7-D/K8-A configuration unchanged (159-d state, predictors, experts,
deployment, environment, success criteria, network, optimizer, lr schedule,
exploration, gamma=1, task order, seed=42). Refuses any checkpoint that is not
a K8-B checkpoint (never warm-starts from K6/K7/K8-A).
No dynamic eta, no historical SR denominator, no fixed weights, no extra
failure penalty or auxiliary reward.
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
K8B_ROOT = HERE.parent
P9K = HERE.parents[1]
REPO = K8B_ROOT.parents[4]
for p in [HERE, P9K / "scripts"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import k_common as kc                                 # noqa: E402
import train17c as base                               # noqa: E402
from pool17 import load_pool                          # noqa: E402
from train_p6 import epsilon                          # noqa: E402
from updates_p9 import (act_p9, make_agents_p9, dqn_update_p9,  # noqa: E402
                        sac_update_p9)
from k8b_common import (                                             # noqa: E402
    K8BReward, K8BReplay, K8BNStep, run_episode_k8b,
    buffer_add_transition, ref_k7d, ref_k8a_fixed, ref_k8b,
    D_UPPER_MS, FIXED_REF_ETA_MS,
)

SCHEDULE = 4000
TYPES = kc.TYPES
UPDATE_EVERY = 4
ALGOS = ["dqn", "sac", "td3"]


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32),
                np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def shares(env):
    ex = {k: 0 for k in TYPES}
    for i, v in enumerate(env.model_selection):
        ex[env.nodes[i]["model_type"]] += int(v)
    return ex, env.model_selection.astype(int).tolist()


def save_ckpt(path, algo, ag, cfg, ep, global_step, updates, perm, ptr, rng,
              perm_rng, replay, hist_sr, state_mode, state_dim, pred_sha,
              d_upper):
    d = {"p9": True, "p9k": True, "p9k7": False, "k8a": False, "k8b": True,
         "reward_family": "K8-B", "reward_mechanism": "K8-B-success-gated-latency",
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
         "d_upper_ms": float(d_upper),
         "state_mode": state_mode, "state_dim": int(state_dim),
         "predictor_sha": pred_sha,
         "replay": replay.state_dict()}
    tmp = path.with_name(path.name + ".tmp")
    torch.save(d, tmp)
    os.replace(tmp, path)


def load_ckpt(path, algo, ag):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not ck.get("k8b"):
        raise SystemExit("K8-B resume requires a K8-B checkpoint (k8b=True); "
                         "K6/K7/K8-A checkpoints cannot be used")
    if ck.get("algorithm") != algo:
        raise SystemExit("checkpoint algorithm mismatch")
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
        raise SystemExit(f"resume history episodes not contiguous 1..{start_ep}: n={len(eps)}")
    return rows, hist_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", choices=ALGOS, required=True)
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--resume", default="")
    ap.add_argument("--state-mode", choices=["pred"], default="pred")
    ap.add_argument("--d-upper-ms", type=float, default=D_UPPER_MS)
    ap.add_argument("--pool-version", default="stage14r")
    ap.add_argument("--norm-file",
                    default="/data/citynav_mec/features/normalization_statistics_stage14_retrain.json")
    ap.add_argument("--sac-alpha-init", type=float, default=3e-4)
    ap.add_argument("--sac-alpha-max", type=float, default=1e-3)
    ap.add_argument("--schedule", type=int, default=SCHEDULE)
    ap.add_argument("--tasks-file", default="")
    ap.add_argument("--orders-file", default="")
    ap.add_argument("--warmup", type=int, default=0, help="smoke override only")
    ap.add_argument("--batch", type=int, default=0, help="smoke override only")
    args = ap.parse_args()
    if abs(args.d_upper_ms - D_UPPER_MS) > 1e-9:
        raise SystemExit("K8-B requires d_upper=80000 ms")
    cfg = base.resolve_config(
        {"episodes": args.episodes, "seed": args.seed, "eval_every": 500},
        Path(REPO / "experiments/17_dual_objective_mec_association/stage17c/train_config.json"))
    cfg.update({"sac_alpha_init": args.sac_alpha_init, "sac_alpha_min": 1e-5,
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
    replay = K8BReplay(state_dim, base.N_ACT, int(cfg["replay_cap"]), args.seed,
                       d_upper=args.d_upper_ms)
    nstep = K8BNStep(5, replay) if args.algorithm == "dqn" else None
    rng = np.random.default_rng(args.seed)
    perm_rng = np.random.default_rng(args.seed)
    perm = np.zeros(round_size, dtype=np.int64)
    ptr = 0; global_step = 0; start_ep = 0; updates = 0
    reward = K8BReward(args.d_upper_ms, window=100, prior=20.0)
    pred_sha = dict(ctx.sha)
    formula = ("K8-B success-gated latency reward: G_i = S_i*(1 - D_i/80000); "
               "nonterminal r_t=-d_t/80000; terminal success +1 once; "
               "terminal failure +D_i/80000 compensation once (total failure reward 0); "
               "gamma=1; no dynamic eta, no historical-SR reward denominator, no fixed weights")
    p9k_cfg = {
        "base_reward": "K8-B success-gated latency reward (SR x success latency utility)",
        "mechanism": "K8-B-success-gated-latency", "reward_family": "K8-B",
        "reward_formula": formula, "d_upper_ms": float(args.d_upper_ms),
        "fixed_reference_eta_ms": FIXED_REF_ETA_MS,
        "k7d_reference_formula": "0.3*S + 0.7*(1 - D/80000)",
        "k8a_reference_formula": "(25000*S - D)/80000",
        "k8b_reference_formula": "S*(1 - D/80000)",
        "schedule": args.schedule, "state_mode": args.state_mode,
        "state_dim": state_dim, "constraint": "none; historical SR kept only as 159-d state channel",
        "predictor_sha": pred_sha, "extra_uav_ms": kc.EXTRA_UAV_MS,
        "extra_energy_j": kc.EXTRA_ENERGY_J,
        "replay_consistency": "fixed reward buffer stores delay_ms, r_latency, terminal_comp, success flag, done, reward; no dynamic recompute needed",
    }
    cfg["p9k"] = p9k_cfg
    cfg["p9d"] = {"state_dim": state_dim, "train_tasks": len(train_tasks),
                  "rounds": len(orders), "round_size": round_size,
                  "tasks_file": str(tasks_path), "orders_file": str(orders_path),
                  "tasks_sha256": tasks_sha, "orders_sha256": orders_sha}
    if args.resume:
        ck = load_ckpt(args.resume, args.algorithm, ag)
        if ck.get("state_mode") != args.state_mode or int(ck.get("state_dim", 0)) != state_dim:
            raise SystemExit("state_mode/state_dim mismatch on resume")
        if abs(float(ck.get("d_upper_ms", -1)) - args.d_upper_ms) > 1e-9:
            raise SystemExit("d_upper mismatch on resume")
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
        print(f"[resume] ep={start_ep} step={global_step} replay={replay.size}", flush=True)
    else:
        if any(out.iterdir()):
            raise SystemExit(f"fresh run requires empty out dir; {out} non-empty")
    rows_prev, hist_p = prepare_history_resume(out, start_ep, args.resume == "")
    (out / "effective_config.json").write_text(json.dumps({
        "algorithm": args.algorithm, "state_mode": args.state_mode,
        "mechanism": "K8-B-success-gated-latency", "reward_family": "K8-B",
        "reward_formula": formula, "state_dim": state_dim,
        "d_upper_ms": args.d_upper_ms, "episodes": args.episodes,
        "schedule": args.schedule, "train_tasks": len(train_tasks),
        "rounds": len(orders), "round_size": round_size, "seed": args.seed,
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
            if replay.size >= int(cfg["warmup"]) and global_step % UPDATE_EVERY == 0:
                if args.algorithm == "dqn":
                    last = dqn_update_p9(ag, replay, args.device, 1.0, cfg)
                elif args.algorithm == "sac":
                    last = sac_update_p9(ag, replay, args.device, 1.0, cfg)
                else:
                    last = base.update_offpolicy("td3", ag, replay, args.device,
                                                 1.0, global_step, cfg)
                updates += 1
            if last and any(isinstance(v, (int, float)) and not math.isfinite(float(v))
                            for v in last.values()):
                (out / "NUMERIC_FAILURE.json").write_text(json.dumps(
                    {"episode": ep, "step": global_step, "metrics": last}, indent=2))
                raise SystemExit("non-finite update; diagnostic saved")

        stats = run_episode_k8b(env, reward, args.algorithm, s, meta, percept,
                                _agent_fn, _next_state, on_transition=_on_transition,
                                nstep=nstep, replay=replay)
        ep_elapsed = time.time() - ep_t0
        ep_r = stats["ep_r"]
        r_lat_sum = stats["r_lat_sum"]
        s_term_sum = stats["success_terminal_reward_sum"]
        f_comp_sum = stats["failure_terminal_compensation_sum"]
        t_comp_sum = stats["terminal_compensation_sum"]
        reward.end_episode(env.success)
        if args.algorithm == "dqn":
            if len(nstep.buf) > 0:
                raise RuntimeError("n-step buffer not empty after episode terminal")
        D_now = float(env.cumulative_coll_latency_ms)
        success_now = bool(env.success)
        expected_return = (1.0 - D_now / args.d_upper_ms) if success_now else 0.0
        _comp = reward.components(D_now, success_now)
        if abs(ep_r - expected_return) > 1e-5:
            raise SystemExit(f"K8-B episode reward identity mismatch ep={ep}: {ep_r} vs {expected_return}")
        if abs(_comp["episode_return"] - expected_return) > 1e-9:
            raise SystemExit("K8-B components identity mismatch")
        if abs((r_lat_sum + s_term_sum + f_comp_sum) - ep_r) > 1e-8:
            raise SystemExit(f"K8-B step-sum identity mismatch ep={ep}: {r_lat_sum}+{s_term_sum}+{f_comp_sum} vs {ep_r}")
        if stats["terminal_events"] != 1:
            raise SystemExit(f"K8-B terminal event count !=1 ep={ep}: {stats['terminal_events']}")
        if abs(s_term_sum - (1.0 if success_now else 0.0)) > 1e-9:
            raise SystemExit(f"success terminal reward mismatch ep={ep}: {s_term_sum}")
        exp_fcomp = 0.0 if success_now else D_now / args.d_upper_ms
        if abs(f_comp_sum - exp_fcomp) > 1e-8:
            raise SystemExit(f"failure terminal compensation mismatch ep={ep}: {f_comp_sum} vs {exp_fcomp}")
        if abs((r_lat_sum + D_now / args.d_upper_ms)) > 1e-6:
            raise SystemExit(f"latency penalty sum mismatch ep={ep}: {r_lat_sum} vs {-D_now/args.d_upper_ms}")
        id_err = abs(ep_r - expected_return)
        max_identity_err = max(max_identity_err, id_err)
        ex, node_list = shares(env)
        svc = max(int(env.service_attempt_count), 1)
        k7d_ref = ref_k7d(success_now, D_now)
        k8a_ref = ref_k8a_fixed(success_now, D_now, FIXED_REF_ETA_MS)
        k8b_ref = ref_k8b(success_now, D_now)
        task_id = f"{task.get('map', 'unknown')}:{int(task['index'])}"
        rec = {
            "episode": ep, "task_id": task_id, "task_index": int(task["index"]),
            "round": int(round_cycle + 1), "order_round": int(round_idx + 1),
            "round_pos": int(round_pos),
            "reward": float(ep_r), "reward_actual": float(ep_r),
            "reward_k8b": float(ep_r), "g_base": float(ep_r),
            "k7d_reference_reward": float(k7d_ref), "reference_k7d": float(k7d_ref),
            "k8a_reference_reward": float(k8a_ref), "reference_k8a": float(k8a_ref),
            "k8b_reference_reward": float(k8b_ref), "reference_k8b": float(k8b_ref),
            "success": bool(success_now), "failure": env.failure,
            "steps": int(env.step_idx), "d_sum_ms": float(D_now),
            "mean_step_latency_ms": float(D_now) / svc,
            "service_count": int(env.service_attempt_count),
            "delay_penalty_sum": float(r_lat_sum),
            "cumulative_latency_penalty": float(r_lat_sum),
            "success_terminal_reward": float(s_term_sum),
            "failure_terminal_compensation": float(f_comp_sum),
            "terminal_compensation": float(t_comp_sum),
            "terminal_compensation_nonzero_count": int(stats["terminal_comp_nonzero_events"]),
            "terminal_events": int(stats["terminal_events"]),
            "reward_identity_expected": float(expected_return),
            "reward_identity_diff": float(ep_r - expected_return),
            "reward_mechanism": "K8-B-success-gated-latency",
            "reward_formula": formula,
            "sr_base": float(sr_base), "sr_hist_base": float(sr_base),
            "sr_est_start": float(sr_est_start),
            "sr_window": (float(np.mean(reward.hist)) if len(reward.hist) else None),
            "latency_regret_mean": float(np.mean(stats["regret"])) if stats["regret"] else None,
            "latency_min_mean": float(np.mean(stats["mins"])) if stats["mins"] else None,
            "buffered_reward_sum": float(stats["buffered_reward_sum"]),
            "n_learning_transitions": int(stats["n_transitions"]),
            "n_buffer_terminal": int(stats["n_buffer_terminal"]),
            "buffer_reward_matches_log": bool(
                abs(stats["buffered_reward_sum"] - ep_r) < 1e-5
                if stats["n_transitions"] > 0 else
                (stats["no_feasible_initial"] and abs(ep_r) < 1e-6)),
            "no_feasible_initial": bool(stats["no_feasible_initial"]),
            "no_feasible_after_action": bool(stats["no_feasible_after_action"]),
            "energy_j": float(env.cumulative_energy_j),
            "episode_time_sec": float(ep_elapsed),
            "d_upper_ms": float(args.d_upper_ms),
            "feasible_mean": float(np.mean(stats["feas_counts"])) if stats["feas_counts"] else None,
            "feasible_min": int(min(stats["feas_counts"])) if stats["feas_counts"] else None,
            "coverage_mean": float(np.mean(stats["cov_counts"])) if stats["cov_counts"] else None,
            "expert_selection": ex, "model_selection": node_list,
            "lr": float(next(v for k, v in ag.items()
                             if k.startswith("opt") and k != "opt_alpha").param_groups[0]["lr"]),
            "epsilon": float(epsilon(ep, args.schedule)) if args.algorithm in ("dqn", "td3") else None,
            "alpha": float(ag["log_alpha"].detach().exp()) if args.algorithm == "sac" else None,
            "effective_updates": int(updates), "global_step": int(global_step),
            "critic_updates": int(ag.get("critic_updates", 0)),
            "state_mode": args.state_mode, "state_dim": state_dim,
            "predictor_ms": kc.EXTRA_UAV_MS,
            **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
               for k, v in last.items()},
        }
        hist.write(json.dumps(rec) + "\n"); hist.flush()
        if ep % args.save_every == 0 or ep == args.episodes:
            save_ckpt(out / "last.pt", args.algorithm, ag, cfg, ep, global_step,
                      updates, perm, ptr, rng, perm_rng, replay, reward.hist,
                      args.state_mode, state_dim, pred_sha, args.d_upper_ms)
            (out / "training_state.json").write_text(json.dumps({
                "episode": ep, "global_step": global_step, "updates": updates,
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
    hist.close()
    (out / "DONE").write_text("ok\n")
    (out / "training_summary.json").write_text(json.dumps({
        "algorithm": args.algorithm, "episodes": args.episodes,
        "final_episode": args.episodes, "seed": args.seed,
        "state_mode": args.state_mode, "state_dim": state_dim,
        "reward_family": "K8-B",
        "mechanism": "K8-B-success-gated-latency",
        "max_reward_identity_diff": float(max_identity_err),
        "n_updates": int(updates),
    }, indent=2))
    print(f"DONE {args.algorithm} eps={args.episodes} max_identity_diff={max_identity_err}", flush=True)


if __name__ == "__main__":
    main()
