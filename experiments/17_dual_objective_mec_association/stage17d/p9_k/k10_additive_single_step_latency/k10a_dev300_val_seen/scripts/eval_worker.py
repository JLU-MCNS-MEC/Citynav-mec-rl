#!/usr/bin/env python3
"""Independent continuous non-sharded K10-A closed-loop evaluation worker.

One process evaluates exactly one (split, strategy/algorithm, checkpoint) job
from task 0 to N-1 in manifest order.  No task sharding inside a checkpoint.
Historical-SR window is independent per job/checkpoint: empty start, last 100
previous successes with Beta prior (mean .5, weight 20), fixed during a task,
updated only after task termination.  K10-A reward is called directly from the
audited k10_common.K10Reward / ref_k10a implementation.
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
from k10a_common import *  # noqa: E402,F403
from k10a_fixed_policy import choose_fixed_policy, load_sr_prior  # noqa: E402
import k_common as kc  # noqa: E402
import train17c as base  # noqa: E402
from pool17 import load_pool  # noqa: E402
from updates_p9 import act_p9, make_agents_p9  # noqa: E402

os.environ.setdefault("MEC_POSITIONS_FILE", str(DEPLOYMENT_FILE))


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32), np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


def build_agent(algo, ck, device):
    cfg = ck["config"]
    ag = make_agents_p9(algo, device, cfg, int(ck["state_dim"]))
    for k, v in ck["policy"].items():
        if k == "log_alpha":
            with torch.no_grad():
                ag["log_alpha"].copy_(v.to(ag["log_alpha"].device))
        elif k in ag:
            ag[k].load_state_dict(v)
    for k, v in ag.items():
        if isinstance(v, torch.nn.Module):
            v.eval()
            for p in v.parameters():
                p.requires_grad_(False)
    return ag


def make_env(device):
    pool = load_pool(POOL_VERSION, device)
    env_cfg = base.load_config(str(ENV_CONFIG_PATH))
    env = kc.K2Env(base.build_deployment_by_map(), device, pool.models,
                   load_norm_file(NORM_FILE), env_cfg, flops_map=pool.flops,
                   state_e2e_from_pool=True, step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ctx = kc.PredictorCtx(device, pool)
    return pool, env_cfg, env, ctx


def expert_counts(env):
    from k_common import TYPES
    ex = {k: 0 for k in TYPES}
    for i, v in enumerate(env.model_selection):
        ex[env.nodes[i]["model_type"]] += int(v)
    return ex


def make_state(env, env_cfg, reward, percept, ctx):
    s, meta = kc.build_state(env, env_cfg, reward, percept, ctx, "pred")
    if s.shape[0] != 159:
        raise RuntimeError(f"expected 159-d state, got {s.shape}")
    return s, meta


def eval_one_task_drl(env, env_cfg, reward, ctx, ag, algo, device, task, rng):
    env.start(task)
    env.clear_cache()
    sr_base = reward.begin_episode()
    hist_before = float(reward.history_sr_raw)
    hist_clipped_before = float(reward.history_sr_clipped)
    hist_len_before = int(reward.history_len)
    percept = env.perceive()
    s, meta = make_state(env, env_cfg, reward, percept, ctx)
    env.prepare(percept)
    ep_r = 0.0
    r_lat_sum = 0.0
    term_sum = 0.0
    terminal_events = 0
    n_service_events = 0
    no_feasible_events = 0
    no_feasible_initial = False
    no_feasible_after_action = False
    while True:
        fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
        if fm.any():
            a, _logp, _val = act_p9(algo, ag, s, meta["feasible_mec_mask"], device,
                                    rng, 1, explore=False)
            if a is not None and not bool(fm[int(a)]):
                raise RuntimeError(f"agent selected infeasible action {a}")
        else:
            a = None
        if a is None:
            no_feasible_events += 1
            t_b = int(env.completed_inference_count)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms)
            n_svc = int(env.completed_inference_count)
            if n_svc != t_b:
                raise RuntimeError("completed_inference_count changed on None step")
            r, rl, term, _c_new = reward.step(new_d, n_svc, True, bool(env.success))
            ep_r += r
            r_lat_sum += rl
            term_sum += term
            terminal_events += 1
            if n_service_events == 0:
                no_feasible_initial = True
            else:
                no_feasible_after_action = True
            break
        env.prepare(percept)
        prev_d = float(env.cumulative_coll_latency_ms)
        prev_t = int(env.completed_inference_count)
        _rew, done_env, _info = env.step(int(a))
        new_d = float(env.cumulative_coll_latency_ms)
        new_t = int(env.completed_inference_count)
        if new_t != prev_t + 1:
            raise RuntimeError(f"valid MEC action did not increment service count: {prev_t}->{new_t}")
        n_service_events += 1
        r, rl, term, _c_new = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        ep_r += r
        r_lat_sum += rl
        term_sum += term
        if done_env:
            terminal_events += 1
            break
        env.clear_cache()
        percept2 = env.perceive()
        s2, meta2 = make_state(env, env_cfg, reward, percept2, ctx)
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
            ep_r += r2
            r_lat_sum += rl2
            term_sum += term2
            terminal_events += 1
            break
        s, meta, percept = s2, meta2, percept2
    if not bool(env.done):
        raise RuntimeError("episode loop ended without env.done")
    D = float(env.cumulative_coll_latency_ms)
    T = int(env.completed_inference_count)
    success = bool(env.success)
    if T != n_service_events:
        raise RuntimeError(f"valid service count mismatch: env={T} events={n_service_events}")
    comp = reward.components(D, T, success)
    formula = float(k10a_reward_value(success, D, T))
    if abs(float(comp["training_reward"]) - formula) > 1e-12:
        raise RuntimeError(f"K10Reward.components != ref_k10a: {comp['training_reward']} vs {formula}")
    if abs(ep_r - formula) > TOL_REWARD:
        raise RuntimeError(f"episode reward identity mismatch: {ep_r} vs {formula}")
    if abs((r_lat_sum + term_sum) - ep_r) > 1e-8:
        raise RuntimeError(f"step reward sum mismatch: {r_lat_sum + term_sum} vs {ep_r}")
    if terminal_events != 1:
        raise RuntimeError(f"terminal_events != 1: {terminal_events}")
    if T == 0 and abs(ep_r) > 1e-12:
        raise RuntimeError(f"zero-service reward nonzero: {ep_r}")
    # History update strictly AFTER current task terminal settlement.
    reward.end_episode(success)
    hist_after = float(sr_estimate(reward.hist)[0])
    avg_L = (D / T) if T > 0 else None
    ex = expert_counts(env)
    failure = env.failure
    term_reason = env.terminated_reason or failure or ("success" if success else "unknown")
    return {
        "success": success,
        "failure": failure,
        "termination_reason": term_reason,
        "navigation_steps": int(env.step_idx),
        "service_attempt_count": int(env.service_attempt_count),
        "valid_mec_service_count": int(T),
        "cumulative_e2e_ms": float(D),
        "avg_single_step_latency_ms": avg_L,
        "actual_episode_reward": float(ep_r),
        "formula_episode_reward": float(comp["training_reward"]),
        "sum_step_rewards": float(r_lat_sum + term_sum),
        "reward_identity_error": float(abs(ep_r - formula)),
        "history_sr_before": float(sr_base),
        "history_sr_clipped_before": float(hist_clipped_before),
        "history_sr_after": float(hist_after),
        "history_len_before": int(hist_len_before),
        "history_len_after": int(len(reward.hist)),
        "no_feasible_mec_count": int(no_feasible_events),
        "no_feasible_initial": bool(no_feasible_initial),
        "no_feasible_after_action": bool(no_feasible_after_action),
        "expert_selection_counts": ex,
        "zero_service_task": bool(T == 0),
    }


def eval_one_task_fixed(env, env_cfg, reward, policy, prior_values, task, seed=42):
    """Exact K7-D-SR fixed policy loop with K10-A reward accounting (fallback)."""
    env.start(task)
    sr_base = reward.begin_episode()
    hist_before = float(reward.history_sr_raw)
    hist_clipped_before = float(reward.history_sr_clipped)
    hist_len_before = int(reward.history_len)
    ep_r = 0.0
    r_lat_sum = 0.0
    term_sum = 0.0
    terminal_events = 0
    n_service_events = 0
    no_feasible_events = 0
    decision_step = 0
    while not bool(env.done):
        rows = env.candidate_table()
        feas = [i for i, r in enumerate(rows) if r["feasible"]]
        if not feas:
            no_feasible_events += 1
        a = choose_fixed_policy(rows, feas, policy, prior_values=prior_values,
                                seed=seed, task_id=task["episode_id"],
                                decision_step=decision_step)
        decision_step += 1
        if a is None:
            t_b = int(env.completed_inference_count)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms)
            n_svc = int(env.completed_inference_count)
            if n_svc != t_b:
                raise RuntimeError("completed_inference_count changed on None step")
            r, rl, term, _c = reward.step(new_d, n_svc, True, bool(env.success))
            ep_r += r; r_lat_sum += rl; term_sum += term; terminal_events += 1
            break
        prev_t = int(env.completed_inference_count)
        _rew, done_env, _info = env.step(int(a))
        new_d = float(env.cumulative_coll_latency_ms)
        new_t = int(env.completed_inference_count)
        if new_t != prev_t + 1:
            raise RuntimeError("valid MEC action did not increment service count")
        n_service_events += 1
        r, rl, term, _c = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        ep_r += r; r_lat_sum += rl; term_sum += term
        if done_env:
            terminal_events += 1
            break
    if not bool(env.done):
        raise RuntimeError("fixed episode loop ended without env.done")
    D = float(env.cumulative_coll_latency_ms)
    T = int(env.completed_inference_count)
    success = bool(env.success)
    if T != n_service_events:
        raise RuntimeError(f"valid service count mismatch: {T} vs {n_service_events}")
    comp = reward.components(D, T, success)
    formula = float(k10a_reward_value(success, D, T))
    if abs(ep_r - formula) > TOL_REWARD:
        raise RuntimeError(f"episode reward identity mismatch: {ep_r} vs {formula}")
    if abs((r_lat_sum + term_sum) - ep_r) > 1e-8:
        raise RuntimeError("step reward sum mismatch")
    if terminal_events != 1:
        raise RuntimeError(f"terminal_events != 1: {terminal_events}")
    reward.end_episode(success)
    hist_after = float(sr_estimate(reward.hist)[0])
    avg_L = (D / T) if T > 0 else None
    ex = expert_counts(env)
    failure = env.failure
    return {
        "success": success,
        "failure": failure,
        "termination_reason": env.terminated_reason or failure or ("success" if success else "unknown"),
        "navigation_steps": int(env.step_idx),
        "service_attempt_count": int(env.service_attempt_count),
        "valid_mec_service_count": int(T),
        "cumulative_e2e_ms": float(D),
        "avg_single_step_latency_ms": avg_L,
        "actual_episode_reward": float(ep_r),
        "formula_episode_reward": float(comp["training_reward"]),
        "sum_step_rewards": float(r_lat_sum + term_sum),
        "reward_identity_error": float(abs(ep_r - formula)),
        "history_sr_before": float(sr_base),
        "history_sr_clipped_before": float(hist_clipped_before),
        "history_sr_after": float(hist_after),
        "history_len_before": int(hist_len_before),
        "history_len_after": int(len(reward.hist)),
        "no_feasible_mec_count": int(no_feasible_events),
        "no_feasible_initial": bool(no_feasible_events > 0 and n_service_events == 0),
        "no_feasible_after_action": bool(no_feasible_events > 0 and n_service_events > 0),
        "expert_selection_counts": ex,
        "zero_service_task": bool(T == 0),
    }


def normalize_existing_row(r, oi, tasks, strategy_name, algorithm, ep, sha):
    """Validate resumed row identity and history sequence (strict)."""
    t = tasks[oi]
    if int(r.get("order_idx", -1)) != oi:
        raise ValueError(f"journal row {oi} order_idx mismatch")
    if str(r.get("task_id")) != t["episode_id"] or int(r.get("task_index", -1)) != int(t["index"]):
        raise ValueError(f"journal row {oi} task identity mismatch")
    if r.get("strategy_name") != strategy_name:
        raise ValueError(f"journal row {oi} strategy mismatch")
    if (r.get("algorithm") or "") != (algorithm or ""):
        raise ValueError(f"journal row {oi} algorithm mismatch")
    if ep is not None and r.get("checkpoint_episode") != ep:
        raise ValueError(f"journal row {oi} episode mismatch")
    if sha is not None and r.get("checkpoint_sha256") != sha:
        raise ValueError(f"journal row {oi} checkpoint sha mismatch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev300", "val_seen"], required=True)
    ap.add_argument("--strategy", required=True,
                    help="dqn/ddpg/td3/sac/ppo or min_latency/max_quality_sr/weighted05_sr")
    ap.add_argument("--episode", type=int, default=None)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--checkpoint-sha256", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--job-id", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tasks", type=int, default=0,
                    help="smoke only; formal jobs must leave 0 (all tasks)")
    args = ap.parse_args()

    split = args.split
    strategy = args.strategy
    is_fixed = strategy in FIXED_KEYS
    if is_fixed:
        algorithm = ""
        strategy_name = FIXED_DISPLAY[strategy]
        ep = None
        ck_path = None
        ck_sha = None
    else:
        if strategy not in ALGOS:
            raise SystemExit(f"unknown strategy {strategy}")
        algorithm = strategy
        strategy_name = ALGO_DISPLAY[strategy]
        if args.episode is None:
            raise SystemExit("--episode required for DRL")
        ep = int(args.episode)
        ck_path = Path(args.checkpoint) if args.checkpoint else checkpoint_path(algorithm, ep)
        ck_sha = verify_checkpoint_sha(ck_path, args.checkpoint_sha256 or None)
    tasks, _mpath, manifest_sha, ids_sha = load_tasks(split)
    n_expected = len(tasks)
    if args.max_tasks:
        tasks = tasks[:args.max_tasks]
        n_expected = len(tasks)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lockf = open(out / "worker.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"ANOTHER WORKER HOLDS LOCK {out}", flush=True)
        return 3
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    jp = out / "journal.jsonl"
    state_p = out / "state.json"
    done_p = out / "DONE"
    if done_p.exists() and not args.max_tasks:
        rows = read_journal(jp)
        aud = audit_rows(rows, tasks, split, checkpoint_episode=ep, checkpoint_sha256=ck_sha)
        if aud["audit_pass"]:
            print(f"ALREADY_DONE {job_id_str(args.job_id, split, strategy, ep)} n={len(rows)}", flush=True)
            return 0
        done_p.unlink()

    rows = read_journal(jp, drop_partial=True)
    if len(rows) > len(tasks):
        raise SystemExit(f"journal rows {len(rows)} > tasks {len(tasks)}")
    hist = deque(maxlen=HIST_WINDOW)
    for i, r in enumerate(rows):
        normalize_existing_row(r, i, tasks, strategy_name, algorithm, ep, ck_sha)
        if not bool(r["success"]) and int(r["valid_mec_service_count"]) <= 0 and abs(float(r["actual_episode_reward"])) > 1e-10:
            raise SystemExit(f"invalid prior zero-service row {i}")
        exp_before = float(sr_estimate(hist)[0])
        if abs(float(r.get("history_sr_before", exp_before)) - exp_before) > 1e-9:
            raise SystemExit(f"prior history_sr_before mismatch at row {i}")
        hist.append(1 if bool(r["success"]) else 0)
        exp_after = float(sr_estimate(hist)[0])
        if abs(float(r.get("history_sr_after", exp_after)) - exp_after) > 1e-9:
            raise SystemExit(f"prior history_sr_after mismatch at row {i}")
    start = len(rows)
    if start == len(tasks):
        aud = audit_rows(rows, tasks, split, checkpoint_episode=ep, checkpoint_sha256=ck_sha)
        if not aud["audit_pass"]:
            raise SystemExit(f"complete journal failed audit: {aud['errors']}")
        write_json_atomic(out / "complete.json", {
            "job_id": args.job_id, "split": split, "strategy": strategy,
            "strategy_name": strategy_name, "algorithm": algorithm or None,
            "checkpoint_episode": ep, "checkpoint_sha256": ck_sha,
            "n_rows": len(rows), "audit_pass": True, "metrics": aud["metrics"],
            "finished_at": now_bjt(),
        })
        done_p.write_text("ok\n")
        print(f"ALREADY_COMPLETE {args.job_id} n={len(rows)}", flush=True)
        return 0

    meta = {
        "job_id": args.job_id, "split": split, "strategy": strategy,
        "strategy_name": strategy_name, "algorithm": algorithm or None,
        "checkpoint_episode": ep, "checkpoint_path": str(ck_path) if ck_path else None,
        "checkpoint_sha256": ck_sha, "device": args.device, "seed": args.seed,
        "manifest_sha256": manifest_sha, "task_ids_sha256": ids_sha,
        "n_tasks_expected": len(tasks), "max_tasks_smoke": args.max_tasks or None,
        "reward": {"config_name": "K10-A", "alpha": K10A_ALPHA, "beta": K10A_BETA,
                   "lambda_hist": 0.0, "d_ref_ms": K10A_D_REF_MS, "gamma": K10A_GAMMA},
        "started_or_resumed_at": now_bjt(),
    }
    run_meta_p = out / "run_meta.json"
    if not run_meta_p.exists():
        write_json_atomic(run_meta_p, meta)
    else:
        old = json.loads(run_meta_p.read_text())
        for k in ("split", "strategy", "checkpoint_sha256", "n_tasks_expected"):
            if str(old.get(k)) != str(meta.get(k)):
                raise SystemExit(f"run_meta mismatch {k}: {old.get(k)} vs {meta.get(k)}")

    # Load GPU models/environment.
    t0 = time.time()
    pool, env_cfg, env, ctx = make_env(args.device)
    ag = None
    prior_values = None
    if not is_fixed:
        ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
        if ck.get("config_name") != "K10-A" or ck.get("experiment") != "K10-A":
            raise SystemExit("checkpoint is not K10-A")
        if ck.get("predictor_sha") != ctx.sha:
            raise SystemExit(f"predictor SHA mismatch: {ck.get('predictor_sha')} vs {ctx.sha}")
        ag = build_agent(algorithm, ck, args.device)
        del ck
        torch.cuda.empty_cache()
    elif args.strategy in ("max_quality_sr", "weighted05_sr"):
        _p, _d, prior_values = load_sr_prior(EXPERT_PRIOR_PATH)

    reward = make_fresh_k10a_reward()
    reward.hist.clear()
    reward.hist.extend(list(hist))
    print(f"WORKER_START job={args.job_id} split={split} strategy={strategy_name} ep={ep} "
          f"start={start}/{len(tasks)} device={args.device} load_sec={time.time()-t0:.1f}", flush=True)
    tloop = time.time()
    n_new = 0
    with open(jp, "a", encoding="utf-8") as jf:
        for oi in range(start, len(tasks)):
            task = tasks[oi]
            if is_fixed:
                res = eval_one_task_fixed(env, env_cfg, reward, strategy, prior_values, task, seed=args.seed)
            else:
                res = eval_one_task_drl(env, env_cfg, reward, ctx, ag, algorithm, args.device, task, rng)
            row = {
                "split": split,
                "algorithm": algorithm or "",
                "strategy_name": strategy_name,
                "checkpoint_episode": ep,
                "checkpoint_sha256": ck_sha,
                "task_index": int(task["index"]),
                "task_id": task["episode_id"],
                "order_idx": int(oi),
                "map": task["map"],
                **res,
                "result_source": "k10a_new_continuous_closed_loop",
                "reused_from": None,
                "timestamp": time.time(),
            }
            # Required field check before writing.
            missing = [k for k in require_field_set() if k not in row]
            if missing:
                raise RuntimeError(f"missing required fields: {missing}")
            jf.write(json.dumps(row, ensure_ascii=False) + "\n")
            jf.flush()
            os.fsync(jf.fileno())
            rows.append(row)
            n_new += 1
            state_obj = {
                "job_id": args.job_id, "split": split, "strategy": strategy,
                "strategy_name": strategy_name, "algorithm": algorithm or None,
                "checkpoint_episode": ep, "checkpoint_sha256": ck_sha,
                "completed_tasks": len(rows),
                "next_task_index": int(tasks[oi + 1]["index"]) if oi + 1 < len(tasks) else None,
                "next_task_id": tasks[oi + 1]["episode_id"] if oi + 1 < len(tasks) else None,
                "history_sr_window": [int(x) for x in reward.hist],
                "history_len": int(len(reward.hist)),
                "history_sr_next_raw": float(sr_estimate(reward.hist)[0]),
                "rng_state": _jsonable(rng.bit_generator.state),
                "torch_rng_state_sha": None,
                "task_order_manifest_sha256": manifest_sha,
                "task_ids_sha256": ids_sha,
                "last_completed_task_id": task["episode_id"],
                "last_update_time": time.time(),
                "updated_at": now_bjt(),
                "done": len(rows) == len(tasks),
            }
            write_json_atomic(state_p, state_obj)
            if n_new % 10 == 0 or oi + 1 == len(tasks):
                elapsed = time.time() - tloop
                rate = n_new / max(elapsed, 1e-9)
                eta = (len(tasks) - oi - 1) / max(rate, 1e-9)
                print(f"[{split}/{strategy_name}/{ep}] {oi+1}/{len(tasks)} "
                      f"rate={rate*60:.2f}/min eta={eta/60:.1f}min last={task['episode_id']} "
                      f"sr_after={row['history_sr_after']:.4f}", flush=True)

    aud = audit_rows(rows, tasks, split, checkpoint_episode=ep, checkpoint_sha256=ck_sha)
    if not aud["audit_pass"]:
        raise SystemExit(f"final journal audit FAILED: {aud['errors'][:10]}")
    comp = {
        "job_id": args.job_id, "split": split, "strategy": strategy,
        "strategy_name": strategy_name, "algorithm": algorithm or None,
        "checkpoint_episode": ep, "checkpoint_sha256": ck_sha,
        "n_rows": len(rows), "audit_pass": True, "metrics": aud["metrics"],
        "max_actual_formula_error": aud["max_actual_formula_error"],
        "max_sum_step_reward_error": aud["max_sum_step_reward_error"],
        "max_history_before_error": aud["max_history_before_error"],
        "finished_at": now_bjt(), "elapsed_sec": time.time() - tloop,
    }
    write_json_atomic(out / "complete.json", comp)
    done_p.write_text("ok\n")
    print(f"DONE_EVAL job={args.job_id} n={len(rows)} metrics={json.dumps(aud['metrics'])}", flush=True)
    return 0


def job_id_str(job_id, split, strategy, ep):
    return job_id or f"{split}:{strategy}:{ep}"


if __name__ == "__main__":
    raise SystemExit(main())
