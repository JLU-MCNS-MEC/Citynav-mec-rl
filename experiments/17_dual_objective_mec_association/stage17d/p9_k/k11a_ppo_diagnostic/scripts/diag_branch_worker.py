#!/usr/bin/env python3
"""Same-state counterfactual branch rollout worker (frozen ep6000 PPO).

For each selected common initial state:
  - replay the stored deterministic prefix to restore the exact environment snapshot
  - verify restored state vector / feasible mask / candidate latencies / baseline action
  - enumerate all feasible MEC root actions
  - for each root action and repeat r, execute root action then continue with
    frozen stochastic PPO (masked-softmax categorical) to termination using
    common random numbers (same uniform stream per repeat across action branches).
Saves Q_S_hat/Q_L_hat/Q_total_hat per branch; no network/parameter updates.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_common as dc

import numpy as np
import torch


def build_target_state(env, env_cfg, reward, ctx, percept, q_sr, q_f1):
    return dc.kc.build_state_k11(env, env_cfg, reward, percept, ctx, "K11-A", q_sr, q_f1=q_f1)


def restore_target(env, env_cfg, reward, ctx, ac, device, task, meta, prefix_actions, q_sr, q_f1, saved_state):
    env.start(task)
    env.clear_cache()
    reward.begin_episode()
    # history SR is constant throughout an episode and only enters state feature [128]
    reward.sr_base = float(meta["history_sr_before"])
    reward.history_sr_raw = float(meta["history_sr_before"])
    reward.history_sr_clipped = float(meta["history_sr_before"])
    reward.sr_est = float(meta["history_sr_before"])
    percept = env.perceive()
    s, state_meta = build_target_state(env, env_cfg, reward, ctx, percept, q_sr, q_f1)
    for k, a in enumerate(prefix_actions):
        if env.done:
            raise RuntimeError(f"prefix replay env done early at step {k}")
        if a is None:
            raise RuntimeError("prefix action None")
        env.prepare(percept)
        _rew, done_env, _info = env.step(int(a))
        new_d = float(env.cumulative_coll_latency_ms); new_t = int(env.completed_inference_count)
        r, rl, term, c_new = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        if k < len(prefix_actions) - 1 and done_env:
            raise RuntimeError(f"prefix terminated at step {k} before target {len(prefix_actions)}")
        env.clear_cache()
        percept = env.perceive()
        s, state_meta = build_target_state(env, env_cfg, reward, ctx, percept, q_sr, q_f1)
    if env.done:
        raise RuntimeError("target state already terminal after prefix")
    env.prepare(percept)
    saved_state = np.asarray(saved_state, np.float32)
    max_abs_state = float(np.max(np.abs(np.asarray(s, np.float32) - saved_state)))
    if max_abs_state > 1e-5:
        raise RuntimeError(f"state restore mismatch max_abs={max_abs_state}")
    # verify candidate table and mask
    rows = env.candidate_table()
    mask = np.asarray([bool(r["feasible"]) for r in rows], np.float32)
    saved_lat = np.asarray(meta["candidate_latency"], np.float64)
    lat_now = np.asarray([float(r["latency"]["d_coll_ms"]) for r in rows], np.float64)
    max_abs_lat = float(np.max(np.abs(lat_now - saved_lat))) if len(saved_lat) == len(lat_now) else 999.0
    if max_abs_lat > 1e-7:
        raise RuntimeError(f"candidate latency restore mismatch {max_abs_lat}")
    # verify deterministic baseline action
    logits, probs, val = dc.policy_outputs(ac, s, mask, device)
    raw = dc.masked_argmax(probs)
    if int(raw) != int(meta["raw_action"]):
        raise RuntimeError(f"restored deterministic action {raw} != logged {meta['raw_action']}")
    # verify candidate model types / mask
    mtypes = [r["model_type"] for r in rows]
    if mtypes != list(meta["candidate_model_type"]):
        raise RuntimeError("candidate model types mismatch on restore")
    snap_env = dc.snapshot_env(env)
    snap_rew = dc.snapshot_reward(reward)
    return {
        "s": np.asarray(s, np.float32), "mask": mask, "rows": rows, "percept": percept,
        "snap_env": snap_env, "snap_reward": snap_rew,
        "restore_max_abs_state": max_abs_state, "restore_max_abs_latency_ms": max_abs_lat,
        "baseline_probs": probs, "baseline_logits": logits, "baseline_value": float(val),
        "deterministic_action": int(raw),
    }


def run_branch(env, env_cfg, reward, ctx, ac, device, target_ctx, root_action, seed, q_sr, q_f1,
               state_meta, repeats_idx):
    s = target_ctx["s"]; mask = target_ctx["mask"]; rows = target_ctx["rows"]; percept = target_ctx["percept"]
    dc.restore_env(env, target_ctx["snap_env"])
    dc.restore_reward(reward, target_ctx["snap_reward"])
    rng = np.random.default_rng(int(seed))
    # root action is fixed; continuation samples frozen stochastic policy with CRN per seed
    pending_action = int(root_action)
    first = True
    Q_S = 0.0; Q_L = 0.0; Q_total = 0.0
    max_decomp_err = 0.0
    n_actions = 0
    done = False
    success = False
    term_reason = ""
    post_none = False
    while not done:
        if pending_action is None:
            raise RuntimeError("pending_action None in branch")
        env.prepare(percept)
        prev_d = float(env.cumulative_coll_latency_ms); prev_t = int(env.completed_inference_count)
        _rew, done_env, _info = env.step(int(pending_action))
        n_actions += 1
        new_d = float(env.cumulative_coll_latency_ms); new_t = int(env.completed_inference_count)
        if new_t != prev_t + 1:
            raise RuntimeError("branch action did not increment service count by 1")
        r, rl, term, c_new = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        decomp = dc.decomp_step(bool(done_env), bool(env.success), new_t, rl, term, r)
        Q_S += decomp["r_S"]; Q_L += decomp["r_L"]; Q_total += float(r)
        max_decomp_err = max(max_decomp_err, abs(decomp["reconstructed_reward"] - float(r)))
        if done_env:
            done = True; success = bool(env.success)
            term_reason = env.terminated_reason or env.failure or ("success" if success else "unknown")
            break
        env.clear_cache()
        percept2 = env.perceive()
        s2, meta2 = build_target_state(env, env_cfg, reward, ctx, percept2, q_sr, q_f1)
        mask2 = np.asarray(meta2["feasible_mec_mask"], np.float32)
        if not bool(np.any(mask2 > 0.5)):
            # mirror run_episode_k10_ext: extra env.step(None) terminal failure merged into same transition
            post_none = True
            t_b = int(env.completed_inference_count)
            env.step(None)
            new_d2 = float(env.cumulative_coll_latency_ms); n2 = int(env.completed_inference_count)
            if n2 != t_b:
                raise RuntimeError("service count changed on branch None step")
            r2, rl2, term2, _c2 = reward.step(new_d2, n2, True, bool(env.success))
            decomp2 = dc.decomp_step(True, bool(env.success), n2, rl2, term2, r2)
            Q_S += decomp2["r_S"]; Q_L += decomp2["r_L"]; Q_total += float(r2)
            max_decomp_err = max(max_decomp_err, abs(decomp2["reconstructed_reward"] - float(r2)))
            done = True; success = bool(env.success)
            term_reason = env.terminated_reason or env.failure or "no_feasible_mec"
            break
        logits, probs, val = dc.policy_outputs(ac, s2, mask2, device)
        u = float(rng.random())
        pending_action = dc.sample_probs(probs, u)
        if pending_action is None:
            raise RuntimeError("stochastic branch sample None with feasible mask")
        s, mask = s2, mask2
        percept = percept2
    D = float(env.cumulative_coll_latency_ms); T = int(env.completed_inference_count)
    energy = float(env.cumulative_energy_j)
    decomp_err_identity = abs((0.1 * Q_S + 0.9 * Q_L) - Q_total)
    return {
        "Q_S": float(Q_S), "Q_L": float(Q_L), "Q_total": float(Q_total),
        "success": bool(success), "termination_reason": term_reason,
        "steps_from_state": int(n_actions), "post_action_no_feasible_none_step": bool(post_none),
        "final_cumulative_latency_ms": D, "final_valid_service_count": T,
        "final_energy_j": energy,
        "branch_latency_delta_ms": float(D - target_ctx["snap_env"]["cumulative_coll_latency_ms"]),
        "branch_energy_delta_j": float(energy - target_ctx["snap_env"]["cumulative_energy_j"]),
        "decomp_identity_error": float(decomp_err_identity),
        "max_step_decomp_error": float(max_decomp_err),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["formal", "smoke"], default="formal")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--state-ids", default="", help="optional comma list of state_ids to run")
    ap.add_argument("--max-states", type=int, default=0)
    ap.add_argument("--checkpoint", type=int, default=6000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    man = dc.load_json(dc.DATA / "branch_states_manifest.json")
    if not man:
        raise SystemExit("branch_states_manifest.json missing; run diag_select_states.py first")
    npz = np.load(dc.STATES / "branch_target_states.npz")
    states_all = npz["states"]
    items = list(man["formal"] if args.set == "formal" else man["smoke"])
    offset = 0 if args.set == "formal" else len(man["formal"])
    if args.state_ids:
        want = {int(x) for x in args.state_ids.split(",") if x.strip() != ""}
        items = [x for x in items if int(x["state_id"]) in want]
    if args.shard_count > 1:
        items = [x for x in items if (int(x["state_id"]) % args.shard_count) == int(args.shard_index)]
    if args.max_states > 0:
        items = items[: args.max_states]
    out_dir = Path(args.out_dir) if args.out_dir else (dc.BRANCH / args.set)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"part_{args.shard_index}.jsonl"
    log_path = out_dir / f"part_{args.shard_index}.log"
    lockf = open(out_dir / f"part_{args.shard_index}.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another branch worker holds lock", flush=True); return 3
    ck, ck_meta = dc.load_checkpoint(args.checkpoint)
    ac = dc.build_actor_critic(ck, device=args.device, requires_grad=False)
    pool, env_cfg, env, ctx = dc.build_env(args.device)
    qt, q_sr, q_f1, prior_values = dc.load_quality()
    tasks, mpath, msha = dc.load_tasks()
    task_by_order = {i: t for i, t in enumerate(tasks)}
    reward = dc.new_reward()
    # resume: load completed (state_id, action, repeat) keys in this part
    done_keys = set()
    if out_path.exists():
        for r in dc.read_jsonl(out_path):
            done_keys.add((int(r["state_id"]), int(r["root_action"]), int(r["repeat"])))
    t0 = time.time()
    n_states_done = 0; n_branches_done = 0
    total_branches_est = sum(int(sum(x["candidate_feasible"])) * int(dc.CONFIG["branch"]["repeats_per_action"]) for x in items)
    for item in items:
        sid = int(item["state_id"])
        task = task_by_order[int(item["order_idx"])]
        if str(task["episode_id"]) != str(item["task_id"]):
            raise RuntimeError(f"state {sid} task mismatch")
        saved_state = states_all[offset + sid]
        ts = time.time()
        # target restore + verification once per state
        target_ctx = restore_target(env, env_cfg, reward, ctx, ac, args.device, task, item,
                                    item["prefix_actions"], q_sr, q_f1, saved_state)
        mask = target_ctx["mask"]
        feas_actions = [int(i) for i in range(len(mask)) if bool(mask[i])]
        if len(feas_actions) != int(item["feasible_count"]):
            raise RuntimeError(f"state {sid} feasible count mismatch {len(feas_actions)} vs {item['feasible_count']}")
        # save target diagnostic outputs once (for gradient / prior analysis)
        meta_out = out_dir / "target_outputs"
        meta_out.mkdir(exist_ok=True)
        outp = meta_out / f"state_{sid:03d}.json"
        if not outp.exists():
            dc.write_json_atomic(outp, {
                "state_id": sid, "task_id": item["task_id"], "map_id": item["map_id"],
                "order_idx": int(item["order_idx"]), "step_index": int(item["step_index"]),
                "progress": float(item["progress"]), "progress_bin": int(item["progress_bin"]),
                "history_sr_before": float(item["history_sr_before"]),
                "feasible_mask": [int(x) for x in mask.tolist()],
                "feasible_actions": feas_actions,
                "candidate_model_type": [r["model_type"] for r in target_ctx["rows"]],
                "candidate_latency_ms": [float(r["latency"]["d_coll_ms"]) for r in target_ctx["rows"]],
                "candidate_energy_j": [float(r["service_energy_j"]) for r in target_ctx["rows"]],
                "baseline_logits": [float(x) for x in target_ctx["baseline_logits"].tolist()],
                "baseline_probs": [float(x) for x in target_ctx["baseline_probs"].tolist()],
                "baseline_value": float(target_ctx["baseline_value"]),
                "deterministic_action": int(target_ctx["deterministic_action"]),
                "deterministic_expert": item["raw_expert"],
                "entropy": float(item["entropy"]), "top1_prob": float(item["top1_prob"]),
                "restore_max_abs_state": float(target_ctx["restore_max_abs_state"]),
                "restore_max_abs_latency_ms": float(target_ctx["restore_max_abs_latency_ms"]),
                "state_sha256": item.get("state_sha256_actual"),
                "prior_A_action": dc.choose_prior(target_ctx["rows"], mask, "A", prior_values)[0],
                "prior_B_action": dc.choose_prior(target_ctx["rows"], mask, "B", prior_values)[0],
            })
        n_feas_actions_run = 0
        for a in feas_actions:
            for r_idx in range(int(dc.CONFIG["branch"]["repeats_per_action"])):
                key = (sid, a, r_idx)
                if key in done_keys:
                    continue
                seed = int(dc.CONFIG["branch"]["seed_base"]) + sid * 100 + r_idx
                res = run_branch(env, env_cfg, reward, ctx, ac, args.device, target_ctx, a, seed,
                                 q_sr, q_f1, item, r_idx)
                row = {
                    "schema": "k11a_ppo_branch_row_v1", "state_id": sid, "task_id": item["task_id"],
                    "task_index": int(item["task_index"]), "map_id": item["map_id"], "order_idx": int(item["order_idx"]),
                    "step_index": int(item["step_index"]), "progress": float(item["progress"]),
                    "progress_bin": int(item["progress_bin"]),
                    "root_action": int(a), "root_expert": item["candidate_model_type"][int(a)],
                    "root_latency_ms": float(item["candidate_latency"][int(a)]),
                    "root_energy_j": float(item["candidate_energy_j"][int(a)] if "candidate_energy_j" in item else target_ctx["rows"][int(a)]["service_energy_j"]),
                    "repeat": int(r_idx), "repeat_seed": int(seed), "common_random_numbers": True,
                    "prefix_D_ms": float(target_ctx["snap_env"]["cumulative_coll_latency_ms"]),
                    "prefix_T": int(target_ctx["snap_env"]["completed_inference_count"]),
                    "prefix_energy_j": float(target_ctx["snap_env"]["cumulative_energy_j"]),
                    "branch_policy": "frozen_stochastic_PPO_masked_softmax",
                    "is_baseline_deterministic_action": bool(int(a) == int(item["raw_action"])),
                    "baseline_probs": [float(x) for x in target_ctx["baseline_probs"].tolist()],
                    "candidate_feasible_count": len(feas_actions),
                    **res, "time": dc.now_bjt(), "elapsed_sec_branch": time.time() - ts,
                }
                dc.append_jsonl(out_path, row, fsync=True)
                done_keys.add(key); n_branches_done += 1; n_feas_actions_run += 1
        n_states_done += 1
        prog = {
            "set": args.set, "shard_index": args.shard_index, "shard_count": args.shard_count,
            "n_states": len(items), "states_done": n_states_done, "branches_done_this_run": n_branches_done,
            "branches_done_total_file": len(done_keys),
            "elapsed_sec": time.time() - t0,
            "sec_per_state": (time.time() - t0) / max(n_states_done, 1),
            "branches_per_min": n_branches_done / max(time.time() - t0, 1e-6) * 60.0,
            "updated_at": dc.now_bjt(), "pid": os.getpid(), "device": args.device,
        }
        dc.write_json_atomic(out_dir / f"state_part_{args.shard_index}.json", prog)
        # update global branch progress for status
        all_parts = []
        for p in sorted(out_dir.glob("state_part_*.json")):
            try:
                all_parts.append(json.load(open(p)))
            except Exception:
                pass
        gp = {
            "set": args.set, "n_states_planned": len(man["formal"] if args.set == "formal" else man["smoke"]),
            "n_states_done": int(sum(int(x.get("states_done", 0)) for x in all_parts)),
            "n_branches_done": int(sum(int(x.get("branches_done_total_file", 0)) for x in all_parts)),
            "n_branches_planned_estimate": int(sum(int(sum(x["candidate_feasible"])) * int(dc.CONFIG["branch"]["repeats_per_action"]) for x in (man["formal"] if args.set == "formal" else man["smoke"]))),
            "parts": len(all_parts), "updated_at": dc.now_bjt(),
            "total_branches_per_min": float(sum(float(x.get("branches_per_min", 0.0)) for x in all_parts)),
        }
        dc.write_json_atomic(dc.DATA / f"branch_progress_{args.set}.json", gp)
        dc.write_json_atomic(dc.DATA / "branch_progress.json", gp)
        dc.update_progress(f"branch_{args.set}_{args.shard_index}", prog)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"[{dc.now_bjt()}] state {sid} done={n_states_done}/{len(items)} branches={n_branches_done} elapsed={time.time()-t0:.1f}s\n")
        print(f"[branch {args.set} shard {args.shard_index}] state {sid} done {n_states_done}/{len(items)} branches={n_branches_done} elapsed={time.time()-t0:.1f}s", flush=True)
    # completion marker per shard
    dc.write_json_atomic(out_dir / f"part_{args.shard_index}_complete.json", {
        "set": args.set, "shard_index": args.shard_index, "shard_count": args.shard_count,
        "n_states": len(items), "branches_done_this_run": n_branches_done, "done": True,
        "finished_at": dc.now_bjt(), "out_file": str(out_path),
    })
    out_lines = dc.read_jsonl(out_path)
    if len(out_lines) > 0:
        max_decomp = max(abs(float(r["decomp_identity_error"])) for r in out_lines)
        max_step = max(abs(float(r["max_step_decomp_error"])) for r in out_lines)
        print(json.dumps({"ok": True, "set": args.set, "shard": args.shard_index, "rows": len(out_lines),
                          "max_decomp_identity_error": max_decomp, "max_step_decomp_error": max_step}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
