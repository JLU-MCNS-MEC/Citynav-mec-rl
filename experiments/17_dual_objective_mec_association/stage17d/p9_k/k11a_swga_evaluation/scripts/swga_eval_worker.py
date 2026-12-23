#!/usr/bin/env python3
"""Independent continuous non-sharded K11-A Val-Seen evaluator for the new
SWGA fixed heuristic:
    U_SWGA(m,t) = Q_m * (1 - 0.9 * D_m(t) / 400)
Only the utility function is new; environment interaction, reward accounting,
feasibility, no-feasible handling and deterministic first-feasible tie follow
the original K11-A/RAGA-SR fixed-policy evaluator. No training, no checkpoint
selection, no changed reward/state/action."""
from __future__ import annotations
import argparse, csv, fcntl, json, math, os, sys, time
from collections import deque
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from swga_common import *  # noqa: E402,F403
from swga_common import _jsonable  # noqa: E402
from pool17 import load_pool  # noqa: E402

os.environ["MEC_POSITIONS_FILE"] = str(DEPLOYMENT_FILE)


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32), np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def make_env(device):
    pool = k11c.load_pool_k11(POOL_VERSION, device)
    env_cfg = base.load_config(str(ENV_CONFIG_PATH))
    env = kcenv.K2Env(base.build_deployment_by_map(), device, pool.models,
                      load_norm_file(NORM_FILE), env_cfg, flops_map=pool.flops,
                      state_e2e_from_pool=True, step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ctx = kcenv.PredictorCtx(device, pool)
    return pool, env_cfg, env, ctx


def _node_counts_10(env):
    arr = np.asarray(env.model_selection)
    if arr.shape != (10,):
        raise RuntimeError(f"env.model_selection shape {arr.shape} != (10,)")
    return {str(i): int(arr[i]) for i in range(10)}


def eval_one_task_swga(env, env_cfg, reward, prior_values, task, seed=42,
                       trace_collector=None, trace_remaining=0):
    env.start(task)
    sr_base = reward.begin_episode()
    hist_before = float(reward.history_sr_raw)
    hist_clipped_before = float(reward.history_sr_clipped)
    hist_len_before = int(reward.history_len)
    ep_r = 0.0; r_lat_sum = 0.0; term_sum = 0.0
    terminal_events = 0; n_service_events = 0; no_feasible_events = 0
    decision_step = 0; valid_decisions = 0
    mec_sequence = []
    mec_switch_count = 0
    last_action = None
    node_counts = np.zeros(10, dtype=np.int64)
    expert_counts = {k: 0 for k in EXPERIMENT_ORDER}
    cand_feas_counts = []
    bstat = {
        "n_decisions": 0, "n_feasible_sum": 0, "no_feasible_decisions": 0,
        "single_feasible_decisions": 0, "tie_utility_decisions": 0,
        "chosen_q_sr_sum": 0.0, "chosen_d_coll_ms_sum": 0.0, "chosen_utility_sum": 0.0,
        "same_expert_comparable_steps": 0, "same_expert_min_latency_steps": 0,
        "same_expert_regret_sum": 0.0,
        "candidate_latency_vs_increment_max_abs_diff": 0.0,
    }
    trace_added = 0
    while not bool(env.done):
        rows = env.candidate_table()
        if decision_step == 0:
            for ci, rr in enumerate(rows):
                if env.nodes[ci]["model_type"] != rr["model_type"]:
                    raise RuntimeError(f"MEC node/expert mapping mismatch: node {ci} env={env.nodes[ci]['model_type']} row={rr['model_type']}")
        feas = [i for i, r in enumerate(rows) if r["feasible"]]
        a, st = choose_swga(rows, feas, prior_values)
        decision_step += 1
        bstat["n_decisions"] += 1
        bstat["n_feasible_sum"] += len(feas)
        cand_feas_counts.append(int(len(feas)))
        if not feas:
            no_feasible_events += 1
            bstat["no_feasible_decisions"] += 1
        if len(feas) == 1:
            bstat["single_feasible_decisions"] += 1
        if st["tie_utility"] > 1:
            bstat["tie_utility_decisions"] += 1
        # prepare trace candidate rows for this decision step
        trace_candidates = None
        if trace_collector is not None and trace_remaining > 0 and a is not None:
            trace_candidates = []
            for ci, r in enumerate(rows):
                qv = float(prior_values[r["model_type"]])
                dv = float(r["latency"]["d_coll_ms"])
                uv = swga_utility(qv, dv)
                trace_candidates.append({
                    "task_id": str(task["episode_id"]), "step_id": int(decision_step - 1),
                    "candidate_mec_id": int(ci), "expert_type": str(r["model_type"]),
                    "expert_closed_loop_sr": qv, "candidate_latency_ms": dv,
                    "feasibility": bool(r["feasible"]), "swga_utility": uv,
                    "selected_mec_id": int(a), "executed_mec_id": None,
                    "selected_flag": bool(int(ci) == int(a)),
                    "executed_latency_increment_ms": None,
                })
        chosen = None
        if a is not None:
            chosen = rows[int(a)]
            qv = float(prior_values[chosen["model_type"]]); dv = float(chosen["latency"]["d_coll_ms"]); uv = swga_utility(qv, dv)
            bstat["chosen_q_sr_sum"] += qv; bstat["chosen_d_coll_ms_sum"] += dv; bstat["chosen_utility_sum"] += uv
            same = [j for j in feas if rows[j]["model_type"] == chosen["model_type"]]
            if len(same) >= 2:
                dmin = min(float(rows[j]["latency"]["d_coll_ms"]) for j in same)
                dsel = float(chosen["latency"]["d_coll_ms"])
                bstat["same_expert_comparable_steps"] += 1
                bstat["same_expert_regret_sum"] += max(0.0, dsel - dmin)
                if dsel <= dmin + 1e-9:
                    bstat["same_expert_min_latency_steps"] += 1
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
        valid_decisions += 1
        prev_d = float(env.cumulative_coll_latency_ms)
        prev_t = int(env.completed_inference_count)
        before_sel = np.asarray(env.model_selection).copy()
        _rew, done_env, _info = env.step(int(a))
        after_sel = np.asarray(env.model_selection).copy()
        delta = after_sel - before_sel
        if int(delta.sum()) != 1 or int(delta[int(a)]) != 1:
            raise RuntimeError(f"executed MEC action mismatch: action={int(a)} model_selection delta={delta.tolist()}")
        executed_mec_id = int(np.argmax(delta))
        if executed_mec_id != int(a):
            raise RuntimeError(f"executed node {executed_mec_id} != selected {a}")
        new_d = float(env.cumulative_coll_latency_ms)
        new_t = int(env.completed_inference_count)
        if new_t != prev_t + 1:
            raise RuntimeError("valid MEC action did not increment service count")
        inc = new_d - prev_d
        chosen_lat = float(rows[int(a)]["latency"]["d_coll_ms"])
        ldiff = abs(inc - chosen_lat)
        if ldiff > bstat["candidate_latency_vs_increment_max_abs_diff"]:
            bstat["candidate_latency_vs_increment_max_abs_diff"] = ldiff
        n_service_events += 1
        mec_sequence.append(int(a))
        node_counts[int(a)] += 1
        ex = env.nodes[int(a)]["model_type"]
        if ex not in expert_counts:
            expert_counts[ex] = 0
        expert_counts[ex] += 1
        if last_action is not None and int(a) != last_action:
            mec_switch_count += 1
        last_action = int(a)
        r, rl, term, _c = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        ep_r += r; r_lat_sum += rl; term_sum += term
        if trace_candidates is not None and trace_collector is not None and trace_remaining > 0:
            for tr in trace_candidates:
                tr["executed_mec_id"] = executed_mec_id
                tr["executed_latency_increment_ms"] = float(inc)
            trace_collector.extend(trace_candidates)
            trace_remaining -= 1
            trace_added += 1
        if done_env:
            terminal_events += 1
            break
    if not bool(env.done):
        raise RuntimeError("SWGA episode loop ended without env.done")
    D = float(env.cumulative_coll_latency_ms); T = int(env.completed_inference_count)
    success = bool(env.success)
    if T != n_service_events:
        raise RuntimeError(f"valid service count mismatch: {T} vs {n_service_events}")
    env_counts = _node_counts_10(env)
    if sum(env_counts.values()) != T:
        raise RuntimeError(f"env.model_selection sum {sum(env_counts.values())} != T {T}")
    for i in range(10):
        if env_counts[str(i)] != int(node_counts[i]):
            raise RuntimeError(f"tracked node count mismatch node {i}: {node_counts[i]} vs env {env_counts[str(i)]}")
    comp = reward.components(D, T, success)
    formula = float(k10a_reward_value(success, D, T))
    if abs(float(comp["training_reward"]) - formula) > 1e-12:
        raise RuntimeError("K10Reward.components != ref_k10a")
    if abs(ep_r - formula) > 1e-7:
        raise RuntimeError(f"episode reward identity mismatch: {ep_r} vs {formula}")
    if abs((r_lat_sum + term_sum) - ep_r) > 1e-7:
        raise RuntimeError("step reward sum mismatch")
    if terminal_events != 1:
        raise RuntimeError(f"terminal_events != 1: {terminal_events}")
    if T == 0 and abs(ep_r) > 1e-10:
        raise RuntimeError(f"zero-service reward nonzero: {ep_r}")
    reward.end_episode(success)
    hist_after = float(sr_estimate(reward.hist)[0])
    avg_L = (D / T) if T > 0 else None
    nd = max(1, len(cand_feas_counts))
    out = {
        "success": success, "failure": env.failure,
        "termination_reason": env.terminated_reason or env.failure or ("success" if success else "unknown"),
        "terminal_reason": env.terminated_reason or env.failure or ("success" if success else "unknown"),
        "navigation_steps": int(env.step_idx),
        "decision_steps": int(env.step_idx),
        "service_attempt_count": int(env.service_attempt_count),
        "valid_mec_service_count": int(T),
        "valid_service_steps": int(T),
        "cumulative_e2e_ms": float(D),
        "cumulative_e2e_latency_ms": float(D),
        "avg_single_step_latency_ms": avg_L,
        "actual_episode_reward": float(ep_r),
        "original_reward": float(ep_r),
        "formula_episode_reward": float(comp["training_reward"]),
        "sum_step_rewards": float(r_lat_sum + term_sum),
        "reward_identity_error": float(abs(ep_r - formula)),
        "swse_contribution": (float(ep_r) if success else 0.0),
        "sle_contribution": (float(ep_r) if success else 0.0),
        "lcsr_120_contribution": (1.0 if (success and avg_L is not None and avg_L <= 120.0) else 0.0),
        "history_sr_before": float(sr_base),
        "history_sr_clipped_before": float(hist_clipped_before),
        "history_sr_after": float(hist_after),
        "history_len_before": int(hist_len_before),
        "history_len_after": int(len(reward.hist)),
        "no_feasible_mec_count": int(no_feasible_events),
        "no_feasible_initial": bool(no_feasible_events > 0 and n_service_events == 0),
        "no_feasible_after_action": bool(no_feasible_events > 0 and n_service_events > 0),
        "selected_mec_counts": {str(i): int(node_counts[i]) for i in range(10)},
        "selected_mec_counts_available": True,
        "selected_expert_counts": {k: int(expert_counts.get(k, 0)) for k in EXPERIMENT_ORDER},
        "expert_selection_counts": {k: int(expert_counts.get(k, 0)) for k in EXPERIMENT_ORDER},
        "zero_service_task": bool(T == 0),
        # SWGA behavior fields
        "mec_sequence": [int(x) for x in mec_sequence],
        "mec_switch_count": int(mec_switch_count),
        "swga_decisions": int(bstat["n_decisions"]),
        "swga_valid_decisions": int(valid_decisions),
        "swga_tie_utility_decisions": int(bstat["tie_utility_decisions"]),
        "swga_no_feasible_decisions": int(bstat["no_feasible_decisions"]),
        "swga_single_feasible_decisions": int(bstat["single_feasible_decisions"]),
        "swga_chosen_q_sr_sum": float(bstat["chosen_q_sr_sum"]),
        "swga_chosen_d_coll_ms_sum": float(bstat["chosen_d_coll_ms_sum"]),
        "swga_chosen_utility_sum": float(bstat["chosen_utility_sum"]),
        "swga_same_expert_comparable_steps": int(bstat["same_expert_comparable_steps"]),
        "swga_same_expert_min_latency_steps": int(bstat["same_expert_min_latency_steps"]),
        "swga_same_expert_regret_sum": float(bstat["same_expert_regret_sum"]),
        "candidate_feasible_count_hist": {str(k): int(v) for k, v in sorted(collections.Counter(cand_feas_counts).items())} if False else {str(k): int(cand_feas_counts.count(k)) for k in sorted(set(cand_feas_counts))},
        "candidate_feasible_count_mean": float(sum(cand_feas_counts) / nd),
        "candidate_feasible_count_min": int(min(cand_feas_counts)) if cand_feas_counts else 0,
        "candidate_feasible_count_max": int(max(cand_feas_counts)) if cand_feas_counts else 0,
        "candidate_latency_vs_increment_max_abs_diff": float(bstat["candidate_latency_vs_increment_max_abs_diff"]),
        "trace_steps_added": int(trace_added),
    }
    return out


def normalize_existing_row(r, oi, tasks, strategy="swga"):
    t = tasks[oi]
    if int(r.get("order_idx", -1)) != oi: raise ValueError(f"row {oi} order_idx mismatch")
    if str(r.get("task_id")) != t["episode_id"] or int(r.get("task_index", -1)) != int(t["index"]):
        raise ValueError(f"row {oi} task identity mismatch")
    if r.get("strategy_key") != strategy or r.get("kind") != "swga":
        raise ValueError(f"row {oi} strategy/kind mismatch")
    if r.get("experiment") != "K11-A":
        raise ValueError(f"row {oi} experiment mismatch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val_seen"], default="val_seen")
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--job-id", default="VAL_SEEN_K11-A_swga")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tasks", type=int, default=0, help="smoke only; formal must leave 0")
    ap.add_argument("--trace-steps", type=int, default=0, help="diagnostic valid decision steps to trace; smoke only")
    ap.add_argument("--trace-out", default="")
    args = ap.parse_args()

    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tasks, _mpath, manifest_sha, ids_sha = load_tasks()
    n_expected = len(tasks)
    if args.max_tasks:
        tasks = tasks[:args.max_tasks]; n_expected = len(tasks)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    lockf = open(out / "worker.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"ANOTHER WORKER HOLDS LOCK {out}", flush=True); return 3
    jp = out / "journal.jsonl"; state_p = out / "state.json"; done_p = out / "DONE"
    if done_p.exists() and not args.max_tasks:
        rows = read_journal(jp)
        aud = audit_rows(rows, tasks, args.split)
        if aud["audit_pass"]:
            print(f"ALREADY_DONE {args.job_id} n={len(rows)}", flush=True); return 0
        done_p.unlink()
    rows = read_journal(jp, drop_partial=True)
    if len(rows) > len(tasks): raise SystemExit(f"journal rows {len(rows)} > tasks {len(tasks)}")
    hist = deque(maxlen=HIST_WINDOW)
    for i, r in enumerate(rows):
        normalize_existing_row(r, i, tasks)
        if not bool(r["success"]) and int(r["valid_mec_service_count"]) <= 0 and abs(float(r["actual_episode_reward"])) > 1e-10:
            raise SystemExit(f"invalid zero-service prior row {i}")
        exp_before = float(sr_estimate(hist)[0])
        if abs(float(r.get("history_sr_before", exp_before)) - exp_before) > 1e-9:
            raise SystemExit(f"prior history_sr_before mismatch row {i}")
        hist.append(1 if bool(r["success"]) else 0)
        exp_after = float(sr_estimate(hist)[0])
        if abs(float(r.get("history_sr_after", exp_after)) - exp_after) > 1e-9:
            raise SystemExit(f"prior history_sr_after mismatch row {i}")
    start = len(rows)
    if start == len(tasks):
        aud = audit_rows(rows, tasks, args.split)
        if not aud["audit_pass"]: raise SystemExit(f"complete journal audit failed: {aud['errors'][:10]}")
        write_json_atomic(out / "complete.json", {
            "job_id": args.job_id, "split": args.split, "kind": "swga", "experiment": "K11-A",
            "strategy_key": "swga", "strategy_name": "SWGA", "n_rows": len(rows), "audit_pass": True,
            "metrics": aud["metrics"], "max_actual_formula_error": aud["max_actual_formula_error"],
            "max_sum_step_reward_error": aud["max_sum_step_reward_error"],
            "finished_at": now_bjt()})
        done_p.write_text("ok\n"); print(f"ALREADY_COMPLETE {args.job_id} n={len(rows)}", flush=True); return 0

    realized_q, raw_q, qmeta = load_expert_quality()
    meta = {
        "job_id": args.job_id, "split": args.split, "kind": "swga", "experiment": "K11-A",
        "variant": "K11-A", "strategy_key": "swga", "strategy": "SWGA", "strategy_name": "SWGA",
        "algorithm": "", "checkpoint_episode": None, "checkpoint_path": None, "checkpoint_sha256": None,
        "device": args.device, "seed": args.seed, "manifest_sha256": manifest_sha,
        "task_ids_sha256": ids_sha, "n_tasks_expected": len(tasks), "max_tasks_smoke": args.max_tasks or None,
        "trace_steps": int(args.trace_steps or 0),
        "env_config_path": str(ENV_CONFIG_PATH), "env_config_sha256": sha256_file(ENV_CONFIG_PATH),
        "norm_file": str(NORM_FILE), "norm_file_sha256": sha256_file(NORM_FILE),
        "pool_config_path": str(POOL_CONFIG_PATH), "pool_config_sha256": sha256_file(POOL_CONFIG_PATH),
        "deployment_file": str(DEPLOYMENT_FILE), "deployment_sha256": sha256_file(DEPLOYMENT_FILE),
        "reward": {"config_name": "K10-A", "alpha": K10_ALPHA, "beta": K10_BETA, "lambda_hist": 0.0,
                   "d_ref_ms": D_REF_MS, "gamma": 1.0, "implementation": "k10_common.K10Reward/ref_k10a unchanged"},
        "swga": {"formula": SWGA_EXPECTED_FORMULA, "latency_coeff": SWGA_LATENCY_COEFF,
                 "d_ref_ms": SWGA_D_REF_MS, "utility_impl": "Q_m*(1 - 0.9*D_m(t)/400)",
                 "tie_rule": "first feasible candidate (np.argmax exact tie)",
                 "history_sr_used_for_action": False, "minmax_used": False,
                 "q_sr_source": "k11_common.load_expert_quality_tables() (same as K11-A/RAGA-SR)"},
        "expert_quality": qmeta,
        "started_or_resumed_at": now_bjt(),
    }
    rmp = out / "run_meta.json"
    if not rmp.exists(): write_json_atomic(rmp, meta)
    else:
        old = json.loads(rmp.read_text())
        for k in ("split", "kind", "experiment", "strategy_key", "n_tasks_expected", "trace_steps"):
            if str(old.get(k)) != str(meta.get(k)):
                raise SystemExit(f"run_meta mismatch {k}: {old.get(k)} vs {meta.get(k)}")
    t0 = time.time()
    # Verify deployed MEC node -> expert mapping for all Val-Seen task maps against frozen quality table
    by_map = base.build_deployment_by_map()
    val_maps = sorted({t["map"] for t in tasks})
    per_map_types = {}
    for mname in val_maps:
        if mname not in by_map:
            raise RuntimeError(f"task map missing in deployment: {mname}")
        nt = [by_map[mname][i]["model_type"] for i in range(len(by_map[mname]))]
        if len(nt) != 10 or any(x not in realized_q for x in nt):
            raise RuntimeError(f"invalid MEC/expert mapping map={mname}: {nt}")
        tc = {k: nt.count(k) for k in EXPERIMENT_ORDER}
        if any(tc.get(k, 0) != 2 for k in EXPERIMENT_ORDER):
            raise RuntimeError(f"expected 2 nodes per expert map={mname}; got {tc}")
        per_map_types[mname] = nt
    distinct_patterns = sorted({tuple(v) for v in per_map_types.values()})
    pool, env_cfg, env, ctx = make_env(args.device)
    node_types = list(distinct_patterns[0]) if distinct_patterns else []
    type_counts = {k: node_types.count(k) for k in EXPERIMENT_ORDER}
    meta["deployment_mapping"] = {
        "node_count": 10, "expert_count": 5, "val_seen_maps_checked": len(val_maps),
        "distinct_node_type_patterns": len(distinct_patterns),
        "pattern_for_first_map": per_map_types.get(tasks[0]["map"]) if tasks else None,
        "node_types_pattern": node_types,
        "expert_node_map_pattern": {k: [i for i, t in enumerate(node_types) if t == k] for k in EXPERIMENT_ORDER},
        "two_nodes_per_expert": type_counts,
        "per_map_node_types": per_map_types,
        "node_type_quality_mapping": {k: {"Q_SR_realized": realized_q[k], "Q_SR_raw": raw_q[k]} for k in EXPERIMENT_ORDER},
    }
    write_json_atomic(rmp, meta)
    reward = make_reward(); reward.hist.clear(); reward.hist.extend(list(hist))
    trace_collector = []
    trace_remaining = int(args.trace_steps or 0)
    trace_path = Path(args.trace_out) if args.trace_out else None
    print(f"WORKER_START job={args.job_id} split={args.split} kind=swga strategy=SWGA start={start}/{len(tasks)} "
          f"device={args.device} load_sec={time.time()-t0:.1f} nodes={node_types}", flush=True)
    tloop = time.time(); n_new = 0
    with open(jp, "a", encoding="utf-8") as jf:
        for oi in range(start, len(tasks)):
            task = tasks[oi]
            tr_added_before = len(trace_collector)
            res = eval_one_task_swga(env, env_cfg, reward, realized_q, task, seed=args.seed,
                                     trace_collector=trace_collector if trace_path is not None else None,
                                     trace_remaining=trace_remaining)
            # trace_remaining is decremented only inside if trace_collector not None; adjust by count of new decision blocks
            if trace_path is not None and trace_remaining > 0:
                new_rows = trace_collector[tr_added_before:]
                if new_rows:
                    # number of distinct trace steps added = count of selected_flag rows with candidate_mec_id == selected? use unique step_id
                    steps_new = len({(x["task_id"], x["step_id"]) for x in new_rows})
                    trace_remaining -= steps_new
            row = {
                "split": args.split, "kind": "swga", "variant": "K11-A", "experiment": "K11-A",
                "strategy_key": "swga", "strategy": "SWGA", "algorithm": "",
                "strategy_name": "SWGA", "checkpoint_episode": None, "checkpoint_path": None,
                "checkpoint_sha256": None, "task_index": int(task["index"]),
                "task_id": task["episode_id"], "order_idx": int(oi), "map": task["map"],
                "map_id": task["map"], **res,
                "result_source": "k11a_swga_new_continuous_closed_loop", "reused_from": None,
                "timestamp": time.time(),
            }
            required = ["split","experiment","algorithm","checkpoint_episode","checkpoint_path","task_id","map_id",
                        "success","terminal_reason","decision_steps","valid_service_steps","cumulative_e2e_latency_ms",
                        "avg_single_step_latency_ms","original_reward","swse_contribution","lcsr_120_contribution",
                        "selected_mec_counts","selected_expert_counts","no_feasible_mec_count"]
            miss = [k for k in required if k not in row]
            if miss: raise RuntimeError(f"missing required fields: {miss}")
            append_journal_row(jp, row, fsync=True)
            rows.append(row); n_new += 1
            state_obj = {
                "job_id": args.job_id, "split": args.split, "kind": "swga", "experiment": "K11-A",
                "strategy_key": "swga", "completed_tasks": len(rows),
                "next_task_index": int(tasks[oi+1]["index"]) if oi+1 < len(tasks) else None,
                "next_task_id": tasks[oi+1]["episode_id"] if oi+1 < len(tasks) else None,
                "history_sr_window": [int(x) for x in reward.hist], "history_len": int(len(reward.hist)),
                "history_sr_next_raw": float(sr_estimate(reward.hist)[0]),
                "rng_state": _jsonable(rng.bit_generator.state),
                "task_order_manifest_sha256": manifest_sha, "task_ids_sha256": ids_sha,
                "last_completed_task_id": task["episode_id"], "last_update_time": time.time(),
                "updated_at": now_bjt(), "done": len(rows) == len(tasks),
                "trace_steps_collected": int(trace_steps_collected if 'trace_steps_collected' in locals() else 0),
            }
            # track trace count separately
            trace_steps_collected = len({(x["task_id"], x["step_id"]) for x in trace_collector})
            state_obj["trace_steps_collected"] = int(trace_steps_collected)
            write_json_atomic(state_p, state_obj)
            if n_new % 10 == 0 or oi + 1 == len(tasks):
                elapsed = time.time() - tloop; rate = n_new / max(elapsed, 1e-9)
                eta = (len(tasks) - oi - 1) / max(rate, 1e-9)
                print(f"[{args.split}/SWGA] {oi+1}/{len(tasks)} rate={rate*60:.2f}/min eta={eta/60:.1f}min "
                      f"last={task['episode_id']} sr_after={row['history_sr_after']:.4f}", flush=True)
    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        cols = ["task_id","step_id","candidate_mec_id","expert_type","expert_closed_loop_sr","candidate_latency_ms",
                "feasibility","swga_utility","selected_mec_id","executed_mec_id","selected_flag","executed_latency_increment_ms"]
        with open(trace_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
            for tr in trace_collector: w.writerow(tr)
        write_json_atomic(out / "trace_summary.json", {
            "trace_path": str(trace_path), "rows": len(trace_collector),
            "valid_decision_steps": len({(x["task_id"], x["step_id"]) for x in trace_collector}),
            "fields": cols})
    aud = audit_rows(rows, tasks, args.split)
    if not aud["audit_pass"]: raise SystemExit(f"final journal audit FAILED: {aud['errors'][:10]}")
    comp = {
        "job_id": args.job_id, "split": args.split, "kind": "swga", "experiment": "K11-A",
        "strategy_key": "swga", "strategy_name": "SWGA", "n_rows": len(rows), "audit_pass": True,
        "metrics": aud["metrics"], "max_actual_formula_error": aud["max_actual_formula_error"],
        "max_sum_step_reward_error": aud["max_sum_step_reward_error"],
        "finished_at": now_bjt(), "elapsed_sec": time.time() - tloop,
    }
    write_json_atomic(out / "complete.json", comp)
    done_p.write_text("ok\n")
    print(f"DONE_EVAL job={args.job_id} n={len(rows)} metrics={json.dumps({k:aud['metrics'].get(k) for k in ('avg_reward','sr','success_avg_single_step_latency_ms','sle','lcsr_120')})}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
