#!/usr/bin/env python3
"""K12-B closed-loop evaluation worker: Dev-300 / Val-Seen, 5-dim expert action with
deterministic minimum-latency feasible MEC execution, 159-d K12-A unified state.
Deterministic eval, no exploration, single continuous task order, K10-A reward unchanged."""
from __future__ import annotations
import argparse, fcntl, hashlib, json, math, os, sys, time
from collections import Counter, deque
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k12b_common as k12b
import k_common as kc
from updates_p9 import act_p9
from k10_common import ref_k10a, sr_estimate, K10_ALPHA, K10_BETA, D_REF_MS
from k11_metrics import compute_metrics, lcsr_curve, audit_journal, read_journal, sha256_file
from k12b_common import atomic_json, now_bjt
ALGO_DISPLAY = k12b.ALGO_DISPLAY


def write_json_atomic(path, obj):
    atomic_json(path, obj)


def append_row_fsync(path, row):
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line); f.flush(); os.fsync(f.fileno())


def build_agent(algo, ck, device):
    cfg = ck["config"]
    if int(ck.get("state_dim", -1)) != k12b.STATE_DIM or int(ck.get("action_dim", -1)) != 5:
        raise RuntimeError("K12-B checkpoint state_dim/action_dim mismatch")
    ag = k12b.make_agents_k12b(algo, device, cfg, k12b.STATE_DIM)
    for k, v in ck["policy"].items():
        if k == "log_alpha":
            with torch.no_grad():
                ag["log_alpha"].copy_(v.to(ag["log_alpha"].device))
        elif k in ag:
            ag[k].load_state_dict(v)
    for v in ag.values():
        if isinstance(v, torch.nn.Module):
            v.eval()
            for p in v.parameters():
                p.requires_grad_(False)
    return ag


def expert_counts(env):
    ex = {k: 0 for k in kc.TYPES}
    for i, v in enumerate(env.model_selection):
        ex[env.nodes[i]["model_type"]] += int(v)
    return ex


def eval_one_task(env, env_cfg, reward, ctx, ag, algo, device, task, rng, q_sr):
    env.start(task); env.clear_cache()
    sr_base = reward.begin_episode()
    hist_before = float(reward.history_sr_raw); hist_clipped_before = float(reward.history_sr_clipped)
    hist_len_before = int(reward.history_len)
    percept = env.perceive()
    s, meta = k12b.build_state_k12b(env, env_cfg, reward, percept, ctx, q_sr)
    if s.shape != (k12b.STATE_DIM,): raise RuntimeError(f"K12-B state dim {s.shape}")
    env.prepare(percept)
    tracker = k12b.K12BDiagnostics()
    ep_r = 0.0; r_lat_sum = 0.0; term_sum = 0.0; terminal_events = 0; n_service_events = 0
    no_feasible_events = 0; no_feasible_initial = False; no_feasible_after_action = False
    chosen_mecs = []
    while True:
        fm5 = np.asarray(meta["feasible_expert_mask"], np.float32) > 0.5
        fm10 = np.asarray(meta["feasible_mec_mask"], np.float32) > 0.5
        if bool(fm5.any()) != bool(fm10.any()):
            raise RuntimeError("K12-B expert feasible mask disagrees with MEC feasible mask")
        tracker.pre_step(s, meta)
        if fm5.any():
            a, _logp, _val = act_p9(algo, ag, s, meta["feasible_expert_mask"], device, rng, 1, explore=False)
            if a is None or not bool(fm5[int(a)]):
                raise RuntimeError(f"K12-B agent selected infeasible/None expert action {a}")
            a = int(a)
            tracker.post_action(meta, a)
            mec = k12b.choose_mec_for_expert(meta, a)
            chosen_mecs.append(mec)
            env.prepare(percept)
            prev_d = float(env.cumulative_coll_latency_ms); prev_t = int(env.completed_inference_count)
            _rew, done_env, _info = env.step(mec)
            new_d = float(env.cumulative_coll_latency_ms); new_t = int(env.completed_inference_count)
            if new_t != prev_t + 1:
                raise RuntimeError(f"valid MEC action did not increment service count {prev_t}->{new_t}")
            n_service_events += 1
            r, rl, term, _c = reward.step(new_d, new_t, bool(done_env), bool(env.success))
            ep_r += r; r_lat_sum += rl; term_sum += term
            if done_env:
                terminal_events += 1
                break
        else:
            if fm5.any():
                raise RuntimeError("K12-B internal: fm5 unexpectedly any in no-feasible branch")
            no_feasible_events += 1
            if n_service_events == 0: no_feasible_initial = True
            else: no_feasible_after_action = True
            t_b = int(env.completed_inference_count)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms); n_svc = int(env.completed_inference_count)
            if n_svc != t_b: raise RuntimeError("service count changed on None step")
            r, rl, term, _c = reward.step(new_d, n_svc, True, bool(env.success))
            ep_r += r; r_lat_sum += rl; term_sum += term; terminal_events += 1
            break
        env.clear_cache(); percept = env.perceive()
        s, meta = k12b.build_state_k12b(env, env_cfg, reward, percept, ctx, q_sr)
        if s.shape != (k12b.STATE_DIM,): raise RuntimeError("K12-B next state dim mismatch")
        env.prepare(percept)
    if not bool(env.done):
        raise RuntimeError("episode loop ended without env.done")
    D = float(env.cumulative_coll_latency_ms); T = int(env.completed_inference_count); success = bool(env.success)
    if T != n_service_events: raise RuntimeError(f"valid service count mismatch {T} vs {n_service_events}")
    comp = reward.components(D, T, success); formula = float(ref_k10a(success, D, T))
    if abs(float(comp["training_reward"]) - formula) > 1e-12: raise RuntimeError("K10Reward.components != ref_k10a")
    if abs(ep_r - formula) > 1e-7: raise RuntimeError(f"episode reward identity mismatch {ep_r} vs {formula}")
    if abs((r_lat_sum + term_sum) - ep_r) > 1e-7: raise RuntimeError("step reward sum mismatch")
    if terminal_events != 1: raise RuntimeError(f"terminal_events {terminal_events} != 1")
    if T == 0 and abs(ep_r) > 1e-10: raise RuntimeError(f"zero-service reward nonzero {ep_r}")
    tr = tracker.summary()
    if tr["state_latency_identity_max_error_ms"] > 1e-3 or tr["state_latency_anomaly_steps"] > 0:
        raise RuntimeError(f"K12-B state latency identity failure {tr['state_latency_identity_max_error_ms']}")
    if tr["mapping_mismatch_count"] != 0 or tr["infeasible_selection_count"] != 0 or tr["same_expert_slower_selections"] != 0:
        raise RuntimeError(f"K12-B expert/mec mapping failure {tr['mapping_mismatch_count']}/{tr['infeasible_selection_count']}/{tr['same_expert_slower_selections']}")
    node_sel = env.model_selection.astype(int).tolist()
    if node_sel != tr["executed_mec_counts"]:
        raise RuntimeError(f"executed MEC counts mismatch env={node_sel} tracker={tr['executed_mec_counts']}")
    if [int(x) for x in chosen_mecs] != [m for m in chosen_mecs]:
        raise RuntimeError("chosen MEC trace invalid")
    expert_env = {k: int(expert_counts(env).get(k, 0)) for k in k12b.EXPERT_ORDER}
    if expert_env != tr["expert_action_counts"]:
        raise RuntimeError(f"expert action counts mismatch env={expert_env} tracker={tr['expert_action_counts']}")
    reward.end_episode(success)
    hist_after = float(sr_estimate(reward.hist)[0]); avg_L = (D / T) if T > 0 else None
    ex = expert_counts(env); tot_ex = sum(ex.values()) or 1
    return {
        "success": success, "failure": env.failure,
        "termination_reason": env.terminated_reason or env.failure or ("success" if success else "unknown"),
        "navigation_steps": int(env.step_idx), "service_attempt_count": int(env.service_attempt_count),
        "valid_mec_service_count": int(T), "valid_service_steps": int(T),
        "cumulative_e2e_ms": float(D), "cumulative_latency_ms": float(D),
        "avg_single_step_latency_ms": avg_L, "actual_episode_reward": float(ep_r),
        "formula_episode_reward": float(comp["training_reward"]), "sum_step_rewards": float(r_lat_sum + term_sum),
        "reward_identity_error": float(abs(ep_r - formula)),
        "history_sr_before": float(sr_base), "history_sr_clipped_before": float(hist_clipped_before),
        "history_sr_after": float(hist_after), "history_len_before": int(hist_len_before),
        "history_len_after": int(len(reward.hist)), "no_feasible_mec_count": int(no_feasible_events),
        "no_feasible_initial": bool(no_feasible_initial), "no_feasible_after_action": bool(no_feasible_after_action),
        "expert_selection_counts": ex, "expert_selection_ratios": {k: ex[k] / tot_ex for k in kc.TYPES},
        "zero_service_task": bool(T == 0), "remaining_energy_j": float(env.remaining_energy_j),
        # K12-B diagnostics
        "expert_action_counts": tr["expert_action_counts"],
        "expert_action_counts_list": tr["expert_action_counts_list"],
        "expert_feasible_step_counts": tr["expert_feasible_step_counts"],
        "expert_feasible_step_counts_list": tr["expert_feasible_step_counts_list"],
        "all5_feasible_steps": tr["all5_feasible_steps"],
        "all5_expert_action_counts": tr["all5_expert_action_counts"],
        "all5_expert_action_counts_list": tr["all5_expert_action_counts_list"],
        "executed_mec_counts": tr["executed_mec_counts"],
        "mec_feasible_step_counts": tr["mec_feasible_step_counts"],
        "expert_action_entropy": tr["expert_action_entropy"],
        "expert_action_entropy_norm": tr["expert_action_entropy_norm"],
        "expert_effective_actions": tr["expert_effective_actions"],
        "expert_action_HHI": tr["expert_action_HHI"],
        "same_expert_comparable_steps": tr["same_expert_comparable_steps"],
        "same_expert_min_latency_selections": tr["same_expert_min_latency_selections"],
        "same_expert_slower_selections": tr["same_expert_slower_selections"],
        "same_expert_min_selection_rate": tr["same_expert_min_selection_rate"],
        "same_expert_regret": tr["same_expert_regret_mean_ms"],
        "same_expert_regret_sum_ms": tr["same_expert_regret_sum_ms"],
        "same_expert_regret_mean_ms": tr["same_expert_regret_mean_ms"],
        "same_expert_regret_max_ms": tr["same_expert_regret_max_ms"],
        "same_expert_regret_values_ms": tr["same_expert_regret_values_ms"],
        "mapping_mismatch_count": tr["mapping_mismatch_count"],
        "infeasible_selection_count": tr["infeasible_selection_count"],
        "chosen_latency_mean_ms": tr["chosen_latency_mean_ms"],
        "expert_min_latency_mean_ms": tr["expert_min_latency_mean_ms"],
        "decision_steps": tr["decision_steps"],
        "state_latency_identity_max_error_ms": tr["state_latency_identity_max_error_ms"],
        "state_latency_identity_mean_error_ms": tr["state_latency_identity_mean_error_ms"],
        "state_min_node_agreement_rate": tr["state_min_node_agreement_rate"],
        "state_pairwise_reversal_rate": tr["state_pairwise_reversal_rate"],
        "state_latency_anomaly_steps": tr["state_latency_anomaly_steps"],
    }


def normalize_existing_row(r, oi, tasks, algo, ep, sha):
    t = tasks[oi]
    if int(r.get("order_idx", -1)) != oi: raise ValueError(f"row {oi} order_idx mismatch")
    if str(r.get("task_id")) != str(t["episode_id"]) or int(r.get("task_index", -1)) != int(t["index"]):
        raise ValueError(f"row {oi} task identity mismatch")
    if r.get("algorithm") != algo or r.get("variant") != "K12-B": raise ValueError(f"row {oi} algo/variant mismatch")
    if int(r.get("checkpoint_episode", -1)) != int(ep): raise ValueError(f"row {oi} checkpoint episode mismatch")
    if r.get("checkpoint_sha256") != sha: raise ValueError(f"row {oi} checkpoint sha mismatch")


def aggregate_diag(rows):
    ex_sel = np.zeros(5, np.int64); ex_feas = np.zeros(5, np.int64); all5_sel = np.zeros(5, np.int64); all5_steps = 0
    mec_sel = np.zeros(10, np.int64); mec_feas = np.zeros(10, np.int64)
    comp = 0; min_sel = 0; slower = 0; reg_sum = 0.0; regs = []; map_err = 0; infeas = 0
    state_max = 0.0; state_sum = 0.0; state_den = 0.0; agree_num = 0.0; agree_den = 0.0; rev_num = 0.0; rev_den = 0.0; anom = 0
    term_counter = Counter(); n_zero = 0; no_feas_tasks = 0
    succ_steps = []; fail_steps = []; succ_L = []; fail_L = []; succ_D = []; fail_D = []; succ_R = []; fail_R = []
    for r in rows:
        ex_sel += np.asarray(r["expert_action_counts_list"], np.int64)
        ex_feas += np.asarray(r["expert_feasible_step_counts_list"], np.int64)
        all5_sel += np.asarray(r["all5_expert_action_counts_list"], np.int64)
        all5_steps += int(r.get("all5_feasible_steps", 0))
        mec_sel += np.asarray(r["executed_mec_counts"], np.int64)
        mec_feas += np.asarray(r["mec_feasible_step_counts"], np.int64)
        comp += int(r.get("same_expert_comparable_steps", 0)); min_sel += int(r.get("same_expert_min_latency_selections", 0))
        slower += int(r.get("same_expert_slower_selections", 0)); reg_sum += float(r.get("same_expert_regret_sum_ms", 0.0))
        regs.extend([float(x) for x in (r.get("same_expert_regret_values_ms") or [])])
        map_err += int(r.get("mapping_mismatch_count", 0)); infeas += int(r.get("infeasible_selection_count", 0))
        state_max = max(state_max, float(r.get("state_latency_identity_max_error_ms", 0.0)))
        if r.get("state_latency_identity_mean_error_ms") is not None:
            w = max(int(r.get("decision_steps", 1)), 1); state_sum += float(r["state_latency_identity_mean_error_ms"]) * w; state_den += w
        if r.get("state_min_node_agreement_rate") is not None:
            w = max(int(r.get("decision_steps", 1)), 1); agree_num += float(r["state_min_node_agreement_rate"]) * w; agree_den += w
        if r.get("state_pairwise_reversal_rate") is not None:
            w = max(int(r.get("decision_steps", 1)), 1); rev_num += float(r["state_pairwise_reversal_rate"]) * w; rev_den += w
        anom += int(r.get("state_latency_anomaly_steps", 0))
        term_counter[str(r.get("termination_reason"))] += 1
        n_zero += int(bool(r.get("zero_service_task"))); no_feas_tasks += int(int(r.get("no_feasible_mec_count", 0)) > 0)
        if bool(r["success"]):
            succ_steps.append(int(r["navigation_steps"])); succ_R.append(float(r["actual_episode_reward"]))
            if r.get("avg_single_step_latency_ms") is not None: succ_L.append(float(r["avg_single_step_latency_ms"]))
            succ_D.append(float(r["cumulative_e2e_ms"]))
        else:
            fail_steps.append(int(r["navigation_steps"])); fail_R.append(float(r["actual_episode_reward"]))
            if r.get("avg_single_step_latency_ms") is not None: fail_L.append(float(r["avg_single_step_latency_ms"]))
            fail_D.append(float(r["cumulative_e2e_ms"]))
    tot = int(ex_sel.sum()); shares = ex_sel / tot if tot else np.zeros(5); nz = shares[shares > 0]
    H = float(-(nz * np.log(nz)).sum()) if len(nz) else 0.0; Hn = H / math.log(5.0) if len(nz) else 0.0
    eff = float(math.exp(H)) if len(nz) else 0.0; HHI = float((shares ** 2).sum())
    top = np.sort(shares)[::-1]
    mtot = int(mec_sel.sum()); mshares = mec_sel / mtot if mtot else np.zeros(10)
    reg_arr = np.asarray(regs, np.float64)
    def q(a, p): return float(np.percentile(a, p)) if a.size else None
    return {
        "n_tasks": len(rows), "n_success": len(succ_steps), "n_failure": len(fail_steps),
        "expert_selection_counts": {k12b.EXPERT_ORDER[i]: int(ex_sel[i]) for i in range(5)},
        "expert_selection_counts_list": ex_sel.tolist(),
        "expert_feasible_step_counts": {k12b.EXPERT_ORDER[i]: int(ex_feas[i]) for i in range(5)},
        "expert_feasible_step_counts_list": ex_feas.tolist(),
        "expert_selection_shares": {k12b.EXPERT_ORDER[i]: float(shares[i]) for i in range(5)},
        "expert_conditional_selection_rate_given_feasible": {k12b.EXPERT_ORDER[i]: (float(ex_sel[i] / ex_feas[i]) if ex_feas[i] > 0 else None) for i in range(5)},
        "all5_experts_feasible_steps": int(all5_steps),
        "all5_expert_selection_shares": {k12b.EXPERT_ORDER[i]: (float(all5_sel[i] / all5_steps) if all5_steps > 0 else None) for i in range(5)},
        "all5_expert_selection_counts": {k12b.EXPERT_ORDER[i]: int(all5_sel[i]) for i in range(5)},
        "used_experts_at_least_once": int((ex_sel > 0).sum()),
        "top1_expert_share": float(top[0]) if tot else None,
        "top2_expert_share": float(top[:2].sum()) if tot else None,
        "top4_expert_share": float(top[:4].sum()) if tot else None,
        "expert_action_entropy_H": H, "expert_action_entropy_norm": Hn,
        "expert_effective_actions_N_eff": eff, "expert_action_HHI": HHI,
        "executed_mec_counts_list": mec_sel.tolist(),
        "executed_mec_shares": {f"G{i+1}": float(mshares[i]) for i in range(10)},
        "mec_feasible_step_counts_list": mec_feas.tolist(),
        "mec_conditional_selection_rate_given_feasible": {f"G{i+1}": (float(mec_sel[i] / mec_feas[i]) if mec_feas[i] > 0 else None) for i in range(10)},
        "used_mec_nodes_at_least_once": int((mec_sel > 0).sum()),
        "same_expert": {
            "comparable_steps": int(comp), "min_selections": int(min_sel), "slower_selections": int(slower),
            "min_selection_rate": (float(min_sel / comp) if comp > 0 else None),
            "slower_selection_rate": (float(slower / comp) if comp > 0 else None),
            "regret_mean_ms": (float(reg_sum / comp) if comp > 0 else None),
            "regret_mean_from_values_ms": (float(reg_arr.mean()) if reg_arr.size else None),
            "regret_p95_ms": q(reg_arr, 95), "regret_max_ms": (float(reg_arr.max()) if reg_arr.size else (0.0 if comp > 0 else None)),
            "conditional_slower_mean_ms": (float(reg_arr[reg_arr > 1e-9].mean()) if np.any(reg_arr > 1e-9) else None),
            "success_comparable_steps": int(sum(int(r.get("same_expert_comparable_steps", 0)) for r in rows if bool(r["success"]))),
            "failure_comparable_steps": int(sum(int(r.get("same_expert_comparable_steps", 0)) for r in rows if not bool(r["success"]))),
        },
        "mapping_mismatch_count": int(map_err), "infeasible_selection_count": int(infeas),
        "state_latency": {"identity_max_abs_error_ms": float(state_max),
                          "identity_mean_abs_error_ms": (float(state_sum / state_den) if state_den else None),
                          "min_node_agreement_rate": (float(agree_num / agree_den) if agree_den else None),
                          "pairwise_reversal_rate": (float(rev_num / rev_den) if rev_den else None),
                          "anomaly_steps_gt_1e-3ms": int(anom)},
        "success_failure": {
            "success_avg_navigation_steps": (float(np.mean(succ_steps)) if succ_steps else None),
            "failure_avg_navigation_steps": (float(np.mean(fail_steps)) if fail_steps else None),
            "success_avg_single_step_latency_ms": (float(np.mean(succ_L)) if succ_L else None),
            "failure_avg_single_step_latency_ms": (float(np.mean(fail_L)) if fail_L else None),
            "success_avg_cumulative_latency_ms": (float(np.mean(succ_D)) if succ_D else None),
            "failure_avg_cumulative_latency_ms": (float(np.mean(fail_D)) if fail_D else None),
            "success_avg_reward": (float(np.mean(succ_R)) if succ_R else None),
            "failure_avg_reward": (float(np.mean(fail_R)) if fail_R else None),
            "termination_reason_counts": dict(term_counter),
            "zero_service_task_count": int(n_zero),
            "tasks_with_any_no_feasible_step": int(no_feas_tasks),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev300", "val_seen"], required=True)
    ap.add_argument("--algorithm", choices=k12b.ALGOS, required=True)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--checkpoint-sha256", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--job-id", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tasks", type=int, default=0)
    args = ap.parse_args()
    split = args.split; algo = args.algorithm; ep = int(args.episode)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    lockf = open(out / "worker.lock", "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"ANOTHER WORKER HOLDS LOCK {out}", flush=True); return 3
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    torch.manual_seed(args.seed); np.random.seed(args.seed); rng = np.random.default_rng(args.seed)
    tasks, _mpath, manifest_sha = k12b.load_tasks(split)
    if split == "dev300" and len(tasks) != 300: raise SystemExit("dev300 tasks != 300")
    if split == "val_seen" and len(tasks) != 2498: raise SystemExit("val_seen tasks != 2498")
    ids_sha = hashlib.sha256("\n".join(str(t["episode_id"]) for t in tasks).encode()).hexdigest()
    if args.max_tasks: tasks = tasks[:args.max_tasks]
    ck_path = Path(args.checkpoint)
    if not ck_path.exists(): raise SystemExit(f"checkpoint not found: {ck_path}")
    ck_sha = sha256_file(ck_path)
    if args.checkpoint_sha256 and args.checkpoint_sha256 != ck_sha:
        raise SystemExit(f"checkpoint SHA mismatch {ck_sha} != {args.checkpoint_sha256}")
    if not args.job_id: args.job_id = f"{split}:K12-B:{algo}:ep{ep}"
    jp = out / "journal.jsonl"; state_p = out / "state.json"; done_p = out / "DONE"
    if done_p.exists() and not args.max_tasks:
        rows = read_journal(jp)
        aud = audit_journal(rows, tasks, split, expect_checkpoint_episode=ep, expect_checkpoint_sha256=ck_sha)
        if aud["audit_pass"]:
            print(f"ALREADY_DONE {args.job_id} n={len(rows)}", flush=True); return 0
        done_p.unlink()
    rows = read_journal(jp, drop_partial=True)
    if len(rows) > len(tasks): raise SystemExit("journal rows > tasks")
    hist = deque(maxlen=100)
    for i, r in enumerate(rows):
        normalize_existing_row(r, i, tasks, algo, ep, ck_sha)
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
        aud = audit_journal(rows, tasks, split, expect_checkpoint_episode=ep, expect_checkpoint_sha256=ck_sha)
        if not aud["audit_pass"]: raise SystemExit(f"complete journal failed audit: {aud['errors'][:10]}")
        diag = aggregate_diag(rows)
        write_json_atomic(out / "complete.json", {
            "job_id": args.job_id, "split": split, "kind": "drl", "variant": "K12-B", "strategy": algo,
            "strategy_name": ALGO_DISPLAY[algo], "algorithm": algo, "checkpoint_episode": ep,
            "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha, "n_rows": len(rows),
            "audit_pass": True, "metrics": aud["metrics"], "diagnostics": diag, "finished_at": now_bjt(),
            "max_reward_error": aud["max_reward_error"], "max_step_reward_error": aud["max_step_reward_error"]})
        done_p.write_text("ok\n"); print(f"ALREADY_COMPLETE {args.job_id} n={len(rows)}", flush=True); return 0
    meta = {"job_id": args.job_id, "split": split, "kind": "drl", "variant": "K12-B",
            "strategy": algo, "strategy_name": ALGO_DISPLAY[algo], "algorithm": algo,
            "checkpoint_episode": ep, "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
            "device": args.device, "gpu_physical": os.environ.get("CUDA_VISIBLE_DEVICES", "unknown"),
            "seed": args.seed, "manifest_sha256": manifest_sha, "task_ids_sha256": ids_sha,
            "n_tasks_expected": len(tasks), "max_tasks_smoke": args.max_tasks or None,
            "state_space_version": "K12-B", "state_mechanism": k12b.STATE_MECHANISM,
            "action_space": {"dim": 5, "order": list(k12b.EXPERT_ORDER), "mapping": "expert id -> min d_coll feasible MEC, tie lower node index"},
            "reward": {"config_name": "K10-A", "alpha": K10_ALPHA, "beta": K10_BETA, "lambda_hist": 0.0,
                       "d_ref_ms": D_REF_MS, "gamma": 1.0}, "started_or_resumed_at": now_bjt()}
    rmp = out / "run_meta.json"
    if not rmp.exists(): write_json_atomic(rmp, meta)
    else:
        old = json.loads(rmp.read_text())
        for k in ("split", "strategy", "checkpoint_sha256", "variant", "n_tasks_expected"):
            if str(old.get(k)) != str(meta.get(k)): raise SystemExit(f"run_meta mismatch {k}")
    t0 = time.time()
    pool, env_cfg, env, ctx = k12b.make_env(args.device)
    qt, q_sr = k12b.load_q_sr()
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
    if ck.get("k12b") is not True or ck.get("k12b_variant") != "K12-B": raise SystemExit("checkpoint is not valid K12-B checkpoint")
    if ck.get("algorithm") != algo: raise SystemExit("checkpoint algorithm mismatch")
    if int(ck.get("state_dim", -1)) != 159 or int(ck.get("action_dim", -1)) != 5: raise SystemExit("K12-B state/action dim mismatch")
    if ck.get("state_mode") != "pred": raise SystemExit("K12-B state_mode must be pred")
    if int(ck.get("episode", -1)) != ep: raise SystemExit(f"checkpoint episode mismatch {ck.get('episode')} vs {ep}")
    if ck.get("predictor_sha") and ck["predictor_sha"] != dict(ctx.sha): raise SystemExit("predictor SHA mismatch")
    if abs(float(ck.get("alpha", -1)) - K10_ALPHA) > 1e-12 or abs(float(ck.get("beta", -1)) - K10_BETA) > 1e-12:
        raise SystemExit("checkpoint reward params mismatch")
    ag = build_agent(algo, ck, args.device)
    del ck; torch.cuda.empty_cache()
    reward = k12b.k11c.make_k11_reward(); reward.hist.clear(); reward.hist.extend(list(hist))
    print(f"WORKER_START job={args.job_id} split={split} algo={algo} ep={ep} start={start}/{len(tasks)} device={args.device} load_sec={time.time()-t0:.1f}", flush=True)
    tloop = time.time(); n_new = 0
    for oi in range(start, len(tasks)):
        task = tasks[oi]
        res = eval_one_task(env, env_cfg, reward, ctx, ag, algo, args.device, task, rng, q_sr)
        row = {"split": split, "kind": "drl", "variant": "K12-B", "algorithm": algo,
               "strategy": algo, "strategy_name": ALGO_DISPLAY[algo],
               "checkpoint_episode": ep, "checkpoint_sha256": ck_sha,
               "task_index": int(task["index"]), "task_id": task["episode_id"], "order_idx": int(oi),
               "map": task["map"], **res, "result_source": "k12b_continuous_closed_loop",
               "action_semantics": {"raw_policy_action_space": "expert action id 0..4", "selected_expert_id": "expert action id", "executed_mec_id": "min-latency feasible MEC of selected expert"},
               "timestamp": time.time()}
        append_row_fsync(jp, row); rows.append(row); n_new += 1
        state_obj = {"job_id": args.job_id, "split": split, "variant": "K12-B", "algorithm": algo,
                     "checkpoint_episode": ep, "checkpoint_sha256": ck_sha, "completed_tasks": len(rows),
                     "next_task_index": int(tasks[oi + 1]["index"]) if oi + 1 < len(tasks) else None,
                     "next_task_id": tasks[oi + 1]["episode_id"] if oi + 1 < len(tasks) else None,
                     "history_len": int(len(reward.hist)), "history_sr_next_raw": float(sr_estimate(reward.hist)[0]),
                     "task_order_manifest_sha256": manifest_sha, "task_ids_sha256": ids_sha,
                     "last_completed_task_id": task["episode_id"], "last_update_time": time.time(),
                     "updated_at": now_bjt(), "done": len(rows) == len(tasks)}
        write_json_atomic(state_p, state_obj)
        if n_new % 10 == 0 or oi + 1 == len(tasks):
            el = time.time() - tloop; rate = n_new / max(el, 1e-9); eta = (len(tasks) - oi - 1) / max(rate, 1e-9)
            print(f"[{split}/K12-B/{algo}/ep{ep}] {oi+1}/{len(tasks)} rate={rate*60:.2f}/min eta={eta/60:.1f}min last={task['episode_id']}", flush=True)
    aud = audit_journal(rows, tasks, split, expect_checkpoint_episode=ep, expect_checkpoint_sha256=ck_sha)
    if not aud["audit_pass"]: raise SystemExit(f"final journal audit FAILED: {aud['errors'][:10]}")
    diag = aggregate_diag(rows)
    if diag["state_latency"]["identity_max_abs_error_ms"] > 1e-3 or diag["state_latency"]["anomaly_steps_gt_1e-3ms"] > 0:
        raise SystemExit(f"K12-B latency identity audit failed: {diag['state_latency']}")
    if diag["mapping_mismatch_count"] != 0 or diag["infeasible_selection_count"] != 0 or diag["same_expert"]["slower_selections"] != 0:
        raise SystemExit(f"K12-B action mapping audit failed: map={diag['mapping_mismatch_count']} inf={diag['infeasible_selection_count']} slower={diag['same_expert']['slower_selections']}")
    comp = {"job_id": args.job_id, "split": split, "kind": "drl", "variant": "K12-B",
            "strategy": algo, "strategy_name": ALGO_DISPLAY[algo], "algorithm": algo,
            "checkpoint_episode": ep, "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
            "n_rows": len(rows), "audit_pass": True, "metrics": aud["metrics"], "diagnostics": diag,
            "max_reward_error": aud["max_reward_error"], "max_step_reward_error": aud["max_step_reward_error"],
            "max_history_before_error": aud["max_history_before_error"], "max_history_after_error": aud["max_history_after_error"],
            "finished_at": now_bjt(), "elapsed_sec": time.time() - tloop,
            "reward_identity_pass": True, "state_latency_identity_pass": True, "action_mapping_pass": True}
    write_json_atomic(out / "complete.json", comp); done_p.write_text("ok\n")
    print(f"DONE_EVAL job={args.job_id} n={len(rows)} metrics={json.dumps(aud['metrics'])} diag_same_expert={json.dumps(diag['same_expert'])} state_lat={json.dumps(diag['state_latency'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
