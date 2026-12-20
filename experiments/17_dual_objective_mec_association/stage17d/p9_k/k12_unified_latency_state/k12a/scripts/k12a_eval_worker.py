#!/usr/bin/env python3
"""K12-A closed-loop evaluation worker (Dev-300 / Val-Seen, continuous task order).
Deterministic eval, caller-provided K12-A checkpoint, unified-latency state with
legacy predictor branch, unchanged K10-A reward, per-task diagnostic aggregates."""
from __future__ import annotations
import argparse, fcntl, hashlib, json, math, os, sys, time
from collections import deque
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k12a_common as k12
import k_common as kc
import train17c as base
from updates_p9 import act_p9, make_agents_p9
from k10_common import ref_k10a, sr_estimate, K10_ALPHA, K10_BETA, D_REF_MS
from k11_metrics import (compute_metrics, lcsr_curve, audit_journal, read_journal, sha256_file)
from k12a_common import atomic_json, now_bjt

ALGO_DISPLAY = k12.ALGO_DISPLAY


def write_json_atomic(path, obj):
    atomic_json(path, obj)


def append_row_fsync(path, row):
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line); f.flush(); os.fsync(f.fileno())


def build_agent(algo, ck, device):
    cfg = ck["config"]
    ag = make_agents_p9(algo, device, cfg, int(ck["state_dim"]))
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
    s, meta = k12.build_state_k12a(env, env_cfg, reward, percept, ctx, q_sr)
    if s.shape != (159,):
        raise RuntimeError(f"K12-A state dim {s.shape}")
    env.prepare(percept)
    ep_r = 0.0; r_lat_sum = 0.0; term_sum = 0.0; terminal_events = 0; n_service_events = 0
    no_feasible_events = 0; no_feasible_initial = False; no_feasible_after_action = False
    feasible_counts = np.zeros(10, np.int64)
    all10_selected = np.zeros(10, np.int64); all10_steps = 0
    se_comp = 0; se_min = 0; se_slower = 0; se_regret_sum = 0.0; se_regrets = []
    selected_lat_sum = 0.0; min_feas_lat_sum = 0.0; decision_steps = 0
    state_max_err = 0.0; state_err_sum = 0.0; state_err_n = 0; state_anomaly_steps = 0
    state_min_node_ok = 0; state_steps = 0; state_rev_pairs = 0; state_pairs = 0
    idxs = np.arange(10, dtype=np.int64)
    while True:
        lat = np.asarray(meta["candidate_service_latency_ms"], dtype=np.float64)
        fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
        # continuous K12-A state latency consistency checks
        svec = np.asarray(s, dtype=np.float64)
        base5 = svec[9 + 7 * idxs] * 100.0
        s77 = svec[77:87] * 400.0
        err_a = np.abs(base5 - lat); err_b = np.abs(s77 - lat); err_c = np.abs(base5 - s77)
        e_now = float(max(err_a.max(), err_b.max(), err_c.max()))
        if e_now > state_max_err: state_max_err = e_now
        state_err_sum += float(err_a.sum() + err_b.sum() + err_c.sum()); state_err_n += 30
        state_steps += 1
        if e_now > 1e-3: state_anomaly_steps += 1
        ma = lat.min(); mb = base5.min()
        if set(np.where(lat <= ma + 1e-4)[0].tolist()) & set(np.where(base5 <= mb + 1e-4)[0].tolist()):
            state_min_node_ok += 1
        for ii in range(10):
            for jj in range(ii + 1, 10):
                d0 = base5[ii] - base5[jj]; d1 = lat[ii] - lat[jj]
                if abs(d0) < 1e-12 or abs(d1) < 1e-12: continue
                state_pairs += 1
                if (d0 > 0) != (d1 > 0): state_rev_pairs += 1
        feasible_counts += fm.astype(np.int64)
        if fm.any():
            a, _logp, _val = act_p9(algo, ag, s, meta["feasible_mec_mask"], device, rng, 1, explore=False)
            if a is None or not bool(fm[int(a)]):
                raise RuntimeError(f"agent selected infeasible/None action {a}")
            a = int(a); decision_steps += 1
            selected_lat_sum += float(lat[a]); min_feas_lat_sum += float(lat[fm].min())
            if bool(fm.all()):
                all10_steps += 1; all10_selected[a] += 1
            chosen_expert = env.nodes[a]["model_type"]
            same = [j for j in range(10) if bool(fm[j]) and env.nodes[j]["model_type"] == chosen_expert]
            if len(same) >= 2:
                dmin = min(float(lat[j]) for j in same); dsel = float(lat[a])
                reg = max(0.0, dsel - dmin)
                se_comp += 1; se_regret_sum += reg; se_regrets.append(round(float(reg), 6))
                if dsel <= dmin + 1e-9: se_min += 1
                else: se_slower += 1
            env.prepare(percept)
            prev_d = float(env.cumulative_coll_latency_ms); prev_t = int(env.completed_inference_count)
            _rew, done_env, _info = env.step(a)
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
        s, meta = k12.build_state_k12a(env, env_cfg, reward, percept, ctx, q_sr)
        if s.shape != (159,): raise RuntimeError("K12-A next state dim mismatch")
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
    if state_max_err > 1e-3:
        raise RuntimeError(f"K12-A state latency identity error {state_max_err} > 1e-3 ms")
    reward.end_episode(success)
    hist_after = float(sr_estimate(reward.hist)[0]); avg_L = (D / T) if T > 0 else None
    node_sel = env.model_selection.astype(int).tolist(); ex = expert_counts(env); tot_ex = sum(ex.values()) or 1
    feas_mean = float(np.mean(feasible_counts)) if len(feasible_counts) else None
    return {
        "success": success, "failure": env.failure,
        "termination_reason": env.terminated_reason or env.failure or ("success" if success else "unknown"),
        "navigation_steps": int(env.step_idx), "service_attempt_count": int(env.service_attempt_count),
        "valid_mec_service_count": int(T), "cumulative_e2e_ms": float(D),
        "avg_single_step_latency_ms": avg_L, "actual_episode_reward": float(ep_r),
        "formula_episode_reward": float(comp["training_reward"]), "sum_step_rewards": float(r_lat_sum + term_sum),
        "reward_identity_error": float(abs(ep_r - formula)),
        "history_sr_before": float(sr_base), "history_sr_clipped_before": float(hist_clipped_before),
        "history_sr_after": float(hist_after), "history_len_before": int(hist_len_before),
        "history_len_after": int(len(reward.hist)), "no_feasible_mec_count": int(no_feasible_events),
        "no_feasible_initial": bool(no_feasible_initial), "no_feasible_after_action": bool(no_feasible_after_action),
        "expert_selection_counts": ex, "zero_service_task": bool(T == 0),
        "remaining_energy_j": float(env.remaining_energy_j),
        # K12-A diagnostics
        "node_selection_counts": node_sel, "node_feasible_step_counts": feasible_counts.tolist(),
        "all10_feasible_step_count": int(all10_steps), "all10_feasible_node_selection_counts": all10_selected.tolist(),
        "same_expert_comparable_steps": int(se_comp), "same_expert_min_latency_selections": int(se_min),
        "same_expert_slower_selections": int(se_slower), "same_expert_regret_sum_ms": float(se_regret_sum),
        "same_expert_regret_mean_ms": (float(se_regret_sum) / se_comp if se_comp > 0 else None),
        "same_expert_regret_values_ms": se_regrets,
        "selected_candidate_latency_mean_ms": (float(selected_lat_sum) / decision_steps if decision_steps > 0 else None),
        "minimum_feasible_latency_mean_ms": (float(min_feas_lat_sum) / decision_steps if decision_steps > 0 else None),
        "decision_steps": int(decision_steps), "feasible_mean": feas_mean,
        "feasible_min": int(feasible_counts.min()) if len(feasible_counts) else None,
        "state_latency_identity_max_error_ms": float(state_max_err),
        "state_latency_identity_mean_error_ms": (float(state_err_sum) / state_err_n if state_err_n > 0 else None),
        "state_min_node_agreement_rate": (float(state_min_node_ok) / state_steps if state_steps > 0 else None),
        "state_pairwise_reversal_rate": (float(state_rev_pairs) / state_pairs if state_pairs > 0 else None),
        "state_latency_anomaly_steps": int(state_anomaly_steps),
    }


def normalize_existing_row(r, oi, tasks, algo, ep, sha):
    t = tasks[oi]
    if int(r.get("order_idx", -1)) != oi: raise ValueError(f"row {oi} order_idx mismatch")
    if str(r.get("task_id")) != str(t["episode_id"]) or int(r.get("task_index", -1)) != int(t["index"]):
        raise ValueError(f"row {oi} task identity mismatch")
    if r.get("algorithm") != algo or r.get("variant") != "K12-A": raise ValueError(f"row {oi} algo/variant mismatch")
    if int(r.get("checkpoint_episode", -1)) != int(ep): raise ValueError(f"row {oi} checkpoint episode mismatch")
    if r.get("checkpoint_sha256") != sha: raise ValueError(f"row {oi} checkpoint sha mismatch")
    if r.get("split") not in (None, "dev300", "val_seen"): raise ValueError("row split mismatch")


def aggregate_diag(rows):
    node_sel = np.zeros(10, np.int64); node_feas = np.zeros(10, np.int64); all10_sel = np.zeros(10, np.int64)
    all10_steps = 0; comp = 0; min_sel = 0; slower = 0; reg_sum = 0.0; regrets = []
    ex_tot = {k: 0 for k in kc.TYPES}
    lat_max = 0.0; lat_mean_num = 0.0; lat_mean_den = 0.0; anomaly = 0
    min_ok_num = 0.0; min_ok_den = 0.0; rev_num = 0.0; rev_den = 0.0
    succ_reg = []; fail_reg = []; succ_comp = 0; fail_comp = 0
    for r in rows:
        node_sel += np.asarray(r["node_selection_counts"], np.int64)
        node_feas += np.asarray(r["node_feasible_step_counts"], np.int64)
        all10_sel += np.asarray(r["all10_feasible_node_selection_counts"], np.int64)
        all10_steps += int(r["all10_feasible_step_count"])
        c = int(r["same_expert_comparable_steps"]); comp += c
        min_sel += int(r["same_expert_min_latency_selections"]); slower += int(r["same_expert_slower_selections"])
        reg_sum += float(r["same_expert_regret_sum_ms"])
        rv = [float(x) for x in (r.get("same_expert_regret_values_ms") or [])]
        regrets.extend(rv)
        if bool(r["success"]): succ_reg.extend(rv); succ_comp += c
        else: fail_reg.extend(rv); fail_comp += c
        for k, v in (r.get("expert_selection_counts") or {}).items(): ex_tot[k] = ex_tot.get(k, 0) + int(v)
        lat_max = max(lat_max, float(r.get("state_latency_identity_max_error_ms", 0.0)))
        if r.get("state_latency_identity_mean_error_ms") is not None:
            # weight by nonempty tasks approx? mean across decision states unavailable; store mean of per-task means weighted by decision_steps
            w = max(int(r.get("decision_steps", 1)), 1)
            lat_mean_num += float(r["state_latency_identity_mean_error_ms"]) * w; lat_mean_den += w
        anomaly += int(r.get("state_latency_anomaly_steps", 0))
        if r.get("state_min_node_agreement_rate") is not None:
            w = max(int(r.get("navigation_steps", 1)), 1)
            min_ok_num += float(r["state_min_node_agreement_rate"]) * w; min_ok_den += w
        if r.get("state_pairwise_reversal_rate") is not None:
            w = max(int(r.get("navigation_steps", 1)), 1)
            rev_num += float(r["state_pairwise_reversal_rate"]) * w; rev_den += w
    reg_arr = np.asarray(regrets, np.float64); succ_arr = np.asarray(succ_reg, np.float64); fail_arr = np.asarray(fail_reg, np.float64)
    tot_nodes = int(node_sel.sum())
    shares = node_sel / tot_nodes if tot_nodes else np.zeros(10)
    nz = shares[shares > 0]
    H = float(-(nz * np.log(nz)).sum()) if len(nz) else 0.0
    H_norm = H / math.log(10.0) if len(nz) else 0.0
    eff = float(math.exp(H)) if len(nz) else 0.0
    HHI = float((shares ** 2).sum())
    top = np.sort(shares)[::-1]
    ex_tot_all = sum(ex_tot.values()) or 1
    def q(a, p):
        return float(np.percentile(a, p)) if a.size else None
    return {
        "n_tasks": len(rows),
        "node_selection_counts": node_sel.tolist(), "node_feasible_step_counts": node_feas.tolist(),
        "node_selection_shares": {f"G{i+1}": float(shares[i]) for i in range(10)},
        "conditional_selection_rate_given_feasible": {f"G{i+1}": (float(node_sel[i] / node_feas[i]) if node_feas[i] > 0 else None) for i in range(10)},
        "all10_feasible_steps": int(all10_steps), "all10_feasible_node_selection_shares": {f"G{i+1}": (float(all10_sel[i] / all10_steps) if all10_steps else None) for i in range(10)},
        "used_nodes": int((node_sel > 0).sum()), "used_experts": int(sum(1 for v in ex_tot.values() if v > 0)),
        "top1_share": float(top[0]) if len(top) else None, "top2_share": float(top[:2].sum()) if len(top) else None,
        "top4_share": float(top[:4].sum()) if len(top) else None,
        "entropy_H": H, "entropy_norm": H_norm, "effective_actions": eff, "HHI": HHI,
        "expert_selection_counts": ex_tot, "expert_selection_shares": {k: float(v / ex_tot_all) for k, v in ex_tot.items()},
        "same_expert": {
            "comparable_steps": int(comp), "min_selections": int(min_sel), "slower_selections": int(slower),
            "min_selection_rate": (float(min_sel / comp) if comp else None),
            "slower_selection_rate": (float(slower / comp) if comp else None),
            "regret_mean_ms": (float(reg_sum / comp) if comp else None),
            "regret_p95_ms": q(reg_arr, 95), "regret_max_ms": (float(reg_arr.max()) if reg_arr.size else None),
            "conditional_slower_mean_ms": (float(reg_arr[reg_arr > 1e-9].mean()) if np.any(reg_arr > 1e-9) else None),
            "success_comparable_steps": int(succ_comp), "success_regret_sum_ms": float(succ_arr.sum()) if succ_arr.size else 0.0,
            "success_regret_mean_ms": (float(succ_arr.mean()) if succ_arr.size else None),
            "success_regret_p95_ms": q(succ_arr, 95),
            "failure_comparable_steps": int(fail_comp), "failure_regret_sum_ms": float(fail_arr.sum()) if fail_arr.size else 0.0,
            "failure_regret_mean_ms": (float(fail_arr.mean()) if fail_arr.size else None),
            "failure_regret_p95_ms": q(fail_arr, 95),
        },
        "state_latency": {
            "identity_max_abs_error_ms": float(lat_max),
            "identity_mean_abs_error_ms": (float(lat_mean_num / lat_mean_den) if lat_mean_den else None),
            "min_node_agreement_rate": (float(min_ok_num / min_ok_den) if min_ok_den else None),
            "pairwise_reversal_rate": (float(rev_num / rev_den) if rev_den else None),
            "anomaly_steps_gt_1e-3ms": int(anomaly),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev300", "val_seen"], required=True)
    ap.add_argument("--algorithm", choices=k12.ALGOS, required=True)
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
    tasks, _mpath, manifest_sha = k12.load_tasks(split)
    if split == "dev300" and len(tasks) != 300: raise SystemExit("dev300 tasks != 300")
    if split == "val_seen" and len(tasks) != 2498: raise SystemExit("val_seen tasks != 2498")
    ids_sha = hashlib.sha256("\n".join(str(t["episode_id"]) for t in tasks).encode()).hexdigest()
    if args.max_tasks: tasks = tasks[:args.max_tasks]
    ck_path = Path(args.checkpoint)
    if not ck_path.exists(): raise SystemExit(f"checkpoint not found: {ck_path}")
    ck_sha = sha256_file(ck_path)
    if args.checkpoint_sha256 and args.checkpoint_sha256 != ck_sha:
        raise SystemExit(f"checkpoint SHA mismatch {ck_sha} != {args.checkpoint_sha256}")
    if not args.job_id:
        args.job_id = f"{split}:K12-A:{algo}:ep{ep}"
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
            "job_id": args.job_id, "split": split, "kind": "drl", "variant": "K12-A",
            "strategy": algo, "strategy_name": ALGO_DISPLAY[algo], "algorithm": algo,
            "checkpoint_episode": ep, "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
            "n_rows": len(rows), "audit_pass": True, "metrics": aud["metrics"],
            "diagnostics": diag, "finished_at": now_bjt(), "max_reward_error": aud["max_reward_error"],
            "max_step_reward_error": aud["max_step_reward_error"]})
        done_p.write_text("ok\n"); print(f"ALREADY_COMPLETE {args.job_id} n={len(rows)}", flush=True); return 0
    meta = {"job_id": args.job_id, "split": split, "kind": "drl", "variant": "K12-A",
            "strategy": algo, "strategy_name": ALGO_DISPLAY[algo], "algorithm": algo,
            "checkpoint_episode": ep, "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
            "device": args.device, "seed": args.seed, "manifest_sha256": manifest_sha,
            "task_ids_sha256": ids_sha, "n_tasks_expected": len(tasks), "max_tasks_smoke": args.max_tasks or None,
            "state_space_version": "K12-A", "state_mechanism": k12.STATE_MECHANISM,
            "reward": {"config_name": "K10-A", "alpha": K10_ALPHA, "beta": K10_BETA, "lambda_hist": 0.0,
                       "d_ref_ms": D_REF_MS, "gamma": 1.0}, "started_or_resumed_at": now_bjt()}
    rmp = out / "run_meta.json"
    if not rmp.exists(): write_json_atomic(rmp, meta)
    else:
        old = json.loads(rmp.read_text())
        for k in ("split", "strategy", "checkpoint_sha256", "variant", "n_tasks_expected"):
            if str(old.get(k)) != str(meta.get(k)): raise SystemExit(f"run_meta mismatch {k}")
    t0 = time.time()
    pool, env_cfg, env, ctx = k12.make_env(args.device)
    qt, q_sr = k12.load_q_sr()
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
    if ck.get("k12a") is not True or ck.get("k12a_variant") != "K12-A":
        raise SystemExit("checkpoint is not valid K12-A checkpoint")
    if ck.get("algorithm") != algo: raise SystemExit("checkpoint algorithm mismatch")
    if int(ck.get("state_dim", -1)) != 159: raise SystemExit("K12-A state_dim must be 159")
    if ck.get("state_mode") != "pred": raise SystemExit("K12-A state_mode must be pred")
    if int(ck.get("episode", -1)) != ep: raise SystemExit(f"checkpoint episode mismatch {ck.get('episode')} vs {ep}")
    if ck.get("predictor_sha") and ck["predictor_sha"] != dict(ctx.sha): raise SystemExit("predictor SHA mismatch")
    if abs(float(ck.get("alpha", -1)) - K10_ALPHA) > 1e-12 or abs(float(ck.get("beta", -1)) - K10_BETA) > 1e-12:
        raise SystemExit("checkpoint reward params mismatch")
    ag = build_agent(algo, ck, args.device)
    del ck; torch.cuda.empty_cache()
    reward = k12.k11c.make_k11_reward(); reward.hist.clear(); reward.hist.extend(list(hist))
    print(f"WORKER_START job={args.job_id} split={split} algo={algo} ep={ep} start={start}/{len(tasks)} device={args.device} load_sec={time.time()-t0:.1f}", flush=True)
    tloop = time.time(); n_new = 0
    for oi in range(start, len(tasks)):
        task = tasks[oi]
        res = eval_one_task(env, env_cfg, reward, ctx, ag, algo, args.device, task, rng, q_sr)
        row = {"split": split, "kind": "drl", "variant": "K12-A", "algorithm": algo,
               "strategy": algo, "strategy_name": ALGO_DISPLAY[algo],
               "checkpoint_episode": ep, "checkpoint_sha256": ck_sha,
               "task_index": int(task["index"]), "task_id": task["episode_id"], "order_idx": int(oi),
               "map": task["map"], **res, "result_source": "k12a_continuous_closed_loop", "timestamp": time.time()}
        append_row_fsync(jp, row); rows.append(row); n_new += 1
        state_obj = {"job_id": args.job_id, "split": split, "variant": "K12-A", "algorithm": algo,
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
            print(f"[{split}/K12-A/{algo}/ep{ep}] {oi+1}/{len(tasks)} rate={rate*60:.2f}/min eta={eta/60:.1f}min last={task['episode_id']}", flush=True)
    aud = audit_journal(rows, tasks, split, expect_checkpoint_episode=ep, expect_checkpoint_sha256=ck_sha)
    if not aud["audit_pass"]: raise SystemExit(f"final journal audit FAILED: {aud['errors'][:10]}")
    diag = aggregate_diag(rows)
    if diag["state_latency"]["identity_max_abs_error_ms"] > 1e-3 or diag["state_latency"]["anomaly_steps_gt_1e-3ms"] > 0:
        raise SystemExit(f"K12-A latency identity audit failed: {diag['state_latency']}")
    comp = {"job_id": args.job_id, "split": split, "kind": "drl", "variant": "K12-A",
            "strategy": algo, "strategy_name": ALGO_DISPLAY[algo], "algorithm": algo,
            "checkpoint_episode": ep, "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
            "n_rows": len(rows), "audit_pass": True, "metrics": aud["metrics"], "diagnostics": diag,
            "max_reward_error": aud["max_reward_error"], "max_step_reward_error": aud["max_step_reward_error"],
            "max_history_before_error": aud["max_history_before_error"], "max_history_after_error": aud["max_history_after_error"],
            "finished_at": now_bjt(), "elapsed_sec": time.time() - tloop,
            "reward_identity_pass": True, "state_latency_identity_pass": True}
    write_json_atomic(out / "complete.json", comp); done_p.write_text("ok\n")
    print(f"DONE_EVAL job={args.job_id} n={len(rows)} metrics={json.dumps(aud['metrics'])} diag_same_expert={json.dumps(diag['same_expert'])} state_lat={json.dumps(diag['state_latency'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
