#!/usr/bin/env python3
"""Closed-loop deterministic eval worker (Dev-300 / Val-Seen) for PPO-E and LR5 tasks.

Original K11-A env/state/reward/pool/task order/seed; every decision step does
MEC association; deterministic PPO argmax with mask_final (PPO-E physical
dominance mask; LR5 original feasible mask). No online learning/param updates.
"""
from __future__ import annotations

import argparse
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
import pe_common as pc
import k10_common as k10c

TOL = 1e-7


def expert_counts(env):
    ex = {k: 0 for k in pc.EXPERT_ORDER}
    for i, v in enumerate(env.model_selection):
        ex[env.nodes[i]["model_type"]] += int(v)
    return ex


def selected_mec_counts(env):
    return {str(i): int(v) for i, v in enumerate(env.model_selection)}


def new_task_diag():
    d = pc.new_pe_diag()
    d.update({"selected_dominated_count": 0, "dominated_available_total": 0,
              "policy_entropy_sum": 0.0, "policy_entropy_steps": 0})
    return d


def eval_one_task(env, env_cfg, reward, ctx, ag, task, device, task_def, q_sr, q_f1, step_record=None):
    dominance = bool(task_def["dominance_mask"])
    env.start(task); env.clear_cache()
    sr_base = float(reward.begin_episode())
    hist_before = float(reward.history_sr_raw)
    hist_clipped_before = float(reward.history_sr_clipped)
    hist_len_before = int(reward.history_len)
    percept = env.perceive()
    s, meta = pc.build_state(env, env_cfg, reward, percept, ctx, q_sr, q_f1)
    env.prepare(percept)
    ep_r = 0.0; r_lat_sum = 0.0; term_sum = 0.0
    terminal_events = 0; n_service_events = 0
    no_feasible_events = 0; no_feasible_initial = False; no_feasible_after_action = False
    diag = new_task_diag()
    while True:
        lats, ens, mts, fm = pc.candidate_arrays(env, meta)
        if dominance:
            mask_final, dominated, dominators = pc.compute_dominance_mask(lats, ens, mts, fm)
            if fm.any() and not mask_final.any():
                raise RuntimeError("dominance mask deleted all feasible actions (eval)")
            if not np.all(mask_final <= fm):
                raise RuntimeError("eval mask_final not subset of original feasible mask")
        else:
            mask_final = fm
        if not mask_final.any():
            # original K11-A no-feasible handling: agent outputs None; env handles no feasible
            no_feasible_events += 1
            t_b = int(env.completed_inference_count)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms)
            n_svc = int(env.completed_inference_count)
            if n_svc != t_b:
                raise RuntimeError("completed_inference_count changed on None step")
            r, rl, term, _c = reward.step(new_d, n_svc, True, bool(env.success))
            ep_r += r; r_lat_sum += rl; term_sum += term; terminal_events += 1
            if n_service_events == 0:
                no_feasible_initial = True
            else:
                no_feasible_after_action = True
            break
        a, probs, pa, val = pc.deterministic_action(ag, s, mask_final, device)
        if a is None:
            raise RuntimeError("deterministic action None with nonempty mask_final")
        if not bool(mask_final[a]) or not bool(fm[a]):
            raise RuntimeError(f"eval action {a} violates mask")
        info = pc.dominance_step_info(lats, ens, mts, fm, mask_final, a)
        pc.accumulate_pe_diag(diag, info)
        diag["selected_dominated_count"] += int(bool(info.get("selected_is_dominated_pre_mask")))
        diag["dominated_available_total"] += int(info.get("n_dominated_available", 0))
        if dominance and info.get("selected_is_dominated_pre_mask"):
            raise RuntimeError(f"PPO-E eval selected dominated action {a}")
        if probs is not None:
            pp = np.asarray(probs, np.float64)
            ent = float(-np.sum(pp * np.log(np.clip(pp, 1e-12, 1.0))))
            diag["policy_entropy_sum"] += ent; diag["policy_entropy_steps"] += 1
        if step_record is not None and info.get("same_expert_comparable"):
            step_record.append(float(info["same_expert_regret_ms"]))
        env.prepare(percept)
        prev_d = float(env.cumulative_coll_latency_ms); prev_t = int(env.completed_inference_count)
        _rew, done_env, _info = env.step(int(a))
        new_d = float(env.cumulative_coll_latency_ms); new_t = int(env.completed_inference_count)
        if new_t != prev_t + 1:
            raise RuntimeError(f"service count did not increment: {prev_t}->{new_t}")
        n_service_events += 1
        r, rl, term, _c = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        ep_r += r; r_lat_sum += rl; term_sum += term
        if done_env:
            terminal_events += 1
            break
        env.clear_cache(); percept2 = env.perceive()
        s2, meta2 = pc.build_state(env, env_cfg, reward, percept2, ctx, q_sr, q_f1)
        if not bool(np.any(np.asarray(meta2["feasible_mec_mask"]) > 0.5)):
            no_feasible_events += 1
            if n_service_events == 0:
                no_feasible_initial = True
            else:
                no_feasible_after_action = True
            t_b = int(env.completed_inference_count)
            env.step(None)
            new_d2 = float(env.cumulative_coll_latency_ms); n2 = int(env.completed_inference_count)
            if n2 != t_b:
                raise RuntimeError("completed_inference_count changed on after-action None step")
            r2, rl2, term2, _c2 = reward.step(new_d2, n2, True, bool(env.success))
            ep_r += r2; r_lat_sum += rl2; term_sum += term2; terminal_events += 1
            break
        s, meta, percept = s2, meta2, percept2
    if not bool(env.done):
        raise RuntimeError("episode loop ended without env.done")
    D = float(env.cumulative_coll_latency_ms); T = int(env.completed_inference_count)
    success = bool(env.success)
    if T != n_service_events:
        raise RuntimeError(f"valid service count mismatch: env={T} events={n_service_events}")
    comp = reward.components(D, T, success)
    formula = float(k10c.ref_k10a(success, D, T))
    if abs(float(comp["training_reward"]) - formula) > 1e-12:
        raise RuntimeError("K10Reward.components != ref_k10a")
    if abs(ep_r - formula) > 1e-8:
        raise RuntimeError(f"episode reward identity mismatch: {ep_r} vs {formula}")
    if abs((r_lat_sum + term_sum) - ep_r) > 1e-8:
        raise RuntimeError("step reward sum mismatch")
    if terminal_events != 1:
        raise RuntimeError(f"terminal_events != 1: {terminal_events}")
    if T == 0 and abs(ep_r) > 1e-12:
        raise RuntimeError(f"zero-service reward nonzero: {ep_r}")
    reward.end_episode(success)
    hist_after = float(k10c.sr_estimate(reward.hist)[0])
    avg_L = (D / T) if T > 0 else None
    ex = expert_counts(env)
    diag_fin = pc.finalize_pe_diag(diag)
    nsteps = int(diag["n_decision_steps"])
    out = {
        "success": bool(success), "failure": env.failure,
        "termination_reason": env.terminated_reason or env.failure or ("success" if success else "unknown"),
        "terminal_reason": env.terminated_reason or env.failure or ("success" if success else "unknown"),
        "navigation_steps": int(env.step_idx), "decision_steps": int(env.step_idx), "nav_steps": int(env.step_idx),
        "service_attempt_count": int(env.service_attempt_count),
        "valid_mec_service_count": int(T), "valid_service_steps": int(T), "valid_service_count": int(T),
        "cumulative_e2e_ms": float(D), "cumulative_e2e_latency_ms": float(D), "cumulative_latency_ms": float(D),
        "avg_single_step_latency_ms": avg_L, "mean_single_step_latency_ms": avg_L,
        "actual_episode_reward": float(ep_r), "original_reward": float(ep_r), "episode_reward": float(ep_r),
        "formula_episode_reward": float(comp["training_reward"]),
        "sum_step_rewards": float(r_lat_sum + term_sum),
        "reward_identity_error": float(abs(ep_r - formula)),
        "reward_success_component": float(comp["success_reward_component"]),
        "reward_latency_component": float(comp["latency_reward_component"]),
        "history_sr_before": float(sr_base), "history_sr_raw_before": float(hist_before),
        "history_sr_clipped_before": float(hist_clipped_before),
        "history_sr_after": float(hist_after), "history_len_before": int(hist_len_before),
        "history_len_after": int(len(reward.hist)),
        "no_feasible_mec_count": int(no_feasible_events),
        "no_feasible_initial": bool(no_feasible_initial),
        "no_feasible_after_action": bool(no_feasible_after_action),
        "expert_selection_counts": ex, "selected_expert_counts": ex,
        "selected_mec_counts": selected_mec_counts(env),
        "mec_selection_counts": selected_mec_counts(env),
        "energy_j": float(env.cumulative_energy_j), "remaining_energy_j": float(env.remaining_energy_j),
        "zero_service_task": bool(T == 0),
        "eval_deterministic": True, "exploration_off": True,
        "eval_selected_dominated_count": int(diag["selected_dominated_count"]),
        "eval_dominated_available_total": int(diag["dominated_available_total"]),
        "eval_policy_entropy": (diag["policy_entropy_sum"] / diag["policy_entropy_steps"]) if diag["policy_entropy_steps"] > 0 else None,
    }
    out.update(diag_fin)
    out.update({
        "eval_dominance_violation_rate": (diag["selected_dominated_count"] / nsteps) if nsteps > 0 else None,
        "eval_dominated_feasible_actions_total": int(diag["dominated_available_total"]),
    })
    return out


def audit_rows(rows, tasks, split, task_def, ep, ck_sha, require_history=True):
    k11c, k10c, kc, base, ActorCritic17, masked_softmax, mask_logits, coc = pc.historical_modules()
    base_aud = coc.audit_rows(rows, tasks, split, checkpoint_episode=int(ep), checkpoint_sha256=ck_sha,
                              require_history=require_history)
    errs = list(base_aud.get("errors") or [])
    if len(rows) != len(tasks):
        errs.append(f"row count {len(rows)} != {len(tasks)}")
    seen = set(); max_reward_err = 0.0; max_lat_err = 0.0; max_hist_err = 0.0
    for i, r in enumerate(rows):
        tid = str(r.get("task_id", ""))
        if tid in seen:
            errs.append(f"duplicate task_id {tid} row {i}")
        seen.add(tid)
        t = tasks[i] if i < len(tasks) else None
        if t is not None:
            if str(r.get("task_id")) != str(t["episode_id"]):
                errs.append(f"task order mismatch row {i}")
            if int(r.get("task_index", -999)) != int(t["index"]):
                errs.append(f"task_index mismatch row {i}")
            if str(r.get("map_id", r.get("map"))) != str(t["map"]):
                errs.append(f"map mismatch row {i}")
            if int(r.get("order_idx", -1)) != i:
                errs.append(f"order_idx mismatch row {i}")
        if r.get("task_key") != task_def["id"] or r.get("algorithm") != "ppo":
            errs.append(f"task_key/algorithm mismatch row {i}")
        if int(r.get("checkpoint_episode", -1)) != int(ep):
            errs.append(f"checkpoint episode mismatch row {i}")
        if str(r.get("checkpoint_sha256")) != str(ck_sha):
            errs.append(f"checkpoint sha mismatch row {i}")
        S = bool(r.get("success")); T = int(r.get("valid_mec_service_count", -1))
        D = float(r.get("cumulative_e2e_ms", float("nan")))
        if not math.isfinite(D) or D < -1e-9:
            errs.append(f"bad D row {i}")
        if T < 0:
            errs.append(f"negative T row {i}")
        if S and T <= 0:
            errs.append(f"success T<=0 row {i}")
        if T <= 0:
            if abs(float(r.get("actual_episode_reward", 0.0))) > 1e-10:
                errs.append(f"zero-service reward nonzero row {i}")
            if r.get("avg_single_step_latency_ms") is not None:
                errs.append(f"zero-service latency nonnull row {i}")
        else:
            L = D / T
            logged = r.get("avg_single_step_latency_ms")
            if logged is None or abs(float(logged) - L) > TOL:
                errs.append(f"avg latency mismatch row {i}")
        formula = float(k10c.ref_k10a(S, D, T))
        actual = float(r.get("actual_episode_reward", float("nan")))
        max_reward_err = max(max_reward_err, abs(actual - formula))
        if abs(actual - formula) > 1e-7:
            errs.append(f"reward formula mismatch row {i}: {actual} vs {formula}")
        if abs(float(r.get("sum_step_rewards", formula)) - actual) > 1e-7:
            errs.append(f"step sum mismatch row {i}")
        # MEC/expert count consistency
        mc = r.get("selected_mec_counts") or {}
        if isinstance(mc, str):
            mc = json.loads(mc)
        if sum(int(v) for v in mc.values()) != T:
            errs.append(f"selected_mec_counts sum {sum(int(v) for v in mc.values())} != T {T} row {i}")
        ex = r.get("expert_selection_counts") or {}
        if isinstance(ex, str):
            ex = json.loads(ex)
        if sum(int(v) for v in ex.values()) != T:
            errs.append(f"expert counts sum != T row {i}")
        if task_def["dominance_mask"]:
            if int(r.get("eval_selected_dominated_count", 0)) != 0:
                errs.append(f"PPO-E selected dominated action count nonzero row {i}")
            if r.get("eval_n_decision_steps") is not None and T > 0:
                pass
        # history SR sequence check
        if require_history:
            exp_before = float(r.get("history_sr_before"))
            exp_after = float(r.get("history_sr_after"))
            if not (math.isfinite(exp_before) and math.isfinite(exp_after)):
                errs.append(f"nonfinite history sr row {i}")
    # history chain exact check
    if require_history and len(rows) > 0:
        hist = deque(maxlen=k10c.HIST_WINDOW)
        for i, r in enumerate(rows):
            exp_before = float(k10c.sr_estimate(hist)[0])
            if abs(float(r.get("history_sr_before", exp_before)) - exp_before) > 1e-9:
                errs.append(f"history_sr_before mismatch row {i}")
            hist.append(1 if bool(r.get("success")) else 0)
            exp_after = float(k10c.sr_estimate(hist)[0])
            if abs(float(r.get("history_sr_after", exp_after)) - exp_after) > 1e-9:
                errs.append(f"history_sr_after mismatch row {i}")
    if len(rows) == len(tasks) and tasks:
        if seen != {str(t["episode_id"]) for t in tasks}:
            errs.append("task_id set mismatch")
    return {"audit_pass": len(errs) == 0, "errors": errs[:50], "n_errors": len(errs),
            "max_reward_formula_error": max_reward_err, "base_audit": base_aud}


def aggregate_eval_diag(rows, ppo_e_regrets=None):
    n_steps = sum(int(r.get("eval_n_decision_steps", 0)) for r in rows)
    n_feas = sum(int(r.get("eval_n_feasible_steps", 0)) for r in rows)
    comp = sum(int(r.get("eval_same_expert_comparable_steps", 0)) for r in rows)
    def wmean(key, weight_key="eval_n_decision_steps"):
        num = sum(float(r.get(key) or 0.0) * int(r.get(weight_key, 0)) for r in rows if r.get(key) is not None)
        den = sum(int(r.get(weight_key, 0)) for r in rows if r.get(key) is not None)
        return num / den if den > 0 else None
    out = {
        "n_decision_steps_total": n_steps,
        "n_feasible_steps_total": n_feas,
        "multi_same_expert_feasible_steps_total": sum(int(r.get("eval_multi_same_expert_feasible_steps", 0)) for r in rows),
        "mask_triggered_steps_total": sum(int(r.get("eval_mask_triggered_steps", 0)) for r in rows),
        "deleted_actions_total": sum(int(r.get("eval_deleted_actions_total", 0)) for r in rows),
        "same_expert_comparable_steps_total": comp,
        "same_expert_min_hit_count_total": sum(int(r.get("eval_same_expert_min_latency_hit_count", 0)) for r in rows),
        "same_expert_non_min_count_total": sum(int(r.get("eval_same_expert_non_min_count", 0)) for r in rows),
        "selected_dominated_count_total": sum(int(r.get("eval_selected_dominated_count", 0)) for r in rows),
        "dominated_available_total": sum(int(r.get("eval_dominated_available_total", 0)) for r in rows),
    }
    out["mask_trigger_rate_feasible_steps"] = (out["mask_triggered_steps_total"] / n_feas) if n_feas > 0 else None
    out["mask_trigger_rate_all_steps"] = (out["mask_triggered_steps_total"] / n_steps) if n_steps > 0 else None
    out["deleted_actions_mean_per_step"] = (out["deleted_actions_total"] / n_steps) if n_steps > 0 else None
    out["deleted_actions_mean_per_triggered_step"] = (out["deleted_actions_total"] / out["mask_triggered_steps_total"]) if out["mask_triggered_steps_total"] > 0 else None
    out["feasible_before_mean"] = wmean("eval_feasible_count_before_mean")
    out["feasible_after_mean"] = wmean("eval_feasible_count_after_mean")
    out["same_expert_min_latency_hit_rate"] = (out["same_expert_min_hit_count_total"] / comp) if comp > 0 else None
    out["same_expert_non_min_selection_rate"] = (out["same_expert_non_min_count_total"] / comp) if comp > 0 else None
    out["dominance_violation_rate_all_decision_steps"] = (out["selected_dominated_count_total"] / n_steps) if n_steps > 0 else None
    out["dominated_actions_per_step"] = (out["dominated_available_total"] / n_steps) if n_steps > 0 else None
    out["policy_entropy_mean"] = wmean("eval_policy_entropy")
    # regret mean weighted by comparable steps from rows
    reg_num = 0.0
    for r in rows:
        comp_i = int(r.get("eval_same_expert_comparable_steps", 0))
        if comp_i > 0 and r.get("eval_same_expert_latency_regret_ms_mean") is not None:
            reg_num += float(r["eval_same_expert_latency_regret_ms_mean"]) * comp_i
    out["same_expert_latency_regret_ms_mean"] = (reg_num / comp) if comp > 0 else None
    if ppo_e_regrets is not None and len(ppo_e_regrets) > 0:
        arr = np.asarray(ppo_e_regrets, np.float64)
        out["same_expert_latency_regret_ms_mean"] = float(arr.mean())
        out["same_expert_latency_regret_ms_p50"] = float(np.percentile(arr, 50))
        out["same_expert_latency_regret_ms_p90"] = float(np.percentile(arr, 90))
        out["same_expert_latency_regret_ms_p95"] = float(np.percentile(arr, 95))
        out["same_expert_latency_regret_ms_max"] = float(arr.max())
    else:
        out.update({"same_expert_latency_regret_ms_p50": None, "same_expert_latency_regret_ms_p90": None,
                    "same_expert_latency_regret_ms_p95": None, "same_expert_latency_regret_ms_max": None})
    # expert feasible before/after means weighted over decision steps
    for name in pc.EXPERT_ORDER:
        out[f"expert_feasible_before_mean_{name}"] = wmean(f"eval_expert_feasible_before_mean_{name}")
        out[f"expert_feasible_after_mean_{name}"] = wmean(f"eval_expert_feasible_after_mean_{name}")
    for k in ("energy_tradeoff_retained_candidates", "energy_tradeoff_retained_steps",
              "equal_latency_retained_candidates", "equal_latency_retained_steps"):
        out[k] = sum(int(r.get(f"eval_{k}", 0)) for r in rows)
    return out


def load_journal_rows(jp):
    rows = []
    p = Path(jp)
    if not p.exists():
        return rows
    bad = 0
    with open(p, encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            try:
                rows.append(json.loads(ln))
            except Exception:
                bad += 1
    return rows


def archive_invalid_output(out, reason):
    out = Path(out)
    tag = pc.now_bjt_compact()
    moved = []
    for name in ("journal.jsonl", "state.json", "complete.json", "DONE", "step_diag.jsonl"):
        src = out / name
        if src.exists():
            dst = out / f"{name}.invalid_{tag}"
            try:
                os.replace(src, dst); moved.append(str(dst))
            except Exception:
                pass
    (out / "invalid_archive_reason.txt").write_text(f"{pc.now_bjt()} {reason}\n", encoding="utf-8")
    return moved


def trim_step_diag(path, n_tasks):
    p = Path(path)
    if not p.exists():
        return
    lines = []
    with open(p, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            try:
                d = json.loads(ln)
                if int(d.get("task_index", -1)) < n_tasks:
                    lines.append(ln)
            except Exception:
                continue
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev300", "val_seen"], required=True)
    ap.add_argument("--task", choices=["ppo_e", "ppo_lr5_decay", "ppo_lr5_fixed"], required=True)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--checkpoint-sha256", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu-idx", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--log-steps", action="store_true")
    args = ap.parse_args()
    if args.seed != 42:
        raise SystemExit("seed must be 42")
    task_def = pc.task_by_id(args.task)
    if task_def["dominance_mask"] and args.task != "ppo_e":
        raise SystemExit("only ppo_e enables dominance mask")
    if args.max_tasks and args.split != "dev300":
        raise SystemExit("max-tasks only for dev300 smoke")
    tasks_all, mpath, msha = pc.load_tasks_checked(args.split)
    tasks = tasks_all[:args.max_tasks] if args.max_tasks else tasks_all
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ck_path = Path(args.checkpoint)
    if not ck_path.exists():
        raise SystemExit(f"checkpoint missing {ck_path}")
    ck_sha = pc.sha256_file(ck_path)
    if args.checkpoint_sha256 and ck_sha != args.checkpoint_sha256:
        raise SystemExit(f"checkpoint SHA mismatch: {ck_sha} != {args.checkpoint_sha256}")
    ck, ck_errs = pc.validate_ppo_checkpoint(ck_path, task_def, args.episode)
    if ck_errs:
        raise SystemExit(f"checkpoint validation failed: {ck_errs}")
    jp = out / "journal.jsonl"; done_p = out / "DONE"; comp_p = out / "complete.json"
    step_diag_p = out / "step_diag.jsonl"
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "2")))
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rows = []
    if done_p.exists():
        try:
            rows0 = load_journal_rows(jp)
            aud0 = audit_rows(rows0, tasks, args.split, task_def, args.episode, ck_sha)
            if aud0["audit_pass"] and len(rows0) == len(tasks) and comp_p.exists():
                print(f"ALREADY_DONE {task_def['task_name']} {args.split} n={len(rows0)}", flush=True)
                return 0
            archive_invalid_output(out, "existing DONE failed audit")
            rows = []
        except Exception as e:
            archive_invalid_output(out, f"existing DONE unreadable: {type(e).__name__}: {e}")
            rows = []
    else:
        try:
            rows = load_journal_rows(jp)
            if len(rows) > len(tasks):
                raise RuntimeError(f"journal rows {len(rows)} > tasks {len(tasks)}")
            for i, r in enumerate(rows):
                t = tasks[i]
                if str(r.get("task_id")) != str(t["episode_id"]) or int(r.get("task_index", -1)) != int(t["index"]):
                    raise RuntimeError(f"journal prefix order mismatch row {i}")
                if int(r.get("checkpoint_episode", -1)) != int(args.episode) or str(r.get("checkpoint_sha256")) != ck_sha:
                    raise RuntimeError(f"journal prefix checkpoint mismatch row {i}")
        except Exception as e:
            archive_invalid_output(out, f"partial journal invalid: {type(e).__name__}: {e}")
            rows = []
    if task_def["dominance_mask"]:
        trim_step_diag(step_diag_p, len(rows))
    qt, q_sr, q_f1, q_sr64, q_map = pc.load_quality_tables()
    pool, env_cfg, env, ctx = pc.make_env(args.device)
    if str(args.device).startswith("cuda"):
        torch.cuda.empty_cache()
    ag = pc.load_ppo_agent_for_eval(ck, task_def, args.device)
    param_count = pc.ppo_param_count(ag)
    if param_count != pc.ppo_checkpoint_param_count():
        raise SystemExit(f"param count mismatch {param_count} != {pc.ppo_checkpoint_param_count()}")
    param_start = pc.param_checksum(ag)
    reward = pc.make_reward(); reward.hist.clear()
    hist = deque(maxlen=k10c.HIST_WINDOW)
    for i, r in enumerate(rows):
        exp_before = float(k10c.sr_estimate(hist)[0])
        if abs(float(r.get("history_sr_before", exp_before)) - exp_before) > 1e-9:
            raise SystemExit(f"resume history_sr_before mismatch row {i}")
        hist.append(1 if bool(r.get("success")) else 0)
        exp_after = float(k10c.sr_estimate(hist)[0])
        if abs(float(r.get("history_sr_after", exp_after)) - exp_after) > 1e-9:
            raise SystemExit(f"resume history_sr_after mismatch row {i}")
    reward.hist.extend(list(hist))
    start = len(rows)
    run_meta = {
        "job_id": f"{args.split}:{task_def['task_name']}:ep{args.episode}",
        "split": args.split, "task_key": args.task, "task_name": task_def["task_name"],
        "algorithm": "ppo", "checkpoint_episode": int(args.episode),
        "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
        "device": args.device, "gpu_idx": int(args.gpu_idx), "seed": args.seed, "manifest_sha256": msha,
        "manifest_path": str(mpath), "n_tasks_expected": len(tasks),
        "actual_n_tasks": len(tasks), "max_tasks_smoke": args.max_tasks or None,
        "dominance_mask": bool(task_def["dominance_mask"]),
        "lr_mode": task_def["lr_mode"],
        "model_param_count": param_count, "model_param_sha256_start": param_start,
        "started_or_resumed_at": pc.now_bjt(),
    }
    if not (out / "run_meta.json").exists():
        pc.write_json_atomic(out / "run_meta.json", run_meta)
    t0 = time.time(); n_new = 0
    with open(jp, "a", encoding="utf-8") as jf, (open(step_diag_p, "a", encoding="utf-8") if task_def["dominance_mask"] else open(os.devnull, "w")) as sdf:
        for oi in range(start, len(tasks)):
            task = tasks[oi]
            step_record = [] if task_def["dominance_mask"] else None
            res = eval_one_task(env, env_cfg, reward, ctx, ag, task, args.device, task_def, q_sr, q_f1, step_record=step_record)
            row = {
                "split": args.split, "task_key": args.task, "task_name": task_def["task_name"],
                "experiment": pc.EXP, "strategy_key": task_def["task_name"], "strategy_name": task_def["task_name"],
                "algorithm": "ppo", "checkpoint_episode": int(args.episode),
                "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
                "task_index": int(task["index"]), "task_id": str(task["episode_id"]), "order_idx": int(oi),
                "map": task["map"], "map_id": task["map"],
                **res, "timestamp": time.time(),
            }
            jf.write(json.dumps(row, ensure_ascii=False, default=pc._json_default) + "\n")
            jf.flush(); os.fsync(jf.fileno())
            if task_def["dominance_mask"]:
                sdf.write(json.dumps({"task_index": int(oi), "task_id": str(task["episode_id"]),
                                      "regret_ms": list(step_record or [])}) + "\n")
                sdf.flush(); os.fsync(sdf.fileno())
            rows.append(row); n_new += 1
            if n_new % 10 == 0 or oi + 1 == len(tasks):
                el = time.time() - t0; rate = n_new / max(el, 1e-9)
                eta = (len(tasks) - oi - 1) / max(rate, 1e-9)
                pc.write_json_atomic(out / "state.json", {
                    "split": args.split, "task_key": args.task, "episode": int(args.episode),
                    "completed": len(rows), "total": len(tasks), "rate_per_min": rate * 60.0,
                    "eta_sec": eta, "updated_at": pc.now_bjt()})
                print(f"[{task_def['task_name']} {args.split} ep{args.episode}] {len(rows)}/{len(tasks)} rate={rate*60:.2f}/min eta={eta/60:.1f}min", flush=True)
    aud = audit_rows(rows, tasks, args.split, task_def, args.episode, ck_sha)
    if not aud["audit_pass"]:
        raise SystemExit(f"final journal audit FAILED: {aud['errors'][:10]}")
    param_end = pc.param_checksum(ag)
    if param_end != param_start:
        raise SystemExit("model parameters changed during eval")
    met = pc.compute_metrics(rows)
    ppo_e_regrets = None
    if task_def["dominance_mask"]:
        ppo_e_regrets = []
        lines = [json.loads(ln) for ln in step_diag_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) != len(rows):
            raise SystemExit(f"step_diag lines {len(lines)} != rows {len(rows)}")
        for d in lines:
            ppo_e_regrets.extend(float(x) for x in d.get("regret_ms", []))
    extra = aggregate_eval_diag(rows, ppo_e_regrets=ppo_e_regrets)
    comp = {
        "job_id": run_meta["job_id"], "split": args.split, "task_key": args.task,
        "task_name": task_def["task_name"], "algorithm": "ppo", "checkpoint_episode": int(args.episode),
        "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
        "n_rows": len(rows), "n_tasks_expected": len(tasks),
        "audit_pass": True, "audit": aud, "metrics": met, "extra_diag": extra,
        "model_param_count": param_count, "model_param_sha256_start": param_start,
        "model_param_sha256_end": param_end, "model_params_unchanged": param_start == param_end,
        "dominance_mask": bool(task_def["dominance_mask"]), "lr_mode": task_def["lr_mode"],
        "manifest_sha256": msha, "device": args.device, "seed": args.seed,
        "max_tasks_smoke": args.max_tasks or None,
        "finished_at": pc.now_bjt(), "elapsed_sec": time.time() - t0,
    }
    pc.write_json_atomic(comp_p, comp)
    done_p.write_text("done\n")
    print(f"DONE_EVAL {task_def['task_name']} {args.split} ep={args.episode} n={len(rows)} "
          f"reward={met.get('avg_reward'):.8f} sr={met.get('sr'):.6f} "
          f"L_succ={met.get('success_avg_single_step_latency_ms')} sle={met.get('swse')}", flush=True)


if __name__ == "__main__":
    main()
