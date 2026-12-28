#!/usr/bin/env python3
"""Exact metric + audit definitions for K11-A-Baseline-Final.

Reward: G_i = 0.1*S_i + 0.9*(1 - L_i/400), L_i = D_i/T_i for T_i>0;
zero-service (T_i=0) failure has G_i=0 and L_i=null (excluded from latency means).
All closed-loop/latency/reward metrics are recomputed from raw per-task rows.
"""
from __future__ import annotations

import json
import math
from collections import Counter

import numpy as np

ALGOS = ["ppo", "ddqn", "ddpg", "dqn", "sac", "td3"]
LABEL = {"ppo": "PPO", "ddqn": "DDQN", "ddpg": "DDPG", "dqn": "DQN", "sac": "SAC", "td3": "TD3"}
EXPERT_ORDER = ["small", "medium", "ts", "tm", "large"]
MEC_NODES = [str(i) for i in range(10)]


def fnum(x, default=None):
    try:
        if x is None or str(x).strip() in ("", "None", "nan", "NaN"):
            return default
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def parse_counts_10(v):
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except Exception:
            return None
    if isinstance(v, dict):
        out = []
        for i in range(10):
            x = v.get(str(i), v.get(i, 0))
            try:
                out.append(int(float(x or 0)))
            except Exception:
                out.append(0)
        return out if sum(out) > 0 else None
    if isinstance(v, (list, tuple)) and len(v) >= 10:
        try:
            out = [int(float(x)) for x in v[:10]]
            return out if sum(out) > 0 else None
        except Exception:
            return None
    return None


def parse_experts(v):
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except Exception:
            return None
    if isinstance(v, dict):
        return {k: int(float(v.get(k, 0) or 0)) for k in EXPERT_ORDER}
    return None


def parse_row(r):
    S = bool(r.get("success"))
    T = int(fnum(r.get("valid_mec_service_count", r.get("valid_service_steps", r.get("valid_service_count", r.get("T_i", 0)))), 0) or 0)
    D = fnum(r.get("cumulative_e2e_ms", r.get("cumulative_e2e_latency_ms", r.get("cumulative_latency_ms", r.get("D_i_ms", 0.0)))), 0.0)
    R = fnum(r.get("actual_episode_reward", r.get("reward", r.get("original_reward", r.get("episode_reward", 0.0)))), 0.0)
    L = (D / T) if T > 0 else None
    steps = int(fnum(r.get("navigation_steps", r.get("decision_steps", r.get("nav_steps", r.get("steps", 0)))), 0) or 0)
    G = 0.0 if T <= 0 else 0.1 * (1.0 if S else 0.0) + 0.9 * (1.0 - L / 400.0)
    term = str(r.get("termination_reason", r.get("terminal_reason", r.get("failure_reason", ""))) or "")
    return {"S": S, "T": T, "D": D, "R": R, "L": L, "G": G, "steps": steps,
            "term": term, "mec": parse_counts_10(r.get("selected_mec_counts", r.get("mec_selection_counts", r.get("model_selection")))),
            "expert": parse_experts(r.get("selected_expert_counts", r.get("expert_selection_counts", r.get("expert_selection")))),
            "no_feasible": int(fnum(r.get("no_feasible_mec_count", r.get("no_feasible_count", 0)), 0) or 0),
            "zero_service": T <= 0}


def normalized_entropy(counts):
    s = sum(counts)
    if s <= 0:
        return None
    p = [x / s for x in counts if x > 0]
    return -sum(pi * math.log(pi) for pi in p) / math.log(10.0)


def action_stats(parsed_rows):
    totals = [0] * 10
    ex_totals = {k: 0 for k in EXPERT_ORDER}
    n_with_actions = 0
    high_conc = 0
    maxshare_vals = []
    ent_vals = []
    for p in parsed_rows:
        c = p["mec"]
        if c and sum(c) > 0:
            n_with_actions += 1
            s = sum(c)
            for i in range(10):
                totals[i] += c[i]
            ms = max(c) / s
            ent = normalized_entropy(c)
            maxshare_vals.append(ms)
            ent_vals.append(ent)
            if ms >= 0.8 or (ent is not None and ent <= 0.3):
                high_conc += 1
        ex = p["expert"]
        if ex:
            for k in EXPERT_ORDER:
                ex_totals[k] += ex.get(k, 0)
    st = sum(totals)
    freqs = {str(i): (totals[i] / st if st > 0 else None) for i in range(10)}
    ex_sum = sum(ex_totals.values())
    ex_freq = {k: (ex_totals[k] / ex_sum if ex_sum > 0 else None) for k in EXPERT_ORDER}
    if st > 0:
        pagg = [x / st for x in totals if x > 0]
        agg_ent = -sum(pi * math.log(pi) for pi in pagg) / math.log(10.0)
        max_share = max(totals) / st
        hhi = sum((x / st) ** 2 for x in totals)
        top_node = max(range(10), key=lambda i: totals[i])
    else:
        agg_ent = None; max_share = None; hhi = None; top_node = None
    return {
        "total_selections": st,
        "mec_counts": {str(i): int(totals[i]) for i in range(10)},
        "mec_frequencies": freqs,
        "expert_counts": {k: int(ex_totals[k]) for k in EXPERT_ORDER},
        "expert_frequencies": ex_freq,
        "max_node_share": max_share,
        "most_selected_mec_node": top_node,
        "hhi": hhi,
        "aggregate_normalized_entropy": agg_ent,
        "n_tasks_with_actions": n_with_actions,
        "episode_mean_max_node_share": (float(np.mean(maxshare_vals)) if maxshare_vals else None),
        "episode_mean_normalized_entropy": (float(np.mean(ent_vals)) if ent_vals else None),
        "single_node_high_concentration_task_share": (high_conc / n_with_actions) if n_with_actions else None,
        "high_concentration_count": high_conc,
        "high_concentration_rule": "per-task max_node_share>=0.8 OR normalized_entropy<=0.3",
    }


def compute_metrics(rows):
    n = len(rows)
    if n == 0:
        return {"n": 0}
    parsed = [parse_row(r) for r in rows]
    rewards = np.asarray([p["R"] for p in parsed], dtype=np.float64)
    succ = [p for p in parsed if p["S"]]
    fail = [p for p in parsed if not p["S"]]
    zero = [p for p in parsed if p["T"] <= 0]
    L_all = [p["L"] for p in parsed if p["T"] > 0 and p["L"] is not None]
    L_succ = [p["L"] for p in succ if p["L"] is not None]
    C_succ = [p["D"] for p in succ]
    L_fail = [p["L"] for p in fail if p["L"] is not None]
    C_fail = [p["D"] for p in fail]
    C_fail_serv = [p["D"] for p in fail if p["T"] > 0]
    sr = len(succ) / n
    avg_reward = float(np.mean(rewards))
    Ls = float(np.mean(L_succ)) if len(L_succ) == len(succ) and L_succ else None
    Cs = float(np.mean(C_succ)) if C_succ else None
    sle_per_task = float(np.mean([(p["R"] if p["S"] else 0.0) for p in parsed]))
    if Ls is not None:
        sle_primary = float(sr * (1.0 - 0.9 * Ls / 400.0))
    else:
        sle_primary = 0.0 if len(succ) == 0 else None
    max_reward_err = max(abs(p["R"] - p["G"]) for p in parsed)
    max_lat_err = 0.0
    for r, p in zip(rows, parsed):
        logged = fnum(r.get("avg_single_step_latency_ms"))
        if p["T"] > 0:
            if logged is None or abs(logged - p["L"]) > 1e-7:
                max_lat_err = max(max_lat_err, abs((logged if logged is not None else -999) - p["L"]))
        else:
            if logged is not None:
                max_lat_err = max(max_lat_err, abs(float(logged)))
    nonfinite = 0
    for p in parsed:
        for v in (p["R"], p["D"], p["L"], p["G"]):
            if v is not None and not math.isfinite(float(v)):
                nonfinite += 1
    term_counts = Counter((p["term"] or ("success" if p["S"] else "unknown")) for p in parsed)
    action = action_stats(parsed)
    no_feas_vals = [p["no_feasible"] for p in parsed]
    out = {
        "n": n, "n_success": len(succ), "n_failure": len(fail), "n_zero_service": len(zero),
        "avg_reward": avg_reward, "sr": sr, "sr_pct": sr * 100.0,
        "success_avg_single_step_latency_ms": Ls,
        "L_success_ms": Ls,
        "success_avg_cumulative_latency_ms": Cs,
        "C_success_ms": Cs,
        "sle": sle_primary, "SLE": sle_primary, "sle_primary": sle_primary,
        "sle_per_task": sle_per_task,
        "sle_formula_abs_diff": (abs(sle_primary - sle_per_task) if sle_primary is not None else None),
        "swse": sle_primary, "swse_sr_times_latency_formula": sle_primary,
        "swse_formula_max_abs_diff": (abs(sle_primary - sle_per_task) if sle_primary is not None else None),
        "all_task_avg_single_step_latency_ms": float(np.mean(L_all)) if L_all else None,
        "failure_avg_single_step_latency_ms": float(np.mean(L_fail)) if len(L_fail) == len(fail) and L_fail else None,
        "all_task_avg_cumulative_latency_ms": float(np.mean([p["D"] for p in parsed])),
        "all_task_with_services_avg_cumulative_latency_ms": (float(np.mean([p["D"] for p in parsed if p["T"] > 0])) if any(p["T"] > 0 for p in parsed) else None),
        "failure_avg_cumulative_latency_ms": float(np.mean(C_fail)) if C_fail else None,
        "failure_avg_cumulative_latency_ms_with_services": float(np.mean(C_fail_serv)) if C_fail_serv else None,
        "n_failure_with_services": len(C_fail_serv),
        "success_avg_navigation_steps": float(np.mean([p["steps"] for p in succ])) if succ else None,
        "failure_avg_navigation_steps": float(np.mean([p["steps"] for p in fail])) if fail else None,
        "all_avg_navigation_steps": float(np.mean([p["steps"] for p in parsed])),
        "failure_reason_distribution": dict(sorted(term_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "no_feasible_count_total": int(sum(no_feas_vals)),
        "no_feasible_count_mean_per_task": float(np.mean(no_feas_vals)),
        "tasks_with_no_feasible": int(sum(1 for x in no_feas_vals if x > 0)),
        "zero_service_count": len(zero),
        "zero_service_share": len(zero) / n,
        "reward_success_contribution": float(sum(p["R"] for p in succ) / n),
        "reward_failure_contribution": float(sum(p["R"] for p in fail) / n),
        "reward_contribution_sum": float(sum(p["R"] for p in parsed) / n),
        "reward_success_component_mean": float(np.mean([0.1 if p["S"] else 0.0 for p in parsed])),
        "reward_latency_component_mean": float(np.mean([0.9 * (1.0 - p["L"] / 400.0) if p["T"] > 0 and p["L"] is not None else 0.0 for p in parsed])),
        "reward_formula_max_abs_error": float(max_reward_err),
        "latency_identity_max_abs_error": float(max_lat_err),
        "nonfinite_count": int(nonfinite),
        "success_plus_failure": len(succ) + len(fail),
        **action,
    }
    # action frequencies flattened for CSV convenience
    for i in range(10):
        out[f"mec_freq_node_{i}"] = action["mec_frequencies"][str(i)]
        out[f"mec_count_node_{i}"] = action["mec_counts"][str(i)]
    for k in EXPERT_ORDER:
        out[f"expert_freq_{k}"] = action["expert_frequencies"][k]
        out[f"expert_count_{k}"] = action["expert_counts"][k]
    return out


def audit_rows(rows, tasks, split, checkpoint_episode=None, checkpoint_sha256=None,
               algorithm=None, require_deterministic=True):
    """Independent completeness/consistency audit from raw per-task rows."""
    errs = []
    n = len(rows)
    if n != len(tasks):
        errs.append(f"row count {n} != expected {len(tasks)}")
    seen = set()
    for i, r in enumerate(rows):
        if i < len(tasks):
            t = tasks[i]
            tid = str(r.get("task_id"))
            if tid != str(t["episode_id"]):
                errs.append(f"task order/id mismatch at {i}: {tid} != {t['episode_id']}")
            if int(r.get("task_index", -999)) != int(t["index"]):
                errs.append(f"task_index mismatch at {i}")
            if int(r.get("order_idx", -1)) != i:
                errs.append(f"order_idx mismatch at {i}")
            if str(r.get("map", r.get("map_id"))) != str(t["map"]):
                errs.append(f"map mismatch at {i}")
        tid = str(r.get("task_id"))
        if tid in seen:
            errs.append(f"duplicate task_id {tid} at {i}")
        seen.add(tid)
        p = parse_row(r)
        if p["T"] < 0:
            errs.append(f"negative T at {i}")
        if p["S"] and p["T"] <= 0:
            errs.append(f"success with T<=0 at {i}")
        if p["T"] <= 0:
            if p["S"]:
                errs.append(f"zero-service success at {i}")
            if abs(p["R"]) > 1e-10:
                errs.append(f"zero-service reward nonzero at {i}")
            logged = r.get("avg_single_step_latency_ms")
            if logged is not None:
                errs.append(f"zero-service latency not null at {i}")
        else:
            logged = fnum(r.get("avg_single_step_latency_ms"))
            if logged is None or abs(logged - p["D"] / p["T"]) > 1e-7:
                errs.append(f"avg_single_step_latency mismatch at {i}")
        if not math.isfinite(p["R"]) or not math.isfinite(p["D"]):
            errs.append(f"nonfinite reward/latency at {i}")
        if abs(p["R"] - p["G"]) > 1e-7:
            errs.append(f"reward formula mismatch at {i}: {p['R']} vs {p['G']}")
        c = p["mec"]
        if c is not None:
            if sum(c) != p["T"]:
                errs.append(f"selected_mec_counts sum {sum(c)} != T {p['T']} at {i}")
            if any(x < 0 for x in c):
                errs.append(f"negative MEC count at {i}")
        ex = p["expert"]
        if ex is not None and c is not None:
            if sum(ex.values()) != sum(c):
                errs.append(f"expert counts sum {sum(ex.values())} != MEC count {sum(c)} at {i}")
        if checkpoint_episode is not None and int(r.get("checkpoint_episode", -1)) != int(checkpoint_episode):
            errs.append(f"checkpoint_episode mismatch at {i}")
        if checkpoint_sha256 is not None and r.get("checkpoint_sha256") != checkpoint_sha256:
            errs.append(f"checkpoint_sha mismatch at {i}")
        if algorithm and r.get("algorithm") != algorithm:
            errs.append(f"algorithm mismatch at {i}")
        if require_deterministic and (r.get("exploration_off") is not True or r.get("eval_deterministic") is not True):
            errs.append(f"deterministic eval flag missing at {i}")
        if r.get("a") is not None or r.get("action") is not None:
            pass
    if n == len(tasks) and tasks:
        exp_ids = {str(t["episode_id"]) for t in tasks}
        if seen != exp_ids:
            errs.append("task_id set mismatch")
    m = compute_metrics(rows) if rows else {"n": 0}
    if m.get("nonfinite_count", 0):
        errs.append(f"nonfinite count {m['nonfinite_count']}")
    if m.get("sle_formula_abs_diff") is not None and m["sle_formula_abs_diff"] > 1e-12:
        errs.append(f"SLE formulas differ {m['sle_formula_abs_diff']}")
    return {"audit_pass": len(errs) == 0, "n_errors": len(errs), "errors": errs[:30],
            "metrics": m, "n": n, "n_expected": len(tasks)}
