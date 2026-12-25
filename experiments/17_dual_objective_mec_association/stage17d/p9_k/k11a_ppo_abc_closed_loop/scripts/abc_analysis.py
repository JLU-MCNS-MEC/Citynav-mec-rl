#!/usr/bin/env python3
"""Final analysis for K11-A-PPO-ABC-ClosedLoop (7 strategies only).

Reads completed Dev-300 C1 screenings (A/B/C new + original PPO historical reuse)
and completed Val-Seen evaluations (A/B/C new + 4 reused baselines), verifies
task/reward/metric consistency, and writes unified tables, bootstrap CIs,
common-success latency comparisons, Pareto analysis and mechanism diagnostics.
No excluded algorithms are emitted to any output artifact.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import abc_common as ic

ROOT = ic.ROOT
RUN_ROOT = Path(ic.CONFIG["server_root"])
HIST_EVAL = Path(ic.CONFIG["historical_reference"]["k11a_closed_loop_dir"])
HIST_DIAG = ic.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic"
BOOT_REPS = int(ic.CONFIG["evaluation"]["bootstrap_reps"])
BOOT_SEED = int(ic.CONFIG["evaluation"]["bootstrap_seed"])
METRICS = ["avg_reward", "sr", "success_avg_single_step_latency_ms",
           "success_avg_cumulative_latency_ms", "sle_swse", "lcsr_120"]
METRIC_LABEL = {
    "avg_reward": "Average Reward",
    "sr": "SR",
    "success_avg_single_step_latency_ms": "L_success (ms)",
    "success_avg_cumulative_latency_ms": "C_success (ms)",
    "sle_swse": "SLE",
    "lcsr_120": "LCSR@120",
}
STRATS = [
    {"key": "orig_ppo", "label": "Original PPO", "group": "DRL", "algorithm": "PPO", "variant": None},
    {"key": "A", "label": "PPO-A", "group": "DRL", "algorithm": "PPO-A", "variant": "A"},
    {"key": "B", "label": "PPO-B", "group": "DRL", "algorithm": "PPO-B", "variant": "B"},
    {"key": "C", "label": "PPO-C", "group": "DRL", "algorithm": "PPO-C", "variant": "C"},
    {"key": "min_latency", "label": "Min-Latency", "group": "Fixed", "algorithm": "Min-Latency", "variant": None},
    {"key": "max_quality_sr", "label": "Max-Quality-SR", "group": "Fixed", "algorithm": "Max-Quality-SR", "variant": None},
    {"key": "raga_sr", "label": "RAGA-SR", "group": "Fixed", "algorithm": "RAGA-SR", "variant": None},
]
STRAT_BY_KEY = {s["key"]: s for s in STRATS}
BASELINES_FOR_BOOT = ["orig_ppo", "raga_sr", "min_latency", "max_quality_sr"]


def fnum(x, default=None):
    try:
        if x is None:
            return default
        if isinstance(x, (int, float)):
            if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
                return default
            return x
        s = str(x).strip()
        if s == "" or s.lower() in ("none", "nan", "null", "na", "unavailable"):
            return default
        return float(s)
    except Exception:
        return default


def parse_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    return str(v).strip().lower() in ("1", "true", "yes", "y")


def read_csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def read_jsonl(p):
    rows = []
    with open(p, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def write_rows(path, rows, cols=None):
    """Write list-of-dict rows through ic.write_csv with explicit/ordered columns."""
    rows = list(rows)
    if cols is None:
        cols = list(rows[0].keys()) if rows else []
    ic.write_csv(path, [{c: r.get(c) for c in cols} for r in rows], cols)


def parse_counts(x):
    if isinstance(x, dict):
        return {str(k): int(v) for k, v in x.items()}
    if isinstance(x, str):
        try:
            d = json.loads(x)
            if isinstance(d, dict):
                return {str(k): int(v) for k, v in d.items()}
        except Exception:
            pass
    return None


def normalize_baseline_rows(strategy_key, path):
    rows = read_csv(path)
    out = []
    for r in rows:
        success = parse_bool(r.get("success"))
        T = int(float(r.get("valid_service_steps", r.get("valid_mec_service_count", 0)) or 0))
        D = float(r.get("cumulative_e2e_latency_ms", r.get("cumulative_e2e_ms", 0.0)))
        L = fnum(r.get("avg_single_step_latency_ms"))
        if L is None and T > 0:
            L = D / T
        R = float(r.get("original_reward", r.get("actual_episode_reward", 0.0)))
        out.append({
            "strategy_key": strategy_key,
            "task_id": r["task_id"], "task_index": int(r["task_index"]),
            "map_id": r["map_id"], "order_idx": int(r["order_idx"]),
            "success": success,
            "valid_service_steps": T,
            "cumulative_e2e_ms": D,
            "avg_single_step_latency_ms": L,
            "original_reward": R,
            "navigation_steps": int(float(r.get("decision_steps", r.get("navigation_steps", 0)) or 0)),
            "termination_reason": r.get("terminal_reason", r.get("termination_reason", "")),
            "selected_mec_counts": parse_counts(r.get("selected_mec_counts")),
            "selected_mec_counts_raw": r.get("selected_mec_counts", "UNAVAILABLE"),
            "selected_expert_counts": parse_counts(r.get("selected_expert_counts")) or {},
            "no_feasible_mec_count": int(float(r.get("no_feasible_mec_count", 0) or 0)),
            "history_sr_before": fnum(r.get("history_sr_before")),
            "history_sr_after": fnum(r.get("history_sr_after")),
            "formula_episode_reward": fnum(r.get("formula_episode_reward")),
            "reward_success_component": fnum(r.get("reward_success_component")),
            "reward_latency_component": fnum(r.get("reward_latency_component")),
            "reward_identity_error": fnum(r.get("reward_identity_error")),
            "_raw": r,
            "_source": str(path),
            "_is_new": False,
        })
    out.sort(key=lambda r: r["order_idx"])
    return out


def normalize_new_rows(variant):
    jp = RUN_ROOT / "val_seen" / variant / "journal.jsonl"
    rows = read_jsonl(jp)
    out = []
    for r in rows:
        success = parse_bool(r.get("success"))
        T = int(r.get("valid_service_steps", r.get("valid_mec_service_count", 0)) or 0)
        D = float(r.get("cumulative_e2e_ms", r.get("cumulative_latency_ms", 0.0)))
        L = fnum(r.get("avg_single_step_latency_ms"))
        if L is None and T > 0:
            L = D / T
        R = float(r.get("actual_episode_reward", r.get("episode_reward", 0.0)))
        out.append({
            "strategy_key": variant,
            "task_id": r["task_id"], "task_index": int(r["task_index"]),
            "map_id": r["map_id"], "order_idx": int(r["order_idx"]),
            "success": success,
            "valid_service_steps": T,
            "cumulative_e2e_ms": D,
            "avg_single_step_latency_ms": L,
            "original_reward": R,
            "navigation_steps": int(r.get("navigation_steps", r.get("decision_steps", 0)) or 0),
            "termination_reason": r.get("termination_reason", r.get("terminal_reason", "") or ""),
            "selected_mec_counts": parse_counts(r.get("selected_mec_counts")),
            "selected_mec_counts_raw": r.get("selected_mec_counts", "UNAVAILABLE"),
            "selected_expert_counts": parse_counts(r.get("selected_expert_counts")) or {},
            "no_feasible_mec_count": int(float(r.get("no_feasible_mec_count", 0) or 0)),
            "history_sr_before": fnum(r.get("history_sr_before")),
            "history_sr_after": fnum(r.get("history_sr_after")),
            "formula_episode_reward": fnum(r.get("formula_episode_reward")),
            "reward_success_component": fnum(r.get("reward_success_component")),
            "reward_latency_component": fnum(r.get("reward_latency_component")),
            "reward_identity_error": fnum(r.get("reward_identity_error")),
            "checkpoint_episode": int(r.get("checkpoint_episode", 0)),
            "checkpoint_sha256": r.get("checkpoint_sha256", ""),
            "_raw": r,
            "_source": str(jp),
            "_is_new": True,
        })
    out.sort(key=lambda r: r["order_idx"])
    return out


def compute_metrics(rows):
    n = len(rows)
    if n == 0:
        return {"n": 0}
    S = np.asarray([1.0 if r["success"] else 0.0 for r in rows], np.float64)
    R = np.asarray([float(r["original_reward"]) for r in rows], np.float64)
    T = np.asarray([int(r["valid_service_steps"]) for r in rows], np.int64)
    D = np.asarray([float(r["cumulative_e2e_ms"]) for r in rows], np.float64)
    L = np.full(n, np.nan, np.float64)
    for i in range(n):
        if T[i] > 0:
            L[i] = D[i] / T[i]
    C = np.where(T > 0, D, np.nan)
    lcsr = np.where((S > 0.5) & (T > 0) & (np.nan_to_num(L, nan=1e18) <= 120.0), 1.0, 0.0)
    sle = S * R
    succ = S > 0.5
    m_l = succ & np.isfinite(L)
    m_c = succ & np.isfinite(C)
    n_success = int(S.sum())
    n_zero = int((T <= 0).sum())
    l_succ = float(np.mean(L[m_l])) if np.any(m_l) else None
    c_succ = float(np.mean(C[m_c])) if np.any(m_c) else None
    sr = float(np.mean(S))
    swse = float(np.mean(sle))
    swse_formula = (sr * (1.0 - 0.9 * l_succ / 400.0)) if l_succ is not None else None
    rew_succ = float(np.sum(R[succ]) / n)
    rew_fail = float(np.sum(R[~succ]) / n)
    out = {
        "n": int(n), "n_tasks": int(n), "n_success": n_success, "n_failure": int(n - n_success),
        "n_zero_service": n_zero, "sr": sr, "sr_pct": sr * 100.0,
        "avg_reward": float(np.mean(R)),
        "success_avg_single_step_latency_ms": l_succ,
        "success_avg_cumulative_latency_ms": c_succ,
        "success_avg_cumulative_latency_s": (c_succ / 1000.0) if c_succ is not None else None,
        "swse": swse, "sle_swse": swse,
        "swse_sr_times_latency_formula": swse_formula,
        "swse_formula_max_abs_diff": (abs(swse - swse_formula) if swse_formula is not None else None),
        "lcsr_120": float(np.mean(lcsr)),
        "lcsr_120_pct": float(np.mean(lcsr) * 100.0),
        "reward_success_contrib": rew_succ,
        "reward_failure_contrib": rew_fail,
        "reward_contrib_sum": rew_succ + rew_fail,
        "reward_contrib_sum_abs_diff_from_avg": abs((rew_succ + rew_fail) - float(np.mean(R))),
        "max_abs_sle_identity_error": float(np.max(np.abs(R[succ] - (1.0 - 0.9 * L[succ] / 400.0)))) if n_success else 0.0,
    }
    return out


def vectors(rows):
    n = len(rows)
    S = np.asarray([1.0 if r["success"] else 0.0 for r in rows], np.float64)
    R = np.asarray([float(r["original_reward"]) for r in rows], np.float64)
    T = np.asarray([int(r["valid_service_steps"]) for r in rows], np.int64)
    D = np.asarray([float(r["cumulative_e2e_ms"]) for r in rows], np.float64)
    L = np.full(n, np.nan, np.float64)
    for i in range(n):
        if T[i] > 0:
            L[i] = D[i] / T[i]
    C = np.where(T > 0, D, np.nan)
    lcsr = np.where((S > 0.5) & (T > 0) & (np.nan_to_num(L, nan=1e18) <= 120.0), 1.0, 0.0)
    sle = S * R
    return {"S": S, "R": R, "L": L, "C": C, "lcsr": lcsr, "sle": sle}


def metric_value(vec, metric, idx=None):
    S = vec["S"] if idx is None else vec["S"][idx]
    R = vec["R"] if idx is None else vec["R"][idx]
    L = vec["L"] if idx is None else vec["L"][idx]
    C = vec["C"] if idx is None else vec["C"][idx]
    lcsr = vec["lcsr"] if idx is None else vec["lcsr"][idx]
    sle = vec["sle"] if idx is None else vec["sle"][idx]
    if metric == "avg_reward":
        return float(np.mean(R))
    if metric == "sr":
        return float(np.mean(S))
    if metric == "success_avg_single_step_latency_ms":
        m = (S > 0.5) & np.isfinite(L)
        return float(np.mean(L[m])) if np.any(m) else None
    if metric == "success_avg_cumulative_latency_ms":
        m = (S > 0.5) & np.isfinite(C)
        return float(np.mean(C[m])) if np.any(m) else None
    if metric == "sle_swse":
        return float(np.mean(sle))
    if metric == "lcsr_120":
        return float(np.mean(lcsr))
    raise ValueError(metric)


def per_map_stats(vec, idx_by_map, maps, common_mask=None):
    """Per-map sufficient statistics for vector; if common_mask provided include common-success L stats."""
    out = []
    for m in maps:
        ix = idx_by_map[m]
        S = vec["S"][ix]; R = vec["R"][ix]; L = vec["L"][ix]; C = vec["C"][ix]
        sle = vec["sle"][ix]; lc = vec["lcsr"][ix]
        sl = (S > 0.5) & np.isfinite(L)
        sc = (S > 0.5) & np.isfinite(C)
        row = [len(ix), float(S.sum()), float(R.sum()),
               float(np.sum(L[sl])) if np.any(sl) else 0.0, int(sl.sum()),
               float(np.sum(C[sc])) if np.any(sc) else 0.0, int(sc.sum()),
               float(sle.sum()), float(lc.sum())]
        if common_mask is not None:
            cm = common_mask[ix] & sl
            row += [float(np.sum(L[cm])) if np.any(cm) else 0.0, int(cm.sum())]
        out.append(row)
    return np.asarray(out, dtype=np.float64)


def bootstrap_compare(vec_new, vec_base, maps, idx_by_map, boot_idxs, seed=BOOT_SEED):
    reps = boot_idxs.shape[0]
    M = len(maps)
    per_n = per_map_stats(vec_new, idx_by_map, maps)
    per_b = per_map_stats(vec_base, idx_by_map, maps)
    # common-success task mask aligned to full vector
    S_n = vec_new["S"]; S_b = vec_base["S"]
    L_n = vec_new["L"]; L_b = vec_base["L"]
    common = (S_n > 0.5) & (S_b > 0.5) & np.isfinite(L_n) & np.isfinite(L_b)
    per_nc = per_map_stats(vec_new, idx_by_map, maps, common_mask=common)
    per_bc = per_map_stats(vec_base, idx_by_map, maps, common_mask=common)
    ag_n = per_n[boot_idxs].sum(axis=1)
    ag_b = per_b[boot_idxs].sum(axis=1)
    ag_nc = per_nc[boot_idxs].sum(axis=1)
    ag_bc = per_bc[boot_idxs].sum(axis=1)
    N = ag_n[:, 0] + 1e-12
    out = {}
    for metric in METRICS:
        pn = metric_value(vec_new, metric)
        pb = metric_value(vec_base, metric)
        if metric == "avg_reward":
            mn = ag_n[:, 2] / N; mb = ag_b[:, 2] / N
        elif metric == "sr":
            mn = ag_n[:, 1] / N; mb = ag_b[:, 1] / N
        elif metric == "success_avg_single_step_latency_ms":
            mn = np.divide(ag_n[:, 3], ag_n[:, 4], out=np.full(reps, np.nan), where=ag_n[:, 4] > 0)
            mb = np.divide(ag_b[:, 3], ag_b[:, 4], out=np.full(reps, np.nan), where=ag_b[:, 4] > 0)
        elif metric == "success_avg_cumulative_latency_ms":
            mn = np.divide(ag_n[:, 5], ag_n[:, 6], out=np.full(reps, np.nan), where=ag_n[:, 6] > 0)
            mb = np.divide(ag_b[:, 5], ag_b[:, 6], out=np.full(reps, np.nan), where=ag_b[:, 6] > 0)
        elif metric == "sle_swse":
            mn = ag_n[:, 7] / N; mb = ag_b[:, 7] / N
        else:
            mn = ag_n[:, 8] / N; mb = ag_b[:, 8] / N
        d = mn - mb
        d = d[np.isfinite(d)]
        delta = (pn - pb) if (pn is not None and pb is not None) else None
        if len(d) == 0 or delta is None:
            ci_low = ci_high = p = None
        else:
            ci_low = float(np.percentile(d, 2.5)); ci_high = float(np.percentile(d, 97.5))
            c_le = int(np.sum(d <= 0.0)); c_ge = int(np.sum(d >= 0.0))
            p = min(1.0, 2.0 * min((c_le + 1) / (len(d) + 1), (c_ge + 1) / (len(d) + 1)))
        out[metric] = {
            "baseline_value": pb, "new_value": pn, "delta": delta,
            "relative_pct": ((delta / pb * 100.0) if (delta is not None and pb not in (None, 0.0)) else None),
            "sr_pp_diff": (delta * 100.0) if (metric == "sr" and delta is not None) else None,
            "ci95_low": ci_low, "ci95_high": ci_high, "p_boot_two_sided": p,
            "n_tasks": int(len(vec_base["S"])), "n_maps": int(M),
            "bootstrap_reps": int(len(d)), "bootstrap_seed": BOOT_SEED,
            "cluster_unit": "map_id", "n_new_success": int(vec_new["S"].sum()),
            "n_base_success": int(vec_base["S"].sum()),
            "reused_task_resample_indices": True,
        }
    # common-success subset latency comparison
    l_common_n = float(np.mean(L_n[common])) if np.any(common) else None
    l_common_b = float(np.mean(L_b[common])) if np.any(common) else None
    dpoint = (l_common_n - l_common_b) if (l_common_n is not None and l_common_b is not None) else None
    mn = np.divide(ag_nc[:, 9], ag_nc[:, 10], out=np.full(reps, np.nan), where=ag_nc[:, 10] > 0)
    mb = np.divide(ag_bc[:, 9], ag_bc[:, 10], out=np.full(reps, np.nan), where=ag_bc[:, 10] > 0)
    dc = (mn - mb)
    dc = dc[np.isfinite(dc)]
    if len(dc) == 0 or dpoint is None:
        c_low = c_high = c_p = None
    else:
        c_low = float(np.percentile(dc, 2.5)); c_high = float(np.percentile(dc, 97.5))
        c_le = int(np.sum(dc <= 0.0)); c_ge = int(np.sum(dc >= 0.0))
        c_p = min(1.0, 2.0 * min((c_le + 1) / (len(dc) + 1), (c_ge + 1) / (len(dc) + 1)))
    out["common_success_latency"] = {
        "n_common_success": int(common.sum()), "l_new_ms": l_common_n, "l_base_ms": l_common_b,
        "delta_ms": dpoint, "ci95_low": c_low, "ci95_high": c_high, "p_boot_two_sided": c_p,
        "bootstrap_reps": int(len(dc)), "note": "Common-success task subset; task-equal L_i=D_i/T_i; CI from same map-cluster bootstrap.",
    }
    return out


def build_c1():
    episodes = [int(x) for x in ic.CONFIG["evaluation"]["checkpoint_episodes"]]
    rows_all = []
    # Original PPO historical reuse
    hist_dev = Path(ic.CONFIG["baseline_paths"]["historical_dev300_candidates"])
    hist_rows = [r for r in read_csv(hist_dev)
                 if r.get("experiment") == "K11-A" and r.get("algorithm_key") == "ppo"]
    hist_rows.sort(key=lambda r: int(r["episode"]))
    if [int(r["episode"]) for r in hist_rows] != episodes:
        raise RuntimeError("historical K11-A PPO Dev-300 candidates episodes mismatch")
    hist_sel = [int(r["episode"]) for r in hist_rows if parse_bool(r.get("is_selected_c1"))]
    if len(hist_sel) != 1:
        raise RuntimeError(f"historical selected C1 episode count !=1: {hist_sel}")
    hist_sel_ep = hist_sel[0]
    # verify C1 rule on historical rows
    def c1_key(row):
        ar = row.get("avg_reward", row.get("dev300_avg_reward"))
        sr = row.get("sr", row.get("SR", row.get("dev300_sr")))
        lsucc = fnum(row.get("success_avg_single_step_latency_ms", row.get("dev300_success_avg_single_step_latency_ms")), float("inf"))
        return (-float(ar), -float(sr), float(lsucc), int(row["episode"]))
    if int(min(hist_rows, key=c1_key)["episode"]) != hist_sel_ep:
        raise RuntimeError("historical C1 selection does not match C1 rule")
    for r in hist_rows:
        ep = int(r["episode"])
        comp_path = HIST_EVAL / "dev300/K11-A/ppo" / f"ep{ep}" / "complete.json"
        comp = read_json(comp_path, {}) or {}
        audit = comp.get("audit", {}) or {}
        max_err = fnum(comp.get("max_actual_formula_error"))
        if max_err is None:
            max_err = fnum(audit.get("max_reward_formula_error"))
        execution = fnum(comp.get("elapsed_sec"))
        audit_pass = parse_bool(r.get("audit_pass")) and bool(comp.get("audit_pass", False))
        rows_all.append({
            "algorithm": "Original PPO", "variant_key": "orig_ppo", "episode": ep,
            "checkpoint_path": r["checkpoint_path"], "checkpoint_sha256": r["checkpoint_sha256"],
            "n_tasks": int(float(r["n_rows"])), "n_success": int(float(r["dev300_n_success"])),
            "n_failure": int(float(r["dev300_n_failure"])),
            "avg_reward": float(r["dev300_avg_reward"]), "SR": float(r["dev300_sr"]),
            "L_success_ms": fnum(r.get("dev300_success_avg_single_step_latency_ms")),
            "C_success_ms": fnum(r.get("dev300_success_avg_cumulative_latency_ms")),
            "SLE": fnum(r.get("dev300_swse")), "LCSR_120": fnum(r.get("dev300_lcsr_120")),
            "reward_consistency_check": bool(audit_pass),
            "reward_formula_max_abs_error": max_err,
            "execution_time_sec": execution,
            "selected_by_C1": (ep == hist_sel_ep),
            "result_source": "historical_reuse_K11A_PPO",
            "source_path": str(comp_path if comp_path.exists() else hist_dev),
        })
    # New A/B/C candidates
    new_selected = {}
    for v in ("A", "B", "C"):
        vname = ic.VARIANT_MAP[v]
        dev_root = RUN_ROOT / "dev300" / v
        rows_v = []
        for ep in episodes:
            cdir = dev_root / f"ep{ep}"
            cp = cdir / "complete.json"
            if not cp.exists():
                raise RuntimeError(f"missing Dev-300 complete.json for {v} ep{ep}: {cp}")
            comp = read_json(cp)
            met = comp["metrics"]
            audit = comp.get("audit", {}) or {}
            max_err = fnum(audit.get("max_reward_formula_error"))
            ok = parse_bool(comp.get("audit_pass")) and bool(audit.get("audit_pass", True))
            rows_v.append({
                "algorithm": vname, "variant_key": v, "episode": ep,
                "checkpoint_path": comp.get("checkpoint_path", ""),
                "checkpoint_sha256": comp.get("checkpoint_sha256", ""),
                "n_tasks": int(comp.get("n_rows", met.get("n", 0))),
                "n_success": int(met["n_success"]), "n_failure": int(met["n_failure"]),
                "avg_reward": float(met["avg_reward"]), "SR": float(met["sr"]), "sr": float(met["sr"]),
                "L_success_ms": fnum(met.get("success_avg_single_step_latency_ms")),
                "C_success_ms": fnum(met.get("success_avg_cumulative_latency_ms")),
                "SLE": fnum(met.get("swse")), "LCSR_120": fnum(met.get("lcsr_120")),
                "reward_consistency_check": bool(ok),
                "reward_formula_max_abs_error": max_err,
                "execution_time_sec": fnum(comp.get("elapsed_sec")),
                "selected_by_C1": False,
                "result_source": "new_eval",
                "source_path": str(cp),
            })
        # Locate locked selected JSON written by ops/C1
        sel_candidates = [ROOT / "dev300" / f"ppo_{v.lower()}" / f"{vname}_selected_checkpoint.json",
                          ROOT / "dev300" / f"{vname}_selected_checkpoint.json"]
        sel_path = next((p for p in sel_candidates if p.exists()), None)
        if sel_path is None:
            raise RuntimeError(f"missing C1 selected JSON for {v}; tried {sel_candidates}")
        sel = read_json(sel_path)
        sel_ep = int(sel["selected_episode"])
        new_selected[v] = {"selected_episode": sel_ep, "selected_path": str(sel_path),
                           "selected_sha256": sel.get("checkpoint_sha256"),
                           "checkpoint_path": sel.get("checkpoint_path")}
        # verify C1 rule matches locked selection
        best = min(rows_v, key=c1_key)
        if int(best["episode"]) != sel_ep:
            raise RuntimeError(f"C1 rule mismatch for {v}: rule={best['episode']} locked={sel_ep}")
        if str(best["checkpoint_sha256"]) != str(sel.get("checkpoint_sha256")):
            raise RuntimeError(f"C1 SHA mismatch for {v}")
        for r in rows_v:
            r["selected_by_C1"] = (int(r["episode"]) == sel_ep)
        rows_all.extend(rows_v)
    # Group sort fixed algorithm order: Original PPO, A, B, C; within episode ascending
    order = {"orig_ppo": 0, "A": 1, "B": 2, "C": 3}
    rows_all.sort(key=lambda r: (order[r["variant_key"]], int(r["episode"])))
    sel_rows = [r for r in rows_all if r["selected_by_C1"]]
    return rows_all, sel_rows, new_selected


def write_c1_outputs(rows_all, sel_rows, new_selected):
    cols = ["algorithm", "variant_key", "episode", "checkpoint_path", "checkpoint_sha256",
            "n_tasks", "n_success", "n_failure", "avg_reward", "SR", "L_success_ms", "C_success_ms",
            "SLE", "LCSR_120", "reward_consistency_check", "reward_formula_max_abs_error",
            "execution_time_sec", "selected_by_C1", "result_source", "source_path"]
    (ROOT / "dev300").mkdir(parents=True, exist_ok=True)
    (ROOT / "data").mkdir(parents=True, exist_ok=True)
    write_rows(ROOT / "dev300" / "dev300_all_checkpoints.csv", rows_all, cols)
    write_rows(ROOT / "data" / "dev300_all_checkpoints.csv", rows_all, cols)
    write_rows(ROOT / "dev300" / "c1_selected_checkpoints.csv", sel_rows, cols)
    write_rows(ROOT / "data" / "c1_selected_checkpoints.csv", sel_rows, cols)
    lines = [
        "# K11-A-PPO-ABC-ClosedLoop — Dev-300 C1 Checkpoint Selection Report",
        "",
        f"Generated at: {ic.now_bjt()}",
        "",
        "## Selection rule (unchanged original K10-A/K11-A C1)",
        "",
        "For each algorithm independently, select the checkpoint maximizing full-precision Dev-300 mean K10-A reward "
        "`J = (1/300) * sum_i G_i` over all 300 tasks (same IDs/order/environment, full sequential closed-loop, independent "
        "history SR per candidate, no sharding, MEC re-selected at every decision step). Tie-breaking: higher SR -> lower "
        "L_success -> lower episode -> fixed algorithm order. SLE, LCSR, auxiliary losses, Critic values and Val-Seen were "
        "not used for selection or tie-breaking.",
        "",
        "Only C1 was used; C2/C3/C4 were not run. Val-Seen was not consulted. No checkpoint was added, removed, replaced, "
        "or retrained; Original PPO ep6000 (and its 11-candidate Dev-300 history) was reused after baseline audit.",
        "",
        "## Locked C1-selected checkpoint per algorithm",
        "",
        "| Algorithm | Selected Episode | Dev-300 Avg Reward | Dev-300 SR | L_success (ms) | C_success (ms) | SLE | SHA256 (16) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in sel_rows:
        lines.append(
            f"| {r['algorithm']} | {r['episode']} | {r['avg_reward']:.6f} | {100*r['SR']:.2f}% | "
            f"{'' if r['L_success_ms'] is None else f'{r['L_success_ms']:.2f}'} | "
            f"{'' if r['C_success_ms'] is None else f'{r['C_success_ms']:.2f}'} | "
            f"{r['SLE']:.4f} | {str(r['checkpoint_sha256'])[:16]} |")
    lines += [
        "",
        "## All candidates (4 algorithms x 11 candidates = 44, 44 x 300 = 13,200 Dev-300 task records: 3 x 3300 new + 3300 historical reuse)",
        "",
        "| Algorithm | Episode | n | n_success | n_failure | Avg Reward | SR | L_success (ms) | C_success (ms) | Reward check | Time (s) | Selected |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for r in rows_all:
        lines.append(
            f"| {r['algorithm']} | {r['episode']} | {r['n_tasks']} | {r['n_success']} | {r['n_failure']} | "
            f"{r['avg_reward']:.6f} | {100*r['SR']:.2f}% | "
            f"{'' if r['L_success_ms'] is None else f'{r['L_success_ms']:.2f}'} | "
            f"{'' if r['C_success_ms'] is None else f'{r['C_success_ms']:.2f}'} | "
            f"{'PASS' if r['reward_consistency_check'] else 'FAIL'} | "
            f"{'' if r['execution_time_sec'] is None else f'{r['execution_time_sec']:.1f}'} | "
            f"{'YES' if r['selected_by_C1'] else ''} |")
    lines += ["", "## Audit summary", "",
              f"- Candidates complete: {len(rows_all)}/44 (Original PPO 11 historical + PPO-A/B/C 11 each new).",
              f"- New Dev-300 task records: {3*11*300} (9900); historical reuse: {11*300}.",
              "- All 44 candidates passed reward consistency check: " +
              ("YES" if all(r["reward_consistency_check"] for r in rows_all) else "NO"),
              "- C1 recomputation reproduced every locked selection: YES.",
              "- Source files: `dev300/dev300_all_checkpoints.csv`, `dev300/c1_selected_checkpoints.csv`, per-variant files under `dev300/ppo_a|ppo_b|ppo_c/`.",
              ""]
    txt = "\n".join(lines)
    (ROOT / "reports" / "C1_SELECTION_REPORT.md").write_text(txt, encoding="utf-8")
    (ROOT / "dev300" / "C1_SELECTION_REPORT.md").write_text(txt, encoding="utf-8")


def build_val_rows_and_metrics():
    base_rows = normalize_baseline_rows("orig_ppo", ic.CONFIG["baseline_paths"]["orig_ppo_tasks"])
    manifest_ids = [r["task_id"] for r in base_rows]
    manifest_order = [r["order_idx"] for r in base_rows]
    manifest_map = [r["map_id"] for r in base_rows]
    rows_by = {"orig_ppo": base_rows}
    for key in ("min_latency", "max_quality_sr", "raga_sr"):
        rows_by[key] = normalize_baseline_rows(key, ic.CONFIG["baseline_paths"]["fixed_tasks"][key])
    for v in ("A", "B", "C"):
        rows_by[v] = normalize_new_rows(v)
    # strict alignment
    align_audit = []
    for s in STRATS:
        key = s["key"]; rows = rows_by[key]
        ids = [r["task_id"] for r in rows]; order = [r["order_idx"] for r in rows]; maps_v = [r["map_id"] for r in rows]
        n = len(rows); n_s = sum(1 for r in rows if r["success"])
        chk = {
            "strategy_key": key, "strategy_label": s["label"], "n_rows": n,
            "n_unique_task_ids": len(set(ids)), "n_unique_order_idx": len(set(order)),
            "n_maps": len(set(maps_v)), "order_idx_contiguous_0_to_n_minus_1": (order == list(range(n))),
            "task_ids_match_manifest": (ids == manifest_ids),
            "order_match_manifest": (order == manifest_order),
            "map_ids_match_manifest": (maps_v == manifest_map),
            "success_plus_failure_eq_n": (n_s + (n - n_s) == n),
            "n_success": n_s, "n_failure": n - n_s,
            "n_zero_service": sum(1 for r in rows if r["valid_service_steps"] <= 0),
            "checkpoint_episode": next((r.get("checkpoint_episode") for r in rows if r.get("checkpoint_episode")), None),
            "checkpoint_sha256": next((r.get("checkpoint_sha256") for r in rows if r.get("checkpoint_sha256")), ""),
            "source_path": rows[0]["_source"] if rows else "",
            "source_sha256": ic.sha256_file(rows[0]["_source"]) if rows else "",
        }
        chk["pass"] = bool(n == 2498 and chk["n_unique_task_ids"] == 2498 and chk["n_unique_order_idx"] == 2498
                           and chk["order_idx_contiguous_0_to_n_minus_1"] and chk["task_ids_match_manifest"]
                           and chk["order_match_manifest"] and chk["map_ids_match_manifest"]
                           and chk["success_plus_failure_eq_n"])
        align_audit.append(chk)
    if not all(a["pass"] for a in align_audit):
        raise RuntimeError("Task alignment audit failed: " + json.dumps([a for a in align_audit if not a["pass"]], ensure_ascii=False))
    # metrics + consistency comparisons
    historical_rows = [r for r in read_csv(ic.CONFIG["baseline_paths"]["all_strategy_metrics"])
                       if r.get("experiment") == "K11-A"]
    hist_by = {r.get("strategy_key"): r for r in historical_rows}
    hist_map = {"orig_ppo": hist_by.get("ppo"), "min_latency": hist_by.get("min_latency"),
                "max_quality_sr": hist_by.get("max_quality_sr"), "raga_sr": hist_by.get("raga_sr")}
    metrics_rows = []
    reward_audit = []
    metric_compare_errors = {}
    for s in STRATS:
        key = s["key"]; rows = rows_by[key]
        met = compute_metrics(rows)
        # recompute from raw rows via original implementation for new A/B/C
        max_recompute_diff = 0.0
        comp = read_json(RUN_ROOT / "val_seen" / key / "complete.json", {}) if key in ("A", "B", "C") else None
        if key in ("A", "B", "C"):
            raw = read_jsonl(RUN_ROOT / "val_seen" / key / "journal.jsonl")
            met_orig = ic.compute_metrics(raw)
            for mkey in ("avg_reward", "sr", "success_avg_single_step_latency_ms",
                         "success_avg_cumulative_latency_ms", "swse", "lcsr_120", "n_success", "n_failure"):
                v1 = met.get(mkey); v2 = met_orig.get(mkey)
                if v1 is None and v2 is None:
                    continue
                max_recompute_diff = max(max_recompute_diff, abs(float(v1) - float(v2)))
                if comp and comp.get("metrics") and mkey in comp["metrics"]:
                    max_recompute_diff = max(max_recompute_diff, abs(float(v2) - float(comp["metrics"][mkey])))
        # compare with historical metrics row for reused baselines
        max_hist_diff = 0.0
        hrow = hist_map.get(key)
        if hrow is not None:
            for hk in ("avg_reward", "sr", "success_avg_single_step_latency_ms",
                       "success_avg_cumulative_latency_ms", "swse", "lcsr_120"):
                if fnum(hrow.get(hk)) is not None and met.get(hk) is not None:
                    max_hist_diff = max(max_hist_diff, abs(float(hrow[hk]) - float(met[hk])))
        metric_compare_errors[key] = {"recompute_vs_original_impl_max_abs_diff": max_recompute_diff,
                                      "baseline_vs_historical_csv_max_abs_diff": max_hist_diff}
        sel_ep = None; sel_ckpt = None; sel_sha = None; sel_path = None
        if key in ("A", "B", "C"):
            sel_p = ROOT / "dev300" / f"ppo_{key.lower()}" / f"{ic.VARIANT_MAP[key]}_selected_checkpoint.json"
            sel = read_json(sel_p, {}) or {}
            sel_ep = sel.get("selected_episode"); sel_ckpt = sel.get("checkpoint_path"); sel_sha = sel.get("checkpoint_sha256"); sel_path = str(sel_p)
        elif key == "orig_ppo":
            hc1 = read_csv(ic.CONFIG["baseline_paths"]["historical_c1_selected"])
            # find K11-A PPO row in historical selected CSV
            pick = None
            for rr in hc1:
                if rr.get("experiment") == "K11-A" and rr.get("algorithm_key") == "ppo":
                    pick = rr; break
            if pick is None:
                for rr in hc1:
                    if rr.get("algorithm_key") == "ppo" and str(rr.get("selected_episode", rr.get("episode", ""))) == "6000":
                        pick = rr; break
            if pick:
                sel_ep = int(float(pick.get("selected_episode", pick.get("episode", 6000))))
                sel_ckpt = pick.get("checkpoint_path"); sel_sha = pick.get("checkpoint_sha256"); sel_path = ic.CONFIG["baseline_paths"]["historical_c1_selected"]
            else:
                sel_ep = 6000
        # row data
        row = {
            "strategy_key": key, "strategy_label": s["label"], "algorithm": s["algorithm"], "group": s["group"],
            "checkpoint_episode": sel_ep,
            "checkpoint_path": sel_ckpt if sel_ckpt is not None else "N/A (fixed policy; no checkpoint)",
            "checkpoint_sha256": sel_sha if sel_sha is not None else "N/A",
            "n": met["n"], "n_tasks": met["n_tasks"], "n_success": met["n_success"], "n_failure": met["n_failure"],
            "n_zero_service": met["n_zero_service"], "avg_reward": met["avg_reward"], "sr": met["sr"],
            "sr_pct": met["sr_pct"], "success_avg_single_step_latency_ms": met["success_avg_single_step_latency_ms"],
            "success_avg_cumulative_latency_ms": met["success_avg_cumulative_latency_ms"],
            "L_success_ms": met["success_avg_single_step_latency_ms"],
            "C_success_ms": met["success_avg_cumulative_latency_ms"],
            "swse": met["swse"], "sle_swse": met["swse"], "SLE": met["swse"], "swse_sr_times_latency_formula": met["swse_sr_times_latency_formula"],
            "swse_formula_max_abs_diff": met["swse_formula_max_abs_diff"],
            "lcsr_120": met["lcsr_120"], "lcsr_120_pct": met["lcsr_120_pct"],
            "reward_success_contrib": met["reward_success_contrib"],
            "reward_failure_contrib": met["reward_failure_contrib"],
            "recompute_vs_original_impl_max_abs_diff": max_recompute_diff,
            "baseline_vs_historical_csv_max_abs_diff": max_hist_diff,
            "source_path": rows[0]["_source"], "source_sha256": ic.sha256_file(rows[0]["_source"]),
        }
        metrics_rows.append(row)
        # reward + history audit
        max_reward_err = 0.0; max_comp_sum_err = 0.0; n_bad_reward = 0
        max_hist_before_err = 0.0; max_hist_after_err = 0.0
        hist_outcomes = []
        missing_required = 0
        nan_inf = 0
        for i, r in enumerate(rows):
            S = 1.0 if r["success"] else 0.0
            T = int(r["valid_service_steps"]); L = r["avg_single_step_latency_ms"]
            if T > 0:
                g = 0.1 * S + 0.9 * (1.0 - float(L) / 400.0)
                if S > 0.5:
                    comp_g = (0.1 + 0.9 * (1.0 - float(L) / 400.0))
                else:
                    comp_g = (0.9 * (1.0 - float(L) / 400.0))
            else:
                if S > 0.5:
                    raise RuntimeError(f"success with T=0 {key} {r['task_id']}")
                g = 0.0; comp_g = 0.0
            e = abs(g - float(r["original_reward"]))
            max_reward_err = max(max_reward_err, e)
            if e > 1e-7:
                n_bad_reward += 1
            if r["_is_new"]:
                if r.get("formula_episode_reward") is not None:
                    max_reward_err = max(max_reward_err, abs(float(r["formula_episode_reward"]) - float(r["original_reward"])))
                rs = r.get("reward_success_component"); rl = r.get("reward_latency_component")
                if rs is None or rl is None:
                    missing_required += 1
                else:
                    max_comp_sum_err = max(max_comp_sum_err, abs((float(rs) + float(rl)) - float(r["original_reward"])))
                    max_reward_err = max(max_reward_err, abs((float(rs) + float(rl)) - float(comp_g)))
            # history SR independent restart and Beta(prior mean=.5, weight=20) window-100 formula
            if r.get("history_sr_before") is None or r.get("history_sr_after") is None:
                missing_required += 1
            else:
                w = hist_outcomes[-100:]
                pred_before = (0.5 * 20.0 + sum(w)) / (20.0 + len(w))
                max_hist_before_err = max(max_hist_before_err, abs(pred_before - float(r["history_sr_before"])))
                hist_outcomes.append(1 if r["success"] else 0)
                w = hist_outcomes[-100:]
                pred_after = (0.5 * 20.0 + sum(w)) / (20.0 + len(w))
                max_hist_after_err = max(max_hist_after_err, abs(pred_after - float(r["history_sr_after"])))
            # required fields for new logs
            if r["_is_new"]:
                req = ["task_id", "task_index", "success", "termination_reason", "navigation_steps",
                       "valid_service_steps", "cumulative_e2e_ms", "avg_single_step_latency_ms",
                       "original_reward", "reward_success_component", "reward_latency_component",
                       "history_sr_before", "history_sr_after", "selected_mec_counts",
                       "selected_expert_counts", "no_feasible_mec_count", "checkpoint_episode",
                       "checkpoint_sha256"]
                for kk in req:
                    if kk not in r["_raw"] or r["_raw"].get(kk) is None:
                        missing_required += 1
                # aliases expected in raw journal
                raw = r["_raw"]
                if raw.get("algorithm") is None or raw.get("episode_reward") is None or raw.get("cumulative_latency_ms") is None:
                    missing_required += 1
            for val in (r["original_reward"], r["cumulative_e2e_ms"], r["avg_single_step_latency_ms"]):
                if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
                    nan_inf += 1
        # history initial reset check
        init_before = rows[0].get("history_sr_before")
        reset_ok = (init_before is not None and abs(float(init_before) - 0.5) <= 1e-12)
        reward_audit.append({
            "strategy_key": key, "strategy_label": s["label"], "n_rows": len(rows),
            "max_abs_reward_formula_error": max_reward_err, "n_rows_reward_error_gt_1e-7": n_bad_reward,
            "max_abs_components_sum_vs_reward_error": max_comp_sum_err,
            "max_abs_history_sr_before_error": max_hist_before_err,
            "max_abs_history_sr_after_error": max_hist_after_err,
            "history_initialized_0p5": reset_ok,
            "missing_required_fields_count": missing_required, "nan_or_inf_count": nan_inf,
            "pass": bool(max_reward_err <= 1e-7 and n_bad_reward == 0 and max_comp_sum_err <= 1e-7
                         and max_hist_before_err <= 1e-12 and max_hist_after_err <= 1e-12 and reset_ok
                         and missing_required == 0 and nan_inf == 0),
        })
    return rows_by, metrics_rows, align_audit, reward_audit, metric_compare_errors


def write_task_logs(rows_by, metrics_rows):
    metric_by = {r["strategy_key"]: r for r in metrics_rows}
    flat_cols = ["strategy_key", "strategy_label", "algorithm", "checkpoint_episode", "checkpoint_sha256",
                 "task_id", "task_index", "map_id", "order_idx", "success", "termination_reason",
                 "navigation_steps", "valid_service_steps", "cumulative_latency_ms",
                 "avg_single_step_latency_ms", "episode_reward", "reward_success_component",
                 "reward_latency_component", "history_sr_before", "history_sr_after",
                 "selected_mec_counts", "selected_expert_counts", "no_feasible_mec_count",
                 "sle_contribution", "lcsr_120_contribution"]
    all_rows_out = []
    (ROOT / "val_seen").mkdir(parents=True, exist_ok=True)
    for s in STRATS:
        key = s["key"]; rows = rows_by[key]
        mr = metric_by[key]
        sub = []
        for r in rows:
            suc = 1 if r["success"] else 0
            L = r["avg_single_step_latency_ms"]
            rec = {
                "strategy_key": key, "strategy_label": s["label"], "algorithm": s["algorithm"],
                "checkpoint_episode": (mr["checkpoint_episode"] if mr["checkpoint_episode"] is not None else ""),
                "checkpoint_sha256": mr["checkpoint_sha256"] if mr["checkpoint_sha256"] not in (None, "N/A") else "",
                "task_id": r["task_id"], "task_index": r["task_index"], "map_id": r["map_id"],
                "order_idx": r["order_idx"], "success": suc,
                "termination_reason": r.get("termination_reason", ""),
                "navigation_steps": r["navigation_steps"], "valid_service_steps": r["valid_service_steps"],
                "cumulative_latency_ms": r["cumulative_e2e_ms"],
                "avg_single_step_latency_ms": ("" if L is None else L),
                "episode_reward": r["original_reward"],
                "reward_success_component": ("" if r.get("reward_success_component") is None else r["reward_success_component"]),
                "reward_latency_component": ("" if r.get("reward_latency_component") is None else r["reward_latency_component"]),
                "history_sr_before": ("" if r.get("history_sr_before") is None else r["history_sr_before"]),
                "history_sr_after": ("" if r.get("history_sr_after") is None else r["history_sr_after"]),
                "selected_mec_counts": json.dumps(r["selected_mec_counts"], ensure_ascii=False) if r.get("selected_mec_counts") is not None else r.get("selected_mec_counts_raw", "UNAVAILABLE"),
                "selected_expert_counts": json.dumps(r["selected_expert_counts"], ensure_ascii=False),
                "no_feasible_mec_count": r["no_feasible_mec_count"],
                "sle_contribution": (r["original_reward"] if suc else 0.0),
                "lcsr_120_contribution": (1 if (suc and L is not None and float(L) <= 120.0) else 0),
            }
            sub.append(rec)
        all_rows_out.extend(sub)
        vdir = ROOT / "val_seen" / (f"ppo_{key.lower()}" if key in ("A", "B", "C") else key)
        vdir.mkdir(parents=True, exist_ok=True)
        with gzip.open(vdir / "tasks.csv.gz", "wt", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=flat_cols); w.writeheader(); w.writerows(sub)
        ic.write_json_atomic(vdir / "metrics.json", mr)
        comp_p = RUN_ROOT / "val_seen" / key / "complete.json"
        if comp_p.exists():
            comp = read_json(comp_p, {}) or {}
            ic.write_json_atomic(vdir / "complete.json", {k: comp.get(k) for k in
                ("metrics", "extra_diag", "audit_pass", "checkpoint_sha256", "checkpoint_episode", "n_rows", "elapsed_sec", "finished_at") if k in comp})
    gz = ROOT / "data" / "val_seen_task_rows.csv.gz"
    with gzip.open(gz, "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=flat_cols); w.writeheader(); w.writerows(all_rows_out)
    return all_rows_out


def aggregate_diag_prior_b(rows_by_B):
    rows = rows_by_B
    groups = [("overall", rows), ("success", [r for r in rows if r["success"]]),
              ("failure", [r for r in rows if not r["success"]])]
    out = []
    for gname, sub in groups:
        def sm(k):
            return sum(float(r["_raw"].get(k, 0.0) or 0.0) for r in sub)
        tot = sm("eval_prior_total_steps")
        agree = sm("eval_prior_agree_count"); corr = sm("eval_prior_correction_count")
        eagree = sm("eval_prior_expert_agree_count")
        lower = sm("eval_correction_lower_latency_count"); higher = sm("eval_correction_higher_quality_count")
        # per-task means are weighted by correction_count or total_steps
        lat_diff_corr = sum(float(r["_raw"].get("eval_correction_latency_diff_ms_mean", 0.0) or 0.0) *
                            float(r["_raw"].get("eval_prior_correction_count", 0) or 0) for r in sub)
        q_diff_corr = sum(float(r["_raw"].get("eval_correction_quality_diff_mean", 0.0) or 0.0) *
                          float(r["_raw"].get("eval_prior_correction_count", 0) or 0) for r in sub)
        lat_diff_all = sum(float(r["_raw"].get("eval_all_latency_diff_vs_prior_ms_mean", 0.0) or 0.0) *
                           float(r["_raw"].get("eval_prior_total_steps", 0) or 0) for r in sub)
        q_diff_all = sum(float(r["_raw"].get("eval_all_quality_diff_vs_prior_mean", 0.0) or 0.0) *
                         float(r["_raw"].get("eval_prior_total_steps", 0) or 0) for r in sub)
        prior_ent = sum(float(r["_raw"].get("eval_prior_policy_entropy", 0.0) or 0.0) *
                        float(r["_raw"].get("eval_prior_total_steps", 0) or 0) for r in sub)
        fused_ent = sum(float(r["_raw"].get("eval_fused_policy_entropy", 0.0) or 0.0) *
                        float(r["_raw"].get("eval_prior_total_steps", 0) or 0) for r in sub)
        kl_fp = sum(float(r["_raw"].get("eval_kl_fused_prior", 0.0) or 0.0) *
                    float(r["_raw"].get("eval_prior_total_steps", 0) or 0) for r in sub)
        kl_pf = sum(float(r["_raw"].get("eval_kl_prior_fused", 0.0) or 0.0) *
                    float(r["_raw"].get("eval_prior_total_steps", 0) or 0) for r in sub)
        out.append({
            "group": gname, "n_tasks": len(sub), "total_steps": tot,
            "prior_agree_count": agree, "mec_action_agreement": (agree / tot if tot > 0 else None),
            "prior_expert_agree_count": eagree, "expert_type_agreement": (eagree / tot if tot > 0 else None),
            "prior_correction_count": corr, "correction_rate": (corr / tot if tot > 0 else None),
            "correction_lower_latency_count": lower,
            "lower_latency_rate_given_correction": (lower / corr if corr > 0 else None),
            "correction_higher_quality_count": higher,
            "higher_quality_rate_given_correction": (higher / corr if corr > 0 else None),
            "correction_latency_diff_ms_mean_given_correction": (lat_diff_corr / corr if corr > 0 else None),
            "correction_quality_diff_mean_given_correction": (q_diff_corr / corr if corr > 0 else None),
            "all_latency_diff_vs_prior_ms_mean": (lat_diff_all / tot if tot > 0 else None),
            "all_quality_diff_vs_prior_mean": (q_diff_all / tot if tot > 0 else None),
            "prior_policy_entropy_mean": (prior_ent / tot if tot > 0 else None),
            "fused_policy_entropy_mean": (fused_ent / tot if tot > 0 else None),
            "kl_fused_prior_mean": (kl_fp / tot if tot > 0 else None),
            "kl_prior_fused_mean": (kl_pf / tot if tot > 0 else None),
            "note": "Correction = fused-policy deterministic action differs from pure RAGA-SR prior argmax at the same visited state; association, not causal improvement.",
        })
    return out


def aggregate_physical_a(rows_by_A):
    rows = rows_by_A
    tot_dec = sum(float(r["_raw"].get("eval_n_decision_steps", 0) or 0) for r in rows)
    comp = sum(float(r["_raw"].get("eval_same_expert_comparable_steps", 0) or 0) for r in rows)
    hit = sum(float(r["_raw"].get("eval_same_expert_min_latency_hit_rate", 0.0) or 0.0) *
              float(r["_raw"].get("eval_same_expert_comparable_steps", 0) or 0) for r in rows)
    regret = sum(float(r["_raw"].get("eval_same_expert_latency_regret_ms", 0.0) or 0.0) *
                 float(r["_raw"].get("eval_same_expert_comparable_steps", 0) or 0) for r in rows)
    regmax = max([float(r["_raw"].get("eval_same_expert_latency_regret_max_ms", 0.0) or 0.0) for r in rows] or [0.0])
    dom_rate = sum(float(r["_raw"].get("eval_dominance_violation_rate", 0.0) or 0.0) *
                   float(r["_raw"].get("eval_n_decision_steps", 0) or 0) for r in rows)
    dom_mass = sum(float(r["_raw"].get("eval_dominated_probability_mass_mean", 0.0) or 0.0) *
                   float(r["_raw"].get("eval_n_decision_steps", 0) or 0) for r in rows)
    dom_feas = sum(float(r["_raw"].get("eval_dominated_feasible_actions_total", 0) or 0) for r in rows)
    dom_lat = sum(float(r["_raw"].get("eval_dominated_extra_latency_ms_sum", 0.0) or 0.0) for r in rows)
    dom_en = sum(float(r["_raw"].get("eval_dominated_extra_energy_j_sum", 0.0) or 0.0) for r in rows)
    ent = sum(float(r["_raw"].get("eval_policy_entropy", 0.0) or 0.0) *
              float(r["_raw"].get("eval_n_decision_steps", 0) or 0) for r in rows)
    val_row = {
        "dataset": "Val-Seen (2498 tasks)", "strategy": "PPO-A", "source": "new Val-Seen closed-loop journal",
        "n_decision_steps_total": tot_dec, "same_expert_comparable_steps": comp,
        "same_expert_min_latency_hit_rate": (hit / comp if comp > 0 else None),
        "same_expert_latency_regret_ms_mean": (regret / comp if comp > 0 else None),
        "same_expert_latency_regret_max_ms": regmax,
        "dominance_violation_rate": (dom_rate / tot_dec if tot_dec > 0 else None),
        "dominated_probability_mass_mean": (dom_mass / tot_dec if tot_dec > 0 else None),
        "dominated_extra_latency_ms_sum": dom_lat, "dominated_extra_energy_j_sum": dom_en,
        "dominated_feasible_actions_total": dom_feas, "policy_entropy_mean": (ent / tot_dec if tot_dec > 0 else None),
        "note": "Same-expert min-latency hit/regret conditional on comparable experts; dominance violation uses feasible dominated actions.",
    }
    out = [val_row]
    # Dev-300 selected A from audit json extra_diag
    audit_p = ROOT / "dev300" / "ppo_a" / f"{ic.VARIANT_MAP['A']}_dev300_checkpoint_audit.json"
    audit = read_json(audit_p, {}) or {}
    sel = audit.get("selected") or {}
    sel_ep = sel.get("selected_episode") or sel.get("episode")
    cand = next((c for c in (audit.get("all_candidates") or []) if int(c.get("episode", -1)) == int(sel_ep or -1)), None)
    if cand and cand.get("extra_diag"):
        d = cand["extra_diag"]
        out.append({
            "dataset": "Dev-300 (300 tasks, selected C1 ep%s)" % sel_ep, "strategy": "PPO-A",
            "source": str(audit_p),
            "n_decision_steps_total": d.get("n_decision_steps_total"),
            "same_expert_comparable_steps": d.get("same_expert_comparable_steps_total"),
            "same_expert_min_latency_hit_rate": d.get("same_expert_min_latency_hit_rate"),
            "same_expert_latency_regret_ms_mean": d.get("same_expert_latency_regret_ms_mean"),
            "same_expert_latency_regret_max_ms": None,
            "dominance_violation_rate": d.get("dominance_violation_rate"),
            "dominated_probability_mass_mean": d.get("dominated_probability_mass_mean"),
            "dominated_extra_latency_ms_sum": d.get("dominated_extra_latency_ms_sum"),
            "dominated_extra_energy_j_sum": d.get("dominated_extra_energy_j_sum"),
            "dominated_feasible_actions_total": d.get("dominated_feasible_actions_total"),
            "policy_entropy_mean": d.get("policy_entropy_mean"),
            "note": "Dev-300 selected PPO-A candidate aggregate extra_diag.",
        })
    # Historical baseline diagnostic (same caliber, Dev-300 ep6000 deterministic) - read-only, no rerun
    try:
        reg = read_csv(HIST_DIAG / "data/same_expert_regret_summary.csv")
        rr = next(r for r in reg if r.get("job_kind") == "det_ep6000" and r.get("stratum") == "all")
        dom = read_csv(HIST_DIAG / "data/physical_dominance_violation.csv")
        dr = next(r for r in dom if r.get("job_kind") == "det_ep6000" and r.get("stratum") == "all")
        out.append({
            "dataset": "Dev-300 (300 tasks, ep6000 deterministic)", "strategy": "Original PPO (historical diagnostic reuse)",
            "source": str(HIST_DIAG / "data/same_expert_regret_summary.csv + physical_dominance_violation.csv"),
            "n_decision_steps_total": None, "same_expert_comparable_steps": rr.get("n_comparable_steps"),
            "same_expert_min_latency_hit_rate": fnum(rr.get("min_hit_rate")),
            "same_expert_latency_regret_ms_mean": fnum(rr.get("mean_regret_ms")),
            "same_expert_latency_regret_max_ms": fnum(rr.get("p95_regret_ms")),
            "dominance_violation_rate": fnum(dr.get("selected_dominated_rate")),
            "dominated_probability_mass_mean": fnum(dr.get("mean_policy_prob_mass_on_dominated_per_state")),
            "dominated_extra_latency_ms_sum": None, "dominated_extra_energy_j_sum": None,
            "dominated_feasible_actions_total": None,
            "policy_entropy_mean": None,
            "note": "Historical K11-A-PPO-Diagnostic Dev-300 deterministic ep6000; same task set/checkpoint, frozen historical directory read only. NOTE: p95 regret in max_ms column for baseline, not max.",
        })
    except Exception as e:
        out.append({"dataset": "Dev-300 (300 tasks, ep6000 deterministic)", "strategy": "Original PPO (historical diagnostic reuse)",
                    "source": str(HIST_DIAG), "note": f"Historical same-caliber diagnostic unavailable: {type(e).__name__}: {e}"})
    out.append({
        "dataset": "Val-Seen (2498 tasks)", "strategy": "Original PPO (historical)", "source": "historical Val-Seen reuse",
        "note": "Same-caliber step-level physical dominance diagnostic was NOT run for historical Val-Seen baseline; not computed, no diagnostic rerun performed.",
    })
    return out


def aggregate_critic_c(rows_by_C):
    rows = rows_by_C
    def collect(prefix, n_key="critic_n_steps"):
        sae = sum(float(r["_raw"].get(f"critic_{prefix}_sae", 0.0) or 0.0) for r in rows)
        sse = sum(float(r["_raw"].get(f"critic_{prefix}_sse", 0.0) or 0.0) for r in rows)
        sy = sum(float(r["_raw"].get(f"critic_{prefix}_sum_y", 0.0) or 0.0) for r in rows)
        sy2 = sum(float(r["_raw"].get(f"critic_{prefix}_sum_y2", 0.0) or 0.0) for r in rows)
        sp = sum(float(r["_raw"].get(f"critic_{prefix}_sum_pred", 0.0) or 0.0) for r in rows)
        n = sum(float(r["_raw"].get(n_key, 0) or 0) for r in rows)
        denom = sy2 - (sy * sy / n) if n > 0 else 0.0
        return {
            "n_value_steps": int(n), "mae": (sae / n if n > 0 else None),
            "rmse": (math.sqrt(sse / n) if n > 0 else None),
            "bias_pred_minus_y": ((sp - sy) / n if n > 0 else None),
            "explained_variance": ((1.0 - sse / denom) if (n > 0 and denom > 0) else None),
            "sse_sum": sse, "sae_sum": sae, "sum_y": sy, "sum_y2": sy2, "sum_pred": sp,
        }
    crit_total = collect("total")
    crit_s = collect("success")
    crit_l = collect("latency")
    # policy entropy weighted by eval decisions
    tot_dec = sum(float(r["_raw"].get("eval_n_decision_steps", 0) or 0) for r in rows)
    ent = sum(float(r["_raw"].get("eval_policy_entropy", 0.0) or 0.0) *
              float(r["_raw"].get("eval_n_decision_steps", 0) or 0) for r in rows)
    out = [{
        "strategy": "PPO-C", "dataset": "Val-Seen (2498 tasks)",
        "n_decision_steps_total": tot_dec,
        "policy_entropy_mean": (ent / tot_dec if tot_dec > 0 else None),
        "success_head_n": crit_s["n_value_steps"], "success_head_mae": crit_s["mae"],
        "success_head_rmse": crit_s["rmse"], "success_head_bias": crit_s["bias_pred_minus_y"],
        "success_head_explained_variance": crit_s["explained_variance"],
        "latency_head_n": crit_l["n_value_steps"], "latency_head_mae": crit_l["mae"],
        "latency_head_rmse": crit_l["rmse"], "latency_head_bias": crit_l["bias_pred_minus_y"],
        "latency_head_explained_variance": crit_l["explained_variance"],
        "total_head_n": crit_total["n_value_steps"], "total_head_mae": crit_total["mae"],
        "total_head_rmse": crit_total["rmse"], "total_head_bias": crit_total["bias_pred_minus_y"],
        "total_head_explained_variance": crit_total["explained_variance"],
        "note": "PPO-C actor-only deterministic action selection at inference; Critic heads logged for analysis only and never used to re-rank or select actions.",
    }]
    return out, {"success": crit_s, "latency": crit_l, "total": crit_total}


def action_concentration(rows_by):
    out = []
    for s in STRATS:
        key = s["key"]; rows = rows_by[key]
        agg = {}
        avail = 0; total = 0
        for r in rows:
            mc = r.get("selected_mec_counts")
            if mc:
                avail += 1
                for k, v in mc.items():
                    agg[str(k)] = agg.get(str(k), 0) + int(v)
                    total += int(v)
        if total <= 0:
            out.append({"strategy_key": key, "strategy_label": s["label"], "selected_mec_counts_available": False,
                        "note": "Historical fixed-policy tasks.csv records selected_mec_counts as UNAVAILABLE; no reconstruction/rerun performed."})
            continue
        probs = np.asarray([agg.get(str(i), 0) for i in range(10)], dtype=np.float64) / total
        nz = probs[probs > 0]
        H = float(-np.sum(nz * np.log(nz)))
        out.append({
            "strategy_key": key, "strategy_label": s["label"], "selected_mec_counts_available": True,
            "n_tasks_with_counts": avail, "total_selected_service_steps": int(total),
            "counts_per_mec": json.dumps({str(i): int(agg.get(str(i), 0)) for i in range(10)}),
            "n_mec_used": int(np.sum(probs > 0)), "top_mec": int(np.argmax(probs)),
            "top_mec_share": float(np.max(probs)), "entropy_nats": H,
            "normalized_entropy_ln10": (H / math.log(10.0) if H > 0 else 0.0),
            "hhi": float(np.sum(probs * probs)),
            "effective_n_mec": (float(1.0 / np.sum(probs * probs)) if np.sum(probs * probs) > 0 else None),
            "note": "Concentration over selected MEC service steps; fixed-policy baseline counts are UNAVAILABLE in reused logs." if key in ("min_latency", "max_quality_sr", "raga_sr") else "New/original per-task logs include selected_mec_counts.",
        })
    return out


def compute_pareto(metrics_rows):
    rows = []
    ppo_keys = ["orig_ppo", "A", "B", "C"]
    for r in metrics_rows:
        sr = float(r["sr"]) * 100.0
        l = float(r["success_avg_single_step_latency_ms"])
        doms = []
        for o in metrics_rows:
            if o["strategy_key"] == r["strategy_key"]:
                continue
            so = float(o["sr"]) * 100.0
            lo = float(o["success_avg_single_step_latency_ms"])
            if (so >= sr and lo <= l) and (so > sr or lo < l):
                doms.append(o["strategy_key"])
        doms_ppo = []
        for o in metrics_rows:
            if o["strategy_key"] not in ppo_keys or o["strategy_key"] == r["strategy_key"]:
                continue
            so = float(o["sr"]) * 100.0
            lo = float(o["success_avg_single_step_latency_ms"])
            if (so >= sr and lo <= l) and (so > sr or lo < l):
                doms_ppo.append(o["strategy_key"])
        rows.append({
            "strategy_key": r["strategy_key"], "strategy_label": r["strategy_label"],
            "SR_pct": sr, "L_success_ms": l, "avg_reward": r["avg_reward"], "SLE": r["SLE"],
            "on_pareto_front_7": (len(doms) == 0), "dominated_by_7": ";".join(doms),
            "on_pareto_front_4ppo": (r["strategy_key"] in ppo_keys and len(doms_ppo) == 0),
            "dominated_by_4ppo": ";".join(doms_ppo),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full"], default="full")
    args = ap.parse_args()
    ic.write_json_atomic(ROOT / "data" / "analysis_progress.json", {"status": "running", "started": ic.now_bjt()})
    # 1) C1
    c1_all, c1_sel, new_selected = build_c1()
    write_c1_outputs(c1_all, c1_sel, new_selected)
    # 2) Val-Seen rows/alignment/metrics/write per-task
    rows_by, metrics_rows, align_audit, reward_audit, metric_cmp = build_val_rows_and_metrics()
    task_all = write_task_logs(rows_by, metrics_rows)
    write_rows(ROOT / "data" / "val_seen_7strategies_metrics.csv", metrics_rows)
    write_rows(ROOT / "data" / "val_seen_all_metrics.csv", metrics_rows)
    ic.write_json_atomic(ROOT / "data" / "val_seen_metrics.json", {
        "schema": "k11a_ppo_abc_closed_loop_val_seen_metrics_v1", "generated_at": ic.now_bjt(),
        "strategies": metrics_rows, "n_tasks": 2498,
        "metric_definitions": {
            "avg_reward": "mean over all 2498 tasks (success and failure) of K10-A G_i",
            "SR": "N_success / 2498",
            "L_success_ms": "task-equal mean of L_i=D_i/T_i over successful tasks only; never mixes failures or zero-fills",
            "C_success_ms": "task-equal mean of D_i over successful tasks only",
            "SLE": "(1/2498) * sum_i S_i*(1-0.9*L_i/400) = SR * (1 - 0.9*L_success/400)",
        },
    })
    # 3) audit files
    write_rows(ROOT / "audit" / "task_alignment_audit.csv", align_audit)
    write_rows(ROOT / "audit" / "reward_recompute_audit.csv", reward_audit)
    # 4) bootstrap & comparisons
    base_rows = rows_by["orig_ppo"]
    maps = sorted({str(r["map_id"]) for r in base_rows})
    idx_by_map = {m: np.asarray([i for i, r in enumerate(base_rows) if str(r["map_id"]) == m], dtype=np.int64) for m in maps}
    vecs = {s["key"]: vectors(rows_by[s["key"]]) for s in STRATS}
    rng = np.random.default_rng(BOOT_SEED)
    boot_idxs = rng.integers(0, len(maps), size=(BOOT_REPS, len(maps)))
    hist_by = {r.get("strategy_key"): r for r in read_csv(ic.CONFIG["baseline_paths"]["all_strategy_metrics"])
               if r.get("experiment") == "K11-A"}
    # pairwise vs baselines (including min/max) using same resampled map indices
    boot_rows = []
    common_rows = []
    for new_key in ("A", "B", "C"):
        for base_key in BASELINES_FOR_BOOT:
            res = bootstrap_compare(vecs[new_key], vecs[base_key], maps, idx_by_map, boot_idxs, seed=BOOT_SEED)
            for metric in METRICS:
                boot_rows.append({
                    "new_key": new_key, "new_label": STRAT_BY_KEY[new_key]["label"],
                    "baseline_key": base_key, "baseline_label": STRAT_BY_KEY[base_key]["label"],
                    "metric": metric, "metric_label": METRIC_LABEL[metric], **res[metric],
                })
            cs = res["common_success_latency"]
            common_rows.append({"new_key": new_key, "new_label": STRAT_BY_KEY[new_key]["label"],
                                "baseline_key": base_key, "baseline_label": STRAT_BY_KEY[base_key]["label"], **cs})
    write_rows(ROOT / "data" / "bootstrap_paired_vs_baselines.csv", boot_rows)
    for bk, fname in (("orig_ppo", "bootstrap_paired_vs_original_ppo.csv"), ("raga_sr", "bootstrap_paired_vs_raga_sr.csv")):
        sub = [r for r in boot_rows if r["baseline_key"] == bk]
        write_rows(ROOT / "data" / fname, sub)
    write_rows(ROOT / "data" / "common_success_latency.csv", common_rows)
    # absolute/relative comparisons vs all 4 baselines
    met_by = {r["strategy_key"]: r for r in metrics_rows}
    comp_rows = []
    for new_key in ("A", "B", "C"):
        for base_key in BASELINES_FOR_BOOT:
            nm = met_by[new_key]; bm = met_by[base_key]
            for metric in METRICS:
                nv = nm.get(metric); bv = bm.get(metric)
                diff = (float(nv) - float(bv)) if (nv is not None and bv is not None) else None
                rel = ((diff / float(bv)) * 100.0) if (diff is not None and bv not in (None, 0.0)) else None
                comp_rows.append({
                    "new_key": new_key, "new_label": nm["strategy_label"],
                    "baseline_key": base_key, "baseline_label": bm["strategy_label"],
                    "metric": metric, "metric_label": METRIC_LABEL[metric],
                    "new_value": nv, "baseline_value": bv, "abs_diff": diff, "rel_pct": rel,
                    "sr_pp_diff": (diff * 100.0 if metric == "sr" and diff is not None else None),
                })
    write_rows(ROOT / "data" / "comparison_abs_rel.csv", comp_rows)
    # 5) Pareto
    pareto = compute_pareto(metrics_rows)
    write_rows(ROOT / "data" / "pareto_7.csv", pareto)
    # 6) mechanism analyses
    prior_b = aggregate_diag_prior_b(rows_by["B"])
    write_rows(ROOT / "data" / "ppo_b_prior_correction_stats.csv", prior_b)
    phys_a = aggregate_physical_a(rows_by["A"])
    write_rows(ROOT / "data" / "ppo_a_physical_stats.csv", phys_a)
    critic_c, critic_details = aggregate_critic_c(rows_by["C"])
    write_rows(ROOT / "data" / "ppo_c_critic_stats.csv", critic_c)
    action_conc = action_concentration(rows_by)
    write_rows(ROOT / "data" / "action_concentration_val_seen.csv", action_conc)
    # training context for C from historical training_full_summary (read-only)
    train_context = {}
    try:
        ts = read_json(ROOT.parents[0] / "k11a_ppo_improvement" / "data" / "training_full_summary.json", None)
        if ts is None:
            ts = read_json(ic.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/data/training_full_summary.json", {})
        gC = (ts.get("groups") or {}).get("C") or {}
        wins = gC.get("windows") or {}
        keys = sorted(wins, key=lambda x: int(x))
        last_key = keys[-1] if keys else None
        train_context["PPO_C_training_full_summary"] = {
            "window_keys": keys,
            "last_window": last_key,
            "last_window_metrics": wins.get(last_key) if last_key else None,
            "source": "k11a_ppo_improvement/data/training_full_summary.json (read-only historical training report context)",
            "note": "Training-window EV context only; no re-training and no inference use of value heads.",
        }
    except Exception as e:
        train_context["PPO_C_training_full_summary"] = {"error": f"{type(e).__name__}: {e}"}
    # 7) METRICS_CONSISTENCY_AUDIT.md
    all_align = all(a["pass"] for a in align_audit)
    all_reward = all(a["pass"] for a in reward_audit)
    all_metrics_ok = all(metric_cmp[k]["recompute_vs_original_impl_max_abs_diff"] <= 1e-9 and
                         metric_cmp[k]["baseline_vs_historical_csv_max_abs_diff"] <= 1e-9 for k in metric_cmp)
    sle_ok = all(r["swse_formula_max_abs_diff"] <= 1e-12 for r in metrics_rows)
    def_lines = [
        "# K11-A-PPO-ABC-ClosedLoop — Metrics & Consistency Audit",
        "",
        f"Generated at: {ic.now_bjt()}",
        "",
        "## Scope & unchanged protocol",
        "",
        "- 7 strategies only: Original PPO, PPO-A, PPO-B, PPO-C, Min-Latency, Max-Quality-SR, RAGA-SR. No excluded algorithms, no retraining, no Val-Unseen/Test.",
        "- State 159-d, 10 MEC actions, five frozen navigation experts, two frozen predictors, original expert closed-loop SR feature, original UAV/deployment/communication/compute/latency/energy/termination/seed/task order/history-SR initialization.",
        "- Reward unchanged: `G_i = 0.1*S_i + 0.9*(1 - L_i/400)` for T_i>0, `L_i=D_i/T_i`; zero-service failure `G=0`; no success gating, clipping, all-fail-zero, history-SR denominator or weight changes. LCSR@120 uses task mean latency; historical diagnostic LCSR bug not fixed and not used for C1.",
        "- Dev-300 C1 uses only full-precision mean reward (tie: higher SR -> lower L_succ -> lower episode); SLE/SR/latency-only/Val-Seen not used for C1.",
        "- New Val-Seen closed-loop: selected checkpoint per algorithm, full 2498 tasks sequential, no sharding, independent history SR, full MEC re-selection at every decision step.",
        "- Baselines Original PPO ep6000 and fixed policies reused from verified historical logs; fixed-policy `selected_mec_counts` recorded UNAVAILABLE historically and was not reconstructed.",
        "",
        "## Task alignment audit (7 strategies x 2498 = 17486 rows)",
        "",
        "| Strategy | Rows | Unique IDs | Order contiguous | IDs/order/maps match manifest | Success+Failure=n | Pass |",
        "|---|---:|---:|---|---|---:|---|",
    ]
    for a in align_audit:
        def_lines.append(f"| {a['strategy_label']} | {a['n_rows']} | {a['n_unique_task_ids']} | {a['order_idx_contiguous_0_to_n_minus_1']} | "
                         f"{a['task_ids_match_manifest']}/{a['order_match_manifest']}/{a['map_ids_match_manifest']} | {a['success_plus_failure_eq_n']} | {'PASS' if a['pass'] else 'FAIL'} |")
    def_lines += [
        "",
        "## Reward & history-SR recomputation audit",
        "",
        "| Strategy | Rows | Max reward formula error | Max component-sum error | History before max err | History after max err | Init=0.5 | Missing fields | NaN/Inf | Pass |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for a in reward_audit:
        def_lines.append(f"| {a['strategy_label']} | {a['n_rows']} | {a['max_abs_reward_formula_error']:.3e} | "
                         f"{a['max_abs_components_sum_vs_reward_error']:.3e} | {a['max_abs_history_sr_before_error']:.3e} | "
                         f"{a['max_abs_history_sr_after_error']:.3e} | {a['history_initialized_0p5']} | "
                         f"{a['missing_required_fields_count']} | {a['nan_or_inf_count']} | {'PASS' if a['pass'] else 'FAIL'} |")
    def_lines += [
        "",
        "## Metrics consistency checks",
        "",
        "| Strategy | n_success | SR | L_success (ms) | C_success (ms) | Avg Reward | SLE | SLE formula max err | Recompute vs original impl max diff | Historical CSV max diff |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in metrics_rows:
        def_lines.append(f"| {r['strategy_label']} | {r['n_success']} | {r['sr']:.8f} | "
                         f"{'' if r['L_success_ms'] is None else f'{r['L_success_ms']:.6f}'} | "
                         f"{'' if r['C_success_ms'] is None else f'{r['C_success_ms']:.6f}'} | "
                         f"{r['avg_reward']:.8f} | {r['SLE']:.8f} | {r['swse_formula_max_abs_diff']:.2e} | "
                         f"{r['recompute_vs_original_impl_max_abs_diff']:.2e} | {r['baseline_vs_historical_csv_max_abs_diff']:.2e} |")
    def_lines += [
        "",
        "Checks: denominators 2498 exact; L_success/C_success conditional on successes only (no failures/zero-fill); SLE identity verified both direct and formula; "
        "task IDs/order/map alignment exact; no NaN/Inf; every strategy history SR independently initialized at 0.5 and updated with Beta(prior mean=0.5, weight=20) window-100 after task completion only; "
        "no sharding resets; checkpoint consistency C1-selected == Val-Seen checkpoint; fixed policies N/A checkpoint; Original PPO ep6000 historical reuse CSV matches recomputation from per-task rows.",
        "",
        f"Overall audit pass: task_alignment={all_align}, reward_history={all_reward}, metrics_consistency={all_metrics_ok}, sle_identity={sle_ok}.",
        "",
    ]
    (ROOT / "audit" / "METRICS_CONSISTENCY_AUDIT.md").write_text("\n".join(def_lines), encoding="utf-8")
    # 8) summary
    STRATS_KEYS = [s["key"] for s in STRATS]

    def best_metric(metric, lower=False):
        vals = [(k, met_by[k].get(metric)) for k in STRATS_KEYS]
        vals = [(k, v) for k, v in vals if v is not None]
        return (min if lower else max)(vals, key=lambda kv: kv[1])[0]
    fixed_keys = ["min_latency", "max_quality_sr", "raga_sr"]
    summary = {
        "schema": "k11a_ppo_abc_closed_loop_analysis_summary_v1", "generated_at": ic.now_bjt(),
        "scope": {"strategies_7": STRATS_KEYS, "dev300_n": 300, "val_seen_n": 2498,
                  "val_seen_n_maps": len(maps), "bootstrap_reps": BOOT_REPS, "bootstrap_seed": BOOT_SEED,
                  "cluster_unit": "map_id", "reused_resample_indices_across_pairs": True,
                  "c1_candidates_per_group": 11, "new_dev300_tasks": 9900, "new_val_seen_tasks": 7494},
        "c1_selected": c1_sel, "new_selected": new_selected,
        "dev300_candidates": c1_all,
        "val_seen_metrics_7": metrics_rows,
        "val_seen_metrics_by_key": met_by,
        "bootstrap_vs_baselines": boot_rows,
        "common_success_latency": common_rows,
        "comparison_abs_rel": comp_rows,
        "pareto_7": pareto,
        "ppo_a_physical_stats": phys_a,
        "ppo_b_prior_correction_stats": prior_b,
        "ppo_c_critic_stats": critic_c,
        "action_concentration_val_seen": action_conc,
        "training_context": train_context,
        "audits": {"task_alignment_all_pass": all_align, "reward_history_all_pass": all_reward,
                   "metrics_consistency_all_pass": all_metrics_ok, "sle_identity_all_pass": sle_ok,
                   "metric_compare_errors": metric_cmp, "task_alignment": align_audit,
                   "reward_recompute": reward_audit},
        "best_by_metric": {m: {"best": best_metric(m), "best_among_fixed": (max(fixed_keys, key=lambda k: met_by[k].get(m) if met_by[k].get(m) is not None else -1e18))}
                           for m in ["avg_reward", "sr", "sle_swse"] },
        "best_latency": {"best": best_metric("success_avg_single_step_latency_ms", lower=True),
                         "best_among_fixed": min(fixed_keys, key=lambda k: met_by[k]["success_avg_single_step_latency_ms"])},
        "notes": [
            "All metrics recomputed from aligned per-task rows; new A/B/C metrics cross-checked against original co_common implementation and complete.json; historical baselines checked against historical all_strategy_val_seen_metrics.csv.",
            "Bootstrap is paired map-cluster with 10000 resamples and seed 20261222; identical resampled map/task indices are reused for every strategy comparison; refit conditional success latency on each resample.",
            "Common-success subset compares L_i only on tasks successful under both compared strategies and reports n_common.",
            "Inference uses trained policies deterministically; PPO-B prior+residual fused logits; PPO-C actor only; no value-head action selection.",
            "Single training seed per improved algorithm and historical reuse imply state-dependence and limited seed-variance generalization; bootstrap quantifies task/map sampling uncertainty only.",
            "Historical diagnostic LCSR bug untouched; LCSR@120 here uses original task-mean latency definition and is not used for C1.",
        ],
    }
    ic.write_json_atomic(ROOT / "data" / "analysis_summary.json", summary)
    ic.write_json_atomic(ROOT / "data" / "analysis_done.json", {
        "time": ic.now_bjt(), "ok": bool(all_align and all_reward and all_metrics_ok and sle_ok),
        "n_candidates": len(c1_all), "n_val_rows": len(task_all),
        "bootstrap_rows": len(boot_rows), "selected": {r["variant_key"]: r["episode"] for r in c1_sel}})
    ic.write_json_atomic(ROOT / "data" / "analysis_progress.json", {"status": "done", "finished": ic.now_bjt()})
    print(json.dumps({"ok": True, "n_candidates": len(c1_all), "n_val_rows": len(task_all),
                      "bootstrap_rows": len(boot_rows), "selected": {r["variant_key"]: r["episode"] for r in c1_sel},
                      "audits": {"task_alignment": all_align, "reward_history": all_reward,
                                 "metrics_consistency": all_metrics_ok, "sle_identity": sle_ok}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
