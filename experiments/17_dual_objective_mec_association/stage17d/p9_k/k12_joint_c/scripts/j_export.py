#!/usr/bin/env python3
"""Metrics/window/curve export utilities for K12-Joint-A (training-only analysis)."""
from __future__ import annotations
import csv, gzip, json, math
from pathlib import Path
import numpy as np
import j_common as jc

FIELDS_CSV = [
    "episode", "task_id", "task_order", "round", "round_pos", "success", "failure", "termination_reason",
    "steps", "T_i", "valid_mec_service_count", "D_i_ms", "cumulative_latency_ms", "avg_single_step_latency_ms", "average_single_step_latency_ms",
    "success_single_step_latency_ms", "episode_reward", "history_sr_raw", "history_sr_clipped",
    "zero_service_task", "no_feasible_mec_count", "energy_j", "remaining_energy_j",
    "learning_rate", "lr_actor", "lr_critic", "lr_alpha", "epsilon", "sac_alpha", "global_step", "updates", "replay_size", "route", "episode_segment",
    "resource_n_steps", "mean_power_w", "std_power_w", "min_power_w", "max_power_w",
    "power_p10_w", "power_p25_w", "power_p50_w", "power_p75_w", "power_p90_w", "power_p95_w",
    "mean_bandwidth_hz", "std_bandwidth_hz", "min_bandwidth_hz", "max_bandwidth_hz",
    "bandwidth_p10_hz", "bandwidth_p25_hz", "bandwidth_p50_hz", "bandwidth_p75_hz",
    "bandwidth_p90_hz", "bandwidth_p95_hz", "power_sat95", "bandwidth_sat95", "joint_sat95",
    "power_sat90", "bandwidth_sat90", "joint_sat90", "power_sat99", "bandwidth_sat99", "joint_sat99",
    "power_exact_max", "bandwidth_exact_max", "joint_exact_max", "norm_power_ge95",
    "norm_bandwidth_ge95", "norm_joint_ge95", "mean_uplink_rate_bps", "mean_uplink_latency_ms",
    "mean_transmission_energy_j", "mean_hovering_energy_j", "mean_total_service_energy_j",
    "resource_constraint_active_ratio", "projection_flag_ratio", "mean_p_lo_w", "mean_b_lo_hz",
    "max_node_share", "node_entropy_norm", "max_expert_share", "expert_entropy_norm",
    "action_entropy", "mec_selection_counts", "expert_selection_counts",
]


def load_rows(run_dir, limit=None):
    p = Path(run_dir) / "history.jsonl"
    rows = []
    if not p.exists(): return rows
    with open(p, encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            try: rows.append(json.loads(ln))
            except Exception: continue
    rows.sort(key=lambda r: int(r.get("episode", 0)))
    # dedupe by episode keep last
    dd = {int(r.get("episode", 0)): r for r in rows}
    rows = [dd[e] for e in sorted(dd)]
    return rows[-limit:] if limit else rows


def _f(v, d=None):
    try:
        if v is None: return d
        x = float(v)
        return x if math.isfinite(x) else d
    except Exception: return d


def row_reward(r): return _f(r.get("episode_reward", r.get("reward", r.get("actual_episode_reward"))))
def row_success(r): return bool(r.get("success"))
def row_L(r):
    # per-episode internal mean single-step latency on success; fallback D/T
    v = _f(r.get("success_single_step_latency_ms"))
    if v is not None: return v
    if row_success(r):
        v = _f(r.get("avg_single_step_latency_ms"))
        if v is not None: return v
        D = _f(r.get("D_i_ms", r.get("cumulative_e2e_ms", r.get("d_sum_ms")))); T = _f(r.get("T_i", r.get("completed_inference_count")))
        if D is not None and T and T > 0: return D / T
    return None


def summarize_window(rows, start_ep, end_ep):
    sub = [r for r in rows if start_ep <= int(r.get("episode", 0)) <= end_ep]
    n = len(sub)
    if n == 0: return {"n": 0, "start": start_ep, "end": end_ep}
    succ = [row_success(r) for r in sub]
    sr = float(np.mean(succ)) if succ else None
    lats = [row_L(r) for r in sub if row_success(r) and row_L(r) is not None]
    L = float(np.mean(lats)) if lats else None
    Ds = [float(r["D_i_ms"]) for r in sub if r.get("D_i_ms") is not None]
    Ts = [float(r["T_i"]) for r in sub if r.get("T_i") is not None]
    sle = (sr * (1.0 - 0.9 * L / 400.0)) if (sr is not None and L is not None) else None
    def mean_of(key, pred=None):
        vals = [float(r[key]) for r in sub if r.get(key) is not None and math.isfinite(float(r[key])) and (pred is None or pred(r))]
        return float(np.mean(vals)) if vals else None
    rewards = [row_reward(r) for r in sub if row_reward(r) is not None]
    maxshare = [float(r["max_node_share"]) for r in sub if r.get("max_node_share") is not None]
    ent = [float(r["action_entropy"]) for r in sub if r.get("action_entropy") is not None]
    out = {
        "n": n, "start": start_ep, "end": end_ep,
        "reward_mean": float(np.mean(rewards)) if rewards else None,
        "reward_std": float(np.std(rewards, ddof=1)) if len(rewards) > 1 else (0.0 if rewards else None),
        "sr": sr, "sr_pct": sr * 100.0 if sr is not None else None,
        "L_success_ms": L, "training_sle": sle,
        "mean_d_sum_ms": mean_of("D_i_ms"), "mean_T": mean_of("T_i"),
        "mean_steps": mean_of("steps"),
        "zero_service_tasks": int(sum(1 for r in sub if r.get("zero_service_task") or int(r.get("T_i", 0) or 0) == 0)),
        "no_feasible_events": int(sum(int(r.get("no_feasible_mec_count", 0) or 0) for r in sub)),
        "mean_max_node_share": float(np.mean(maxshare)) if maxshare else None,
        "mean_action_entropy": float(np.mean(ent)) if ent else None,
    }
    for k in ["mean_power_w", "mean_bandwidth_hz", "mean_uplink_rate_bps", "mean_uplink_latency_ms",
              "mean_transmission_energy_j", "mean_hovering_energy_j", "mean_total_service_energy_j",
              "power_sat95", "bandwidth_sat95", "joint_sat95", "power_sat90", "bandwidth_sat90",
              "joint_sat90", "power_sat99", "bandwidth_sat99", "joint_sat99",
              "resource_constraint_active_ratio", "projection_flag_ratio", "mean_p_lo_w", "mean_b_lo_hz",
              "node_entropy_norm", "max_expert_share", "expert_entropy_norm"]:
        out[k] = mean_of(k)
    if out.get("mean_bandwidth_hz") is not None: out["mean_bandwidth_mhz"] = out["mean_bandwidth_hz"] / 1e6
    # resource step-weighted stats if rows carry resource fields; for exact step-weighted use j_analysis step logs
    return out


def rolling_series(rows, windows=(100, 150, 200)):
    n = len(rows); eps = [int(r.get("episode", i + 1)) for i, r in enumerate(rows)]
    rew = np.asarray([row_reward(r) if row_reward(r) is not None else np.nan for r in rows], np.float64)
    suc = np.asarray([1.0 if row_success(r) else 0.0 for r in rows], np.float64)
    lat = np.asarray([row_L(r) if (row_success(r) and row_L(r) is not None) else np.nan for r in rows], np.float64)
    power = np.asarray([_f(r.get("mean_power_w"), np.nan) for r in rows], np.float64)
    bw = np.asarray([_f(r.get("mean_bandwidth_hz"), np.nan) for r in rows], np.float64)
    psat = np.asarray([_f(r.get("power_sat95"), np.nan) for r in rows], np.float64)
    bsat = np.asarray([_f(r.get("bandwidth_sat95"), np.nan) for r in rows], np.float64)
    jsat = np.asarray([_f(r.get("joint_sat95"), np.nan) for r in rows], np.float64)
    out = {}
    for W in windows:
        curves = {k: [None] * n for k in ("reward", "sr", "lat", "sle", "power", "bandwidth_hz",
                                           "power_sat95", "bandwidth_sat95", "joint_sat95")}
        for i in range(n):
            if i + 1 < W: continue
            sl = slice(i + 1 - W, i + 1)
            rw = rew[sl]; rw = rw[np.isfinite(rw)]
            curves["reward"][i] = float(np.mean(rw)) if len(rw) else None
            su = suc[sl]; sr = float(np.mean(su)) if len(su) else None
            curves["sr"][i] = sr
            la = lat[sl]; la = la[np.isfinite(la)]
            L = float(np.mean(la)) if len(la) else None
            curves["lat"][i] = L
            curves["sle"][i] = (sr * (1.0 - 0.9 * L / 400.0)) if (sr is not None and L is not None) else None
            for key, arr in (("power", power), ("bandwidth_hz", bw), ("power_sat95", psat),
                             ("bandwidth_sat95", bsat), ("joint_sat95", jsat)):
                vv = arr[sl]; vv = vv[np.isfinite(vv)]
                curves[key][i] = float(np.mean(vv)) if len(vv) else None
        out[W] = curves
    return eps, out


def write_history_csv_gz(rows, path):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    fields = FIELDS_CSV
    tmp = p.with_name(p.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader()
        for r in rows:
            rr = {k: r.get(k) for k in fields}
            for k in ("mec_selection_counts", "expert_selection_counts"):
                if isinstance(rr.get(k), (dict, list)):
                    rr[k] = json.dumps(rr[k], ensure_ascii=False)
            w.writerow(rr)
    tmp.replace(p)
    return p


def old_baseline_metrics(aid):
    """Compute fixed-resource 1000x6 baseline last500/window metrics from historical history JSONL."""
    import j_common as jc
    meta = jc.CONFIG["baselines_fixed_resource"][aid]
    hp = Path(meta["history"])
    rows = []
    if hp.exists():
        with open(hp, encoding="utf-8", errors="replace") as f:
            for ln in f:
                ln = ln.strip()
                if not ln: continue
                try: rows.append(json.loads(ln))
                except Exception: continue
    rows.sort(key=lambda r: int(r.get("episode", 0)))
    dd = {int(r.get("episode", 0)): r for r in rows}; rows = [dd[e] for e in sorted(dd)]
    return rows
