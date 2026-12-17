#!/usr/bin/env python3
"""K8-A training analysis: per-500 / early-late / all statistics, eta history,
reward correctness audit, fast-failure diagnostics, 5-factor Shapley latency
decomposition, K7-D comparison, and M100 plotting source data."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K8A = HERE.parent
P9K = HERE.parents[1]
REP = K8A / "reports"; REP.mkdir(parents=True, exist_ok=True)
DATA = K8A / "data"; DATA.mkdir(parents=True, exist_ok=True)
LOGD = Path("/data/citynav_mec/logs/p9_k8a"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8a")
K7DROOT = Path("/data/citynav_mec/runs/p9_k/k7d")
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
ALG_UP = {"dqn": "DQN", "sac": "SAC", "td3": "TD3", "ddpg": "DDPG", "ppo": "PPO"}
D_UPPER = 80000.0
ETA_INIT = 25000.0
ETA_EVERY = 500
FIXED_REF_ETA = 25000.0
WINDOWS = [("E1_500", 1, 500), ("E501_1000", 501, 1000), ("E1001_1500", 1001, 1500),
           ("E1501_2000", 1501, 2000), ("E2001_2500", 2001, 2500),
           ("E2501_3000", 2501, 3000), ("E3001_3500", 3001, 3500),
           ("E3501_4000", 3501, 4000), ("E4001_4500", 4001, 4500),
           ("E4501_5000", 4501, 5000), ("ALL_5000", 1, 5000)]
FIRST = "E1_500"
LAST = "E4501_5000"
FAILURE_TYPES = ["premature_stop", "out_of_bounds", "step_cap", "collision",
                 "no_feasible_mec", "energy_budget_exhausted", "invalid_mec_action"]


def nowstr():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def fmt(x, nd=6):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return ""
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return round(float(x), nd)
    return x


def write_csv(path, rows, fields=None):
    if not rows:
        Path(path).write_text("")
        return
    if fields is None:
        fields = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load_k8a(algo):
    p = RUNROOT / f"D_{algo}" / "history.jsonl"
    rows = []
    if p.exists():
        for ln in p.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                r["success"] = bool(r.get("success"))
                r["d_sum_ms"] = float(r["d_sum_ms"])
                r["steps"] = int(r["steps"])
                r["service_count"] = int(r["service_count"])
                r["reward"] = float(r["reward"])
                r["k7d_reference_reward"] = float(r.get("k7d_reference_reward", 0.3 * (1 if r["success"] else 0) + 0.7 * (1 - r["d_sum_ms"] / D_UPPER)))
                r["k8a_reference_reward"] = float(r.get("k8a_reference_reward", (FIXED_REF_ETA * (1 if r["success"] else 0) - r["d_sum_ms"]) / D_UPPER))
                rows.append(r)
    rows.sort(key=lambda x: int(x["episode"]))
    return rows


def load_k7d(algo):
    p = K7DROOT / f"D_{algo}" / "history.jsonl"
    rows = []
    if p.exists():
        for ln in p.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                r["success"] = bool(r.get("success"))
                r["d_sum_ms"] = float(r["d_sum_ms"])
                r["steps"] = int(r["steps"])
                r["service_count"] = int(r["service_count"])
                r["reward"] = float(r["reward"])
                r["k7d_reference_reward"] = 0.3 * (1 if r["success"] else 0) + 0.7 * (1 - r["d_sum_ms"] / D_UPPER)
                r["k8a_reference_reward"] = (FIXED_REF_ETA * (1 if r["success"] else 0) - r["d_sum_ms"]) / D_UPPER
                rows.append(r)
    rows.sort(key=lambda x: int(x["episode"]))
    return rows


def agg(rows):
    n = len(rows)
    if n == 0:
        return None
    succ = [r for r in rows if r["success"]]
    fail = [r for r in rows if not r["success"]]
    ns, nf = len(succ), len(fail)
    D = np.asarray([r["d_sum_ms"] for r in rows], float)
    sc = np.asarray([r["service_count"] for r in rows], float)
    st = np.asarray([r["steps"] for r in rows], float)
    rw = np.asarray([r["reward"] for r in rows], float)
    k7 = np.asarray([r["k7d_reference_reward"] for r in rows], float)
    k8 = np.asarray([r["k8a_reference_reward"] for r in rows], float)
    out = {
        "n": n, "n_success": ns, "n_failure": nf, "sr": ns / n if n else None,
        "d_avg_ms": float(D.mean()), "sr_weighted_e2e_ms": (float(D.mean()) / (ns / n)) if ns > 0 else None,
        "steps_all_mean": float(st.mean()), "service_count_all_mean": float(sc.mean()),
        "single_step_latency_all_ratio_ms": float(D.sum() / sc.sum()) if sc.sum() > 0 else None,
        "single_step_latency_all_taskmean_ms": float(np.mean(D / np.maximum(sc, 1.0))),
        "actual_reward_mean": float(rw.mean()), "k7d_ref_reward_mean": float(k7.mean()),
        "k8a_ref_reward_mean": float(k8.mean()),
    }
    for name, rs in (("success", succ), ("failure", fail)):
        if rs:
            d = np.asarray([r["d_sum_ms"] for r in rs], float)
            s = np.asarray([r["service_count"] for r in rs], float)
            stp = np.asarray([r["steps"] for r in rs], float)
            rww = np.asarray([r["reward"] for r in rs], float)
            k7s = np.asarray([r["k7d_reference_reward"] for r in rs], float)
            k8s = np.asarray([r["k8a_reference_reward"] for r in rs], float)
            out[f"{name}_mean_D_ms"] = float(d.mean())
            out[f"{name}_steps_mean"] = float(stp.mean())
            out[f"{name}_service_count_mean"] = float(s.mean())
            out[f"{name}_single_step_ratio_ms"] = float(d.sum() / s.sum()) if s.sum() > 0 else None
            out[f"{name}_single_step_taskmean_ms"] = float(np.mean(d / np.maximum(s, 1.0)))
            out[f"{name}_reward_actual_mean"] = float(rww.mean())
            out[f"{name}_reward_k7d_ref_mean"] = float(k7s.mean())
            out[f"{name}_reward_k8a_ref_mean"] = float(k8s.mean())
        else:
            for suf in ("mean_D_ms", "steps_mean", "service_count_mean", "single_step_ratio_ms",
                        "single_step_taskmean_ms", "reward_actual_mean",
                        "reward_k7d_ref_mean", "reward_k8a_ref_mean"):
                out[f"{name}_{suf}"] = None
    fc = Counter(r["failure"] for r in fail)
    out["failure_type_counts"] = dict(fc)
    return out


def block_row(a, wname, lo, hi, rows, eta_block, eta_next=None, exp="K8-A"):
    sub = [r for r in rows if lo <= int(r["episode"]) <= hi]
    s = agg(sub)
    if s is None:
        return None
    rec = {"experiment": exp, "algo": ALG_UP[a], "window": wname,
           "ep_start": lo, "ep_end": hi, "n_episodes": s["n"],
           "n_success": s["n_success"], "n_failure": s["n_failure"],
           "SR": fmt(s["sr"]), "eta_used_block": fmt(eta_block),
           "eta_next_after_block": fmt(eta_next),
           "actual_reward_mean": fmt(s["actual_reward_mean"]),
           "k7d_ref_reward_mean": fmt(s["k7d_ref_reward_mean"]),
           "k8a_ref_reward_mean": fmt(s["k8a_ref_reward_mean"]),
           "D_avg_ms": fmt(s["d_avg_ms"]),
           "SR_weighted_e2e_ms": fmt(s["sr_weighted_e2e_ms"]),
           "D_success_ms": fmt(s.get("success_mean_D_ms")),
           "D_failure_ms": fmt(s.get("failure_mean_D_ms")),
           "success_steps_mean": fmt(s.get("success_steps_mean")),
           "failure_steps_mean": fmt(s.get("failure_steps_mean")),
           "success_service_count_mean": fmt(s.get("success_service_count_mean")),
           "failure_service_count_mean": fmt(s.get("failure_service_count_mean")),
           "success_single_step_ratio_ms": fmt(s.get("success_single_step_ratio_ms")),
           "success_single_step_taskmean_ms": fmt(s.get("success_single_step_taskmean_ms")),
           "failure_single_step_ratio_ms": fmt(s.get("failure_single_step_ratio_ms")),
           "failure_single_step_taskmean_ms": fmt(s.get("failure_single_step_taskmean_ms")),
           "all_single_step_ratio_ms": fmt(s["single_step_latency_all_ratio_ms"]),
           "all_single_step_taskmean_ms": fmt(s["single_step_latency_all_taskmean_ms"]),
           "success_reward_actual_mean": fmt(s.get("success_reward_actual_mean")),
           "failure_reward_actual_mean": fmt(s.get("failure_reward_actual_mean")),
           "success_reward_k7d_ref_mean": fmt(s.get("success_reward_k7d_ref_mean")),
           "failure_reward_k7d_ref_mean": fmt(s.get("failure_reward_k7d_ref_mean")),
           "success_reward_k8a_ref_mean": fmt(s.get("success_reward_k8a_ref_mean")),
           "failure_reward_k8a_ref_mean": fmt(s.get("failure_reward_k8a_ref_mean"))}
    for ft in FAILURE_TYPES:
        cnt = s["failure_type_counts"].get(ft, 0)
        rec[f"failure_{ft}_count"] = cnt
        rec[f"failure_{ft}_rate_of_tasks"] = fmt(cnt / s["n"] if s["n"] else None)
        rec[f"failure_{ft}_share_of_failures"] = fmt(cnt / s["n_failure"] if s["n_failure"] else None)
    ident = None
    if s.get("success_mean_D_ms") is not None and s.get("failure_mean_D_ms") is not None:
        ident = s["d_avg_ms"] - (s["sr"] * s["success_mean_D_ms"] + (1 - s["sr"]) * s["failure_mean_D_ms"])
    rec["D_all_identity_diff_ms"] = fmt(ident, 12)
    return rec


def shapley_generic(f, early, late, names):
    n = len(names)
    contrib = {k: 0.0 for k in names}
    for perm in itertools.permutations(names):
        cur = dict(early)
        for k in perm:
            nxt = dict(cur); nxt[k] = late[k]
            contrib[k] += f(nxt) - f(cur)
            cur = nxt
    fact = math.factorial(n)
    return {k: v / fact for k, v in contrib.items()}


def decompose_pair(early_s, late_s):
    """Return nested 3-factor, within-category 2-factor, and exact 5-factor Shapley."""
    e = {"SR": early_s["sr"], "Ds": early_s.get("success_mean_D_ms"),
         "Df": early_s.get("failure_mean_D_ms")}
    l = {"SR": late_s["sr"], "Ds": late_s.get("success_mean_D_ms"),
         "Df": late_s.get("failure_mean_D_ms")}
    if any(v is None for v in list(e.values()) + list(l.values())):
        return None
    def f3(v):
        return v["SR"] * v["Ds"] + (1 - v["SR"]) * v["Df"]
    c3 = shapley_generic(f3, e, l, ["SR", "Ds", "Df"])
    delta = f3(l) - f3(e)
    c3_sum = c3["SR"] + c3["Ds"] + c3["Df"]
    # within-category two-factor product decompositions (exact on actual ΔD_category)
    def prod2(a0, b0, a1, b1):
        da, db = a1 - a0, b1 - b0
        ca = 0.5 * (b1 + b0) * da
        cb = 0.5 * (a1 + a0) * db
        tot = a1 * b1 - a0 * b0
        return ca, cb, tot, ca + cb - tot
    Ns0, Ls0 = early_s["success_service_count_mean"], early_s["success_single_step_ratio_ms"]
    Ns1, Ls1 = late_s["success_service_count_mean"], late_s["success_single_step_ratio_ms"]
    Nf0, Lf0 = early_s["failure_service_count_mean"], early_s["failure_single_step_ratio_ms"]
    Nf1, Lf1 = late_s["failure_service_count_mean"], late_s["failure_single_step_ratio_ms"]
    cNs, cLs, dDs, diff_s = prod2(Ns0, Ls0, Ns1, Ls1)
    cNf, cLf, dDf, diff_f = prod2(Nf0, Lf0, Nf1, Lf1)
    # exact 5-variable Shapley on SR, Ns, Ls, Nf, Lf
    e5 = {"SR": e["SR"], "Ns": Ns0, "Ls": Ls0, "Nf": Nf0, "Lf": Lf0}
    l5 = {"SR": l["SR"], "Ns": Ns1, "Ls": Ls1, "Nf": Nf1, "Lf": Lf1}
    def f5(v):
        return v["SR"] * v["Ns"] * v["Ls"] + (1 - v["SR"]) * v["Nf"] * v["Lf"]
    c5 = shapley_generic(f5, e5, l5, ["SR", "Ns", "Ls", "Nf", "Lf"])
    delta5 = f5(l5) - f5(e5)
    c5_sum = sum(c5.values())
    return {
        "early_SR": e["SR"], "late_SR": l["SR"], "delta_SR": l["SR"] - e["SR"],
        "early_D_all_ms": f3(e), "late_D_all_ms": f3(l), "delta_D_all_ms": delta5,
        "early_D_success_ms": e["Ds"], "late_D_success_ms": l["Ds"], "delta_D_success_ms": l["Ds"] - e["Ds"],
        "early_D_failure_ms": e["Df"], "late_D_failure_ms": l["Df"], "delta_D_failure_ms": l["Df"] - e["Df"],
        "contrib_3f_success_latency_ms": c3["Ds"], "contrib_3f_failure_latency_ms": c3["Df"],
        "contrib_3f_SR_ms": c3["SR"], "sum_contrib_3f_ms": c3_sum,
        "identity_diff_3f_ms": c3_sum - delta,
        "early_success_N": Ns0, "late_success_N": Ns1, "delta_success_N": Ns1 - Ns0,
        "early_success_L_ms": Ls0, "late_success_L_ms": Ls1, "delta_success_L_ms": Ls1 - Ls0,
        "contrib_within_success_N_ms": cNs, "contrib_within_success_L_ms": cLs,
        "within_success_identity_diff_ms": diff_s,
        "early_failure_N": Nf0, "late_failure_N": Nf1, "delta_failure_N": Nf1 - Nf0,
        "early_failure_L_ms": Lf0, "late_failure_L_ms": Lf1, "delta_failure_L_ms": Lf1 - Lf0,
        "contrib_within_failure_N_ms": cNf, "contrib_within_failure_L_ms": cLf,
        "within_failure_identity_diff_ms": diff_f,
        "contrib5_SR_composition_ms": c5["SR"],
        "contrib5_success_service_count_ms": c5["Ns"],
        "contrib5_success_per_service_latency_ms": c5["Ls"],
        "contrib5_failure_service_count_ms": c5["Nf"],
        "contrib5_failure_per_service_latency_ms": c5["Lf"],
        "sum_contrib5_ms": c5_sum,
        "identity_diff_5f_ms": c5_sum - delta5,
        "f5_early_minus_Dall_ms": f5(e5) - f3(e),
        "f5_late_minus_Dall_ms": f5(l5) - f3(l),
        "N_success_product_identity_early_ms": Ns0 * Ls0 - e["Ds"],
        "N_failure_product_identity_early_ms": Nf0 * Lf0 - e["Df"],
    }


def m100_rows(rows, exp, algo):
    out = []
    for end in range(100, 5001):
        sub = [r for r in rows if end - 99 <= int(r["episode"]) <= end]
        if len(sub) != 100 or int(sub[-1]["episode"]) != end:
            continue
        s = agg(sub)
        if s is None:
            continue
        succ = [r for r in sub if r["success"]]
        fail = [r for r in sub if not r["success"]]
        rec = {
            "experiment": exp, "algo": algo, "window_start": end - 99, "window_end": end,
            "n_episodes": 100, "n_success": len(succ), "n_failure": len(fail),
            "sr": fmt(s["sr"]), "d_avg_ms": fmt(s["d_avg_ms"]),
            "sr_weighted_e2e_ms": fmt(s["sr_weighted_e2e_ms"]),
            "actual_reward_mean": fmt(s["actual_reward_mean"]),
            "k7d_ref_reward_mean": fmt(s["k7d_ref_reward_mean"]),
            "k8a_ref_reward_mean": fmt(s["k8a_ref_reward_mean"]),
            "success_mean_D_ms": fmt(s.get("success_mean_D_ms")),
            "success_steps_mean": fmt(s.get("success_steps_mean")),
            "success_single_step_ratio_ms": fmt(s.get("success_single_step_ratio_ms")),
            "success_single_step_taskmean_ms": fmt(s.get("success_single_step_taskmean_ms")),
            "failure_mean_D_ms": fmt(s.get("failure_mean_D_ms")),
            "failure_steps_mean": fmt(s.get("failure_steps_mean")),
            "failure_single_step_ratio_ms": fmt(s.get("failure_single_step_ratio_ms")),
            "failure_single_step_taskmean_ms": fmt(s.get("failure_single_step_taskmean_ms")),
            "failure_premature_stop_rate": fmt(s["failure_type_counts"].get("premature_stop", 0) / max(len(fail), 1)),
            "failure_out_of_bounds_rate": fmt(s["failure_type_counts"].get("out_of_bounds", 0) / max(len(fail), 1)),
            "failure_step_cap_rate": fmt(s["failure_type_counts"].get("step_cap", 0) / max(len(fail), 1)),
        }
        out.append(rec)
    return out


def load_eta_updates(algo):
    p = RUNROOT / f"D_{algo}" / "eta_updates.jsonl"
    rows = []
    if p.exists():
        for ln in p.read_text().splitlines():
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def check_eta_history(algo, rows, hist_rows):
    ups = load_eta_updates(algo)
    out = []
    expected_updates = len(hist_rows) // ETA_EVERY
    for u in ups:
        eb = u.get("eta_before"); en = u.get("eta_next")
        out.append({
            "experiment": "K8-A", "algo": ALG_UP[algo],
            "phase_index": u.get("phase_index"), "phase_start_ep": u.get("phase_start_ep"),
            "phase_end_ep": u.get("episode"), "update_every": u.get("update_every"),
            "eta_before": float(eb) if eb is not None else None,
            "D_avg_k_ms": float(u.get("D_avg_k_ms")) if u.get("D_avg_k_ms") is not None else None,
            "SR_k": float(u.get("SR_k")) if u.get("SR_k") is not None else None,
            "eta_next": float(en) if en is not None else None,
            "block_episodes": u.get("block_episodes"),
            "block_d_sum_ms": float(u.get("block_d_sum_ms")) if u.get("block_d_sum_ms") is not None else None,
            "success_count": float(u.get("success_count")) if u.get("success_count") is not None else None,
            "relative_change_pct": (((float(en) / float(eb)) - 1.0) * 100.0 if (eb and en is not None) else None),
            "warning": u.get("warning") or "",
            "formula_recompute_diff": None,
        })
    # independent verification from history rows (keep full float precision for audit)
    for idx, u in enumerate(out):
        end = int(u["phase_end_ep"])
        sub = [r for r in hist_rows if end - ETA_EVERY + 1 <= int(r["episode"]) <= end]
        if len(sub) == ETA_EVERY:
            d_avg = float(np.mean([r["d_sum_ms"] for r in sub]))
            sr_k = float(np.mean([1.0 if r["success"] else 0.0 for r in sub]))
            u["history_recomputed_D_avg_ms"] = d_avg
            u["history_recomputed_SR_k"] = sr_k
            expected_next = float(u["eta_before"]) if sr_k <= 0 else d_avg / sr_k
            if u["warning"]:
                u["formula_recompute_diff"] = abs(float(u["eta_next"]) - float(u["eta_before"]))
                u["formula_expected_eta_next"] = float(u["eta_before"])
            else:
                u["formula_recompute_diff"] = abs(float(u["eta_next"]) - expected_next)
                u["formula_expected_eta_next"] = expected_next
    return out


def failure_type_rows(rows, exp, algo, period_label, lo, hi):
    sub = [r for r in rows if lo <= int(r["episode"]) <= hi]
    fails = [r for r in sub if not r["success"]]
    n_all, n_fail = len(sub), len(fails)
    out = []
    for ft in FAILURE_TYPES:
        rs = [r for r in fails if r["failure"] == ft]
        D = np.asarray([r["d_sum_ms"] for r in rs], float)
        sc = np.asarray([r["service_count"] for r in rs], float)
        st = np.asarray([r["steps"] for r in rs], float)
        rw = np.asarray([r["reward"] for r in rs], float)
        k7 = np.asarray([r["k7d_reference_reward"] for r in rs], float)
        k8 = np.asarray([r["k8a_reference_reward"] for r in rs], float)
        out.append({
            "experiment": exp, "algo": ALG_UP[algo] if algo in ALG_UP else algo,
            "period": period_label, "ep_start": lo, "ep_end": hi,
            "failure_type": ft, "n_type": len(rs), "n_all": n_all, "n_fail_total": n_fail,
            "share_of_failures": fmt(len(rs) / n_fail if n_fail else None),
            "share_of_all_tasks": fmt(len(rs) / n_all if n_all else None),
            "mean_steps": fmt(float(st.mean()) if len(st) else None),
            "median_steps": fmt(float(np.median(st)) if len(st) else None),
            "q10_steps": fmt(float(np.percentile(st, 10)) if len(st) else None),
            "q25_steps": fmt(float(np.percentile(st, 25)) if len(st) else None),
            "q75_steps": fmt(float(np.percentile(st, 75)) if len(st) else None),
            "q90_steps": fmt(float(np.percentile(st, 90)) if len(st) else None),
            "mean_D_ms": fmt(float(D.mean()) if len(D) else None),
            "mean_service_count": fmt(float(sc.mean()) if len(sc) else None),
            "single_step_latency_ratio_ms": fmt(float(D.sum() / sc.sum()) if len(sc) and sc.sum() > 0 else None),
            "single_step_latency_taskmean_ms": fmt(float(np.mean(D / np.maximum(sc, 1.0))) if len(sc) else None),
            "mean_reward_actual": fmt(float(rw.mean()) if len(rw) else None),
            "mean_reward_k7d_ref": fmt(float(k7.mean()) if len(k7) else None),
            "mean_reward_k8a_ref": fmt(float(k8.mean()) if len(k8) else None),
        })
    # ALL_FAILURES summary
    D = np.asarray([r["d_sum_ms"] for r in fails], float)
    sc = np.asarray([r["service_count"] for r in fails], float)
    st = np.asarray([r["steps"] for r in fails], float)
    rw = np.asarray([r["reward"] for r in fails], float)
    k7 = np.asarray([r["k7d_reference_reward"] for r in fails], float)
    k8 = np.asarray([r["k8a_reference_reward"] for r in fails], float)
    out.append({
        "experiment": exp, "algo": ALG_UP[algo] if algo in ALG_UP else algo,
        "period": period_label, "ep_start": lo, "ep_end": hi,
        "failure_type": "ALL_FAILURES", "n_type": n_fail, "n_all": n_all, "n_fail_total": n_fail,
        "share_of_failures": 1.0 if n_fail else None,
        "share_of_all_tasks": fmt(n_fail / n_all if n_all else None),
        "mean_steps": fmt(float(st.mean()) if len(st) else None),
        "median_steps": fmt(float(np.median(st)) if len(st) else None),
        "q10_steps": fmt(float(np.percentile(st, 10)) if len(st) else None),
        "q25_steps": fmt(float(np.percentile(st, 25)) if len(st) else None),
        "q75_steps": fmt(float(np.percentile(st, 75)) if len(st) else None),
        "q90_steps": fmt(float(np.percentile(st, 90)) if len(st) else None),
        "mean_D_ms": fmt(float(D.mean()) if len(D) else None),
        "mean_service_count": fmt(float(sc.mean()) if len(sc) else None),
        "single_step_latency_ratio_ms": fmt(float(D.sum() / sc.sum()) if len(sc) and sc.sum() > 0 else None),
        "single_step_latency_taskmean_ms": fmt(float(np.mean(D / np.maximum(sc, 1.0))) if len(sc) else None),
        "mean_reward_actual": fmt(float(rw.mean()) if len(rw) else None),
        "mean_reward_k7d_ref": fmt(float(k7.mean()) if len(k7) else None),
        "mean_reward_k8a_ref": fmt(float(k8.mean()) if len(k8) else None),
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-complete", action="store_true")
    args = ap.parse_args()
    k8 = {a: load_k8a(a) for a in ALGOS}
    k7 = {a: load_k7d(a) for a in ALGOS}
    complete = {a: len(k8[a]) == 5000 and (RUNROOT / f"D_{a}/DONE").exists() for a in ALGOS}
    if args.require_complete and not all(complete.values()):
        print("WAIT incomplete", {a: len(k8[a]) for a in ALGOS}); return 2
    # eta history CSV
    eta_rows = []
    for a in ALGOS:
        co = check_eta_history(a, k8[a], k8[a])
        eta_rows.extend(co)
    eta_fields = ["experiment", "algo", "phase_index", "phase_start_ep", "phase_end_ep",
                  "update_every", "eta_before", "D_avg_k_ms", "SR_k", "eta_next",
                  "block_episodes", "block_d_sum_ms", "success_count", "relative_change_pct",
                  "warning", "history_recomputed_D_avg_ms", "history_recomputed_SR_k",
                  "formula_expected_eta_next", "formula_recompute_diff"]
    write_csv(REP / "K8A_ETA_UPDATE_HISTORY.csv", eta_rows, eta_fields)
    # training stats per algo windows
    stat_rows = []
    for a in ALGOS:
        rows = k8[a]
        for wname, lo, hi in WINDOWS:
            sub = [r for r in rows if lo <= int(r["episode"]) <= hi]
            if not sub:
                continue
            eta_block = float(sub[0]["eta_used"]) if sub else ETA_INIT
            # eta after block if complete block ends at update boundary
            upd = [u for u in load_eta_updates(a) if int(u.get("episode",u.get("phase_end_ep",-1))) == hi]
            eta_next = upd[0].get("eta_next") if upd else (float(sub[-1].get("eta_after_update", eta_block)))
            rec = block_row(a, wname, lo, hi, rows, eta_block, eta_next, "K8-A")
            if rec:
                stat_rows.append(rec)
    write_csv(REP / "K8A_TRAINING_STATISTICS.csv", stat_rows, list(stat_rows[0].keys()))
    # M100 source data (K8-A and K7-D)
    m_rows = []
    for a in ALGOS:
        m_rows.extend(m100_rows(k8[a], "K8-A", ALG_UP[a]))
        m_rows.extend(m100_rows(k7[a], "K7-D", ALG_UP[a]))
    write_csv(DATA / "k8a_m100_source_data.csv", m_rows, list(m_rows[0].keys()))
    # decomposition rows K8-A and K7-D
    dec_rows = []
    for exp, data in (("K8-A", k8), ("K7-D", k7)):
        for a in ALGOS:
            erows = [r for r in data[a] if 1 <= int(r["episode"]) <= 500]
            lrows = [r for r in data[a] if 4501 <= int(r["episode"]) <= 5000]
            if not erows or not lrows:
                continue
            es, ls = agg(erows), agg(lrows)
            d = decompose_pair(es, ls)
            if d is None:
                continue
            rec = {"experiment": exp, "algo": ALG_UP[a],
                   "early_window": "E1_500", "late_window": "E4501_5000"}
            for k, v in d.items():
                rec[k] = fmt(v, 6 if isinstance(v, float) and k.endswith("_ms") else 9)
            dec_rows.append(rec)
    if dec_rows:
        write_csv(REP / "K8A_LATENCY_DECOMPOSITION.csv", dec_rows, list(dec_rows[0].keys()))
    # failure type analysis rows K8-A + K7-D early/late
    ft_rows = []
    for exp, data in (("K8-A", k8), ("K7-D", k7)):
        for a in ALGOS:
            ft_rows.extend(failure_type_rows(data[a], exp, a, "first_500", 1, 500))
            ft_rows.extend(failure_type_rows(data[a], exp, a, "last_500", 4501, 5000))
    if ft_rows:
        write_csv(REP / "K8A_FAILURE_TYPE_ANALYSIS.csv", ft_rows, list(ft_rows[0].keys()))

    # ---------- reward correctness audit (complete or partial) ----------
    aud = ["# K8-A 奖励/Buffer/η 正确性审计", "",
           f"生成时间：{nowstr()}（北京时间 UTC+8）。数据：`/data/citynav_mec/runs/p9_k/k8a/D_<algo>/history.jsonl` 与 `eta_updates.jsonl`（DQN/SAC/TD3/DDPG/PPO）。", ""]
    audit_pass = True
    aud.append("| 算法 | Episodes | 最大|奖励恒等式误差| | Buffer奖励不一致行 | 成功终端奖励次数错误 | 非有限字段 | η更新次数(期望10) | 最大η公式重算误差 | 最大奖励参考公式误差 | 完成 |")
    aud.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for a in ALGOS:
        rows = k8[a]
        if not rows:
            aud.append(f"| {ALG_UP[a]} | 0 | – | – | – | – | – | – | – | 进行中 |")
            audit_pass = False
            continue
        max_id = max(abs(float(r.get("reward_identity_diff", 0.0))) for r in rows)
        buf_bad = sum(1 for r in rows if not bool(r.get("buffer_reward_matches_log")))
        term_bad = sum(1 for r in rows if int(r.get("terminal_bonus_count", -1)) != (1 if r.get("success") else 0))
        nonfin = 0
        for r in rows:
            for k in ("reward", "d_sum_ms", "eta_used", "k7d_reference_reward", "k8a_reference_reward"):
                v = r.get(k)
                if v is None or isinstance(v, float) and not math.isfinite(v):
                    nonfin += 1
        eta_chk = check_eta_history(a, rows, rows)
        eta_err = max([abs(float(r["formula_recompute_diff"])) for r in eta_chk if r.get("formula_recompute_diff") not in (None, "")] or [0.0])
        # reference formula errors
        max_ref = 0.0
        for r in rows:
            s = 1.0 if r.get("success") else 0.0
            d = float(r["d_sum_ms"])
            e1 = abs(float(r["k7d_reference_reward"]) - (0.3 * s + 0.7 * (1 - d / D_UPPER)))
            e2 = abs(float(r["k8a_reference_reward"]) - ((FIXED_REF_ETA * s - d) / D_UPPER))
            max_ref = max(max_ref, e1, e2)
        ok = (max_id <= 1e-5 and buf_bad == 0 and term_bad == 0 and nonfin == 0
              and len(eta_chk) == 10 and eta_err <= 1e-9 and max_ref <= 1e-9 and len(rows) == 5000)
        audit_pass = audit_pass and ok
        aud.append(f"| {ALG_UP[a]} | {len(rows)} | {max_id:.3e} | {buf_bad} | {term_bad} | {nonfin} | "
                   f"{len(eta_chk)} | {eta_err:.3e} | {max_ref:.3e} | {complete[a]} |")
    ckpt_audit = {}
    if all(complete.values()):
        try:
            import torch
            aud += ["", "## 最终 checkpoint Replay 原始数组审计（stage_5000.pt）", "",
                    "| 算法 | replay size | 最大采集时重算误差 | 非终止 succ_term 非零数 | succ_term取值异常 | delay<0/非有限 | η采集/当前值(ms) | 当前η成功终端重采样最大变化 | 校验 |",
                    "|---|---:|---:|---:|---:|---:|---|---:|---|"]
            for a in ALGOS:
                ck = torch.load(RUNROOT / f"D_{a}/stage_5000.pt", map_location="cpu", weights_only=False)
                if a == "ppo":
                    raw = (ck.get("ppo_buf") or {}).get("rows_raw", []) or []
                    n = len(raw)
                    if n > 0:
                        delay = np.asarray([d["delay_ms"] for d in raw], np.float64)
                        succ = np.asarray([d["succ_term"] for d in raw], np.float64)
                        eta_col = np.asarray([d["eta_collected"] for d in raw], np.float64)
                        rc = np.asarray([d["r_collected"] for d in raw], np.float64)
                        done = np.asarray([1.0 if d["done"] else 0.0 for d in raw], np.float64)
                        eta_cur = float((ck.get("ppo_buf") or {}).get("eta_current", ck.get("eta_state", {}).get("eta", 0.0)))
                        rec = -delay / D_UPPER + eta_col * succ / D_UPPER
                        max_col = float(np.max(np.abs(rec - rc)))
                        nonterm_succ = int(np.sum((done == 0) & (succ != 0)))
                        bad_succ = int(np.sum(~np.isin(succ, [0.0, 1.0])))
                        bad_delay = int(np.sum(~np.isfinite(delay) | (delay < 0)))
                        finite_all = bool(np.all(np.isfinite(delay)) and np.all(np.isfinite(succ)) and np.all(np.isfinite(eta_col))
                                          and np.all(np.isfinite(rc)) and np.all(np.isfinite(done)))
                        max_resamp_change = float(np.max(np.abs(eta_cur - eta_col) * succ / D_UPPER))
                        okc = bool(ck.get("k8a") and int(ck.get("episode", -1)) == 5000 and max_col <= 1e-6
                                   and nonterm_succ == 0 and bad_succ == 0 and bad_delay == 0 and finite_all
                                   and np.all(eta_col > 0) and eta_cur > 0)
                        eta_col_last = float(eta_col[-1])
                        note = "PPO buffer raw rows"
                    else:
                        # Final residual PPO update consumes and clears the rollout buffer; history per-episode identity/buffer checks cover training.
                        has_res = (RUNROOT / f"D_{a}/final_residual_update.json").exists()
                        max_col = 0.0; nonterm_succ = 0; bad_succ = 0; bad_delay = 0; finite_all = True
                        max_resamp_change = 0.0; eta_cur = float(ck.get("eta_state", {}).get("eta", 0.0))
                        eta_col_last = eta_cur
                        okc = bool(ck.get("k8a") and int(ck.get("episode", -1)) == 5000 and eta_cur > 0 and has_res)
                        note = "empty after final residual update; verified per-episode history + residual file"
                    ckpt_audit[ALG_UP[a]] = {"n": n, "max_abs_recompute_at_collected_eta": max_col,
                                             "nonterminal_succ_term_nonzero": nonterm_succ,
                                             "bad_succ_values": bad_succ, "bad_delay": bad_delay,
                                             "finite_all": finite_all, "eta_collected_last": eta_col_last,
                                             "eta_current": eta_cur, "max_abs_success_reward_resample_shift": max_resamp_change,
                                             "pass": okc, "note": note}
                    audit_pass = audit_pass and okc
                    aud.append(f"| {ALG_UP[a]} ({note}) | {n} | {max_col:.3e} | {nonterm_succ} | {bad_succ} | {bad_delay} | "
                               f"{eta_col_last:.1f} / {eta_cur:.1f} | {max_resamp_change:.6f} | {okc} |")
                    continue
                rp = ck["replay"]; n = int(rp["size"])
                delay = np.asarray(rp["delay_ms"][:n], np.float64)
                succ = np.asarray(rp["succ_term"][:n], np.float64)
                eta_col = np.asarray(rp["eta_collected"][:n], np.float64)
                rc = np.asarray(rp["r_collected"][:n], np.float64)
                done = np.asarray(rp["d"][:n], np.float64)
                eta_cur = float(rp.get("eta_current", 0.0))
                rec = -delay / D_UPPER + eta_col * succ / D_UPPER
                max_col = float(np.max(np.abs(rec - rc))) if n else 0.0
                nonterm_succ = int(np.sum((done == 0) & (succ != 0)))
                bad_succ = int(np.sum(~np.isin(succ, [0.0, 1.0])))
                bad_delay = int(np.sum(~np.isfinite(delay) | (delay < 0)))
                finite_all = bool(np.all(np.isfinite(delay)) and np.all(np.isfinite(succ)) and np.all(np.isfinite(eta_col))
                                  and np.all(np.isfinite(rc)) and np.all(np.isfinite(done)))
                max_resamp_change = float(np.max(np.abs(eta_cur - eta_col) * succ / D_UPPER)) if n else 0.0
                okc = bool(ck.get("k8a") and int(ck.get("episode", -1)) == 5000 and n > 0 and max_col <= 1e-6
                           and nonterm_succ == 0 and bad_succ == 0 and bad_delay == 0 and finite_all
                           and np.all(eta_col > 0) and eta_cur > 0)
                ckpt_audit[ALG_UP[a]] = {"n": n, "max_abs_recompute_at_collected_eta": max_col,
                                         "nonterminal_succ_term_nonzero": nonterm_succ,
                                         "bad_succ_values": bad_succ, "bad_delay": bad_delay,
                                         "finite_all": finite_all, "eta_collected_last": float(eta_col[-1]) if n else None,
                                         "eta_current": eta_cur, "max_abs_success_reward_resample_shift": max_resamp_change,
                                         "pass": okc}
                audit_pass = audit_pass and okc
                aud.append(f"| {ALG_UP[a]} | {n} | {max_col:.3e} | {nonterm_succ} | {bad_succ} | {bad_delay} | "
                           f"{eta_col[-1] if n else 0:.1f} / {eta_cur:.1f} | {max_resamp_change:.6f} | {okc} |")
            aud += ["", "- Replay 中仅保存原始逐时延与 `succ_term`/采集时 η 及采集时实际奖励；采样时按当前 η 重算 `r_train = -delay_ms/80000 + eta_current*succ_term/80000`；非终止 transition 的 succ_term 全为 0，成功终端奖励仅在成功终止 transition 生效一次。"]
        except Exception as e:
            audit_pass = False
            ckpt_audit = {"error": f"{type(e).__name__}: {e}"}
            aud += ["", f"- 最终 checkpoint Replay 审计异常：{ckpt_audit['error']}"]
    else:
        ckpt_audit = {}
    # per-episode training log field completeness audit
    core_fields = ["episode", "task_id", "success", "d_sum_ms", "steps", "service_count",
                   "mean_step_latency_ms", "eta_used", "reward", "reward_fractional",
                   "success_terminal_reward", "delay_penalty_sum", "cumulative_latency_penalty",
                   "reward_identity_diff", "failure", "sr_base", "sr_hist_base", "sr_est_start",
                   "sr_window", "expert_selection", "model_selection", "latency_regret_mean",
                   "latency_min_mean", "lr", "effective_updates", "critic_updates"]
    log_field_audit = {}
    aud += ["", "## 每 Episode 训练日志字段完整性审计", "",
            "| 算法 | 行数 | 核心字段缺失/空值数(行×字段) | 学习率/探索率/优化器状态说明 |",
            "|---|---:|---:|---|"]
    for a in ALGOS:
        rows = k8[a]
        miss = 0
        for r in rows:
            for k in core_fields:
                if k not in r or r[k] is None:
                    miss += 1
            # exploration: DQN/TD3 epsilon; SAC alpha; optimizer state proxy fields
            if a in ("dqn", "td3", "ddpg"):
                if r.get("epsilon") is None:
                    miss += 1
            if a == "sac":
                if r.get("alpha") is None:
                    miss += 1
        log_field_audit[ALG_UP[a]] = {"rows": len(rows), "missing_core_fields": miss}
        audit_pass = audit_pass and (miss == 0 and len(rows) == 5000)
        aud.append(f"| {ALG_UP[a]} | {len(rows)} | {miss} | lr/epsilon(或alpha)/effective_updates/critic_updates/loss/grad 等字段逐局记录（DQN: epsilon+loss_q/grad_q；SAC: alpha+loss_q/loss_pi/grad_q/grad_pi；TD3: epsilon+loss_q/grad_q/actor_updates；DDPG: epsilon+loss_q/loss_pi/grad_q/grad_pi；PPO: loss_pi/loss_v/grad_pi/approx_kl/policy_entropy） |")
    aud += ["",
            "- 奖励恒等式：每 Episode `reward_actual == (eta_used*S_i - D_i)/80000`；逐步奖励 `r_t=-d_t/80000`，成功终止仅一次 `+eta/80000`，失败无成功终端奖励。",
            "- Buffer 一致性：有 transition 的 Episode 中 buffer reward sum 等于 Episode 奖励；无可行 MEC 初始状态的 Episode 不伪造动作/transition，奖励仍满足恒等式。",
            "- η 更新：每 500 完整 Episode 用本算法已结束 Episode 统计；独立从 history 重算 D_avg/SR 与 eta_updates 记录一致；无截断/平滑；SR=0 保护（如有）日志记录 warning。",
            "- 参考奖励：`K7D_ref=0.3S+0.7(1-D/80000)`；`K8A_ref=(25000S-D)/80000`。",
            f"- 审计结论：**{'PASS' if audit_pass else 'INCOMPLETE/FAIL'}**（PASS要求五算法均5000 Episodes且全部校验通过）。", ""]
    (REP / "K8A_REWARD_CORRECTNESS_AUDIT.md").write_text("\n".join(aud) + "\n")

    # helper lookups
    sb = {(r["algo"], r["window"]): r for r in stat_rows if r["experiment"] == "K8-A"}
    kb = {(r["algo"], r["window"]): r for r in stat_rows if r["experiment"] == "K8-A"}
    # build K7D window stats separately
    k7b = {}
    for a in ALGOS:
        rows = k7[a]
        for wname, lo, hi in WINDOWS:
            sub = [r for r in rows if lo <= int(r["episode"]) <= hi]
            if sub:
                rec = block_row(a, wname, lo, hi, rows, None, None, "K7-D")
                if rec:
                    k7b[(ALG_UP[a], wname)] = rec
    # training progress report
    TP = ["# K8-A 训练进度与阶段统计报告", "",
          f"生成时间：{nowstr()}（北京时间 UTC+8）。", "",
          "统计口径：成功/失败条件均值以各自任务数为分母；SR加权平均累积时延 = 窗口平均累积时延 / 窗口SR（SR 为 0–1 比例，窗口 SR=0 记 N/A）；M100 先计算连续100 Episode 的均值与时延/SR 再求比值。", ""]
    for a in ALGOS:
        au = ALG_UP[a]
        TP += [f"## {au}", "",
               "| 窗口 | N | SR | 实际奖励 | K7-D参考奖励 | K8-A参考奖励 | 平均累积E2E ms | SR加权E2E ms | 成功E2E ms | 失败E2E ms | 成功单步ms | 失败单步ms | 成功步数 | 失败步数 | η(阶段) |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for wname, lo, hi in WINDOWS:
            r = sb.get((au, wname))
            if not r:
                continue
            TP.append(f"| {wname} | {r['n_episodes']} | {float(r['SR'])*100 if r['SR'] else 0:.1f}% | "
                      f"{float(r['actual_reward_mean']):.4f} | {float(r['k7d_ref_reward_mean']):.4f} | {float(r['k8a_ref_reward_mean']):.4f} | "
                      f"{float(r['D_avg_ms']):.0f} | {('N/A' if r['SR_weighted_e2e_ms']=='' else f'{float(r['SR_weighted_e2e_ms']):.0f}')} | "
                      f"{float(r['D_success_ms']):.0f} | {float(r['D_failure_ms']):.0f} | "
                      f"{float(r['success_single_step_ratio_ms']):.1f} | {float(r['failure_single_step_ratio_ms']):.1f} | "
                      f"{float(r['success_steps_mean']):.1f} | {float(r['failure_steps_mean']):.1f} | {float(r['eta_used_block']):.1f} |")
        TP.append("")
    if eta_rows:
        TP += ["## η 更新历史（全部，详见 K8A_ETA_UPDATE_HISTORY.csv）", "",
               "| 算法 | 阶段 | Episode区间 | eta_before | D_avg_k | SR_k | eta_next | 相对变化% | 异常 |",
               "|---|---:|---|---:|---:|---:|---:|---:|---|"]
        for r in eta_rows:
            TP.append(f"| {r['algo']} | {r['phase_index']} | {r['phase_start_ep']}–{r['phase_end_ep']} | "
                      f"{float(r['eta_before']):.1f} | {float(r['D_avg_k_ms']):.0f} | {float(r['SR_k'])*100:.1f}% | "
                      f"{float(r['eta_next']):.1f} | {float(r['relative_change_pct']) if r['relative_change_pct']!='' else float('nan'):+.1f}% | {r['warning']} |")
        TP.append("")
    (REP / "K8A_TRAINING_PROGRESS_REPORT.md").write_text("\n".join(TP) + "\n")

    # fast failure analysis report
    def e2e_s(r):
        return "N/A" if r["SR_weighted_e2e_ms"] == "" else f"{float(r['SR_weighted_e2e_ms']):.0f}"
    FF = ["# K8-A 快速失败专项诊断报告", "",
          f"生成时间：{nowstr()}（北京时间 UTC+8）。对比前500与后500 Episodes，并与 K7-D 对应算法及 K7-D-Failure-Analysis 结论对照。失败奖励同时比较固定参考奖励，避免动态η尺度影响。", ""]
    for a in ALGOS:
        au = ALG_UP[a]
        e, la = sb.get((au, FIRST)), sb.get((au, LAST))
        ke, kl = k7b.get((au, FIRST)), k7b.get((au, LAST))
        if not e or not la:
            continue
        FF += [f"## {au}", "",
               f"- K8-A 前500→后500：SR {float(e['SR'])*100:.1f}%→{float(la['SR'])*100:.1f}%，平均累积E2E {float(e['D_avg_ms']):.0f}→{float(la['D_avg_ms']):.0f} ms，"
               f"SR加权E2E {e2e_s(e)} → {e2e_s(la)} ms；"
               f"失败步数 {float(e['failure_steps_mean']):.1f}→{float(la['failure_steps_mean']):.1f}，失败平均E2E {float(e['D_failure_ms']):.0f}→{float(la['D_failure_ms']):.0f} ms，"
               f"失败固定K7-D参考奖励 {float(e['failure_reward_k7d_ref_mean']):.4f}→{float(la['failure_reward_k7d_ref_mean']):.4f} / K8-A固定参考 {float(e['failure_reward_k8a_ref_mean']):.4f}→{float(la['failure_reward_k8a_ref_mean']):.4f}；"
               f"成功单步时延 {float(e['success_single_step_ratio_ms']):.1f}→{float(la['success_single_step_ratio_ms']):.1f} ms，成功E2E {float(e['D_success_ms']):.0f}→{float(la['D_success_ms']):.0f} ms。"]
        if ke and kl:
            FF.append(f"- K7-D 对照 前500→后500：SR {float(ke['SR'])*100:.1f}%→{float(kl['SR'])*100:.1f}%，平均累积E2E {float(ke['D_avg_ms']):.0f}→{float(kl['D_avg_ms']):.0f} ms；"
                      f"失败步数 {float(ke['failure_steps_mean']):.1f}→{float(kl['failure_steps_mean']):.1f}，失败E2E {float(ke['D_failure_ms']):.0f}→{float(kl['D_failure_ms']):.0f} ms，"
                      f"成功单步时延 {float(ke['success_single_step_ratio_ms']):.1f}→{float(kl['success_single_step_ratio_ms']):.1f} ms。")
        for ft in ("premature_stop", "out_of_bounds", "step_cap", "collision"):
            r = next((x for x in ft_rows if x["experiment"] == "K8-A" and x["algo"] == au
                      and x["period"] == "last_500" and x["failure_type"] == ft), None)
            rf = next((x for x in ft_rows if x["experiment"] == "K8-A" and x["algo"] == au
                       and x["period"] == "first_500" and x["failure_type"] == ft), None)
            if (r and int(r["n_type"]) > 0) or (rf and int(rf["n_type"]) > 0):
                def sline(x, tag):
                    if not x or int(x["n_type"]) == 0:
                        return f"{tag} n=0"
                    return (f"{tag} n={x['n_type']}（占失败 {float(x['share_of_failures'])*100:.1f}%）均值步数 {float(x['mean_steps']):.1f} "
                            f"中位 {float(x['median_steps']):.1f} q25/q75/q90 {float(x['q25_steps']):.0f}/{float(x['q75_steps']):.0f}/{float(x['q90_steps']):.0f} "
                            f"平均E2E {float(x['mean_D_ms']):.0f}ms K7-D参考奖 {float(x['mean_reward_k7d_ref']):.4f} K8-A固定参考奖 {float(x['mean_reward_k8a_ref']):.4f}")
                FF.append(f"  - {ft}: {sline(rf, '前500')} → {sline(r, '后500')}。")
        FF.append("")
    FF += ["完整失败类型×阶段统计见 `K8A_FAILURE_TYPE_ANALYSIS.csv`。", ""]
    (REP / "K8A_FAST_FAILURE_ANALYSIS_REPORT.md").write_text("\n".join(FF) + "\n")

    # K7-D comparison report
    KC = ["# K8-A 与 K7-D 训练对照报告", "",
          f"生成时间：{nowstr()}（北京时间 UTC+8）。比较使用统一参考奖励（K7-D ref 与 K8-A 固定 η=25000 ref），避免动态 η 实际奖励尺度差异。", ""]
    for a in ALGOS:
        au = ALG_UP[a]
        e, la = sb.get((au, FIRST)), sb.get((au, LAST))
        ke, kl = k7b.get((au, FIRST)), k7b.get((au, LAST))
        if not e or not la or not ke or not kl:
            continue
        KC += [f"## {au}", "",
               f"- 后500（E4501–5000）K8-A vs K7-D：SR {float(la['SR'])*100:.2f}% vs {float(kl['SR'])*100:.2f}%；"
               f"D_avg {float(la['D_avg_ms']):.0f} vs {float(kl['D_avg_ms']):.0f} ms；SR加权E2E {('N/A' if la['SR_weighted_e2e_ms']=='' else f'{float(la['SR_weighted_e2e_ms']):.0f}')} vs "
               f"{('N/A' if kl['SR_weighted_e2e_ms']=='' else f'{float(kl['SR_weighted_e2e_ms']):.0f}')} ms；"
               f"统一K7-D参考奖励 {float(la['k7d_ref_reward_mean']):.4f} vs {float(kl['k7d_ref_reward_mean']):.4f}；K8-A固定参考奖励 {float(la['k8a_ref_reward_mean']):.4f} vs {float(kl['k8a_ref_reward_mean']):.4f}。",
               f"- 成功任务单步时延 K8-A {float(e['success_single_step_ratio_ms']):.1f}→{float(la['success_single_step_ratio_ms']):.1f} ms vs K7-D {float(ke['success_single_step_ratio_ms']):.1f}→{float(kl['success_single_step_ratio_ms']):.1f} ms；"
               f"失败步数 K8-A {float(e['failure_steps_mean']):.1f}→{float(la['failure_steps_mean']):.1f} vs K7-D {float(ke['failure_steps_mean']):.1f}→{float(kl['failure_steps_mean']):.1f}。"]
    if dec_rows:
        KC += ["", "## 时延变化贡献分解对照（前500 vs 后500；五项精确 Shapley 之和 = ΔD_all）", "",
               "| 实验 | 算法 | ΔD_all ms | 成功服务次数 | 成功单步时延 | 失败服务次数 | 失败单步时延 | SR组成效应 | 五项和 | 误差 |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in dec_rows:
            KC.append(f"| {r['experiment']} | {r['algo']} | {float(r['delta_D_all_ms']):+.1f} | "
                      f"{float(r['contrib5_success_service_count_ms']):+.1f} | {float(r['contrib5_success_per_service_latency_ms']):+.1f} | "
                      f"{float(r['contrib5_failure_service_count_ms']):+.1f} | {float(r['contrib5_failure_per_service_latency_ms']):+.1f} | "
                      f"{float(r['contrib5_SR_composition_ms']):+.1f} | {float(r['sum_contrib5_ms']):+.1f} | {float(r['identity_diff_5f_ms']):.2e} |")
        KC.append("")
    (REP / "K8A_K7D_COMPARISON_REPORT.md").write_text("\n".join(KC) + "\n")

    summary = {
        "generated_at": nowstr(), "complete": complete, "audit_pass": audit_pass,
        "n_history": {a: len(k8[a]) for a in ALGOS},
        "eta_updates": len(eta_rows),
        "dec_rows": len(dec_rows),
        "stat_rows": len(stat_rows),
        "ckpt_replay_audit": ckpt_audit,
        "log_field_audit": log_field_audit,
    }
    (DATA / "analysis_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("ANALYSIS_DONE", summary, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
