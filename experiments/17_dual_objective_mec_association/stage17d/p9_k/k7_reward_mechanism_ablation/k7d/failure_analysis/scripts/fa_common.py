#!/usr/bin/env python3
"""Shared data loading, validation, and metric helpers for K7-D-Failure-Analysis.

Strictly read-only for historical K7-D / K7-D-SR data. All outputs go to
k7d/failure_analysis and /data/citynav_mec/logs/p9_k7d_fa.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
K7ROOT = (REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/"
          "k7_reward_mechanism_ablation/k7d")
SRROOT = K7ROOT.parent / "k7d_sr"
FA = K7ROOT / "failure_analysis"
SCRIPTS = FA / "scripts"
DATA = FA / "data"
PLOTS = FA / "plots"
LOGD = Path("/data/citynav_mec/logs/p9_k7d_fa")
TRAIN_ROOT = Path("/data/citynav_mec/runs/p9_k/k7d")
CHECKPOINT_MANIFEST = K7ROOT / "reports/K7D_SELECTED_CHECKPOINT_MANIFEST.json"
K7D_FINAL_MANIFEST = K7ROOT / "reports/K7D_FINAL_COMPLETION_MANIFEST.json"
K7DSR_FINAL_MANIFEST = SRROOT / "reports/K7D_SR_COMPLETION_MANIFEST.json"

DRL = ["DQN", "SAC", "TD3", "DDPG", "PPO"]
FIXED = ["Min-Latency", "Max-Quality-F1", "Max-Quality-SR",
         "Weighted05-F1", "Weighted05-SR"]
TEN = DRL + FIXED
DRL_LOWER = {d: d.lower() for d in DRL}
FIXED_PAIR = ["Min-Latency", "Weighted05-F1"]

# Consistent strategy colors (same as K7-D-SR plots) and fixed colors
COL = {
    "DQN": "#2a78d6", "SAC": "#eb6834", "TD3": "#8e44ad",
    "DDPG": "#9c6644", "PPO": "#1b9e77",
    "Min-Latency": "#7f7f7f", "Max-Quality-F1": "#17becf",
    "Max-Quality-SR": "#e377c2", "Weighted05-F1": "#c2185b",
    "Weighted05-SR": "#ffb000",
}
HATCH = {
    "DRL": "", "Min-Latency": "///", "Max-Quality-F1": "\\\\\\\\",
    "Max-Quality-SR": "xx", "Weighted05-F1": "..", "Weighted05-SR": "oo",
}

FAILURE_TYPES = [
    "premature_stop", "out_of_bounds", "step_cap", "collision",
    "no_feasible_mec", "energy_budget_exhausted", "invalid_mec_action",
]
FAILURE_DISPLAY = {
    "premature_stop": "Premature Stop",
    "out_of_bounds": "Out of Bounds",
    "step_cap": "Step Cap",
    "collision": "Collision",
    "no_feasible_mec": "No Feasible MEC",
    "energy_budget_exhausted": "Energy Budget Exhausted",
    "invalid_mec_action": "Invalid MEC Action",
}
FAILURE_COL = {
    "premature_stop": "#f58518", "out_of_bounds": "#e45756",
    "step_cap": "#4c78a8", "collision": "#b279a2",
    "no_feasible_mec": "#79706e", "energy_budget_exhausted": "#bab0ac",
    "invalid_mec_action": "#9d755d", "other": "#7f7f7f",
}

REWARD_A = 0.3
REWARD_B = 0.7
D_UPPER = 80000.0

# 500-episode blocks + early/late/all
TRAIN_WINDOWS = [
    ("first_500_E1_500", 1, 500),
    ("block_2_E501_1000", 501, 1000),
    ("block_3_E1001_1500", 1001, 1500),
    ("block_4_E1501_2000", 1501, 2000),
    ("block_5_E2001_2500", 2001, 2500),
    ("block_6_E2501_3000", 2501, 3000),
    ("block_7_E3001_3500", 3001, 3500),
    ("block_8_E3501_4000", 3501, 4000),
    ("block_9_E4001_4500", 4001, 4500),
    ("last_500_E4501_5000", 4501, 5000),
    ("all_5000_E1_5000", 1, 5000),
]
EARLY_LABEL = "first_500_E1_500"
LATE_LABEL = "last_500_E4501_5000"


def nowstr():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def reward_formula(success, d_sum_ms):
    s = 1.0 if success else 0.0
    return REWARD_A * s + REWARD_B * (1.0 - float(d_sum_ms) / D_UPPER)


def safe_mean(xs):
    xs = list(xs)
    if not xs:
        return None
    return float(np.mean(xs))


def quantile(xs, q):
    xs = list(xs)
    if not xs:
        return None
    return float(np.percentile(xs, q))


def load_training(algo):
    """Load one DRL's 5000-line training history (read-only)."""
    key = algo.lower()
    p = TRAIN_ROOT / f"D_{key}" / "history.jsonl"
    rows = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rec = dict(r)
            rec["algo"] = algo
            rec["episode"] = int(r["episode"])
            rec["steps"] = int(r["steps"])
            rec["service_count"] = int(r["service_count"])
            rec["d_sum_ms"] = float(r["d_sum_ms"])
            rec["mean_step_latency_ms"] = float(r["mean_step_latency_ms"])
            rec["reward_logged"] = float(r["reward"])
            rec["reward"] = float(r["reward"])
            rec["reward_formula"] = reward_formula(bool(r["success"]), rec["d_sum_ms"])
            rec["success"] = bool(r["success"])
            rec["failure"] = str(r.get("failure", "success" if rec["success"] else "unknown"))
            rec["task_index"] = int(r.get("task_index", -1))
            rows.append(rec)
    rows.sort(key=lambda x: x["episode"])
    return rows


def load_val(split):
    """Load K7-D-SR compact per-task logs for 10 methods, keyed by method."""
    p = SRROOT / "reports" / f"K7D_SR_{split}_per_task_compact.csv"
    out = defaultdict(list)
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            method = r["method"]
            success = str(r["success"]).strip().lower() in ("true", "1", "yes")
            d_sum = float(r["d_sum_ms"])
            sc = int(float(r["service_count"]))
            stored_rew = None
            for k in ("reward_online", "reward_offline"):
                if r.get(k) not in (None, ""):
                    stored_rew = float(r[k])
                    break
            rec = {
                "split": split, "method": method, "type": r.get("type", ""),
                "task_id": r["task_id"], "order_idx": int(float(r["order_idx"])),
                "index": int(float(r["index"])), "map": r.get("map", ""),
                "success": success, "failure": str(r.get("failure", "success" if success else "unknown")),
                "steps": int(float(r["steps"])), "d_sum_ms": d_sum,
                "service_count": sc,
                "mean_step_latency_ms": float(r["mean_step_latency_ms"]),
                "reward_stored": stored_rew,
                "reward_formula": reward_formula(success, d_sum),
                "reward": reward_formula(success, d_sum),
                "checkpoint_episode": int(float(r["checkpoint_episode"])) if r.get("checkpoint_episode") not in (None, "") else None,
                "checkpoint_sha256": r.get("checkpoint_sha256") or None,
                "source": r.get("source", ""),
            }
            out[method].append(rec)
    for m in out:
        out[m].sort(key=lambda x: x["order_idx"])
    return dict(out), p


def basic_stats(rows):
    """Conditional statistics; success/failure denominators are their own counts."""
    n = len(rows)
    succ = [r for r in rows if r["success"]]
    fail = [r for r in rows if not r["success"]]

    def agg(rs):
        if not rs:
            return {
                "n": 0, "mean_D_ms": None, "sum_D_ms": 0.0,
                "mean_steps": None, "mean_service_count": None,
                "sum_service_count": 0.0,
                "single_step_latency_ratio_ms": None,
                "single_step_latency_taskmean_ms": None,
                "mean_reward": None, "mean_reward_stored": None,
            }
        D = np.asarray([r["d_sum_ms"] for r in rs], dtype=float)
        sc = np.asarray([r["service_count"] for r in rs], dtype=float)
        st = np.asarray([r["steps"] for r in rs], dtype=float)
        rw = np.asarray([r["reward"] for r in rs], dtype=float)
        stored = [r["reward_stored"] for r in rs if r.get("reward_stored") is not None]
        with np.errstate(divide="ignore", invalid="ignore"):
            tsl = np.where(sc > 0, D / np.maximum(sc, 1.0), np.nan)
        total_d = float(D.sum())
        total_sc = float(sc.sum())
        return {
            "n": len(rs),
            "mean_D_ms": float(D.mean()),
            "sum_D_ms": total_d,
            "mean_steps": float(st.mean()),
            "mean_service_count": float(sc.mean()),
            "sum_service_count": total_sc,
            "single_step_latency_ratio_ms": (total_d / total_sc) if total_sc > 0 else None,
            "single_step_latency_taskmean_ms": (float(np.nanmean(tsl))
                                                if np.any(np.isfinite(tsl)) else None),
            "mean_reward": float(rw.mean()),
            "mean_reward_stored": float(np.mean(stored)) if stored else None,
        }

    all_agg, succ_agg, fail_agg = agg(rows), agg(succ), agg(fail)
    fc = Counter(r["failure"] for r in fail)
    out = {
        "n": n, "n_success": len(succ), "n_failure": len(fail),
        "sr": (len(succ) / n) if n else None,
        "D_all_ms": all_agg["mean_D_ms"],
        "D_success_ms": succ_agg["mean_D_ms"],
        "D_failure_ms": fail_agg["mean_D_ms"],
        "steps_all_mean": all_agg["mean_steps"],
        "steps_success_mean": succ_agg["mean_steps"],
        "steps_failure_mean": fail_agg["mean_steps"],
        "service_count_all_mean": all_agg["mean_service_count"],
        "service_count_success_mean": succ_agg["mean_service_count"],
        "service_count_failure_mean": fail_agg["mean_service_count"],
        "single_step_latency_all_ratio_ms": all_agg["single_step_latency_ratio_ms"],
        "single_step_latency_all_taskmean_ms": all_agg["single_step_latency_taskmean_ms"],
        "single_step_latency_success_ratio_ms": succ_agg["single_step_latency_ratio_ms"],
        "single_step_latency_success_taskmean_ms": succ_agg["single_step_latency_taskmean_ms"],
        "single_step_latency_failure_ratio_ms": fail_agg["single_step_latency_ratio_ms"],
        "single_step_latency_failure_taskmean_ms": fail_agg["single_step_latency_taskmean_ms"],
        "reward_all_mean": all_agg["mean_reward"],
        "reward_success_mean": succ_agg["mean_reward"],
        "reward_failure_mean": fail_agg["mean_reward"],
        "failure_type_counts": dict(fc),
    }
    return out


def category_stats(rows, want_success=None):
    """Conditional stats restricted to success or failure tasks (helper for plots/tables)."""
    if want_success is None:
        rs = rows
    else:
        rs = [r for r in rows if r["success"] == want_success]
    D = np.asarray([r["d_sum_ms"] for r in rs], dtype=float)
    sc = np.asarray([r["service_count"] for r in rs], dtype=float)
    st = np.asarray([r["steps"] for r in rs], dtype=float)
    rw = np.asarray([r["reward"] for r in rs], dtype=float)
    total_d = float(D.sum()) if len(D) else 0.0
    total_sc = float(sc.sum()) if len(sc) else 0.0
    tsl = D / np.maximum(sc, 1.0) if len(rs) else np.asarray([])
    return {
        "n": len(rs),
        "mean_D_ms": float(D.mean()) if len(D) else None,
        "mean_steps": float(st.mean()) if len(st) else None,
        "mean_service_count": float(sc.mean()) if len(sc) else None,
        "single_step_latency_ratio_ms": (total_d / total_sc) if total_sc > 0 else None,
        "single_step_latency_taskmean_ms": (float(np.nanmean(tsl))
                                            if len(tsl) and np.any(np.isfinite(tsl)) else None),
        "mean_reward": float(rw.mean()) if len(rw) else None,
    }


def check_decomp_identity(early, late):
    """Return 3-factor Shapley contributions and exactness checks.

    f(SR, D_s, D_f) = SR*D_s + (1-SR)*D_f = overall D_all.
    """
    import itertools
    e = {"SR": float(early["sr"]), "D_s": float(early["D_success_ms"]),
         "D_f": float(early["D_failure_ms"])}
    l = {"SR": float(late["sr"]), "D_s": float(late["D_success_ms"]),
         "D_f": float(late["D_failure_ms"])}

    def f(v):
        return v["SR"] * v["D_s"] + (1.0 - v["SR"]) * v["D_f"]

    names = ["SR", "D_s", "D_f"]
    contrib = {k: 0.0 for k in names}
    for perm in itertools.permutations(names):
        cur = dict(e)
        for k in perm:
            nxt = dict(cur)
            nxt[k] = l[k]
            contrib[k] += f(nxt) - f(cur)
            cur = nxt
    contrib = {k: contrib[k] / 6.0 for k in names}
    delta_total = f(l) - f(e)
    return contrib, delta_total, f(e), f(l)


def product_two_factor_shapley(a0, b0, a1, b1):
    """Exact symmetric decomposition of a1*b1 - a0*b0.

    Returns (contrib_a, contrib_b, total, identity_diff).
    """
    da = a1 - a0
    db = b1 - b0
    ca = 0.5 * (b1 + b0) * da
    cb = 0.5 * (a1 + a0) * db
    total = a1 * b1 - a0 * b0
    return ca, cb, total, (ca + cb) - total


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
