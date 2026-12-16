#!/usr/bin/env python3
"""Shared K7-D analysis: journal validation, metrics, fixed-strategy reuse."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K7DROOT = HERE.parent
P9K = HERE.parents[2]
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k7d_eval")
TRAINROOT = Path("/data/citynav_mec/runs/p9_k/k7d")
OLD_ROOT = Path("/data/citynav_mec/runs/p9_k/k6b_eval")
K6ROOT = P9K / "k6_reward_weight_ablation"
VAL_MANIFEST = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
                    "06_closed_loop_success_rate/results/seed42/manifest.json")
DEV_MANIFEST = K6ROOT / "diagnostics/configs/dev300_manifest.json"
DEPLOY_OFFICIAL = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
                       "mec_deployment_feasibility/results/mec_positions_k10.json")
DEPLOY_ALL = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
                  "mec_deployment_feasibility/results/mec_positions_k10_all_tasks.json")
A, B, DUPPER = 0.3, 0.7, 80000.0
EPS = [1000, 2000, 3000, 4000, 4500, 5000]
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
FIXED = ["min_latency", "max_quality_pure", "weighted05"]
CLOSE = 0.005
N_TASKS = {"dev300": 300, "val_seen": 2498, "val_unseen": 2826}


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def manifest_tasks(split):
    if split in ("val_seen", "val_unseen"):
        raw = json.loads(VAL_MANIFEST.read_text())
        return [t for t in raw["tasks"] if t.get("split") == split]
    raw = json.loads(DEV_MANIFEST.read_text())
    return list(raw["tasks"])


def method_name(algo, ep):
    return f"k7d_{algo}_ep{ep}"


def expected_sr(hist):
    sr_base = float((sum(hist) + 0.5 * 20.0) / (len(hist) + 20.0))
    sr_est = float(np.clip(sr_base, 0.2, 1.0))
    return sr_base, sr_est


def load_dynamic_journal(split, method, out_root=RUNROOT):
    tasks = manifest_tasks(split)
    jp = Path(out_root) / split / method / "journal.jsonl"
    if not jp.exists():
        return None, {"complete": False, "n": 0, "expected": len(tasks),
                      "missing": len(tasks), "path": str(jp)}
    rows = []
    for ln in jp.read_text().splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    ids = [r.get("episode_id", r.get("task_id")) for r in rows]
    exp_ids = [t["episode_id"] for t in tasks]
    dup = len(ids) - len(set(ids))
    missing = len(set(exp_ids) - set(ids))
    extra = len(set(ids) - set(exp_ids))
    order_ok = [r.get("order_idx") for r in rows] == list(range(len(rows)))
    prefix_ok = len(rows) <= len(tasks) and all(
        rows[i].get("episode_id", rows[i].get("task_id")) == tasks[i]["episode_id"]
        and int(rows[i].get("index", tasks[i]["index"])) == int(tasks[i]["index"])
        for i in range(len(rows)))
    info = {"n": len(rows), "unique": len(set(ids)), "duplicates": dup,
            "missing": missing, "extra": extra, "expected": len(tasks),
            "order_ok": order_ok, "prefix_ok": prefix_ok,
            "complete": (len(rows) == len(tasks) and dup == 0 and missing == 0
                         and extra == 0 and order_ok and prefix_ok),
            "path": str(jp)}
    return rows, info


def validate_k7d_rewards(rows, check_state_sr=True):
    """Validate K7-D reward formula/online-offline/history SR state reconstruction."""
    hist = deque(maxlen=100)
    max_sr_diff = 0.0
    max_online_offline = 0.0
    max_offline = 0.0
    ids = []
    for i, r in enumerate(rows):
        sr_base, sr_est = expected_sr(hist)
        if "sr_base_start" in r and "sr_est_start" in r:
            max_sr_diff = max(max_sr_diff, abs(float(r["sr_base_start"]) - sr_base),
                              abs(float(r["sr_est_start"]) - sr_est))
        d = float(r["d_sum_ms"])
        s = 1.0 if r["success"] else 0.0
        rew = A * s + B * (1.0 - d / DUPPER)
        if r.get("reward_offline") is not None:
            max_offline = max(max_offline, abs(float(r["reward_offline"]) - rew))
        if r.get("reward_online") is not None:
            max_online_offline = max(max_online_offline,
                                     abs(float(r["reward_online"]) - rew))
        ids.append(r.get("episode_id", r.get("task_id")))
        hist.append(1 if r["success"] else 0)
    return {"max_sr_diff": max_sr_diff, "max_reward_offline_diff": max_offline,
            "max_online_vs_offline_diff": max_online_offline,
            "n_unique_ids": len(set(ids))}


def compute_metrics_k7d(rows):
    if not rows:
        return None
    val = validate_k7d_rewards(rows)
    n = len(rows)
    succ = [r for r in rows if r["success"]]
    d_arr = np.array([float(r["d_sum_ms"]) for r in rows], float)
    s_arr = np.array([1.0 if r["success"] else 0.0 for r in rows], float)
    reward_formula = A * s_arr + B * (1.0 - d_arr / DUPPER)
    if all(r.get("reward_online") is not None for r in rows):
        rewards = np.array([float(r["reward_online"]) for r in rows], float)
        online_available = True
    else:
        rewards = reward_formula
        online_available = False
    avg_reward = float(rewards.mean())
    sr = float(s_arr.mean())
    e2e = float(d_arr.mean())
    sr_weighted = (e2e / sr) if sr > 0 else None
    linear_identity_diff = abs(avg_reward - (A * sr + B * (1.0 - e2e / DUPPER)))
    fc = Counter(r.get("failure") for r in rows if not r["success"])
    ex = Counter(); node_sel = np.zeros(10, float)
    for r in rows:
        for k, v in (r.get("expert_selection") or {}).items():
            ex[k] += v
        ms = r.get("model_selection")
        if ms is not None and len(ms) == 10:
            node_sel += np.asarray(ms, float)
    tot = sum(ex.values()) or 1
    reg = [r.get("regret_mean") for r in rows if r.get("regret_mean") is not None]
    sr_hist = [r.get("sr_base_start") for r in rows if r.get("sr_base_start") is not None]
    return {
        "n": n, "n_success": len(succ),
        "average_reward": avg_reward,
        "reward_formula_mean": float(reward_formula.mean()),
        "linear_identity_diff": float(linear_identity_diff),
        "online_reward_available": online_available,
        "max_online_vs_offline_diff": val["max_online_vs_offline_diff"],
        "max_reward_offline_diff": val["max_reward_offline_diff"],
        "max_sr_diff": val["max_sr_diff"],
        "sr": sr, "e2e_ms": e2e,
        "e2e_success_ms": float(np.mean([r["d_sum_ms"] for r in succ])) if succ else None,
        "e2e_failure_ms": (float(np.mean([r["d_sum_ms"] for r in rows if not r["success"]]))
                           if len(succ) < n else None),
        "sr_weighted_e2e_ms": sr_weighted,
        "regret_mean": float(np.mean(reg)) if reg else 0.0,
        "steps_mean": float(np.mean([r["steps"] for r in rows])),
        "steps_success": float(np.mean([r["steps"] for r in succ])) if succ else None,
        "steps_failure": (float(np.mean([r["steps"] for r in rows if not r["success"]]))
                          if len(succ) < n else None),
        "premature_stop": fc.get("premature_stop", 0) / n,
        "step_cap": fc.get("step_cap", 0) / n,
        "out_of_bounds": fc.get("out_of_bounds", 0) / n,
        "collision": fc.get("collision", 0) / n,
        "no_feasible_mec": fc.get("no_feasible_mec", 0) / n,
        "energy_budget_exhausted": fc.get("energy_budget_exhausted", 0) / n,
        "invalid_mec_action": fc.get("invalid_mec_action", 0) / n,
        "sr_hist_mean": float(np.mean(sr_hist)) if sr_hist else None,
        "sr_hist_last": float(sr_hist[-1]) if sr_hist else None,
        "expert_small": ex["small"] / tot, "expert_medium": ex["medium"] / tot,
        "expert_ts": ex["ts"] / tot, "expert_tm": ex["tm"] / tot,
        "expert_large": ex["large"] / tot,
        "node_selection_share": (node_sel / max(node_sel.sum(), 1)).tolist(),
        "mean_step_latency_ms": float(e2e / max(np.mean([r["steps"] for r in rows]), 1e-9)),
    }


def old_fixed_rows(split, policy):
    """Merge old fixed-strategy sharded K6b_eval journals in manifest order."""
    tasks = manifest_tasks(split)
    by = {}; dups = 0; srcs = []
    for sh in (0, 1):
        p = OLD_ROOT / split / f"fixed_{policy}" / f"shard{sh}" / "journal.jsonl"
        srcs.append(str(p))
        if p.exists():
            for ln in p.read_text().splitlines():
                if not ln.strip(): continue
                r = json.loads(ln)
                if r["episode_id"] in by: dups += 1
                by[r["episode_id"]] = r
    order = [t["episode_id"] for t in tasks]
    missing = [i for i in order if i not in by]
    extra = [i for i in by if i not in set(order)]
    rows = [by[i] for i in order if i in by]
    info = {"n": len(rows), "unique": len(set(by)), "duplicates": dups,
            "missing": len(missing), "extra": len(extra), "expected": len(tasks),
            "complete": len(rows) == len(tasks) and dups == 0 and not extra,
            "source_files": srcs,
            "source_sha256": [sha256_file(p) if Path(p).exists() else None for p in srcs]}
    return rows, info


def old_fixed_metrics(split, policy):
    rows, info = old_fixed_rows(split, policy)
    if not info["complete"]:
        return None, info
    return compute_metrics_k7d(rows), info


def select_from_metrics(cands):
    best = max(c["average_reward"] for c in cands)
    close = [c for c in cands if c["average_reward"] >= best - CLOSE]
    close.sort(key=lambda c: (c["sr_weighted_e2e_ms"]
                              if c["sr_weighted_e2e_ms"] is not None else 1e18,
                              -c["sr"], c["episode"]))
    return close[0], close
