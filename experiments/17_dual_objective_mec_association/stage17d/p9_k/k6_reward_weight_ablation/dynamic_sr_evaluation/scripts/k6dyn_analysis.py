#!/usr/bin/env python3
"""Analysis utilities for dynamic historical-SR full closed-loop evaluation."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K6ROOT = HERE.parents[1]
P9K = K6ROOT.parent
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k6dyn_eval")
OLD_ROOT = Path("/data/citynav_mec/runs/p9_k/k6b_eval")
VAL_MANIFEST = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
                    "06_closed_loop_success_rate/results/seed42/manifest.json")
DEV_MANIFEST = K6ROOT / "diagnostics/configs/dev300_manifest.json"
DEPLOY_OFFICIAL = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
                       "mec_deployment_feasibility/results/mec_positions_k10.json")
DEPLOY_ALL = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
                  "mec_deployment_feasibility/results/mec_positions_k10_all_tasks.json")
EPS = [1000, 2000, 3000, 4000, 4500, 5000]
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
FIXED = ["min_latency", "max_quality", "weighted05"]
REWARD_CFG = {"k6b": (0.1, 0.9), "k6d": (0.3, 0.7)}
CLOSE = 0.005


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def manifest_tasks(split):
    if split in ("val_seen", "val_unseen"):
        raw = json.loads(VAL_MANIFEST.read_text())
        return [t for t in raw["tasks"] if t.get("split") == split]
    raw = json.loads(DEV_MANIFEST.read_text())
    return list(raw["tasks"])


def method_name(family, algo, ep):
    return f"{family}_{algo}_ep{ep}"


def load_dynamic_journal(family, split, method, out_root=RUNROOT):
    tasks = manifest_tasks(split)
    jp = Path(out_root) / family / split / method / "journal.jsonl"
    if not jp.exists():
        return None, {"complete": False, "n": 0, "expected": len(tasks),
                      "missing": len(tasks), "path": str(jp)}
    rows = []
    for ln in jp.read_text().splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    ids = [r["episode_id"] for r in rows]
    expected_ids = [t["episode_id"] for t in tasks]
    dup = len(ids) - len(set(ids))
    missing = len(set(expected_ids) - set(ids))
    extra = len(set(ids) - set(expected_ids))
    order_ok = [r["order_idx"] for r in rows] == list(range(len(rows)))
    # verify each row aligns with manifest prefix
    prefix_ok = len(rows) <= len(tasks) and all(
        rows[i]["episode_id"] == tasks[i]["episode_id"]
        and int(rows[i]["index"]) == int(tasks[i]["index"])
        for i in range(len(rows)))
    info = {"n": len(rows), "unique": len(set(ids)), "duplicates": dup,
            "missing": missing, "extra": extra, "expected": len(tasks),
            "order_ok": order_ok, "prefix_ok": prefix_ok,
            "complete": (len(rows) == len(tasks) and dup == 0
                         and missing == 0 and extra == 0 and order_ok
                         and prefix_ok),
            "path": str(jp)}
    return rows, info


def validate_and_recompute(rows, reward_a=0.1, reward_b=0.9, d_upper=80000.0):
    """Independently recompute sequential history SR and rewards from outcomes."""
    hist = deque(maxlen=100)
    max_sr_diff = 0.0; max_rew_diff = 0.0; max_rew_online_offline = 0.0
    sr_seq = []
    for i, r in enumerate(rows):
        sr_base = float((sum(hist) + 0.5 * 20.0) / (len(hist) + 20.0))
        sr_est = float(np.clip(sr_base, 0.2, 1.0))
        if "sr_base_start" in r:
            max_sr_diff = max(max_sr_diff, abs(float(r["sr_base_start"]) - sr_base),
                              abs(float(r["sr_est_start"]) - sr_est))
        s = 1.0 if r["success"] else 0.0
        rew_ab = float(reward_a * s + reward_b * (1.0 - float(r["d_sum_ms"])
                                                  / (d_upper * sr_est)))
        if r.get("reward_offline") is not None:
            max_rew_diff = max(max_rew_diff, abs(float(r["reward_offline"]) - rew_ab))
        if r.get("reward_online") is not None:
            max_rew_online_offline = max(max_rew_online_offline,
                                           abs(float(r["reward_online"]) - rew_ab))
        sr_seq.append({"sr_base_start": sr_base, "sr_est_start": sr_est,
                       "rew_a": rew_ab})
        hist.append(1 if r["success"] else 0)
    return {"max_sr_diff": max_sr_diff, "max_reward_offline_diff": max_rew_diff,
            "max_online_vs_recompute_diff": max_rew_online_offline,
            "sr_seq": sr_seq}


def compute_metrics_dynamic(rows, reward_family="k6b", d_upper=80000.0):
    """Four main metrics + cross-config Reference_B/Reference_D + Fixed Reference."""
    if not rows:
        return None
    a, b = REWARD_CFG[reward_family]
    rec = validate_and_recompute(rows, a, b, d_upper)
    n = len(rows)
    succ = [r for r in rows if r["success"]]
    e2e = np.array([float(r["d_sum_ms"]) for r in rows])
    sr_b_vals, sr_d_vals, fixed_vals, fixed_d_vals = [], [], [], []
    hist = deque(maxlen=100)
    merged_online = []
    for i, r in enumerate(rows):
        sr_base = float((sum(hist) + 10.0) / (len(hist) + 20.0))
        sr_est = float(np.clip(sr_base, 0.2, 1.0))
        s = 1.0 if r["success"] else 0.0
        d = float(r["d_sum_ms"])
        sr_b_vals.append(0.1 * s + 0.9 * (1.0 - d / (d_upper * sr_est)))
        sr_d_vals.append(0.3 * s + 0.7 * (1.0 - d / (d_upper * sr_est)))
        fixed_vals.append(0.1 * s + 0.9 * (1.0 - d / d_upper))
        fixed_d_vals.append(0.3 * s + 0.7 * (1.0 - d / d_upper))
        if r.get("reward_online") is not None:
            merged_online.append(float(r["reward_online"]))
        else:
            merged_online.append(float(a * s + b * (1.0 - d / (d_upper * sr_est))))
        hist.append(1 if r["success"] else 0)
    sr = len(succ) / n
    d_mean = float(e2e.mean())
    fc = Counter(r["failure"] for r in rows if not r["success"])
    ex = Counter()
    node_sel = np.zeros(10, float)
    for r in rows:
        for k, v in (r.get("expert_selection") or {}).items():
            ex[k] += v
        ms = r.get("model_selection")
        if ms is not None and len(ms) == 10:
            node_sel += np.asarray(ms, float)
    tot = sum(ex.values()) or 1
    reg = [r["regret_mean"] for r in rows if r.get("regret_mean") is not None]
    sr_hist = [x["sr_est_start"] for x in rec["sr_seq"]]
    sr_base_hist = [x["sr_base_start"] for x in rec["sr_seq"]]
    return {
        "n": n, "n_success": len(succ),
        "reward_family": reward_family, "reward_a": a, "reward_b": b,
        "k6b_reward": float(np.mean(sr_b_vals)),
        "k6d_reward": float(np.mean(sr_d_vals)),
        "average_reward": float(np.mean(merged_online)),
        "reward_offline_recomputed": float(np.mean(
            [x["rew_a"] for x in rec["sr_seq"]])),
        "max_online_offline_diff": rec["max_online_vs_recompute_diff"],
        "max_offline_diff": rec["max_reward_offline_diff"],
        "max_sr_diff": rec["max_sr_diff"],
        "reference_b": float(np.mean(sr_b_vals)),
        "reference_d": float(np.mean(sr_d_vals)),
        "fixed_ref_reward": float(np.mean(fixed_vals)),
        "fixed_ref_d": float(np.mean(fixed_d_vals)),
        "sr": float(sr),
        "e2e_ms": d_mean,
        "e2e_success_ms": float(np.mean([r["d_sum_ms"] for r in succ])) if succ else None,
        "e2e_failure_ms": (float(np.mean([r["d_sum_ms"] for r in rows if not r["success"]]))
                           if len(succ) < n else None),
        "sr_weighted_e2e_ms": (d_mean / sr) if sr > 0 else None,
        "regret_mean": float(np.mean(reg)) if reg else 0.0,
        "steps_mean": float(np.mean([r["steps"] for r in rows])),
        "steps_success": float(np.mean([r["steps"] for r in succ])) if succ else None,
        "steps_failure": (float(np.mean([r["steps"] for r in rows if not r["success"]]))
                          if len(succ) < n else None),
        "premature_stop": fc.get("premature_stop", 0) / n,
        "step_cap": fc.get("step_cap", 0) / n,
        "out_of_bounds": fc.get("out_of_bounds", 0) / n,
        "collision": fc.get("collision", 0) / n,
        "sr_hist_mean": float(np.mean(sr_hist)),
        "sr_hist_last": float(sr_hist[-1]) if sr_hist else None,
        "sr_base_mean": float(np.mean(sr_base_hist)),
        "sr_base_min": float(np.min(sr_base_hist)) if sr_base_hist else None,
        "sr_base_max": float(np.max(sr_base_hist)) if sr_base_hist else None,
        "expert_small": ex["small"] / tot, "expert_medium": ex["medium"] / tot,
        "expert_ts": ex["ts"] / tot, "expert_tm": ex["tm"] / tot,
        "expert_large": ex["large"] / tot,
        "node_selection_share": (node_sel / max(node_sel.sum(), 1)).tolist(),
    }


def load_old_fixed(reward_family_unused=None):
    pass


def old_fixed_rows(split, policy):
    """Merge old fixed-strategy sharded journals into original manifest order."""
    tasks = manifest_tasks(split)
    by_id = {}
    dups = 0
    src_files = []
    for sh in (0, 1):
        p = OLD_ROOT / split / f"fixed_{policy}" / f"shard{sh}" / "journal.jsonl"
        src_files.append(str(p))
        if not p.exists():
            continue
        for ln in p.read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r["episode_id"] in by_id:
                dups += 1
            by_id[r["episode_id"]] = r
    order_ids = [t["episode_id"] for t in tasks]
    missing = [i for i in order_ids if i not in by_id]
    extra = [i for i in by_id if i not in set(order_ids)]
    rows = [by_id[i] for i in order_ids if i in by_id]
    info = {"n": len(rows), "unique": len(set(by_id)), "duplicates": dups,
            "missing": len(missing), "extra": len(extra),
            "expected": len(tasks),
            "complete": len(rows) == len(tasks) and dups == 0 and not extra,
            "source_files": src_files,
            "source_sha256": [sha256_file(p) if Path(p).exists() else None
                              for p in src_files]}
    return rows, info


def fixed_dynamic_metrics(split, policy):
    """Recompute sequential dynamic-SR rewards for reused fixed-strategy outcomes."""
    rows, info = old_fixed_rows(split, policy)
    if not info["complete"]:
        return None, info
    # attach nothing; compute both configs using outcomes in original manifest order
    out = {}
    for fam in ("k6b", "k6d"):
        a, b = REWARD_CFG[fam]
        m = compute_metrics_dynamic(rows, fam)
        m["reused_old_fixed"] = True
        out[fam] = m
    return out, info


def select_from_metrics(rows_metrics):
    """Apply preregistered checkpoint selection rule."""
    best = max(r["average_reward"] for r in rows_metrics)
    close = [r for r in rows_metrics if r["average_reward"] >= best - CLOSE]
    close.sort(key=lambda r: (r["sr_weighted_e2e_ms"]
                              if r["sr_weighted_e2e_ms"] is not None else 1e18,
                              -r["sr"], r["episode"]))
    return close[0], close
