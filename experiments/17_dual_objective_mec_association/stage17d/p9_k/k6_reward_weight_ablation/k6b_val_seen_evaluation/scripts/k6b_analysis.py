#!/usr/bin/env python3
"""Shared merging / metric / K6-B reward computation for K6-B evaluations."""
from __future__ import annotations

import json
from collections import Counter, deque
from pathlib import Path

import numpy as np

P9K = Path(__file__).resolve().parents[3]
EVAL_ROOT = Path("/data/citynav_mec/runs/p9_k/k6b_eval")
VAL_MANIFEST = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
                    "06_closed_loop_success_rate/results/seed42/manifest.json")
DEV_MANIFEST = (P9K / "k6_reward_weight_ablation/diagnostics/configs/"
                "dev300_manifest.json")


def task_order(split):
    if split in ("val_seen", "val_unseen"):
        raw = json.loads(VAL_MANIFEST.read_text())
        return [t["episode_id"] for t in raw["tasks"]
                if t.get("split") == split]
    raw = json.loads(DEV_MANIFEST.read_text())
    return [t["episode_id"] for t in raw["tasks"]]


def load_merged(split, method, shards=2):
    """Return rows in original task order and validation info."""
    rows_by_id = {}
    dup = 0
    for sh in range(shards):
        p = EVAL_ROOT / split / method / f"shard{sh}" / "journal.jsonl"
        if not p.exists():
            continue
        for ln in p.read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r["episode_id"] in rows_by_id:
                dup += 1
            rows_by_id[r["episode_id"]] = r
    order = task_order(split)
    missing = [i for i in order if i not in rows_by_id]
    extra = [i for i in rows_by_id if i not in set(order)]
    rows = [rows_by_id[i] for i in order if i in rows_by_id]
    info = {"n": len(rows), "unique": len(set(rows_by_id)),
            "duplicates": dup, "missing": len(missing), "extra": len(extra),
            "expected": len(order), "complete": (len(rows) == len(order)
                                                 and dup == 0 and not extra)}
    return rows, info


def compute_metrics(rows):
    if not rows:
        return None
    n = len(rows)
    succ = [r for r in rows if r["success"]]
    e2e = np.array([float(r["d_sum_ms"]) for r in rows])
    # Offline sequential K6-B historical-SR reward in original task order.
    hist = deque(maxlen=100)
    g_k6b = []
    sr_hist = []
    for r in rows:
        sr_base = (sum(hist) + 0.5 * 20.0) / (len(hist) + 20.0)
        sr_est = float(np.clip(sr_base, 0.2, 1.0))
        sr_hist.append(sr_est)
        s = 1.0 if r["success"] else 0.0
        g_k6b.append(0.1 * s + 0.9 * (1.0 - float(r["d_sum_ms"])
                                      / (80000.0 * sr_est)))
        hist.append(1 if r["success"] else 0)
    ref = [0.1 * (1 if r["success"] else 0)
           + 0.9 * (1 - float(r["d_sum_ms"]) / 80000.0) for r in rows]
    sr = len(succ) / n
    d = float(e2e.mean())
    fc = Counter(r["failure"] for r in rows if not r["success"])
    ex = Counter()
    for r in rows:
        for k, v in (r.get("expert_selection") or {}).items():
            ex[k] += v
    tot = sum(ex.values()) or 1
    reg = [r["regret_mean"] for r in rows if r.get("regret_mean") is not None]
    return {
        "n": n, "n_success": len(succ),
        "k6b_reward": float(np.mean(g_k6b)),
        "fixed_ref_reward": float(np.mean(ref)),
        "sr": float(sr),
        "e2e_ms": d,
        "e2e_success_ms": float(np.mean([r["d_sum_ms"] for r in succ])) if succ else None,
        "e2e_failure_ms": (float(np.mean([r["d_sum_ms"] for r in rows
                                          if not r["success"]]))
                           if len(succ) < n else None),
        "sr_weighted_e2e_ms": (d / sr) if sr > 0 else None,
        "regret_mean": float(np.mean(reg)) if reg else 0.0,
        "steps_mean": float(np.mean([r["steps"] for r in rows])),
        "steps_success": (float(np.mean([r["steps"] for r in succ]))
                          if succ else None),
        "steps_failure": (float(np.mean([r["steps"] for r in rows
                                         if not r["success"]]))
                          if len(succ) < n else None),
        "premature_stop": fc.get("premature_stop", 0) / n,
        "step_cap": fc.get("step_cap", 0) / n,
        "out_of_bounds": fc.get("out_of_bounds", 0) / n,
        "collision": fc.get("collision", 0) / n,
        "sr_hist_mean": float(np.mean(sr_hist)),
        "sr_hist_last": float(sr_hist[-1]) if sr_hist else None,
        "expert_small": ex["small"] / tot, "expert_medium": ex["medium"] / tot,
        "expert_ts": ex["ts"] / tot, "expert_tm": ex["tm"] / tot,
        "expert_large": ex["large"] / tot,
    }
