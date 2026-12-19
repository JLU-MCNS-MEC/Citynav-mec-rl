#!/usr/bin/env python3
"""Exact K7-D-SR fixed association policies, reused without changing formulas.

- min_latency: argmin feasible d_coll_ms (strictly min; first index on tie)
- max_quality_sr: max frozen historical closed-loop expert navigation SR prior;
  pure uniform random tie by sha256(seed|task_id|decision_step), NO latency
  tie-break (the corrected K7-D-SR / K7-D pure policy).
- weighted05_sr: 0.5*minmax(SR quality) + 0.5*(1-minmax(d_coll_ms)); argmax,
  first feasible index on exact tie (identical to K7-D-SR implementation).
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

def _tie_rng(seed, task_id, decision_step):
    h = hashlib.sha256(f"{seed}|{task_id}|{decision_step}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))

def load_sr_prior(path):
    p = Path(path)
    d = json.loads(p.read_text())
    if not d.get("frozen"):
        raise ValueError("SR prior is not frozen")
    if not d.get("no_val_seen_or_val_unseen_used"):
        raise ValueError("SR prior claims Val-Seen/Val-Unseen use")
    vals = {k: float(v["Q_SR"]) for k, v in d["experts"].items()}
    if set(vals) != {"small", "medium", "ts", "tm", "large"}:
        raise ValueError(f"invalid SR prior keys: {sorted(vals)}")
    return p, d, vals

def choose_fixed_policy(rows, feas, policy, prior_values=None, seed=42,
                        task_id="", decision_step=0, model_types=None):
    """Exact copy of K7-D-SR choose_fixed decision logic.
    rows: list of dicts with latency['d_coll_ms'] and model_type (or model_types[10]).
    """
    if not feas:
        return None
    def mtype(i):
        if model_types is not None:
            return model_types[i]
        return rows[i]["model_type"]
    def dlat(i):
        return float(rows[i]["latency"]["d_coll_ms"])
    if policy == "min_latency":
        return int(min(feas, key=dlat))
    if policy in ("max_quality_sr",):
        if prior_values is None:
            raise ValueError("max_quality_sr requires frozen SR prior")
        q = [float(prior_values[mtype(i)]) for i in feas]
        qmax = max(q)
        ties = sorted([int(feas[j]) for j in range(len(feas)) if q[j] == qmax])
        if len(ties) == 1:
            return ties[0]
        rng = _tie_rng(seed, task_id, decision_step)
        return int(ties[int(rng.integers(0, len(ties)))])
    if policy == "weighted05_sr":
        if prior_values is None:
            raise ValueError("weighted05_sr requires frozen SR prior")
        q = np.asarray([float(prior_values[mtype(i)]) for i in feas], float)
        d = np.asarray([dlat(i) for i in feas], float)
        qn = ((q - q.min()) / (q.max() - q.min())) if q.max() > q.min() else np.zeros_like(q)
        dn = ((d - d.min()) / (d.max() - d.min())) if d.max() > d.min() else np.zeros_like(d)
        return int(feas[int((0.5 * qn + 0.5 * (1.0 - dn)).argmax())])
    raise ValueError(policy)
