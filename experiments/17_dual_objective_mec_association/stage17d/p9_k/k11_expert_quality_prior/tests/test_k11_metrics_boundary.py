#!/usr/bin/env python3
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import k11_common as kc
from k11_metrics import compute_metrics, lcsr_curve
import k11_eval_worker as ew

def row(success, D, T, reward=None, task_id="t0", mapn="m0"):
    from k10_common import ref_k10a
    if reward is None: reward = ref_k10a(success, D, T)
    return {"success": success, "cumulative_e2e_ms": D, "valid_mec_service_count": T,
            "avg_single_step_latency_ms": (D / T if T > 0 else None),
            "actual_episode_reward": reward, "task_id": task_id, "map": mapn}

def test_task_equal_single_step_latency_not_pooled():
    # Task A: D=100,T=10 -> L=10 ; Task B: D=900,T=10 -> L=90.
    # Task-equal mean L = (10+90)/2 = 50, NOT sum D / sum T = 1000/20 = 50 (coincides here);
    # use unequal T: A D=100,T=10 L=10; B D=300,T=2 L=150 -> task mean 80, pooled=400/12=33.33
    rows = [row(True, 100.0, 10, task_id="a"), row(True, 300.0, 2, task_id="b")]
    m = compute_metrics(rows)
    assert abs(m["success_avg_single_step_latency_ms"] - 80.0) < 1e-12
    assert abs(m["success_avg_cumulative_latency_ms"] - 200.0) < 1e-12
    assert abs(m["success_avg_cumulative_latency_s"] - 0.2) < 1e-12
    assert m["sr"] == 1.0

def test_lcsr_denominator_all_tasks_and_curve():
    # 2 successes (L=80,150), 1 failure (D/T large not counted), 1 zero-service failure
    rows = [row(True, 800.0, 10, task_id="a"), row(True, 450.0, 3, task_id="b"),
            row(False, 200.0, 2, task_id="c"), row(False, 0.0, 0, task_id="d")]
    m = compute_metrics(rows, taus=(100, 120, 150, 200))
    assert m["n"] == 4 and m["n_success"] == 2 and m["n_zero_service"] == 1
    assert m["lcsr_100"] == 0.25  # only a (L=80), denominator N=4
    assert m["lcsr_120"] == 0.25
    assert m["lcsr_150"] == 0.5   # a+b
    assert m["lcsr_200"] == 0.5
    taus, vals = lcsr_curve(rows, 0, 400, 1)
    assert len(taus) == 401
    assert abs(vals[80] - 0.25) < 1e-12 and abs(vals[149] - 0.25) < 1e-12 and abs(vals[150] - 0.5) < 1e-12
    assert abs(m["success_avg_single_step_latency_ms"] - (80.0 + 150.0) / 2) < 1e-12

def test_weighted_boundary_rules():
    vals = {kk: float(v) for kk, v in zip(kc.EXPERT_ORDER, kc.load_expert_quality_tables()["q_sr"])}
    types = ["small", "medium", "ts", "tm", "large", "small", "medium", "ts", "tm", "large"]
    rows = [{"model_type": types[i], "latency": {"d_coll_ms": 100.0 + i}} for i in range(10)]
    feas = [0, 1, 2, 3, 4]
    a0, _ = ew.choose_weighted_alpha(rows, feas, vals, 0.0)
    a05, _ = ew.choose_weighted_alpha(rows, feas, vals, 0.5)
    assert a0 == 0  # min latency first index
    # tie at max quality (ts appears at index 2 and 7; feasible includes 2 only? add 7)
    feas2 = [0, 2, 7]
    a1, _ = ew.choose_weighted_alpha(rows, feas2, vals, 1.0)
    assert a1 == 2  # deterministic first max-Q (ts at 2 before 7)
    # no feasible -> None
    a, _ = ew.choose_weighted_alpha(rows, [], vals, 0.5)
    assert a is None
    # single feasible
    a, _ = ew.choose_weighted_alpha(rows, [5], vals, 0.3)
    assert a == 5
