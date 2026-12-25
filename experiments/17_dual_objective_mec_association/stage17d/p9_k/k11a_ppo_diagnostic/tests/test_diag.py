#!/usr/bin/env python3
"""Unit tests for K11-A-PPO-Diagnostic offline logic."""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import diag_common as dc
from diag_traj_worker import seml_choose


def test_decomp_identity():
    # nonterminal increment
    for rl in [-0.3, 0.0, 0.2]:
        d = dc.decomp_step(False, False, 3, rl, 0.0)
        assert abs(0.1 * d["r_S"] + 0.9 * d["r_L"] - rl) < 1e-12
    # terminal success with T>0
    d = dc.decomp_step(True, True, 5, -0.25, 1.0)
    assert d["r_S"] == 1.0 and abs(d["r_L"] - (-0.25 / 0.9 + 1.0)) < 1e-12
    assert abs(0.1 * d["r_S"] + 0.9 * d["r_L"] - 0.75) < 1e-12
    # terminal failure T>0
    d = dc.decomp_step(True, False, 5, 0.1, 0.9)
    assert d["r_S"] == 0.0 and abs(d["r_L"] - (0.1 / 0.9 + 1.0)) < 1e-12
    assert abs(0.1 * d["r_S"] + 0.9 * d["r_L"] - 1.0) < 1e-12
    # zero-service terminal
    d = dc.decomp_step(True, False, 0, 0.0, 0.0)
    assert d["r_S"] == 0.0 and d["r_L"] == 0.0 and d["reconstructed_reward"] == 0.0


def test_k10_reward_decomposition_episode():
    r = dc.new_reward()
    r.begin_episode()
    # two services: d_coll values 150, 250 -> D=400, T=2, L=200
    ep = 0.0
    steps = []
    for i, D_cum in enumerate([150.0, 400.0]):
        done = (i == 1)
        rw, rl, term, c = r.step(D_cum, i + 1, done, done)
        ep += rw
        d = dc.decomp_step(done, done, i + 1, rl, term, rw)
        steps.append(d)
    GS = sum(x["r_S"] for x in steps); GL = sum(x["r_L"] for x in steps)
    assert abs(GS - 1.0) < 1e-12
    assert abs(GL - (1.0 - 200.0 / 400.0)) < 1e-12
    ref = dc.ref_k10a(True, 400.0, 2)
    assert abs(ep - ref) < 1e-12
    assert abs(0.1 * GS + 0.9 * GL - ref) < 1e-12


def test_zero_service_reward():
    r = dc.new_reward(); r.begin_episode()
    rw, rl, term, c = r.step(0.0, 0, True, False)
    assert rw == 0.0 and rl == 0.0 and term == 0.0
    d = dc.decomp_step(True, False, 0, rl, term, rw)
    assert d["reconstructed_reward"] == 0.0 and d["r_L"] == 0.0


def test_seml_choose_preserves_expert_and_picks_min():
    rows = []
    mtypes = ["small", "medium", "ts", "tm", "large", "small", "medium", "ts", "tm", "large"]
    lats = [120, 100, 150, 140, 130, 110, 90, 170, 135, 125]
    for i in range(10):
        rows.append({"model_type": mtypes[i], "feasible": True, "latency": {"d_coll_ms": float(lats[i])}})
    a, corr, mn, dmin = seml_choose(rows, 0)
    assert a == 5 and corr and dmin == 110.0 and rows[a]["model_type"] == rows[0]["model_type"]
    # tie preserves raw
    rows[5]["latency"]["d_coll_ms"] = 120.0
    a2, corr2, mn2, dmin2 = seml_choose(rows, 0)
    assert a2 == 0 and not corr2


def test_prior_choice_formulas():
    rows = [
        {"model_type": "small", "feasible": True, "latency": {"d_coll_ms": 100.0}},
        {"model_type": "ts", "feasible": True, "latency": {"d_coll_ms": 200.0}},
        {"model_type": "medium", "feasible": True, "latency": {"d_coll_ms": 250.0}},
        {"model_type": "large", "feasible": False, "latency": {"d_coll_ms": 10.0}},
    ]
    mask = np.asarray([1, 1, 1, 0], np.float32)
    qmap = {"small": 0.463333333333, "medium": 0.316666666667, "ts": 0.603333333333, "tm": 0.5, "large": 0.553333333333}
    aA, uA = dc.choose_prior(rows, mask, "A", qmap)
    assert aA == 0 and abs(uA - 0.75) < 1e-12
    aB, uB = dc.choose_prior(rows, mask, "B", qmap)
    # U_B small=0.1*.46333+0.9*.75=0.72133; ts=0.06033+0.9*.5=0.51033
    assert aB == 0 and abs(uB - (0.1 * qmap["small"] + 0.9 * (1 - 100 / 400))) < 1e-12


def test_candidate_physical_info():
    rows = []
    mtypes = ["small", "medium", "ts", "tm", "large", "small", "medium", "ts", "tm", "large"]
    lats = [120, 100, 150, 140, 130, 110, 90, 170, 135, 125]
    ens = [2.0 - 0.01 * i for i in range(10)]
    for i in range(10):
        rows.append({"model_type": mtypes[i], "feasible": True, "latency": {"d_coll_ms": float(lats[i])},
                     "service_energy_j": ens[i]})
    mask = np.ones(10, np.float32)
    info = dc.candidate_physical_info(rows, 0, mask)
    assert info["same_expert_comparable"] and info["same_expert_min_mec"] == 5
    assert abs(info["same_expert_regret_ms"] - 10.0) < 1e-12
    assert info["selected_is_dominated"] and abs(info["dominated_extra_latency_ms"] - 10.0) < 1e-12


def test_sample_probs():
    p = np.asarray([0.0, 0.2, 0.0, 0.8])
    assert dc.sample_probs(p, 0.0) == 1
    assert dc.sample_probs(p, 0.19) == 1
    assert dc.sample_probs(p, 0.21) == 3
    assert dc.sample_probs(p, 0.999) == 3
    assert dc.sample_probs(np.zeros(4), 0.5) is None


def test_snapshot_reward_roundtrip():
    r = dc.new_reward(); r.begin_episode(); r.step(100.0, 1, False, False)
    snap = dc.snapshot_reward(r)
    r.step(150.0, 2, False, False)
    dc.restore_reward(r, snap)
    assert abs(r.d_prev - 100.0) < 1e-12 and r.t_prev == 1 and abs(r.c_prev - 0.25) < 1e-12
    assert not r.done_seen
