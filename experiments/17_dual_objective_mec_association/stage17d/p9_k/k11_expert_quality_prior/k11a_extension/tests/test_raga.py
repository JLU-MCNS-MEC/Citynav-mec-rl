#!/usr/bin/env python3
"""Unit tests for RAGA exact rule and same-state Weighted01 counterfactual."""
import math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import ext_common as ec

Q = {"small": 0.4633333384990692, "medium": 0.3166666626930237, "ts": 0.6033333539962769,
     "tm": 0.5, "large": 0.5533333420753479}
# expected frozen prior counts 139/300,95/300,181/300,150/300,166/300
EXPECTED = {"small": 139/300, "medium": 95/300, "ts": 181/300, "tm": 150/300, "large": 166/300}


def mk(pairs):
    return [{"model_type": mt, "latency": {"d_coll_ms": float(d)}, "feasible": True} for mt, d in pairs]


def check(name, rows, feas, expected_action, expected_mismatch=None):
    a, st = ec.choose_raga(rows, feas, Q)
    w, _ = ec.choose_weighted01_counterfactual(rows, feas, Q)
    assert a == expected_action, f"{name}: got {a}, expected {expected_action}, st={st}"
    if expected_mismatch is not None:
        assert int(w != a) == expected_mismatch, f"{name}: mismatch {w}!={a}"
    return a, st, w


def test_prior_matches_expected_counts():
    for k, v in EXPECTED.items():
        assert abs(Q[k] - v) < 1e-7, (k, Q[k], v)


def test_equal_quality_diff_latency_picks_lower_latency():
    rows = mk([("ts", 120.0), ("ts", 90.0), ("ts", 110.0)])
    a, st, w = check("equal_q_diff_d", rows, [0, 1, 2], 1)
    assert rows[a]["latency"]["d_coll_ms"] == 90.0


def test_equal_latency_diff_quality_picks_higher_quality():
    rows = mk([("medium", 100.0), ("ts", 100.0), ("small", 100.0)])
    a, st, w = check("equal_d_diff_q", rows, [0, 1, 2], 1)
    assert rows[a]["model_type"] == "ts"


def test_high_quality_high_latency_vs_low_quality_low_latency():
    qh, ql = Q["ts"], Q["medium"]  # diff 0.286666...
    delta = 400.0 * (0.1 / 0.9) * (qh - ql)  # 12.7407 ms threshold
    rows = mk([("ts", 100.0 + delta * 0.5), ("medium", 100.0)])
    a, _, _ = check("high_q_slightly_slower", rows, [0, 1], 0)
    rows2 = mk([("ts", 100.0 + delta * 1.5), ("medium", 100.0)])
    a2, _, _ = check("high_q_much_slower", rows2, [0, 1], 1)


def test_small_quality_spread_and_small_latency_spread_raw_not_normalized():
    # quality spread tiny, latency spread tiny: RAGA uses raw magnitudes, so
    # it should be dominated by latency because beta=0.9 & d/400 vs alpha=0.1 & dq.
    rows = mk([("ts", 100.0), ("ts", 100.001), ("tm", 100.002)])
    # raw Q: ts=.6033 > tm=.5; d: 100<100.001<100.002
    # U(ts,100)=.1*.6033+.9*(1-100/400)=.73533; U(tm,100.002)=.05+.9*(1-.250005)=.7249955 -> picks ts
    a, _, _ = check("tiny_spreads", rows, [0, 1, 2], 0)
    # same candidate set under dynamic minmax Weighted01: q_norm ts=1, tm=0; d_norm ts=0, d tm=1 -> likely also ts
    # make dm tiny but tm latency lower by tiny amount -> raw RAGA may pick tm if delta_d>threshold? tiny 0.001 not
    rows2 = mk([("ts", 100.002), ("tm", 100.0)])
    # qdiff=.10333 -> threshold=4.5926ms; 0.002<4.59 -> RAGA picks ts (high q), while Weighted01 with qnorm=1 vs0 and dnorm=1 vs0:
    # U_w01(ts)=.1*1+.9*(1-0)=1.0 ; U_w01(tm)=.1*0+.9*(1-1)=0.0 -> also ts. construct opposite:
    rows3 = mk([("ts", 100.0), ("tm", 100.05)])
    # threshold 4.5926ms; 0.05<4.59 -> RAGA picks ts; Weighted01: ts dnorm=0,qnorm=1 => .1 ; tm dnorm=1,qnorm=0 => 0 -> ts
    # tiny spreads let minmax exaggerate, so test a case where RAGA picks ts but Weighted01 picks tm:
    rows4 = mk([("ts", 100.0), ("tm", 104.0)])
    # threshold 4.5926ms; 4.0 < 4.59 -> RAGA ts; Weighted01: ts qn=1,dn=0 -> .1 ; tm qn=0,dn=1 -> 0 -> ts too.
    # choose delta between 4.59 and... Weighted01 always picks high q when max q and min d are same candidate.
    rows5 = mk([("ts", 104.7), ("tm", 100.0)])
    # threshold 4.5926; 4.7 > threshold -> RAGA picks tm (low latency). Weighted01: ts qn=1,dn=1 -> .1; tm qn=0,dn=0 -> .9 -> tm too.
    # Weighted01 differs when q max candidate is mid-d and d min candidate is low-q; RAGA can prefer max-q because raw q range small.
    rows6 = mk([("ts", 100.5), ("small", 100.0), ("medium", 100.0)])
    # RAGA: ts utility=.06033+.9*(1-.25125)=.73421; small: .04633+.9*(1-.25)=.72133 -> ts wins.
    # W01: q values ts .6033, small .4633, med .3167 => qn ts=1, small=.48, med=0; d: min .100 for small/med, ts 100.5 -> dn ts=1, others0.
    # W01 ts=.1; small=.1*.48+.9=.948; med=.9 -> picks small. RAGA picks ts; mismatch.
    a6, st6, w6 = check("tiny_q_vs_minmax_divergence", rows6, [0, 1, 2], 0, expected_mismatch=1)
    assert int(st6["mismatch_weighted01"]) == 1 and w6 == 1


def test_analytic_delta_d_threshold_0p2():
    # two experts with quality difference exactly 0.2 (use arbitrary prior values)
    Q2 = dict(Q); Q2["high"] = 0.8; Q2["low"] = 0.6
    delta_d = 400.0 * (0.1 / 0.9) * 0.2
    assert abs(delta_d - 8.88888888888889) < 1e-9
    below = delta_d * 0.99
    above = delta_d * 1.01
    rows_b = [{"model_type": "high", "latency": {"d_coll_ms": 100.0 + below}, "feasible": True},
              {"model_type": "low", "latency": {"d_coll_ms": 100.0}, "feasible": True}]
    a_b, _ = ec.choose_raga(rows_b, [0, 1], Q2)
    assert a_b == 0, "below threshold must prefer higher-quality expert"
    rows_a = [{"model_type": "high", "latency": {"d_coll_ms": 100.0 + above}, "feasible": True},
              {"model_type": "low", "latency": {"d_coll_ms": 100.0}, "feasible": True}]
    a_a, _ = ec.choose_raga(rows_a, [0, 1], Q2)
    assert a_a == 1, "above threshold must prefer lower-latency expert"


def test_single_feasible():
    rows = mk([("ts", 100.0), ("medium", 50.0), ("large", 150.0)])
    a, st, _ = check("single_feasible", rows, [2], 2)
    assert st["single_feasible"] == 1


def test_no_feasible():
    rows = mk([("ts", 100.0), ("medium", 50.0)])
    a, st = ec.choose_raga(rows, [], Q)
    assert a is None and st["no_feasible"] == 1


def test_exact_tie_utility_takes_first_feasible():
    # identical U: same expert and same latency; first feasible candidate in env order
    rows = mk([("medium", 100.0), ("medium", 100.0), ("medium", 100.0)])
    a, st, _ = check("exact_tie", rows, [2, 0, 1], 2)
    assert st["tie_utility"] == 3
    # different expert/latency producing exact same utility analytically:
    # U(ts, 100) vs U(medium, d2): .1*.603333.. + .9*(.75) = .1*.316666.. + .9*(1-d2/400)
    # solve d2 = 100 + 400*(0.1/0.9)*(Qts-Qmed) = 112.74074074074075
    qts, qmed = Q["ts"], Q["medium"]
    d2 = 100.0 + 400.0 * (0.1 / 0.9) * (qts - qmed)
    rows2 = mk([("ts", 100.0), ("medium", d2)])
    # analytical boundary: due to binary float rounding the utility difference is ~1e-16;
    # first-candidate argmax must still keep candidate 0 (no secondary delay/quality sort).
    a2, st2, _ = check("analytic_tie", rows2, [0, 1], 0)
    assert st2["tie_utility"] in (1, 2)


def test_matches_weighted01_different_choice_case():
    # candidate set where RAGA and Weighted01 diverge (from previous: max-q slightly slower)
    rows = mk([("ts", 100.5), ("small", 100.0), ("medium", 100.0)])
    check("raga_vs_weighted01_diff", rows, [0, 1, 2], 0, expected_mismatch=1)
