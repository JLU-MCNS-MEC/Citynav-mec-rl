#!/usr/bin/env python3
"""Determinism/tie/feasibility tests for K7-D fixed policies (no GPU needed)."""
from __future__ import annotations
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import k7d_eval as E  # noqa: E402


class Pool:
    def __init__(self, quality):
        self.quality = quality


def make_case():
    # 10 MEC candidates; feasibility subset; top quality shared by 3 nodes
    quality = {"small": 0.50, "medium": 0.60, "ts": 0.80, "tm": 0.90, "large": 0.70}
    types = ["small", "medium", "ts", "tm", "large", "tm", "tm", "ts", "large", "small"]
    lat = [100.0, 80.0, 60.0, 50.0, 70.0, 40.0, 90.0, 55.0, 65.0, 110.0]
    rows = [{"model_type": types[i], "latency": {"d_coll_ms": lat[i]}, "feasible": True}
            for i in range(10)]
    pool = Pool(quality)
    feas = list(range(10))
    return rows, feas, pool


def main():
    rows, feas, pool = make_case()
    # max quality = 0.90: nodes 3,5,6 (all tm). latency tie-break old selects node5 (40ms) always.
    assert E.choose_fixed(rows, feas, pool, "max_quality") == 5
    # pure: deterministic same key; choices in tie set; no latency tie-break
    choices = {}
    for tid in ["val_seen:00001", "val_seen:00002", "val_unseen:02796", "dev300:00003"]:
        for step in range(5):
            a1 = E.choose_fixed(rows, feas, pool, "max_quality_pure", seed=42,
                                task_id=tid, decision_step=step)
            a2 = E.choose_fixed(rows, feas, pool, "max_quality_pure", seed=42,
                                task_id=tid, decision_step=step)
            assert a1 == a2 and a1 in (3, 5, 6), (tid, step, a1)
            choices[(tid, step)] = a1
    # task/order independence: call other tasks in between
    _ = E.choose_fixed(rows, feas, pool, "max_quality_pure", seed=42,
                       task_id="other:task", decision_step=3)
    for (tid, step), a in list(choices.items())[:6]:
        assert E.choose_fixed(rows, feas, pool, "max_quality_pure", seed=42,
                              task_id=tid, decision_step=step) == a
    # pure must sometimes choose non-min latency among ties, unlike legacy
    assert any(a in (3, 6) for a in choices.values()), "pure tie never deviated from latency min"
    # feasibility: remove nodes 3/5/6 -> only feasible max quality tie changed; ensure returns feasible
    feas2 = [0, 1, 2, 7, 8, 9]
    for tid in ["t1", "t2"]:
        a = E.choose_fixed(rows, feas2, pool, "max_quality_pure", seed=42,
                           task_id=tid, decision_step=0)
        assert a in feas2 and a in (2, 7), a  # ts quality .80 max
    # no feasible -> None
    assert E.choose_fixed(rows, [], pool, "max_quality_pure", seed=42, task_id="x", decision_step=0) is None
    # min_latency unchanged
    assert E.choose_fixed(rows, feas, pool, "min_latency") == 5  # 40ms
    # weighted05 equal q & d -> no div0/NaN, returns feasible argmax
    rows_eq = [{"model_type": "ts", "latency": {"d_coll_ms": 10.0}, "feasible": True},
               {"model_type": "ts", "latency": {"d_coll_ms": 10.0}, "feasible": True}]
    a = E.choose_fixed(rows_eq, [0, 1], pool, "weighted05")
    assert a in (0, 1)
    print("ALL_MAXQ_PURE_TIETEST_PASSED", len(choices))


if __name__ == "__main__":
    main()
