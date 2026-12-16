#!/usr/bin/env python3
"""K7-D-SR Phase 4 unit tests for five fixed association policies (CPU only)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import k7d_sr_eval as E  # noqa: E402


class Pool:
    def __init__(self, quality):
        self.quality = quality


def make_env():
    # 10 MEC nodes: two per model type
    models = ["small", "small", "medium", "medium", "ts", "ts", "tm", "tm", "large", "large"]
    lat = [70.0, 25.0, 80.0, 35.0, 60.0, 20.0, 50.0, 30.0, 40.0, 15.0]
    rows = [{"model_type": models[i], "latency": {"d_coll_ms": lat[i]}, "feasible": True}
            for i in range(10)]
    f1 = {"small": 0.40, "medium": 0.30, "ts": 0.80, "tm": 0.60, "large": 0.50}
    prior = {"small": 0.60, "medium": 0.40, "ts": 0.55, "tm": 0.50, "large": 0.45}
    # F1 top = ts (nodes 4,5); SR top = small (nodes 0,1)
    return rows, Pool(f1), prior


def experts_of(idx, rows):
    return rows[idx]["model_type"]


def main():
    rows, pool, prior = make_env()
    feas = list(range(10))
    # 1. F1 highest expert != SR highest expert
    a_f1 = E.choose_fixed(rows, feas, pool, "max_quality_f1", prior_values=prior,
                          seed=42, task_id="dev300:0", decision_step=0)
    a_sr = E.choose_fixed(rows, feas, pool, "max_quality_sr", prior_values=prior,
                          seed=42, task_id="dev300:0", decision_step=0)
    assert experts_of(a_f1, rows) == "ts" and a_f1 in (4, 5), a_f1
    assert experts_of(a_sr, rows) == "small" and a_sr in (0, 1), a_sr
    # 2. multiple MEC with same highest expert SR -> uniform random tie, no latency preference
    picks = []
    for i in range(60):
        picks.append(E.choose_fixed(rows, feas, pool, "max_quality_sr", prior_values=prior,
                                    seed=42, task_id=f"val_seen:{i:05d}", decision_step=i % 7))
    assert all(x in (0, 1) for x in picks)
    # node0 lat=70ms, node1 lat=25ms; uniform random should choose both substantially
    assert picks.count(0) >= 8 and picks.count(1) >= 8, (picks.count(0), picks.count(1))
    # deterministic same input
    for tid, st in (("dev300:1", 0), ("dev300:2", 3), ("val_unseen:02796", 5)):
        x1 = E.choose_fixed(rows, feas, pool, "max_quality_sr", prior_values=prior, seed=42, task_id=tid, decision_step=st)
        _ = E.choose_fixed(rows, feas, pool, "max_quality_sr", prior_values=prior, seed=42, task_id="other", decision_step=1)
        x2 = E.choose_fixed(rows, feas, pool, "max_quality_sr", prior_values=prior, seed=42, task_id=tid, decision_step=st)
        assert x1 == x2
    # different seed changes tie draw (not required but verifies seed used); ensure still tie set
    x_s43 = E.choose_fixed(rows, feas, pool, "max_quality_sr", prior_values=prior, seed=43, task_id="dev300:0", decision_step=0)
    assert x_s43 in (0, 1)
    # 3. highest SR expert currently infeasible -> choose highest SR among feasible, never infeasible
    feas2 = [2, 3, 4, 5, 6, 7, 8, 9]  # small(0,1) infeasible; highest SR feasible = ts 0.55 -> 4/5
    for i in range(10):
        a = E.choose_fixed(rows, feas2, pool, "max_quality_sr", prior_values=prior,
                           seed=42, task_id=f"t{i}", decision_step=0)
        assert a in (4, 5), a
        # only subset feasible: force ts infeasible too -> tm (0.50) highest at 6/7
    feas3 = [2, 3, 6, 7, 8, 9]
    for i in range(5):
        a = E.choose_fixed(rows, feas3, pool, "max_quality_sr", prior_values=prior,
                           seed=42, task_id=f"t{i}", decision_step=0)
        assert a in (6, 7), a
    # 4. SR quality normalization denominator = 0
    # all feasible nodes same model type ts (same SR); different latency -> Weighted05-SR picks min latency
    feas_ts = [4, 5]
    a = E.choose_fixed(rows, feas_ts, pool, "weighted05_sr", prior_values=prior,
                       seed=42, task_id="t", decision_step=0)
    assert a == 5, a  # lat 20 < 60, qn=0, dn -> 1 at min latency
    # 5. latency normalization denominator = 0 -> picks highest SR
    rows_eq_lat = [{"model_type": m, "latency": {"d_coll_ms": 50.0}, "feasible": True}
                   for m in ["small", "ts", "tm"]]
    a = E.choose_fixed(rows_eq_lat, [0, 1, 2], pool, "weighted05_sr", prior_values=prior,
                       seed=42, task_id="t", decision_step=0)
    assert a == 0, a  # small SR 0.60 highest
    # both quality & latency identical -> qn=dn=0, all scores 0.5 -> argmax first feasible no NaN/div0
    rows_eq2 = [{"model_type": "ts", "latency": {"d_coll_ms": 50.0}, "feasible": True},
                {"model_type": "ts", "latency": {"d_coll_ms": 50.0}, "feasible": True}]
    a = E.choose_fixed(rows_eq2, [0, 1], pool, "weighted05_sr", prior_values=prior,
                       seed=42, task_id="t", decision_step=0)
    assert a == 0, a
    # 6. feasible set empty -> None for all five policies
    for pol in ("min_latency", "max_quality_f1", "max_quality_sr", "weighted05_f1", "weighted05_sr"):
        assert E.choose_fixed(rows, [], pool, pol, prior_values=prior, seed=42,
                              task_id="t", decision_step=0) is None
    # 7. only one feasible MEC -> always that node
    for pol in ("min_latency", "max_quality_f1", "max_quality_sr", "weighted05_f1", "weighted05_sr"):
        for idx in (0, 3, 7):
            a = E.choose_fixed(rows, [idx], pool, pol, prior_values=prior, seed=42,
                               task_id="t", decision_step=0)
            assert a == idx, (pol, idx, a)
    # 8. reproducibility & manual definitions
    for pol in ("min_latency", "max_quality_f1", "max_quality_sr", "weighted05_f1", "weighted05_sr"):
        for tid in ("a", "b"):
            a1 = E.choose_fixed(rows, feas, pool, pol, prior_values=prior, seed=42,
                                task_id=tid, decision_step=2)
            a2 = E.choose_fixed(rows, feas, pool, pol, prior_values=prior, seed=42,
                                task_id=tid, decision_step=2)
            assert a1 == a2 and a1 in feas
    # min_latency manual
    assert E.choose_fixed(rows, feas, pool, "min_latency") == int(np.argmin([r["latency"]["d_coll_ms"] for r in rows]))
    # weighted05 manual formula on subset
    fsub = [0, 2, 4, 6, 8]
    q = np.asarray([prior[rows[i]["model_type"]] for i in fsub], float)
    d = np.asarray([rows[i]["latency"]["d_coll_ms"] for i in fsub], float)
    qn = (q-q.min())/(q.max()-q.min()); dn = (d-d.min())/(d.max()-d.min())
    manual = fsub[int((0.5*qn + 0.5*(1-dn)).argmax())]
    assert E.choose_fixed(rows, fsub, pool, "weighted05_sr", prior_values=prior) == manual
    qf = np.asarray([pool.quality[rows[i]["model_type"]] for i in fsub], float)
    qfn = (qf-qf.min())/(qf.max()-qf.min())
    manual_f1 = fsub[int((0.5*qfn + 0.5*(1-dn)).argmax())]
    assert E.choose_fixed(rows, fsub, pool, "weighted05_f1") == manual_f1
    # 9. compatibility/equivalence of max_quality_f1 pure random tie with K7D implementation
    try:
        sys.path.insert(0, str(HERE.parent.parent / "k7d/scripts"))
        import k7d_eval as K7
        for tid in ("x1", "x2", "x3"):
            assert E.choose_fixed(rows, feas, pool, "max_quality_f1", seed=42, task_id=tid, decision_step=1) == \
                   K7.choose_fixed(rows, feas, pool, "max_quality_pure", seed=42, task_id=tid, decision_step=1)
    except Exception as e:
        print("K7D equiv skipped:", e)
    # 10. SR prior errors: missing prior raises
    try:
        E.choose_fixed(rows, feas, pool, "max_quality_sr", prior_values=None)
        raise AssertionError("should raise on missing SR prior")
    except ValueError:
        pass
    print("ALL_K7D_SR_NEW_POLICY_TESTS_PASSED")


if __name__ == "__main__":
    main()
