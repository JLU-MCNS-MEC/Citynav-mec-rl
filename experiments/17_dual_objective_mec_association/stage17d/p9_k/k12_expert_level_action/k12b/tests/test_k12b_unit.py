"""Fast unit tests for K12-B action mapping / mask / reward / network output dimensions.
Run with the project venv: python -m pytest tests/test_k12b_unit.py -q
"""
import math, sys
from pathlib import Path
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import k12b_common as kb
from k10_common import K10Reward, ref_k10a


def mk_table(types, feas, lat):
    return [{"node": i, "model_type": types[i], "feasible": bool(feas[i]),
             "latency": {"d_coll_ms": float(lat[i]), "d_up_ms": 10.0, "d_inf_ms": 5.0},
             "service_energy_j": 1.0, "coverage_valid": True, "deadline_valid": True,
             "energy_valid": True} for i in range(10)]


def test_expert_order_and_dynamic_mapping():
    assert list(kb.EXPERT_ORDER) == ["small", "medium", "ts", "tm", "large"]
    types = ["large", "small", "tm", "medium", "ts", "large", "small", "tm", "medium", "ts"]
    lat = [50, 70, 10, 20, 5, 40, 60, 30, 15, 25]
    m = kb.compute_expert_mapping(mk_table(types, [True] * 10, lat))
    # dynamic derivation must follow permuted model_type, not node numbers
    assert m["expert_to_mec"].tolist() == [6, 8, 4, 2, 5]
    assert m["feasible_expert_mask"].tolist() == [1, 1, 1, 1, 1]
    assert np.allclose(m["expert_min_latency_ms"], [60, 15, 5, 10, 40])


def test_single_feasible_and_two_feasible_min():
    types = list(kb.EXPERT_ORDER) * 2
    feas = [True, True, False, True, True, False, True, True, False, True]
    lat = [20, 50, 5, 30, 40, 1, 10, 25, 2, 35]
    m = kb.compute_expert_mapping(mk_table(types, feas, lat))
    # small: G1 feasible 20, G6 infeasible -> single feasible G1
    assert m["expert_to_mec"][0] == 0 and m["expert_min_latency_ms"][0] == 20.0
    # medium: G2 50, G7 10 -> two feasible pick G7
    assert m["expert_to_mec"][1] == 6 and m["expert_min_latency_ms"][1] == 10.0
    # ts: G3 infeasible, G8 25 -> single feasible G8
    assert m["expert_to_mec"][2] == 7 and m["expert_min_latency_ms"][2] == 25.0
    # tm: G4 30, G9 infeasible -> single feasible G4
    assert m["expert_to_mec"][3] == 3 and m["expert_min_latency_ms"][3] == 30.0
    # large: G5 40, G10 35 -> two feasible pick G10
    assert m["expert_to_mec"][4] == 9 and m["expert_min_latency_ms"][4] == 35.0


def test_exact_tie_lower_node_index_and_infeasible_expert():
    types = list(kb.EXPERT_ORDER) * 2
    lat = [10.0, 20.0, 30.0, 40.0, 50.0, 10.0, 15.0, 25.0, 35.0, 45.0]
    m = kb.compute_expert_mapping(mk_table(types, [True] * 10, lat))
    assert m["expert_to_mec"][0] == 0  # exact tie 10.0 -> lower node index G1 not G6
    feas = [False, True, False, True, True, False, True, False, True, False]
    m2 = kb.compute_expert_mapping(mk_table(types, feas, lat))
    assert m2["feasible_expert_mask"].tolist() == [0, 1, 0, 1, 1]
    assert m2["expert_to_mec"][0] == -1 and np.isnan(m2["expert_min_latency_ms"][0])


def test_all_infeasible_mask_empty_inherited_no_feasible():
    types = list(kb.EXPERT_ORDER) * 2
    m = kb.compute_expert_mapping(mk_table(types, [False] * 10, [10.0] * 10))
    assert m["feasible_expert_mask"].sum() == 0
    assert (m["expert_to_mec"] == -1).all()
    meta = {"feasible_expert_mask": m["feasible_expert_mask"], "expert_to_mec": m["expert_to_mec"],
            "feasible_mec_mask": m["feasible_mec_mask"].astype(np.float32), "model_types": types}
    assert not kb.next_state_has_feasible_k12b(meta)
    with pytest.raises(RuntimeError):
        kb.choose_mec_for_expert(meta, 0)
    r = K10Reward("K10-A"); r.begin_episode()
    out = r.step(0.0, 0, True, False)
    assert out == (0.0, 0.0, 0.0, 0.0)
    assert r.components(0.0, 0, False)["training_reward"] == 0.0
    assert K10Reward("K10-A").config_name == "K10-A"


def test_choose_mec_matches_expert_and_min():
    types = list(kb.EXPERT_ORDER) * 2
    lat = [20, 50, 5, 30, 40, 10, 60, 25, 35, 45]
    table = mk_table(types, [True] * 10, lat)
    m = kb.compute_expert_mapping(table)
    meta = {"feasible_expert_mask": m["feasible_expert_mask"], "expert_to_mec": m["expert_to_mec"],
            "feasible_mec_mask": m["feasible_mec_mask"].astype(np.float32), "model_types": types}
    for a in range(5):
        mec = kb.choose_mec_for_expert(meta, a)
        assert meta["model_types"][mec] == kb.EXPERT_ORDER[a]
        feas_nodes = [j for j in range(10) if meta["model_types"][j] == kb.EXPERT_ORDER[a] and meta["feasible_mec_mask"][j] > 0.5]
        assert lat[mec] == min(lat[j] for j in feas_nodes)


def test_reward_formula_identity_ref_k10a():
    r = K10Reward("K10-A")
    for succ in (False, True):
        for D, T in ((100.0, 1), (400.0, 4), (0.0, 0)):
            c = r.components(D, T, succ)
            assert abs(c["training_reward"] - ref_k10a(succ, D, T)) < 1e-12
    assert abs(ref_k10a(True, 400.0, 4) - (0.1 + 0.9 * (1 - 100.0 / 400.0))) < 1e-12
    assert ref_k10a(False, 0.0, 0) == 0.0


def test_network_output_dim_5_and_forward():
    torch = kb.torch
    cfg = {"hidden": 16, "lr_actor": 3e-4, "lr_dqn": 1e-4, "sac_alpha_init": 0.1}
    for algo in kb.ALGOS:
        ag = kb.make_agents_k12b(algo, "cpu", cfg, 159)
        s = torch.randn(3, 159)
        m = torch.ones(3, 5)
        if algo == "dqn":
            assert ag["q"](s).shape == (3, 5)
        elif algo == "ppo":
            logits, val = ag["ac"](s); assert logits.shape == (3, 5) and val.shape == (3,)
        elif algo == "sac":
            logits, _ = ag["ac"](s); assert logits.shape == (3, 5)
            assert ag["q1"](s).shape == (3, 5)
            assert ag["log_alpha"].shape == (1,)
        elif algo == "td3":
            assert ag["pi"](s)[0].shape == (3, 5) and ag["q1"](s).shape == (3, 5)
        elif algo == "ddpg":
            assert ag["pi"](s)[0].shape == (3, 5) and ag["q"](s).shape == (3, 5)
