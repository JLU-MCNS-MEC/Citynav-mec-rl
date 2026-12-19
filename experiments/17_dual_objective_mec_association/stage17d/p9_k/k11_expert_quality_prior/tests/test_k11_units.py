#!/usr/bin/env python3
"""K11 unit tests: state assembly/slices, dimensions, frozen prior, reward
identity/zero-service boundary, checkpoint loading safety, audit artifacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import k11_common as kc  # noqa: E402
from k10_common import K10Reward, K10Replay, ref_k10a, D_REF_MS, K10_ALPHA, K10_BETA  # noqa: E402
from k10_ext_common import K10PpoBuffer  # noqa: E402
import train17c as base  # noqa: E402
from updates_p9 import make_agents_p9  # noqa: E402
import train_p9k11 as tr  # noqa: E402


def test_expert_tables_frozen_order_and_shas():
    qt = kc.load_expert_quality_tables()
    assert qt["order"] == ["small", "medium", "ts", "tm", "large"]
    assert qt["prior_raw"]["frozen"] is True
    assert qt["prior_raw"]["no_val_seen_or_val_unseen_used"] is True
    assert np.allclose(qt["q_sr"], [139 / 300, 95 / 300, 181 / 300, 150 / 300, 166 / 300], atol=1e-6)
    assert np.allclose(qt["q_f1"], [0.6132454103678778, 0.5994739901581578, 0.6459113914100157,
                                    0.6421292805855306, 0.6394591636780703], atol=1e-6)
    for k, v in qt["expert_checks"].items():
        assert v["checkpoint_sha256"] == qt["prior_raw"]["experts"][k]["checkpoint_sha256"]


def test_assemble_state_slices_and_dims():
    qt = kc.load_expert_quality_tables()
    q_sr, q_f1 = qt["q_sr"], qt["q_f1"]
    base154 = np.linspace(-1, 1, 154).astype(np.float32)
    sA = kc.assemble_state_k11(base154, q_sr, q_f1, "K10-A")
    s11a = kc.assemble_state_k11(base154, q_sr, q_f1, "K11-A")
    s11b = kc.assemble_state_k11(base154, q_sr, q_f1, "K11-B")
    assert kc.state_dim_for("K10-A") == 159 and kc.state_dim_for("K11-A") == 159 and kc.state_dim_for("K11-B") == 164
    assert sA.shape == (159,) and s11a.shape == (159,) and s11b.shape == (164,)
    assert np.array_equal(sA[:154], base154) and np.array_equal(sA[154:], q_f1)
    assert np.array_equal(s11a[:154], base154) and np.array_equal(s11a[154:], q_sr)
    assert np.array_equal(s11b[:159], sA)
    assert np.array_equal(s11b[159:], q_sr)
    assert np.array_equal(s11a[:154], sA[:154])
    assert not np.array_equal(q_f1, q_sr)
    # Macro-F1 stays in K11-B, absent in K11-A replacement.
    assert np.array_equal(s11b[154:159], q_f1)


def test_layout_covers_every_index_and_quality_groups():
    for v, dim in [("K10-A", 159), ("K11-A", 159), ("K11-B", 164)]:
        groups = sorted(kc.state_layout(v), key=lambda g: g["start"])
        pos = 0
        for g in groups:
            assert g["start"] == pos and g["end"] - g["start"] == g["dim"]
            pos = g["end"]
        assert pos == dim
    rows = list(__import__("csv").DictReader(open(kc.K11_ROOT / "data/k11_state_dimension_table.csv")))
    assert len(rows) == 164
    assert [int(r["index"]) for r in rows] == list(range(164))


def test_reward_identical_and_zero_service_boundary():
    r = kc.make_k11_reward()
    ref = K10Reward("K10-A", K10_ALPHA, K10_BETA, 0.0, D_REF_MS, window=100, prior=20.0)
    assert (r.config_name, r.alpha, r.beta, r.lambda_hist, r.d_ref, r.window, r.prior) == \
           (ref.config_name, ref.alpha, ref.beta, ref.lambda_hist, ref.d_ref, ref.window, ref.prior)
    # zero-service terminal must be exactly zero with no 0.9 terminal bonus
    r.begin_episode()
    rstep, rlat, rterm, cnew = r.step(0.0, 0, True, False)
    assert rstep == 0.0 and rlat == 0.0 and rterm == 0.0 and cnew == 0.0
    # success and failure trajectories telescope to ref_k10a
    for S, D, T in [(True, 120.0, 2), (False, 500.0, 4), (True, 800.0, 1)]:
        rr = kc.make_k11_reward(); rr.begin_episode()
        total = 0.0
        for t in range(1, T + 1):
            last = (t == T)
            ri, _, _, _ = rr.step(D * t / T, t, last, S if last else False)
            total += ri
        assert abs(total - ref_k10a(S, D, T)) < 1e-12
    r2 = kc.make_k11_reward(); r2.begin_episode()
    comp = r2.components(100.0, 0, False)
    assert comp["training_reward"] == 0.0 and comp["terminal_reward_component"] == 0.0


def test_network_replay_ppo_dims_164():
    cfg = base.resolve_config({"episodes": 5000, "seed": 42, "eval_every": 500}, kc.TRAIN_CONFIG)
    cfg.update({"ppo_minibatch": 128, "ppo_entropy": 0.001, "ppo_target_kl": 0.02, "ppo_gae_lambda": 0.99,
                "target_sync_steps": 200, "update_every": 4, "policy_delay": 2})
    for algo in ("dqn", "ddpg", "ppo"):
        ag = make_agents_p9(algo, "cpu", cfg, 164)
        s = torch.zeros(2, 164)
        if algo == "dqn":
            assert ag["q"](s).shape == (2, 10)
        elif algo == "ddpg":
            assert ag["q"](s).shape == (2, 10) and ag["pi"](s)[0].shape == (2, 10)
        else:
            logits, val = ag["ac"](s)
            assert logits.shape == (2, 10) and val.shape == (2,)
    rp = K10Replay(164, base.N_ACT, 8, 42)
    rp.add_transition(np.zeros(164, np.float32), np.ones(10, np.float32), 0, np.zeros(164, np.float32),
                      np.ones(10, np.float32), False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, denominator=D_REF_MS)
    assert rp.s.shape == (8, 164) and rp.sample(2)[0].shape == (2, 164)
    pb = K10PpoBuffer("K10-A", K10_ALPHA, K10_BETA, 0.0, D_REF_MS)
    pb.add(np.zeros(164, np.float32), np.ones(10, np.float32), 0, 0.0, 0.0, 0.0, 0.0, True,
           0.0, -1.0, 0.0, np.zeros(164, np.float32), np.ones(10, np.float32))
    assert pb.rows[0][0].shape == (164,)


def test_checkpoint_loading_refuses_k10_and_other_variant(tmp_path):
    bad = tmp_path / "k10.pt"
    torch.save({"k10": True, "k11": False, "k11_variant": "K10-A", "algorithm": "dqn",
                "state_dim": 159, "state_mode": "pred", "policy": {}, "optimizers": {}}, bad)
    with pytest.raises(SystemExit):
        tr.load_ckpt(str(bad), "dqn", "K11-A", {}, 159)
    other = tmp_path / "k11b.pt"
    torch.save({"k10": False, "k11": True, "k11_variant": "K11-B", "algorithm": "ddpg",
                "state_dim": 164, "state_mode": "pred", "policy": {}, "optimizers": {}}, other)
    with pytest.raises(SystemExit):
        tr.load_ckpt(str(other), "ddpg", "K11-A", {}, 159)
    ok = tmp_path / "k11a.pt"
    torch.save({"k10": False, "k11": True, "k11_variant": "K11-A", "algorithm": "dqn",
                "state_dim": 159, "state_mode": "pred", "policy": {}, "optimizers": {}}, ok)
    ck = tr.load_ckpt(str(ok), "dqn", "K11-A", {}, 159)
    assert ck["k11_variant"] == "K11-A"


def test_pretrain_audit_artifacts_pass():
    audit = json.loads((ROOT / "data/k11_pretrain_audit.json").read_text())
    assert audit["audit_pass"] is True
    assert audit["trajectory_audit"]["K10A_state_exactly_equals_original_k_common_build_state"] is True
    assert audit["trajectory_audit"]["slices_exact"] is True
    assert audit["trajectory_audit"]["all_variants_same_outcomes_and_rewards"] is True
    assert all(audit["predictor_sha_match_expected"].values())
    assert audit["checkpoint_safety"]["k10_rejected"] is True
    assert audit["task_overlap"]["dev300_vs_val_seen_episode_id_overlap"] == 0
    assert audit["task_overlap"]["dev300_vs_val_seen_coord_overlap"] == 0
    assert audit["task_overlap"]["dev300_vs_train1000_map_index_overlap"] == 0
