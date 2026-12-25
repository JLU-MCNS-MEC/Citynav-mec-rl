#!/usr/bin/env python3
"""Correctness unit tests for K11-A PPO improvements A/B/C (CPU synthetic + formulas)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
import imp_common as ic


def _synthetic_rows(variant, n=12, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        done = (i == n - 1) or (i % 5 == 4)
        succ = bool(done and (i % 10 == 4))
        rs = 1.0 if succ else 0.0
        rl = float(rng.normal(0.0, 0.005))
        rl_raw = rl
        if done:
            # terminal reward = r_latency + terminal_comp (T>0)
            tc = ic.BETA + ic.ALPHA * (1.0 if succ else 0.0)
            r = rl_raw + tc
            rl_unw = rl_raw / ic.BETA + 1.0
        else:
            tc = 0.0
            r = rl_raw
            rl_unw = rl_raw / ic.BETA
        rs_val = 1.0 if (done and succ) else 0.0
        assert abs(r - (ic.ALPHA * rs_val + ic.BETA * rl_unw)) < 1e-9
        s = rng.normal(size=ic.STATE_DIM).astype(np.float32)
        m = np.ones(ic.N_ACT, np.float32)
        s2 = rng.normal(size=ic.STATE_DIM).astype(np.float32)
        lats = rng.uniform(50, 250, size=ic.N_ACT)
        ens = rng.uniform(1, 20, size=ic.N_ACT)
        mts = np.asarray([i % 5 for i in range(ic.N_ACT)], np.int64)
        pv, pw, _ = ic.build_physical_pairs(lats, ens, mts, m > 0.5)
        prior_u, prior_logits, prior_action = ic.compute_prior_B(lats, mts, m > 0.5, np.linspace(0.4, 0.7, 5))
        row = {
            "s": s, "m": m, "a": int(rng.integers(0, 10)), "reward": float(r),
            "terminal": bool(done), "success": bool(succ),
            "r_latency": float(rl_raw), "terminal_comp": float(tc),
            "delay_ms": float(lats[0]), "d_cum_ms": 100.0, "n_service": i + 1,
            "denominator": ic.D_REF, "logp": float(rng.uniform(-2.5, -2.0)),
            "val": float(rng.uniform(0.8, 1.0)), "s2": s2, "m2": m,
            "pair_valid": pv, "pair_weight": pw, "cand_latency": lats,
            "cand_energy": ens, "expert_idx": mts, "feasible": m,
            "prior_logits": prior_logits, "prior_u": prior_u, "prior_action": int(prior_action),
            "r_s": float(rs_val), "r_l": float(rl_unw),
            "val_s": float(rng.uniform(0.2, 0.6)), "val_l": float(rng.uniform(0.8, 1.0)),
        }
        rows.append(row)
    return rows


def test_physical_pairs_and_loss_direction():
    lats = np.asarray([100.0, 120.0, 100.0, 80.0, 90.0, 200.0, 210.0, 100.0, 100.0, 150.0])
    ens = np.asarray([5.0] * 10)
    mts = np.asarray([0, 0, 1, 1, 1, 2, 2, 0, 0, 3])
    fm = np.ones(10, bool)
    pv, pw, cnt = ic.build_physical_pairs(lats, ens, mts, fm)
    # expert0: node0 (100) dominates node1 (120), node7/8 (100) tie cannot dominate strictly; node1 dominated by 0,7,8
    # expert1: node3(80) dominates 2(100),4(90); node4(90) dominates 2(100)
    # expert2: node5(200) dominates 6(210)
    assert cnt > 0
    assert np.all(pw[pv > 0.5] > 0)
    # only same expert pairs
    for k in range(len(pv)):
        if pv[k] > 0.5:
            assert mts[ic.PAIR_I[k]] == mts[ic.PAIR_J[k]]
    # gradient direction: decreasing loss increases dominator logits
    z = torch.zeros(2, 10, requires_grad=True)
    pv_t = torch.as_tensor(pv[None].repeat(2, 0), dtype=torch.float32)
    pw_t = torch.as_tensor(pw[None].repeat(2, 0), dtype=torch.float32)
    diff = z[:, ic.PAIR_J] - z[:, ic.PAIR_I]
    terms = torch.where(pv_t > 0.5, pw_t * F.softplus(diff), torch.zeros_like(diff))
    cnt_t = pv_t.sum(1)
    loss = (terms.sum(1) / cnt_t.clamp(min=1)).mean()
    loss.backward()
    # sum grad over dominators should be negative (grad descent raises logits)
    assert z.grad is not None
    dom_sum = sum(float(z.grad[0, i]) for i in range(10) if mts[i] in (0, 1, 2) and any(
        pv[k] > 0.5 and ic.PAIR_I[k] == i for k in range(len(pv))))
    assert dom_sum < 0


def test_prior_B_zero_residual_init_and_deterministic_policy():
    torch.manual_seed(42)
    ag = ic.make_agent("B", "cpu")
    ac = ag["ac"]
    assert float(ac.pi.weight.abs().max()) == 0.0
    assert float(ac.pi.bias.abs().max()) == 0.0
    # random backbone/critic not zero
    assert float(ac.body[0].weight.abs().max()) > 0
    lats = np.asarray([90, 200, 120, 80, 150, 100, 250, 60, 130, 110], float)
    mts = np.asarray([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    fm = np.ones(10, bool)
    q64 = np.asarray([0.5, 0.55, 0.6, 0.65, 0.7], float)
    u, prior_logits, prior_action = ic.compute_prior_B(lats, mts, fm, q64)
    ens = np.full(10, 5.0)
    a, logp, val, extras = ic.policy_step("B", ag, np.zeros(ic.STATE_DIM, np.float32), {"feasible_mec_mask": fm.astype(np.float32)},
                                          lats, ens, mts, fm, q64, "cpu", explore=False)
    assert a == int(np.argmax(u[fm]))
    assert extras["residual_logit_norm"] == 0.0
    # masked softmax equivalence to prior prob
    prior_p = torch.softmax(torch.as_tensor(prior_logits), -1).detach().numpy()
    assert np.allclose(extras["probs_np"], prior_p, atol=1e-6)


def test_reward_decomposition_identity_and_buffer():
    rows = _synthetic_rows("C")
    buf = ic.ImpPpoBuffer("C")
    for r in rows:
        buf.add(r)
    aud = buf.audit()
    assert aud["pass"], aud
    assert aud["max_abs_decomp_identity_diff"] <= 1e-9


def test_ppo_update_variants_cpu():
    torch.set_num_threads(2)
    for variant in ("A", "B", "C"):
        torch.manual_seed(2)
        ag = ic.make_agent(variant, "cpu")
        buf = ic.ImpPpoBuffer(variant)
        for r in _synthetic_rows(variant, n=16, seed=11):
            buf.add(r)
        cfg = {"ppo_minibatch": 8, "ppo_epochs": 2, "ppo_clip": 0.2,
               "ppo_entropy": 0.001, "ppo_target_kl": 0.02, "gradient_clip": 1.0,
               "value_loss_coef": 0.5}
        out = ic.ppo_update_imp(ag, buf, "cpu", cfg, variant, episode=1, update_idx=1)
        assert len(buf) == 0
        assert "loss_pi" in out and "grad_pi" in out
        if variant == "A":
            assert "physical_ranking_loss" in out
            assert "auxiliary_gradient_norm" in out
            assert "policy_gradient_norm" in out
        if variant == "B":
            assert "prior_policy_entropy" in out
            assert "fused_policy_entropy" in out
            assert "kl_fused_prior" in out
        if variant == "C":
            assert out["reward_decomposition_error"] <= 1e-6
            assert out["gae_identity_error"] <= 1e-6
            assert out["return_identity_error"] <= 1e-6
            assert out["combined_value_loss"] >= 0


def test_checkpoint_dual_critic_keys_and_restore(tmp_path):
    for v in ("A", "B", "C"):
        ag = ic.make_agent(v, "cpu")
        if v == "B":
            assert ic.model_parameter_count(v) == 109579
        if v == "C":
            assert ic.model_parameter_count(v) == 109579 + 257
        buf = ic.ImpPpoBuffer(v)
        for r in _synthetic_rows(v, n=4, seed=3):
            buf.add(r)
        rs = {"torch": torch.get_rng_state(), "cuda": [], "numpy": np.random.get_state(), "python": __import__("random").getstate()}
        ck = tmp_path / f"{v}.pt"
        ic.save_checkpoint(ck, v, ag, {"lr_actor": 3e-4}, 3, 12, 1, rs, buf, [1, 0], {}, {}, {})
        ck2, ag2 = ic.load_policy_for_eval(ck, v, "cpu")
        assert ck2["variant_key"] == v
        if v == "C":
            ks = list(ck2["policy"]["ac"].keys())
            assert any(k.startswith("v_s.") for k in ks) and any(k.startswith("v_l.") for k in ks)
        buf2 = ic.ImpPpoBuffer(v)
        buf2.load_state_dict(ck2["ppo_buf"])
        assert len(buf2) == 4



def test_all_variants_policy_probabilities_and_feasibility():
    rng = np.random.default_rng(123)
    lats = rng.uniform(60, 300, 10)
    ens = rng.uniform(1, 10, 10)
    mts = np.asarray([0, 1, 2, 3, 4, 0, 1, 2, 3, 4], np.int64)
    fm = np.asarray([1, 0, 1, 1, 0, 1, 1, 0, 1, 1], bool)
    s = rng.normal(size=ic.STATE_DIM).astype(np.float32)
    q64 = np.asarray([0.4, 0.5, 0.6, 0.65, 0.7], float)
    for v in ("A", "B", "C"):
        torch.manual_seed(5)
        ag = ic.make_agent(v, "cpu")
        a, logp, val, extras = ic.policy_step(v, ag, s, {"feasible_mec_mask": fm.astype(np.float32)},
                                              lats, ens, mts, fm, q64, "cpu", explore=True)
        p = extras["probs_np"]
        assert abs(float(p.sum()) - 1.0) < 1e-6
        assert np.all(p[~fm] == 0.0)
        assert np.all(p[fm] >= 0.0)
        assert bool(fm[a])
        assert math.isfinite(logp) and math.isfinite(val)
        # deterministic iteration must stay feasible and valid
        a2, logp2, val2, extras2 = ic.policy_step(v, ag, s, {"feasible_mec_mask": fm.astype(np.float32)},
                                                 lats, ens, mts, fm, q64, "cpu", explore=False)
        assert bool(fm[a2]) and logp2 is None
        p2 = extras2["probs_np"]
        assert abs(float(p2.sum()) - 1.0) < 1e-6 and np.all(p2[~fm] == 0.0)


def test_empty_mask_returns_none():
    lats = np.ones(10); ens = np.ones(10); mts = np.arange(10) % 5; fm = np.zeros(10, bool)
    s = np.zeros(ic.STATE_DIM, np.float32)
    for v in ("A", "B", "C"):
        ag = ic.make_agent(v, "cpu")
        a, logp, val, extras = ic.policy_step(v, ag, s, {"feasible_mec_mask": fm.astype(np.float32)},
                                              lats, ens, mts, fm, np.ones(5) * 0.5, "cpu", explore=True)
        assert a is None


if __name__ == "__main__":
    import tempfile
    test_physical_pairs_and_loss_direction()
    test_prior_B_zero_residual_init_and_deterministic_policy()
    test_reward_decomposition_identity_and_buffer()
    test_ppo_update_variants_cpu()
    test_all_variants_policy_probabilities_and_feasibility()
    test_empty_mask_returns_none()
    with tempfile.TemporaryDirectory() as d:
        test_checkpoint_dual_critic_keys_and_restore(Path(d))
    print("ALL TESTS PASSED")
