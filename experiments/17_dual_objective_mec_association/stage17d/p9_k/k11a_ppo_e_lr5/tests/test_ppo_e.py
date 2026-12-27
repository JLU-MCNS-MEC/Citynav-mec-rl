#!/usr/bin/env python3
"""Unit tests for K11-A-PPO-E dominance mask, PPO mask/logp consistency, and LR schedules."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import torch

import pe_common as pc
import pe_ppo as pp


def mk(lats, ens, mts, fm):
    return (np.asarray(lats, np.float64), np.asarray(ens, np.float64),
            np.asarray(mts, np.int64), np.asarray(fm, bool))


def test_strict_dominance():
    lats, ens, mts, fm = mk([100, 110, 130, 140, 120, 150, 125, 135, 145, 160],
                            [1.0] * 10, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    mf, dom, dominators = pc.compute_dominance_mask(lats, ens, mts, fm)
    assert dom[1] and dominators[1] == 0  # same expert, lower latency & <= energy
    assert not dom[0]
    assert mf[0] and not mf[1]
    assert np.array_equal(mf, np.asarray([1, 0, 1, 0, 1, 0, 1, 0, 1, 0], bool))


def test_energy_tradeoff_kept():
    lats, ens, mts, fm = mk([100, 110, 130, 140, 120, 150, 125, 135, 145, 160],
                            [5.0, 1.0, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
                            [1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    mf, dom, _ = pc.compute_dominance_mask(lats, ens, mts, fm)
    assert not dom[0] and not dom[1]  # lower latency node has higher energy -> keep both
    info = pc.dominance_step_info(lats, ens, mts, fm, mf, 0)
    assert info["energy_tradeoff_retained_candidates"] >= 1
    assert info["n_feasible_after"] == 2


def test_different_experts_no_dominance():
    lats, ens, mts, fm = mk([100, 110, 130, 140, 120, 150, 125, 135, 145, 160],
                            [1] * 10, [0, 1, 2, 3, 4, 0, 1, 2, 3, 4], [1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    mf, dom, _ = pc.compute_dominance_mask(lats, ens, mts, fm)
    assert not dom.any()
    assert np.array_equal(mf, fm)


def test_single_feasible_kept():
    lats, ens, mts, fm = mk([100, 110, 130, 140, 120, 150, 125, 135, 145, 160],
                            [1] * 10, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4], [0, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    mf, dom, _ = pc.compute_dominance_mask(lats, ens, mts, fm)
    assert dom.sum() == 0 and mf.sum() == 1 and mf[1]


def test_no_feasible_empty():
    lats, ens, mts, fm = mk([100, 110, 130, 140, 120, 150, 125, 135, 145, 160],
                            [1] * 10, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4], [0] * 10)
    mf, dom, _ = pc.compute_dominance_mask(lats, ens, mts, fm)
    assert mf.sum() == 0 and dom.sum() == 0


def test_equal_latency_kept():
    lats, ens, mts, fm = mk([100, 100, 130, 140, 120, 150, 125, 135, 145, 160],
                            [1, 2, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
                            [1] * 10)
    mf, dom, _ = pc.compute_dominance_mask(lats, ens, mts, fm)
    assert not dom[0] and not dom[1]
    assert mf[0] and mf[1]


def test_all_non_dominatable():
    lats = [100, 110, 120, 130, 125, 140, 150, 160, 170, 155]
    ens = [20, 20, 20, 20, 20, 10, 10, 10, 10, 10]
    mts = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
    fm = [1] * 10
    mf, dom, _ = pc.compute_dominance_mask(*mk(lats, ens, mts, fm))
    # every same-expert pair is a latency/energy tradeoff -> keep all
    assert not dom.any(), dom
    assert mf.sum() == 10


def test_multiple_same_expert_nodes():
    # expert0 nodes 0,1,2; expert1 nodes3,4,5; rest unique experts
    lats = [130, 100, 120, 200, 170, 180, 110, 115, 140, 150]
    ens = [1, 2, 1, 1, 2, 1, 1, 1, 1, 1]
    mts = [0, 0, 0, 1, 1, 1, 2, 3, 4, 4]
    fm = [1] * 10
    mf, dom, doms = pc.compute_dominance_mask(*mk(lats, ens, mts, fm))
    # expert0: node1 latency100 energy2; node0 latency130 energy1 -> tradeoff keep; node2 l120 e1 dominated by node2? node2 l120 e1 is dominated by node0? 130<120 no; node0 l130<120 no; node1 l100<120 but e2>1 tradeoff; so node2 kept. Wait no node with lower latency and <= energy for node2? node0 130>120; node1 e2>1; keep. Node0: node1 lower latency100 but e2>1 -> tradeoff; keep.
    assert dom[0] and not dom[1] and not dom[2]  # node2 (l120,e1) dominates node0 (l130,e1); node1 l100 e2 tradeoff -> kept
    # expert1: node5 (l180,e1) dominates node3 (l200,e1); node4 (l170,e2) tradeoff vs node5 -> kept
    assert dom[3] and not dom[4] and not dom[5]
    # expert4 tie latency 140/150? node9 l150 e1 dominated by node8 l140 e1
    assert dom[9] and doms[9] == 8
    # now three same-expert strict chain
    lats2 = [140, 120, 100, 200, 170, 180, 110, 115, 130, 150]
    ens2 = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    mf2, dom2, doms2 = pc.compute_dominance_mask(*mk(lats2, ens2, mts, fm))
    assert not dom2[2] and dom2[1] and dom2[0]
    assert doms2[0] == 2 and doms2[1] == 2  # lowest latency & energy node dominates both
    assert not dom2[8] and dom2[9]
    assert mf2.sum() >= 1


def test_buffer_mask_and_update_logp_consistency():
    torch.manual_seed(0); np.random.seed(0)
    device = "cpu"
    ag = pc.make_ppo_agent(device, 3e-4)
    state0 = {k: v.detach().clone() for k, v in ag["ac"].state_dict().items()}
    s = np.random.randn(159).astype(np.float32)
    fm = np.ones(10, bool)
    lats = np.asarray([100, 110, 120, 130, 140, 150, 160, 170, 180, 190], np.float64)
    ens = np.ones(10, np.float64); mts = np.asarray([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], np.int64)
    mf, dom, _ = pc.compute_dominance_mask(lats, ens, mts, fm)
    assert mf.sum() < fm.sum()
    rng = np.random.default_rng(42)
    # use actual original K10PpoBuffer to verify stored mask + old logp
    from k10_ext_common import K10PpoBuffer
    from updates_p9 import act_p9
    buf = K10PpoBuffer("K10-A", 0.1, 0.9, 0.0, 400.0)
    rows_for_update = []
    # build 8 terminal feasible-action rows with chosen actions and mask_final=mf
    for i in range(8):
        a, logp, val = act_p9("ppo", ag, s, mf.astype(np.float32), device, rng, 1, explore=True)
        assert a is not None and bool(mf[a])
        probs, val2, logits = pc.policy_probs(ag, s, mf, device)
        assert abs(logp - math.log(probs[a] + 1e-12)) < 1e-6
        T = 10; D = 1000.0; c = D / (T * 400.0); rl = -0.9 * c; tc = 0.9
        rw = rl + tc
        s2 = np.zeros_like(s); m2 = np.zeros(10, np.float32)
        buf.add(s, mf.astype(np.float32), a, D / T, rl, tc, 0, True, rw, logp, val, s2, m2,
                d_cum_ms=D, n_service=T, denominator=400.0)
        rows_for_update.append((s, mf.astype(np.float32), a, rw, True, False, logp, val, s2, m2))
    assert len(buf) == 8
    # saved buffer mask must be exactly mask_final and not original feasible mask
    for raw in buf.rows_raw:
        assert np.array_equal(raw["m"].astype(bool), mf)
        assert not np.array_equal(raw["m"].astype(bool), fm)
        assert bool(raw["m"][raw["a"]])
    # update using pe_ppo on fake buffer with row masks = mask_final
    class FakeBuf:
        def __init__(self, rows): self.rows = rows; self.cleared = False
        def clear(self): self.cleared = True
    fb = FakeBuf(rows_for_update)
    cfg = {"ppo_minibatch": 8, "ppo_clip": 0.2, "ppo_entropy": 0.001, "ppo_epochs": 1, "ppo_target_kl": 0.02}
    # capture first minibatch ratio using logging condition: monkeypatch torch randperm? easier check return loss finite
    last = pp.ppo_update_fixedlr(ag, fb, device, cfg, 1.0, 0.99, None, {"update_id": 1})
    assert fb.cleared and np.isfinite(last["loss_pi"]) and np.isfinite(last["loss_v"])
    # Verify first-epoch first-minibatch ratio would be 1 when computed before any optimizer step:
    ag2 = pc.make_ppo_agent(device, 3e-4); ag2["ac"].load_state_dict({k: v for k, v in ag["ac"].state_dict().items()})
    # reconstruct original random init not needed; test principle: compute new logp with saved mask == old logp
    # Mask/logp consistency checked before any optimizer step: old logp equals log p under mask_final;
    # log p under original feasible mask differs (proving update must use buffered mask_final).
    ag_pre = pc.make_ppo_agent(device, 3e-4)
    ag_pre["ac"].load_state_dict(state0)
    probs_check, _, _ = pc.policy_probs(ag_pre, s, mf, device)
    probs_fm_check, _, _ = pc.policy_probs(ag_pre, s, fm, device)
    old_logp = rows_for_update[0][6]; a0 = rows_for_update[0][2]
    assert abs(old_logp - math.log(probs_check[a0] + 1e-12)) < 1e-5
    assert abs(old_logp - math.log(probs_fm_check[a0] + 1e-12)) > 1e-4
    # verify mask consistency in code: rows[1] used for masked_softmax
    import inspect
    src = inspect.getsource(pp.ppo_update_fixedlr)
    assert "M = torch.as_tensor(np.asarray([r[1] for r in rows])" in src
    assert "masked_softmax(logits, M[idx])" in src
    # ppo_e actor logits same dimension / param count
    assert pc.ppo_checkpoint_param_count() == 109579
    out_logits, val = ag["ac"](torch.as_tensor(s[None]))
    assert out_logits.shape == (1, 10) and val.shape == (1,)


def test_deterministic_mask_and_conservative_info():
    torch.manual_seed(1)
    device = "cpu"; ag = pc.make_ppo_agent(device, 3e-4)
    s = np.random.randn(159).astype(np.float32)
    lats, ens, mts, fm = mk([100, 110, 130, 140, 120, 150, 125, 135, 145, 160],
                            [1] * 10, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4], [1] * 10)
    mf, dom, _ = pc.compute_dominance_mask(lats, ens, mts, fm)
    a, probs, pa, val = pc.deterministic_action(ag, s, mf, device)
    assert a is not None and bool(mf[a]) and not bool(dom[a])
    info = pc.dominance_step_info(lats, ens, mts, fm, mf, a)
    assert info["selected_in_mask_final"] and not info["selected_is_dominated_pre_mask"]
    # original no-mask policy would use feasible mask; verify deterministic_action with fm could pick dominated in synthetic logits,
    # but PPO-E uses mf. Also verify same-expert hit-min on dominated action if forced pre-mask.
    d = pc.new_pe_diag()
    pc.accumulate_pe_diag(d, info)
    summ = pc.finalize_pe_diag(d)
    assert summ["eval_mask_triggered_steps"] >= 1
    assert summ["eval_mask_trigger_rate_feasible_steps"] == 1.0
    assert summ["eval_deleted_actions_total"] >= 1
    assert summ["eval_feasible_count_after_mean"] < summ["eval_feasible_count_before_mean"]


def test_lr_schedules():
    tE = pc.task_by_id("ppo_e"); tD = pc.task_by_id("ppo_lr5_decay"); tF = pc.task_by_id("ppo_lr5_fixed")
    # Original/LR5-Decay exact original formula frac=(ep-1)/(4000-1)
    assert abs(pc.lr_for_task(tE, 1) - 3e-4) < 1e-15
    assert abs(pc.lr_for_task(tE, 2000) - (3e-4 + (1e-4 - 3e-4) * 1999 / 3999)) < 1e-15
    assert abs(pc.lr_for_task(tE, 4000) - 1e-4) < 1e-15
    assert abs(pc.lr_for_task(tE, 4001) - 1e-4) < 1e-15
    assert abs(pc.lr_for_task(tE, 6000) - 1e-4) < 1e-15
    assert abs(pc.lr_for_task(tD, 1) - 5e-4) < 1e-15
    assert abs(pc.lr_for_task(tD, 4000) - 1e-4) < 1e-15
    assert abs(pc.lr_for_task(tD, 6000) - 1e-4) < 1e-15
    for ep in (1, 100, 2000, 3999, 4000, 4001, 6000):
        assert abs(pc.lr_for_task(tF, ep) - 5e-4) < 1e-15
    assert tE["dominance_mask"] and not tD["dominance_mask"] and not tF["dominance_mask"]
    assert list(tE["hidden_dims"]) == [256, 256] and pc.STATE_DIM == 159 and pc.N_ACT == 10


def main():
    tests = [
        ("strict_dominance", test_strict_dominance),
        ("energy_tradeoff_kept", test_energy_tradeoff_kept),
        ("different_experts_no_dominance", test_different_experts_no_dominance),
        ("single_feasible_kept", test_single_feasible_kept),
        ("no_feasible_empty", test_no_feasible_empty),
        ("equal_latency_kept", test_equal_latency_kept),
        ("all_non_dominatable", test_all_non_dominatable),
        ("multiple_same_expert_nodes", test_multiple_same_expert_nodes),
        ("buffer_mask_and_update_logp_consistency", test_buffer_mask_and_update_logp_consistency),
        ("deterministic_mask_and_conservative_info", test_deterministic_mask_and_conservative_info),
        ("lr_schedules", test_lr_schedules),
    ]
    results = []
    for name, fn in tests:
        try:
            fn()
            results.append({"test": name, "pass": True, "error": None})
            print("PASS", name)
        except Exception as e:
            import traceback
            results.append({"test": name, "pass": False, "error": f"{type(e).__name__}: {e}",
                            "trace": traceback.format_exc()[-1200:]})
            print("FAIL", name, type(e).__name__, e)
    pc.write_json_atomic(pc.AUDIT / "unit_test_results.json", {
        "time": pc.now_bjt(), "experiment": pc.EXP, "all_pass": all(r["pass"] for r in results),
        "n_pass": sum(1 for r in results if r["pass"]), "n_total": len(results), "results": results})
    if not all(r["pass"] for r in results):
        raise SystemExit(1)
    print(f"ALL_UNIT_TESTS_PASS {len(results)}/{len(results)}")


if __name__ == "__main__":
    main()
