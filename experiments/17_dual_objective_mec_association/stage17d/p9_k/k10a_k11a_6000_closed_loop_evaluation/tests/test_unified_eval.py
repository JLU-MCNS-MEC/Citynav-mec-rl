#!/usr/bin/env python3
"""Unit tests for unified reward/SWSE/C1/RAGA-F1/checkpoint scoping."""
from __future__ import annotations
import json, math, sys, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
import co_common as cc


def fake_row(success, D, T, reward=None, tid="t0"):
    if reward is None:
        reward = float(cc.k10a_reward_value(success, D, T))
    return {
        "success": bool(success), "valid_mec_service_count": int(T),
        "cumulative_e2e_ms": float(D), "actual_episode_reward": float(reward),
        "formula_episode_reward": float(reward), "avg_single_step_latency_ms": (D / T if T > 0 else None),
        "navigation_steps": 10, "task_id": tid, "map": "m", "task_index": 0,
    }


class TestUnifiedEval(unittest.TestCase):
    def test_candidate_scope(self):
        self.assertEqual(cc.CANDIDATE_EPISODES, [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000])
        self.assertTrue(all(ep <= 6000 for ep in cc.CANDIDATE_EPISODES))
        for exp in cc.EXPERIMENTS:
            for strat in cc.ALGOS:
                for ep in cc.CANDIDATE_EPISODES:
                    p = cc.checkpoint_path(exp, strat, ep)
                    self.assertTrue(p.exists(), str(p))
        with self.assertRaises(ValueError):
            cc.checkpoint_path("K10-A", "ddqn", 6500)

    def test_reward_and_swse_identity(self):
        # success D=200,T=2 => L=100; R=0.1+0.9*(1-100/400)=0.775; SWSE contrib = R
        r_ok = fake_row(True, 200.0, 2)
        # failure with service D=100,T=2 => L=50; R=0.9*(1-50/400)=0.7875; SWSE contrib 0
        r_fail = fake_row(False, 100.0, 2)
        m = cc.compute_extended_metrics([r_ok, r_fail])
        self.assertAlmostEqual(m["avg_reward"], (0.775 + 0.7875) / 2, places=12)
        self.assertAlmostEqual(m["sr"], 0.5, places=12)
        self.assertAlmostEqual(m["swse"], 0.775 / 2, places=12)
        self.assertAlmostEqual(m["swse"], m["swse_sr_times_latency_formula"], places=12)
        self.assertAlmostEqual(m["reward_success_contrib"], m["swse"], places=12)
        self.assertAlmostEqual(m["reward_success_contrib"] + m["reward_failure_contrib"], m["avg_reward"], places=12)
        self.assertAlmostEqual(m["reward_failure_contrib"], 0.7875 / 2, places=12)
        self.assertEqual(m["lcsr_120"], 0.5)
        self.assertEqual(m["lcsr_100"], 0.5)

    def test_zero_service_failure(self):
        r = fake_row(False, 0.0, 0)
        self.assertEqual(r["actual_episode_reward"], 0.0)
        m = cc.compute_extended_metrics([r])
        self.assertEqual(m["avg_reward"], 0.0)
        self.assertEqual(m["n_zero_service"], 1)
        self.assertIsNone(m["success_avg_single_step_latency_ms"])

    def test_unified_c1_tie_rule(self):
        base = {"experiment": "K10-A", "display": "DQN"}
        entries = [
            dict(base, episode=2000, dev300_avg_reward=0.7, sr=0.50, success_avg_single_step_latency_ms=100.0),
            dict(base, episode=1000, dev300_avg_reward=0.7, sr=0.52, success_avg_single_step_latency_ms=120.0),
            dict(base, episode=1500, dev300_avg_reward=0.7, sr=0.52, success_avg_single_step_latency_ms=110.0),
        ]
        self.assertEqual(cc.select_c1(entries)["episode"], 1500)
        entries2 = [
            dict(base, episode=2000, dev300_avg_reward=0.7, sr=0.52, success_avg_single_step_latency_ms=110.0),
            dict(base, episode=1500, dev300_avg_reward=0.7, sr=0.52, success_avg_single_step_latency_ms=110.0),
        ]
        self.assertEqual(cc.select_c1(entries2)["episode"], 1500)
        # higher reward always wins regardless latency/sr
        entries3 = [dict(base, episode=2000, dev300_avg_reward=0.71, sr=0.1, success_avg_single_step_latency_ms=300.0),
                    dict(base, episode=1000, dev300_avg_reward=0.70, sr=1.0, success_avg_single_step_latency_ms=10.0)]
        self.assertEqual(cc.select_c1(entries3)["episode"], 2000)

    def test_raga_f1_exact_rule(self):
        import ext_common as ec
        q_f1 = {"small": 0.6132454103678778, "medium": 0.5994739901581578,
                "ts": 0.6459113914100157, "tm": 0.6421292805855306, "large": 0.6394591636780703}
        rows = [
            {"model_type": "small", "latency": {"d_coll_ms": 50.0}},
            {"model_type": "large", "latency": {"d_coll_ms": 100.0}},
            {"model_type": "ts", "latency": {"d_coll_ms": 100.0}},
        ]
        # U = 0.1*q + 0.9*(1-d/400)
        # small: .06132 + .9*(.875)=.84882; large: .06395+.9*(.75)=.73895; ts: .06459+.675=.73959
        a, st = ec.choose_raga(rows, [0, 1, 2], q_f1)
        self.assertEqual(a, 0)
        self.assertAlmostEqual(st["chosen_utility"], 0.1 * q_f1["small"] + 0.9 * (1 - 50.0 / 400.0), places=12)
        # exact tie: same q and same d -> deterministic first feasible candidate
        rows2 = [
            {"model_type": "ts", "latency": {"d_coll_ms": 100.0}},
            {"model_type": "ts", "latency": {"d_coll_ms": 100.0}},
        ]
        a2, st2 = ec.choose_raga(rows2, [0, 1], q_f1)
        self.assertEqual(a2, 0)
        self.assertEqual(st2["tie_utility"], 2)
        # no min-max: raw difference; a q-only tiny difference matters only via 0.1 * dq vs 0.9 * latency term
        self.assertTrue(st["chosen_q_sr"] <= 1.0)

    def test_quality_provenance(self):
        p = ROOT / "data/quality_provenance.json"
        if p.exists():
            q = json.loads(p.read_text())
            self.assertTrue(q["all_checkpoint_sha_match"])
            self.assertTrue(q["all_values_in_0_1"])
            self.assertEqual(len(q["experts"]), 5)
            self.assertAlmostEqual(q["q_f1_vector"][0], 0.6132454103678778, places=12)
            self.assertAlmostEqual(q["q_sr_vector"][0], 0.4633333333333333, places=12)

    def test_historical_audit_and_inventory(self):
        inv = ROOT / "data/checkpoint_inventory.json"
        if inv.exists():
            d = json.loads(inv.read_text())
            self.assertEqual(d["n_candidates"], 154)
            self.assertEqual(d["n_audit_pass"], 154)
            self.assertTrue(d["all_episodes_le_6000"])
            self.assertEqual(len(d["duplicate_sha_groups"]), 0)
        s = ROOT / "data/historical_audit_summary.json"
        if s.exists():
            d = json.loads(s.read_text())
            self.assertEqual(d["historical_dev300_reuse_eligible"], 90)
            self.assertEqual(d["historical_valseen_drl_eligible"], 10)
            for k in ("min_latency", "max_quality_sr", "raga_sr"):
                self.assertTrue(d["historical_fixed_reuse_eligible"][k])


if __name__ == "__main__":
    unittest.main(verbosity=2)
