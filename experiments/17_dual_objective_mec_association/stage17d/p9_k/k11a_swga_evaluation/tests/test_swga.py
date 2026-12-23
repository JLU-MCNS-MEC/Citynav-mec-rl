#!/usr/bin/env python3
import json, math, sys, unittest
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
import swga_common as sc


def cand_row(mtype, d, feasible=True):
    return {"model_type": mtype, "latency": {"d_coll_ms": float(d)}, "feasible": bool(feasible)}


class TestSWGA(unittest.TestCase):
    def setUp(self):
        self.q = {"small": 0.4633333333333333, "medium": 0.31666666666666665,
                  "ts": 0.6033333333333334, "tm": 0.5, "large": 0.5533333333333333}

    def test_formula_exact(self):
        q, d = 0.5, 100.0
        self.assertAlmostEqual(sc.swga_utility(q, d), 0.5 * (1 - 0.9 * 100 / 400), places=15)
        # distinguish from common wrong formulas
        correct = 0.5 * (1 - 0.9 * 100 / 400)  # 0.3875
        self.assertNotAlmostEqual(correct, 0.5 * (1 - 100 / 400), places=4)  # 0.375
        self.assertNotAlmostEqual(correct, 0.1 * 0.5 + 0.9 * (1 - 100 / 400), places=4)  # 0.725
        self.assertNotAlmostEqual(correct, 0.5 * 0.9 * (1 - 100 / 400), places=4)  # 0.3375
        self.assertAlmostEqual(correct, 0.3875, places=12)

    def test_same_expert_latency(self):
        rows = [cand_row("ts", 100), cand_row("ts", 60), cand_row("ts", 80)]
        a, st = sc.choose_swga(rows, [0, 1, 2], self.q)
        self.assertEqual(a, 1)
        self.assertEqual(st["chosen_model_type"], "ts")
        self.assertAlmostEqual(st["chosen_utility"], sc.swga_utility(self.q["ts"], 60), places=15)

    def test_same_latency_quality(self):
        rows = [cand_row("medium", 100), cand_row("ts", 100), cand_row("small", 100)]
        a, st = sc.choose_swga(rows, [0, 1, 2], self.q)
        self.assertEqual(a, 1)
        self.assertEqual(st["chosen_model_type"], "ts")

    def test_manual_mixed(self):
        rows = [cand_row("small", 40), cand_row("ts", 160), cand_row("large", 90), cand_row("tm", 70)]
        feas = [0, 1, 2, 3]
        utils = [sc.swga_utility(self.q[rows[i]["model_type"]], rows[i]["latency"]["d_coll_ms"]) for i in feas]
        expected = feas[int(max(range(len(utils)), key=lambda j: utils[j]))]
        a, st = sc.choose_swga(rows, feas, self.q)
        self.assertEqual(a, expected)
        self.assertAlmostEqual(max(utils), max(sc.swga_utility(0.4633333333333333, 40),
                                                sc.swga_utility(0.6033333333333334, 160),
                                                sc.swga_utility(0.5533333333333333, 90),
                                                sc.swga_utility(0.5, 70)), places=15)

    def test_partial_infeasible(self):
        rows = [cand_row("ts", 20, False), cand_row("ts", 80, True), cand_row("small", 10, False)]
        a, st = sc.choose_swga(rows, [1], self.q)
        self.assertEqual(a, 1)
        self.assertEqual(st["n_feasible"], 1)
        # wrong if infeasible high-quality nodes included: ts 20 would beat ts 80
        self.assertNotEqual(a, 0)

    def test_no_feasible(self):
        rows = [cand_row("ts", 20, False), cand_row("small", 10, False)]
        a, st = sc.choose_swga(rows, [], self.q)
        self.assertIsNone(a)
        self.assertEqual(st["no_feasible"], 1)

    def test_exact_tie_first_feasible(self):
        rows = [cand_row("tm", 100), cand_row("tm", 100), cand_row("small", 300)]
        a, st = sc.choose_swga(rows, [0, 1, 2], self.q)
        self.assertEqual(a, 0)
        self.assertEqual(st["tie_utility"], 2)
        # tie with first infeasible: feasible list order [1,2] -> index1 first
        a2, _ = sc.choose_swga(rows, [1, 2], self.q)
        self.assertEqual(a2, 1)

    def test_quality_source_matches_k11a_raga_sr(self):
        realized, raw, meta = sc.load_expert_quality()
        ref = {"small": 0.4633333333333333, "medium": 0.31666666666666665,
               "ts": 0.6033333333333334, "tm": 0.5, "large": 0.5533333333333333}
        self.assertEqual(meta["expert_order"], ["small", "medium", "ts", "tm", "large"])
        for k in ref:
            self.assertAlmostEqual(raw[k], ref[k], places=12)
            self.assertAlmostEqual(realized[k], ref[k], places=6)
        self.assertTrue(all(e["checkpoint_sha_match"] for e in meta["expert_checks"]))
        self.assertTrue(meta["no_val_seen_or_val_unseen_used"])
        self.assertEqual(meta["prior_sha256"], "a6e3f1ec39b6d79d6c11c410dfc07f9c1ba3b3eac8ec6a86f674cc353228f914")

    def test_sle_reward_identity(self):
        # success L=100 -> R=0.775; failure with service L=50 -> R=0.7875
        rows = [
            {"success": True, "valid_mec_service_count": 2, "cumulative_e2e_ms": 200.0,
             "actual_episode_reward": sc.k10a_reward_value(True, 200.0, 2), "avg_single_step_latency_ms": 100.0,
             "navigation_steps": 10},
            {"success": False, "valid_mec_service_count": 2, "cumulative_e2e_ms": 100.0,
             "actual_episode_reward": sc.k10a_reward_value(False, 100.0, 2), "avg_single_step_latency_ms": 50.0,
             "navigation_steps": 10},
        ]
        m = sc.compute_extended_metrics(rows)
        self.assertAlmostEqual(m["sle"], 0.775 / 2, places=12)
        self.assertAlmostEqual(m["swse"], m["sle"], places=15)
        self.assertAlmostEqual(m["reward_success_contrib"], m["sle"], places=12)
        self.assertAlmostEqual(m["reward_success_contrib"] + m["reward_failure_contrib"], m["avg_reward"], places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
