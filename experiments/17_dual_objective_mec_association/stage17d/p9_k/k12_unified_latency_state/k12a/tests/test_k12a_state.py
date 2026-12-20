#!/usr/bin/env python3
"""K12-A unit/integrity tests: state edge rules, reward identity, config parity."""
import json, sys, unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import k12a_common as k12
from k10_common import K10Reward, ref_k10a, sr_estimate

def make_table(d_coll, d_up=None, d_inf=None):
    rows=[]
    for i,d in enumerate(d_coll):
        rows.append({"node":i,"model_type":k12.EXPERT_ORDER[i%5],"latency":{"d_coll_ms":float(d),
            "d_up_ms":float(d*0.8 if d_up is None else d_up[i]),
            "d_inf_ms":float(d*0.1 if d_inf is None else d_inf[i]),"d_uav_total_ms":float(d*0.1)}})
    return rows

class TestK12AState(unittest.TestCase):
    def test_unify_only_allowed_fields_and_no_inplace_mutation(self):
        legacy = np.arange(74, dtype=np.float32)
        snapshot = legacy.copy()
        d = [100.0 + 7.5*i for i in range(10)]
        up = [80.0 + 5*i for i in range(10)]
        inf = [10.0 + i for i in range(10)]
        tab = make_table(d, up, inf)
        out = k12.unify_base74_from_table(legacy, tab)
        np.testing.assert_array_equal(legacy, snapshot)  # no mutation
        allowed = set()
        for i in range(10): allowed.update([7+7*i, 8+7*i, 9+7*i])
        for i in range(74):
            if i not in allowed: self.assertEqual(out[i], legacy[i], i)
        for i in range(10):
            b = 4+7*i
            self.assertAlmostEqual(float(out[b+3])*100.0, up[i], delta=1e-4)
            self.assertAlmostEqual(float(out[b+4])*25.0, inf[i], delta=1e-4)
            self.assertAlmostEqual(float(out[b+5])*100.0, d[i], delta=1e-4)

    def test_base5_equals_candidate_latency_field_float32(self):
        legacy = np.random.RandomState(0).randn(74).astype(np.float32)
        d = np.random.RandomState(1).uniform(70, 260, 10)
        tab = make_table(d, d*0.85, d*0.07)
        out = k12.unify_base74_from_table(legacy, tab)
        b5 = np.asarray([out[9+7*i] for i in range(10)], dtype=np.float64)*100.0
        self.assertLessEqual(float(np.abs(b5-d).max()), 1e-3)

    def test_reward_k10a_edges_and_identity(self):
        # zero-service failure -> 0
        r = K10Reward("K10-A")
        r.hist.clear(); r.begin_episode()
        rstep, rl, term, c = r.step(0.0, 0, True, False)
        self.assertEqual((rstep, rl, term), (0.0, 0.0, 0.0))
        # valid trajectory step-sum identity
        r = K10Reward("K10-A"); r.hist.clear(); r.begin_episode()
        ep_r = 0.0; rl_sum = 0.0; t_sum = 0.0
        for k in range(1, 5):
            D = 100.0 * k
            s, rl, term, c = r.step(D, k, k == 4, False)
            ep_r += s; rl_sum += rl; t_sum += term
        comp = r.components(400.0, 4, False)
        self.assertAlmostEqual(ep_r, comp["training_reward"], places=12)
        self.assertAlmostEqual(ep_r, ref_k10a(False, 400.0, 4), places=12)
        self.assertAlmostEqual(rl_sum + t_sum, ep_r, places=10)
        self.assertAlmostEqual(ep_r, 0.9 * (1 - 100.0 / 400.0), places=12)
        # success value
        self.assertAlmostEqual(ref_k10a(True, 400.0, 4), 0.1 + 0.9 * (1 - 100.0 / 400.0), places=12)
        # history SR update identical K10-A
        r.end_episode(True); raw, clipped, n = sr_estimate(r.hist)
        self.assertEqual(n, 1); self.assertAlmostEqual(raw, (1 + 10) / 21, places=12)

    def test_q_sr_prior_and_parity_audit(self):
        qt, q = k12.load_q_sr()
        self.assertEqual(q.shape, (5,))
        self.assertFalse(np.allclose(q, qt["q_f1"]))
        au = json.loads((ROOT / "data" / "k12a_pretrain_audit.json").read_text())
        self.assertTrue(au["all_pretrain_checks_pass"])
        self.assertTrue(all(v["match"] for v in au["hyperparameter_parity"].values()))

    def test_state_audit_pass_when_present(self):
        p = ROOT / "data" / "k12a_state_consistency_audit.json"
        if p.exists():
            d = json.loads(p.read_text())
            self.assertTrue(d["audit_pass"]); self.assertGreaterEqual(d["n_states"], 1000)
            self.assertEqual(d["state_layout"]["changed_indices_not_allowed"], [])
            self.assertEqual(d["predictor_compatibility"]["legacy_s129_max_abs_diff"], 0.0)
            self.assertEqual(d["predictor_compatibility"]["probs_max_abs_diff"], 0.0)
            self.assertLessEqual(d["latency_identity"]["base5_vs_table_max_ms"], 1e-3)
            self.assertGreaterEqual(d["latency_identity"]["k12a_min_node_agreement"], 0.9999)

    def test_required_scripts_exist(self):
        for fn in ["k12a_common.py", "k12a_train.py", "k12a_eval_worker.py", "k12a_audit_pretrain.py", "k12a_audit_state.py"]:
            self.assertTrue((ROOT / "scripts" / fn).exists(), fn)

if __name__ == "__main__":
    unittest.main(verbosity=2)
