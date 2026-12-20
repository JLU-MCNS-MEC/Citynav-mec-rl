#!/usr/bin/env python3
"""K11-E lightweight unit/integrity tests (no training, no GPU)."""
import json, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import k11e_common as kd

def seml_select(raw_node, raw_expert, candidates, feasible_mask, latencies, experts, tol=kd.SAME_EXPERT_TIE_TOL_MS):
    """Reference SEML selector: minimum service latency within same expert among feasible candidates; tie keeps raw."""
    feasible_same = [i for i in range(len(candidates)) if feasible_mask[i] and experts[i] == raw_expert]
    if not feasible_same:
        return raw_node, False
    dmin = min(latencies[i] for i in feasible_same)
    best = [i for i in feasible_same if latencies[i] <= dmin + tol]
    if raw_node in best:
        return raw_node, False
    return min(feasible_same, key=lambda i: (latencies[i], i)), True

class TestK11E(unittest.TestCase):
    def test_same_expert_pairs(self):
        self.assertEqual(list(kd.EXPECTED_SAME_PAIRS), [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)])
        self.assertEqual(kd.SAME_EXPERT_TIE_TOL_MS, 1e-9)

    def test_seml_rule_preserves_expert_and_min_latency(self):
        experts = ["small", "medium", "small", "large"] + ["large"] * 6
        lat = [50.0, 10.0, 20.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0]
        feas = [True] * 10
        n, c = seml_select(0, "small", list(range(10)), feas, lat, experts)
        self.assertEqual(n, 2); self.assertTrue(c)  # global min expert medium forbidden; same-expert min G3
        self.assertEqual(experts[n], "small")

    def test_seml_tie_preserves_raw(self):
        experts = ["large"] * 10
        lat = [40.0] * 10; lat[5] = 40.0
        n, c = seml_select(5, "large", list(range(10)), [True] * 10, lat, experts)
        self.assertEqual(n, 5); self.assertFalse(c)

    def test_seml_floor_and_infeasible_ignored(self):
        experts = ["tm"] * 10
        lat = [10.0] * 10; lat[4] = 5.0; lat[8] = 20.0
        feas = [True] * 10; feas[4] = False
        n, c = seml_select(8, "tm", list(range(10)), feas, lat, experts)
        self.assertEqual(n, 0); self.assertTrue(c)
        self.assertNotEqual(n, 4)

    def test_checkpoint_shas(self):
        specs = kd.checkpoint_specs()
        for a, sp in specs.items():
            self.assertTrue(Path(sp["checkpoint_path"]).exists(), a)
            self.assertEqual(kd.sha256_file(sp["checkpoint_path"]), sp["checkpoint_sha256"])

    def test_outputs_and_reports_exist(self):
        for f in ["K11E_CODE_AND_MODEL_AUDIT.md", "K11E_FINAL_DIAGNOSTIC_REPORT.md", "K11E_COMPLETION_MANIFEST.json",
                  "K11E_ALL_METRICS.csv", "K11E_NODE_SELECTION.csv", "K11E_SAME_EXPERT_REGRET.csv", "K11E_ACTION_CONCENTRATION.csv",
                  "K11E_DUAL_LATENCY_ERRORS.csv", "K11E_SEML_COMPARISON.csv", "K11E_FEATURE_SENSITIVITY.csv", "K11E_ALGORITHM_AUDIT.csv"]:
            self.assertTrue((ROOT / f).exists(), f)
        for i in range(1, 10):
            self.assertTrue(list((ROOT / "plots").glob(f"fig{i}_*.png")), i)
            self.assertTrue(list((ROOT / "plots").glob(f"fig{i}_*.pdf")), i)
            self.assertTrue(list((ROOT / "plots/data").glob(f"fig{i}*.csv")), i)

    def test_manifest_complete(self):
        m = json.loads((ROOT / "K11E_COMPLETION_MANIFEST.json").read_text())
        self.assertEqual(m["required_deliverables_missing"], [])
        self.assertTrue(m["validation"]["baseline_reproduced_exactly"])
        self.assertTrue(m["validation"]["all_journals_audit_pass"])

if __name__ == "__main__":
    unittest.main(verbosity=2)
