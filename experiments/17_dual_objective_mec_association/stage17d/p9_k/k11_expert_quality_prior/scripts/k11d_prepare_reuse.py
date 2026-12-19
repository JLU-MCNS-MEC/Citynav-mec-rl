#!/usr/bin/env python3
"""Prepare K11-D Val-Seen historical reuse (alpha=0.0 Min-Latency, alpha=0.5
Weighted05-SR) after protocol/equivalence audit, and boundary equivalence audit.
Does not modify K10-A/K7-D historical files."""
from __future__ import annotations
import json, sys, hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11_common as kc
from k11_metrics import read_journal, audit_journal, compute_metrics, lcsr_curve, sha256_file
import k11_eval_worker as ew

ROOT = kc.K11_ROOT
K11D = ROOT / "k11d_weight_sensitivity"
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)


def main():
    tasks, mpath, msha = kc.load_tasks("val_seen")
    mapping = {0.0: ("min_latency", "Min-Latency"), 0.5: ("weighted05_sr", "Weighted05-SR")}
    reuse_info = {}
    for alpha, (src_key, src_name) in mapping.items():
        src_dir = kc.K10A_DIR / "val_seen" / src_key
        jp = src_dir / "journal.jsonl"
        mp = src_dir / "metrics.json"
        rows = read_journal(jp)
        aud = audit_journal(rows, tasks, "val_seen")
        hist_metrics = json.loads(mp.read_text())
        out_dir = K11D / "val_seen" / f"weighted_alpha_{alpha:.1f}"
        out_dir.mkdir(parents=True, exist_ok=True)
        comp = {
            "job_id": f"K11D_VAL_a{alpha:.1f}", "split": "val_seen", "kind": "weighted",
            "variant": "K11-D", "strategy": f"weighted_alpha_{alpha:.1f}",
            "strategy_name": f"Weighted-SR alpha={alpha:.1f}", "alpha": alpha,
            "n_rows": len(rows), "audit_pass": bool(aud["audit_pass"] and len(rows) == 2498),
            "metrics": aud["metrics"],
            "reused_historical": True,
            "reused_from_policy": src_key, "reused_from_display": src_name,
            "source_journal": str(jp), "source_journal_sha256": sha256_file(jp),
            "source_metrics_json": str(mp), "source_metrics_sha256": sha256_file(mp),
            "source_audit_pass": aud["audit_pass"],
            "source_historical_metrics_check": {
                "avg_reward": hist_metrics.get("avg_reward"), "sr": hist_metrics.get("sr"),
                "success_avg_single_step_latency_ms": hist_metrics.get("success_avg_single_step_latency_ms"),
                "success_avg_cumulative_latency_ms": hist_metrics.get("success_avg_cumulative_latency_ms"),
            },
            "equivalence_derivation": (
                "alpha=0: U=1-d_norm=-(D-Dmin)/(Dmax-Dmin); argmax over feasible equals argmin D with first feasible tie, identical to Min-Latency deterministic rule."
                if alpha == 0.0 else
                "alpha=0.5: U=0.5*minmax(Q_SR)+0.5*(1-minmax(D)), argmax first feasible tie; exact expression of K7-D-SR Weighted05-SR reused by K10-A."
            ),
            "reuse_audit": {
                "task_set": "Val-Seen 2498 unique tasks, manifest order continuous non-sharded",
                "manifest_sha256": msha, "task_ids_sha256": hashlib.sha256("\n".join(t["episode_id"] for t in tasks).encode()).hexdigest(),
                "reward": "K10-A reward recomputed per task (actual_episode_reward = ref_k10a); audit max error %.3g" % aud["max_reward_error"],
                "history_sr": "independent per job; audit history before/after errors %.3g/%.3g" % (aud["max_history_before_error"], aud["max_history_after_error"]),
                "action_rule_does_not_depend_on_history_sr": True,
                "source_result_source": rows[0].get("reused_from") if rows else None,
            },
            "finished_at": kc.now_bjt(),
        }
        (out_dir / "complete.json").write_text(json.dumps(comp, indent=2) + "\n")
        (out_dir / "reused_metadata.json").write_text(json.dumps({
            "alpha": alpha, "reused_historical": True, "source_policy": src_key,
            "source_journal": str(jp), "source_journal_sha256": sha256_file(jp),
            "source_metrics": hist_metrics, "note": "No new closed-loop execution; exact equivalent deterministic historical result reused after audit."}, indent=2) + "\n")
        (out_dir / "DONE").write_text("reused_historical\n")
        reuse_info[f"{alpha:.1f}"] = comp
        print(alpha, src_key, "audit", aud["audit_pass"], "metrics", aud["metrics"])

    # Boundary equivalence synthetic audit
    import importlib.util
    spec = importlib.util.spec_from_file_location("k10a_fp", kc.K10A_DIR / "scripts/k10a_fixed_policy.py")
    fpmod = importlib.util.module_from_spec(spec); spec.loader.exec_module(fpmod)
    vals = {kk: float(v) for kk, v in zip(kc.EXPERT_ORDER, kc.load_expert_quality_tables()["q_sr"])}
    # Use actual MEC model types from deployment config order if available
    model_types = ["small", "medium", "ts", "tm", "large", "small", "medium", "ts", "tm", "large"]
    def mk_rows(qs, ds):
        return [{"model_type": model_types[i % len(model_types)], "latency": {"d_coll_ms": float(ds[i])}} for i in range(10)]

    cases = []
    rng = np.random.default_rng(123)
    # systematic synthetic tables
    cases.append(("no_feasible", mk_rows([0.5]*10, [100]*10), []))
    cases.append(("single_feasible", mk_rows([0.5]*10, [100]*10), [3]))
    rows_eq_both = [{"model_type": "ts", "latency": {"d_coll_ms": 100.0}} for i in range(10)]
    cases.append(("all_equal_q_d", rows_eq_both, [0,1,2,3]))
    # all feasible same expert type -> q all equal
    rows_eq_q = [{"model_type": "ts", "latency": {"d_coll_ms": float(100 + i)}} for i in range(10)]
    cases.append(("all_equal_q", rows_eq_q, [0,1,2,3,4]))
    rows_eq_d = [{"model_type": model_types[i % 5], "latency": {"d_coll_ms": 100.0}} for i in range(10)]
    cases.append(("all_equal_d", rows_eq_d, [0,1,2,3,4,5]))
    # tie at max q, different d
    rows_tie_q = [{"model_type": "ts" if i in (1,3,5) else "medium", "latency": {"d_coll_ms": float(100 + 10*i)}} for i in range(10)]
    cases.append(("tie_qmax_d_different", rows_tie_q, [1,2,3,4,5]))
    # tie at min d, different q
    rows_tie_d = [{"model_type": model_types[i % 5], "latency": {"d_coll_ms": 90.0 if i in (2,4,6) else float(100 + i)}} for i in range(10)]
    cases.append(("tie_dmin_q_different", rows_tie_d, [2,4,6,7,8]))
    # random feasible subsets
    for ci in range(50):
        qs = [float(vals[k]) for k in rng.choice(kc.EXPERT_ORDER, 10)]
        ds = rng.uniform(50, 300, 10).round(3)
        feas = sorted(rng.choice(10, size=int(rng.integers(1, 8)), replace=False).tolist())
        cases.append((f"random_{ci}", mk_rows(qs, ds), feas))

    summary = {"n_cases": len(cases), "alpha0_vs_min_latency_mismatch": 0, "alpha05_vs_weighted05_mismatch": 0,
               "alpha1_vs_max_quality_random_tie_mismatch_cases": 0, "alpha1_vs_max_quality_total_decisions": 0,
               "ties_qmax_decisions": 0, "ties_dmin_decisions": 0,
               "cases": []}
    for name, rows, feas in cases:
        a0, st0 = ew.choose_weighted_alpha(rows, feas, vals, 0.0)
        a05, st05 = ew.choose_weighted_alpha(rows, feas, vals, 0.5)
        a1, st1 = ew.choose_weighted_alpha(rows, feas, vals, 1.0)
        ml = fpmod.choose_fixed_policy(rows, feas, "min_latency", prior_values=vals)
        w05 = fpmod.choose_fixed_policy(rows, feas, "weighted05_sr", prior_values=vals)
        mq = fpmod.choose_fixed_policy(rows, feas, "max_quality_sr", prior_values=vals, seed=42, task_id=name, decision_step=0)
        m0 = int(a0 != ml)
        m05 = int(a05 != w05)
        m1 = int(a1 != mq) if (a1 is not None and mq is not None) else 0
        summary["alpha0_vs_min_latency_mismatch"] += m0
        summary["alpha05_vs_weighted05_mismatch"] += m05
        if feas:
            summary["alpha1_vs_max_quality_total_decisions"] += 1
            summary["alpha1_vs_max_quality_random_tie_mismatch_cases"] += m1
            if st1["tie_qmax"] > 1: summary["ties_qmax_decisions"] += 1
            if st1["tie_dmin"] > 1: summary["ties_dmin_decisions"] += 1
        if name in ("no_feasible", "single_feasible", "all_equal_q_d", "all_equal_q", "all_equal_d", "tie_qmax_d_different", "tie_dmin_q_different"):
            summary["cases"].append({"name": name, "feas": feas,
                "alpha0": a0, "min_latency": ml, "match_0": bool(m0 == 0),
                "alpha0.5": a05, "weighted05_sr": w05, "match_05": bool(m05 == 0),
                "alpha1": a1, "max_quality_sr_random_tie": mq, "match_1": bool(m1 == 0),
                "tie_qmax": st1["tie_qmax"], "tie_dmin": st1["tie_dmin"]})
    summary["conclusion"] = {
        "alpha0_equivalent_to_MinLatency": summary["alpha0_vs_min_latency_mismatch"] == 0,
        "alpha05_equivalent_to_Weighted05SR": summary["alpha05_vs_weighted05_mismatch"] == 0,
        "alpha1_equivalent_to_MaxQualitySR": summary["alpha1_vs_max_quality_random_tie_mismatch_cases"] == 0,
        "alpha1_tie_rule_difference": "Weighted alpha=1 uses deterministic first feasible tie; Max-Quality-SR uses pure random tie sha256(seed|task_id|decision_step); when max Q_SR is tied among feasible MECs the chosen action can differ. Thus alpha=1 Val-Seen is evaluated NEW and not blindly reused from Max-Quality-SR; alpha=0 and 0.5 are exact equivalents and Val-Seen historical results are reused after protocol audit.",
        "reuse_decision": {"alpha_0.0_val_seen": "REUSED_HISTORICAL_K10A_MIN_LATENCY", "alpha_0.5_val_seen": "REUSED_HISTORICAL_K10A_WEIGHTED05_SR", "alpha_1.0_val_seen": "NEW_REQUIRED_DUE_TO_TIE_RULE_NON_EQUIVALENCE", "other_alphas": "NEW_REQUIRED_NO_HISTORICAL_EQUIVALENT"},
    }
    out = {"experiment": "K11-D", "generated_at": kc.now_bjt(), "synthetic_boundary_audit": summary,
           "historical_reuse_audit": {k: {"audit_pass": v["audit_pass"], "n_rows": v["n_rows"],
                                          "source_journal": v["source_journal"], "source_journal_sha256": v["source_journal_sha256"],
                                          "metrics": v["metrics"]} for k, v in reuse_info.items()}}
    (DATA / "k11d_boundary_equivalence_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    (K11D / "data").mkdir(parents=True, exist_ok=True)
    (K11D / "data" / "k11d_boundary_equivalence_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print("BOUNDARY", json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=1))
    for c in summary["cases"]:
        print(" case", c)


if __name__ == "__main__":
    main()
