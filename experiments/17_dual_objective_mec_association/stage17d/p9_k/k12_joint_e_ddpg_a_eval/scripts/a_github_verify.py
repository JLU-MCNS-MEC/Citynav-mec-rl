#!/usr/bin/env python3
"""Verify final GitHub remote commit/tree and key files via authenticated API; write final_status/GITHUB_VERIFY.json."""
from __future__ import annotations
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import a_common as dc
import a_git_push as gp


def main():
    rc = gp.git(["rev-parse", "HEAD"], 30); commit = rc[1].strip() if rc[0] == 0 else None
    if not commit: raise SystemExit("no local HEAD")
    rel = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval"
    keys = ["configs/config.json", "configs/dev300_manifest.json", "configs/val_seen_manifest.json",
            "audit/ddpg_a_model_audit.md", "audit/ddpg_a_effective_config.json", "audit/ddpg_a_action_mapping_audit.json",
            "audit/checkpoint_inventory.csv", "audit/checkpoint_manifest_ddpg_a.json", "audit/config_comparison_with_original_ddpg.json",
            "audit/ddpg_a_deterministic_action_test.json", "audit/ddpg_a_resource_index_test.json", "audit/ddpg_a_smoke_test.md",
            "dev300/all_6_checkpoint_metrics.csv", "dev300/c1_ranking_ddpg_a.csv", "dev300/c1_selected_checkpoint.json", "dev300/checkpoint_audit.json", "dev300/C1_SELECTION_REPORT.md",
            "val_seen/journal.jsonl", "val_seen/task_results.csv", "val_seen/val_seen_summary.csv", "val_seen/val_seen_summary.json", "val_seen/metrics.json",
            "val_seen/run_meta.json", "val_seen/evaluation_audit.json",
            "data/val_seen_ddpg_a_metrics.json", "data/val_seen_ddpg_a_behavior.json", "data/val_seen_ddpg_a_candidate_diagnostics.json",
            "data/seven_algo_val_seen_metrics.csv", "data/seven_algo_rankings.csv", "data/seven_algo_resource_stats.csv", "data/seven_algo_energy_stats.csv",
            "data/seven_algo_pareto.csv", "data/seven_algo_pareto_analysis.json", "data/seven_algo_verification.json", "data/seven_algo_comparison.json",
            "data/paired_ddpg_a_vs_ddpg_bootstrap.csv", "data/paired_ddpg_a_vs_ddpg_tasks.csv", "data/ddpg_a_vs_ddpg_special_comparison.json",
            "data/behavior_ddpg_vs_ddpg_a.json", "data/candidate_resource_mechanism_analysis.json", "data/training_curves_7algos_M100_M150_M200.csv.gz",
            "data/ddpg_vs_ddpg_a_dev300_six_checkpoints.csv",
            "plots/figures_manifest.json", "plots/source/a_plots.py",
            "reports/VAL_SEEN_DDPG_A_REPORT.md", "reports/SEVEN_ALGO_COMPARISON_REPORT.md", "reports/DDPG_A_VS_DDPG_REPORT.md",
            "K12_JOINT_E_DDPG_A_EVAL_FINAL_REPORT.md", "REPRODUCE.md", "RECOVERY_LOG.md"]
    # add all figure png/pdf/source csv from manifest
    man = dc.read_json(dc.PLOTS / "figures_manifest.json", {}) or {}
    for f in man.get("figures", []) or []:
        for k in ("png", "pdf"):
            p = Path(f.get(k, ""))
            if p.is_absolute():
                try: keys.append(str(p.relative_to(gp.ROOT)))
                except Exception: pass
        for c in f.get("source_csv", []) or []:
            p = Path(c)
            if p.is_absolute():
                try: keys.append(str(p.relative_to(gp.ROOT)))
                except Exception: pass
    keys = list(dict.fromkeys(keys))
    existing = [f"{rel}/{k}" for k in keys if (gp.ROOT / k).exists()]
    missing_local = [k for k in keys if not (gp.ROOT / k).exists()]
    ver = gp.verify_remote_files(commit, existing)
    status = dc.read_json(dc.OPS / "push_status.json", {}) or dc.read_json(ROOT / "logs/git_push_status.json", {}) or {}
    stages = status.get("stages", {}) or {}
    all_stage_ok = all(bool(v.get("remote_verified")) for v in stages.values()) if stages else False
    out = {"time": dc.now_bjt(), "local_commit": commit, "remote_commit": ver.get("remote_commit"), "remote_verified": bool(ver.get("remote_verified")),
           "tree_match": ver.get("tree_match"), "errors": ver.get("errors"), "checked_files": ver.get("checked_files"), "missing_expected_files": missing_local,
           "n_checked": len(ver.get("checked_files", [])),
           "stages": {k: {"commit": v.get("commit"), "remote_verified": v.get("remote_verified"), "time": v.get("time"), "files_count": v.get("files_count")} for k, v in stages.items()},
           "all_content_stages_remote_verified": bool(all_stage_ok), "branch": dc.CONFIG.get("branch"), "repo": "JLU-MCNS-MEC/Citynav-mec-rl",
           "remote_branch_head_verified": ver.get("remote_commit") == commit}
    dc.write_json_atomic(dc.FINAL / "GITHUB_VERIFY.json", out)
    print(json.dumps({"ok": out["remote_verified"] and out["all_content_stages_remote_verified"] and not missing_local, "commit": commit,
                      "n_checked": out["n_checked"], "missing": missing_local, "stages": {k: v["remote_verified"] for k, v in out["stages"].items()}, "errors": out["errors"]}, ensure_ascii=False, indent=1))
    return 0 if (out["remote_verified"] and out["all_content_stages_remote_verified"] and not missing_local) else 2


if __name__ == "__main__":
    sys.exit(main())
