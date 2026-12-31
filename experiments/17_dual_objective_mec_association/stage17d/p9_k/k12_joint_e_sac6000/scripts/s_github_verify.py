#!/usr/bin/env python3
"""Verify final GitHub remote commit/tree and key files via authenticated API; write final_status/GITHUB_VERIFY.json."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import s_common as dc
ROOT=dc.ROOT
import s_git_push as gp

def main():
    rc=gp.git(["rev-parse","HEAD"],30); commit=rc[1].strip() if rc[0]==0 else None
    if not commit: raise SystemExit("no local HEAD")
    rel="experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_sac6000"
    keys=["configs/config.json","audit/resume_audit.json","audit/resume_audit.md","audit/source_checkpoint_manifest.json","audit/config_diff.json",
          "training/export_manifest.json","training/window_metrics.csv","training/training_comparison.json","training/checkpoint_manifest.json",
          "training/rolling_m100_sac_hybrid.csv.gz","training/rolling_m150_sac_hybrid.csv.gz","training/rolling_m200_sac_hybrid.csv.gz",
          "dev300/all_6_checkpoint_metrics.csv","dev300/c1_ranking_sac_hybrid.csv","dev300/c1_selected_checkpoint.json","dev300/checkpoint_audit.json",
          "val_seen/journal.jsonl","val_seen/task_results.csv","val_seen/metrics.json","data/val_seen_sac_hybrid_metrics.json",
          "data/four_algo_val_seen_metrics.csv","data/four_algo_rankings.csv","data/four_algo_paired_bootstrap.csv","data/four_algo_verification.json",
          "plots/figures/fig1_sac_original_vs_hybrid_m100_m200.png","plots/figures/fig1_sac_original_vs_hybrid_m100_m200.pdf",
          "plots/figures/fig2_four_algo_reward_m100_m150_m200.png","plots/figures/fig2_four_algo_reward_zoom.png",
          "plots/figures/fig3_four_algo_m100_m200_three_metrics.png","plots/figures/fig4_sac_hybrid_dev300_c1.png",
          "plots/figures/fig5_four_algo_val_seen_bars.png","plots/figures/fig6_four_algo_joint_eval.png",
          "plots/figures/fig7_four_algo_resource.png","plots/figures/fig8_four_algo_energy.png","plots/figures/fig9_four_algo_double_objective_scatter.png",
          "plots/figures_manifest.json","K12_JOINT_E_SAC6000_FINAL_REPORT.md","REPRODUCE.md","RECOVERY_LOG.md"]
    existing=[f"{rel}/{k}" for k in keys if (gp.ROOT/k).exists()]
    missing_local=[k for k in keys if not (gp.ROOT/k).exists()]
    ver=gp.verify_remote_files(commit,existing)
    status=dc.read_json(dc.OPS/"push_status.json",{}) or {}
    stages=status.get("stages",{}) or {}
    all_stage_ok=all(bool(v.get("remote_verified")) for v in stages.values()) if stages else False
    out={"time":dc.now_bjt(),"local_commit":commit,"remote_commit":ver.get("remote_commit"),"remote_verified":bool(ver.get("remote_verified")),
         "tree_match":ver.get("tree_match"),"errors":ver.get("errors"),"checked_files":ver.get("checked_files"),
         "missing_expected_files":missing_local,"n_checked":len(ver.get("checked_files",[])),
         "stages":{k:{"commit":v.get("commit"),"remote_verified":v.get("remote_verified"),"time":v.get("time"),"files_count":v.get("files_count")} for k,v in stages.items()},
         "all_content_stages_remote_verified":bool(all_stage_ok),"branch":dc.CONFIG.get("branch"),
         "repo":"JLU-MCNS-MEC/Citynav-mec-rl","remote_branch_head_verified":ver.get("remote_commit")==commit}
    dc.write_json_atomic(dc.FINAL/"GITHUB_VERIFY.json",out)
    print(json.dumps({"ok":out["remote_verified"] and out["all_content_stages_remote_verified"] and not missing_local,"commit":commit,"n_checked":out["n_checked"],"missing":missing_local,"stages":{k:v["remote_verified"] for k,v in out["stages"].items()},"errors":out["errors"]},ensure_ascii=False,indent=1))
    return 0 if (out["remote_verified"] and out["all_content_stages_remote_verified"] and not missing_local) else 2
if __name__=="__main__": sys.exit(main())
