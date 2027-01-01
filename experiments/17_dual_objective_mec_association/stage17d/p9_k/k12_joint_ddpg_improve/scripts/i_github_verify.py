#!/usr/bin/env python3
"""Verify remote GitHub commit/tree and all key files/figures/stages via authenticated API; write final_status/GITHUB_VERIFY.json."""
from __future__ import annotations
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import j_common as jc
import i_git_push as gp


def main():
    jc.ensure_dirs()
    rc = gp.git(["rev-parse", "HEAD"], 30); commit = rc[1].strip() if rc[0] == 0 else None
    if not commit: raise SystemExit("no local HEAD")
    rel = str(jc.ROOT.relative_to(gp.REPO))
    keys = ["configs/config.json", "configs/train1000_tasks.json", "configs/episode_task_mapping_6000.csv",
            "README.md", "REPRODUCE.md", "RECOVERY_LOG.md", "K12_JOINT_DDPG_IMPROVE_FINAL_REPORT.md",
            "audit/AUDIT_AND_DESIGN.md", "audit/audit_summary.json", "audit/config_diff.csv", "audit/config_diff.json",
            "audit/source_equivalence.json", "audit/expert_mapping.json", "audit/h2_reference_check.json",
            "audit/smoke_test.json", "audit/implementation_audit.json", "smoke/smoke_test.json", "smoke/smoke_test.md",
            "stages/STAGE_INDEX.json"]
    # scripts
    for p in sorted((jc.ROOT / "scripts").glob("*.py")): keys.append(str(p.relative_to(jc.ROOT)))
    # training all groups
    for g in jc.ALL_GROUPS:
        for fn in [f"per_episode_{g}.csv.gz", f"rolling_m100_{g}.csv.gz", f"rolling_m150_{g}.csv.gz", f"rolling_m200_{g}.csv.gz",
                   f"window_metrics_{g}.csv", f"window_metrics_{g}.json", f"stability_convergence_{g}.json",
                   f"last500_{g}.json", f"last1000_{g}.json", f"resource_energy_{g}.csv", f"checkpoint_manifest_{g}.json",
                   f"episode_latency_components_{g}.json"]:
            if (jc.TRAINING / fn).exists() or g != "h2": keys.append(f"training/{fn}")
        if g != "h2": keys.append(f"data/group_{g}_summary.json")
    keys += ["training/unified_summary.json", "training/comparison_last500_all_groups.csv", "training/comparison_last500_deltas.csv",
             "training/comparison_last1000_all_groups.csv", "training/per1000_metrics_all_groups.csv", "training/convergence_all_groups.csv",
             "training/stability_all_groups.csv", "training/resource_energy_all_groups.csv", "training/c_diagnostics_windows.csv",
             "training/c_diagnostics_windows.json", "training/d_gradient_diagnostics_windows.csv", "training/d_gradient_diagnostics_windows.json",
             "training/behavior_concentration_comparison.json", "training/ablation_analysis.json", "training/efficiency_cost_all_groups.csv",
             "training/inference_timing.json"]
    # figures from manifest
    man = jc.read_json(jc.PLOTS / "figures_manifest.json", {}) or {}
    keys.append("plots/figures_manifest.json")
    for f in man.get("figures", []) or []:
        for k in ("png", "pdf"):
            p = Path(f.get(k, ""))
            if p.is_absolute():
                try: keys.append(str(p.relative_to(jc.ROOT)))
                except Exception: pass
        for c in f.get("source_csv", []) or []:
            p = Path(c)
            if p.is_absolute():
                try: keys.append(str(p.relative_to(jc.ROOT)))
                except Exception: pass
        ss = f.get("source_script")
        if ss:
            p = Path(ss)
            if p.is_absolute():
                try: keys.append(str(p.relative_to(jc.ROOT)))
                except Exception: pass
    for p in sorted((jc.SRC).glob("*")):
        if p.is_file(): keys.append(str(p.relative_to(jc.ROOT)))
    # stages all files
    if jc.STAGES.exists():
        for p in sorted(jc.STAGES.rglob("*")):
            if p.is_file(): keys.append(str(p.relative_to(jc.ROOT)))
    # final status (exclude GITHUB_VERIFY itself since it is being written). Dynamic live progress reports are not remote-verified keys.
    for fn in ("FINAL_REPORT_17_ITEMS.md", "acceptance_checklist.json", "final_report_summary.json", "SERVICE_CLEANUP_RECORD.json", "SERVICE_CLEANUP_RECORD.md"):
        if (jc.FINAL / fn).exists(): keys.append(f"final_status/{fn}")
    keys = list(dict.fromkeys(keys))
    existing = []; missing_local = []; not_in_commit = []
    for k in keys:
        if not (jc.ROOT / k).exists():
            missing_local.append(k); continue
        rk = f"{rel}/{k}"
        rc, _, _ = gp.git(["cat-file", "-e", f"{commit}:{rk}"], 30)
        if rc == 0: existing.append(rk)
        else: not_in_commit.append(k)
    ver = gp.verify_remote_files(commit, existing)
    status = jc.read_json(jc.OPS / "push_status.json", {}) or jc.read_json(jc.ROOT / "logs/git_push_status.json", {}) or {}
    stages = status.get("stages", {}) or {}
    required_prefixes = ["Stage0", "Stage1_ddpg_c", "Stage1_ddpg_d", "Stage2_ddpg_c", "Stage2_ddpg_d", "Stage3_ddpg_c", "Stage3_ddpg_d", "Stage4"]
    req_ok = {p: any(str(k).startswith(p) for k in stages) for p in required_prefixes}
    all_stage_ok = all(bool(v.get("remote_verified")) for v in stages.values()) if stages else False
    out = {"time": jc.now_bjt(), "local_commit": commit, "remote_commit": ver.get("remote_commit"), "remote_verified": bool(ver.get("remote_verified")),
           "tree_match": ver.get("tree_match"), "errors": ver.get("errors"), "checked_files": ver.get("checked_files"),
           "missing_expected_files": missing_local, "not_in_commit_local_files": not_in_commit, "n_checked": len(ver.get("checked_files", [])),
           "stages": {k: {"commit": v.get("commit"), "remote_verified": v.get("remote_verified"), "time": v.get("time"),
                          "files_count": v.get("files_count"), "stage": v.get("stage")} for k, v in stages.items()},
           "required_stage_prefixes_present": req_ok, "all_stages_remote_verified": bool(all_stage_ok),
           "branch": jc.CONFIG.get("branch"), "repo": "JLU-MCNS-MEC/Citynav-mec-rl", "remote_branch_head_verified": ver.get("remote_commit") == commit}
    jc.write_json_atomic(jc.FINAL / "GITHUB_VERIFY.json", out)
    print(json.dumps({"ok": out["remote_verified"] and out["all_stages_remote_verified"] and all(req_ok.values()) and not missing_local,
                      "commit": commit, "n_checked": out["n_checked"], "missing": missing_local[:20], "n_missing": len(missing_local),
                      "required_stage_prefixes_present": req_ok,
                      "stages": {k: v["remote_verified"] for k, v in out["stages"].items()}, "errors": out["errors"]}, ensure_ascii=False, indent=1))
    return 0 if (out["remote_verified"] and out["all_stages_remote_verified"] and all(req_ok.values()) and not missing_local) else 2


if __name__ == "__main__":
    sys.exit(main())
