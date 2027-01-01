#!/usr/bin/env python3
"""Verify final GitHub remote commit/tree and key files via authenticated API; write final_status/GITHUB_VERIFY.json."""
from __future__ import annotations
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import h_common as hc
import h_git_push as gp


def main():
    hc.ensure_dirs()
    rc = gp.git(["rev-parse", "HEAD"], 30); commit = rc[1].strip() if rc[0] == 0 else None
    if not commit: raise SystemExit("no local HEAD")
    rel = str(hc.ROOT.relative_to(gp.REPO))
    keys = ["configs/config.json",
            "audit/config_diff.csv", "audit/config_diff.json", "audit/network_audit.md", "audit/network_audit.json",
            "audit/initialization_audit.json", "audit/episode_mapping_audit.json", "audit/optimizer_audit.json",
            "audit/smoke_test.json", "audit/h0_reference_check.json"]
    for g in hc.ALL_GROUPS:
        keys += [f"data/group_{g}_summary.json", f"training/per_episode_{g}.csv.gz", f"training/rolling_m100_{g}.csv.gz",
                 f"training/rolling_m150_{g}.csv.gz", f"training/rolling_m200_{g}.csv.gz", f"training/window_metrics_{g}.csv",
                 f"training/window_metrics_{g}.json", f"training/last500_{g}.json", f"training/last1000_{g}.json",
                 f"training/diagnostics_{g}.json", f"training/resource_energy_{g}.csv", f"training/checkpoint_manifest_{g}.json",
                 f"training/step_episode_stats_{g}.csv.gz"]
    keys += ["training/unified_summary.json", "training/window_metrics_all_groups.csv", "training/window_metrics_all_groups.json",
             "training/last500_all_groups.csv", "training/last1000_all_groups.csv", "training/stability_metrics_all_groups.csv",
             "training/stability_metrics_all_groups.json", "training/convergence_efficiency_all_groups.csv",
             "training/convergence_efficiency_all_groups.json", "training/interaction_analysis.csv", "training/interaction_analysis.json",
             "training/sample_efficiency_all_groups.csv", "training/resource_energy_all_groups.csv",
             "reports/STAGE1_H1_REPORT.md", "reports/STAGE1_H2_REPORT.md", "reports/STAGE1_H3_REPORT.md",
             "reports/UNIFIED_TRAINING_ANALYSIS.md", "plots/figures_manifest.json",
             "scripts/h_plots.py", "K12_JOINT_DDPG_HYPERPARAM_FINAL_REPORT.md", "README.md", "REPRODUCE.md", "RECOVERY_LOG.md"]
    for g in hc.GROUPS:
        keys += [f"plots/stage1_{g}_vs_h0.png", f"plots/stage1_{g}_vs_h0.pdf", f"plots/source/stage1_{g}_vs_h0_source.csv",
                 f"plots/source/stage1_{g}_vs_h0_source.py", f"plots/figures_manifest_stage1_{g}.json"]
    # add all Figure1-9 png/pdf/source csv from manifest
    man = hc.read_json(hc.PLOTS / "figures_manifest.json", {}) or {}
    for f in man.get("figures", []) or []:
        for k in ("png", "pdf"):
            p = Path(f.get(k, ""))
            if p.is_absolute():
                try: keys.append(str(p.relative_to(hc.ROOT)))
                except Exception: pass
        for c in f.get("source_csv", []) or []:
            p = Path(c)
            if p.is_absolute():
                try: keys.append(str(p.relative_to(hc.ROOT)))
                except Exception: pass
        ss = f.get("source_script")
        if ss:
            p = Path(ss)
            if p.is_absolute():
                try: keys.append(str(p.relative_to(hc.ROOT)))
                except Exception: pass
    keys = list(dict.fromkeys(keys))
    existing = [f"{rel}/{k}" for k in keys if (hc.ROOT / k).exists()]
    missing_local = [k for k in keys if not (hc.ROOT / k).exists()]
    ver = gp.verify_remote_files(commit, existing)
    status = hc.read_json(hc.OPS / "push_status.json", {}) or hc.read_json(hc.LOGS / "git_push_status.json", {}) or {}
    stages = status.get("stages", {}) or {}
    # content stages: Stage0, Stage1*, Stage2* all remote verified
    content_stages = {k: v for k, v in stages.items() if str(k).startswith(("Stage0", "Stage1", "Stage2"))}
    all_stage_ok = all(bool(v.get("remote_verified")) for v in content_stages.values()) if content_stages else False
    out = {"time": hc.now_bjt(), "local_commit": commit, "remote_commit": ver.get("remote_commit"), "remote_verified": bool(ver.get("remote_verified")),
           "tree_match": ver.get("tree_match"), "errors": ver.get("errors"), "checked_files": ver.get("checked_files"),
           "missing_expected_files": missing_local, "n_checked": len(ver.get("checked_files", [])),
           "stages": {k: {"commit": v.get("commit"), "remote_verified": v.get("remote_verified"), "time": v.get("time"), "files_count": v.get("files_count")} for k, v in stages.items()},
           "all_content_stages_remote_verified": bool(all_stage_ok), "branch": hc.CONFIG.get("branch"),
           "repo": "JLU-MCNS-MEC/Citynav-mec-rl", "remote_branch_head_verified": ver.get("remote_commit") == commit}
    hc.write_json_atomic(hc.FINAL / "GITHUB_VERIFY.json", out)
    print(json.dumps({"ok": out["remote_verified"] and out["all_content_stages_remote_verified"] and not missing_local, "commit": commit,
                      "n_checked": out["n_checked"], "missing": missing_local, "n_missing": len(missing_local),
                      "stages": {k: v["remote_verified"] for k, v in out["stages"].items()}, "errors": out["errors"]}, ensure_ascii=False, indent=1))
    return 0 if (out["remote_verified"] and out["all_content_stages_remote_verified"] and not missing_local) else 2


if __name__ == "__main__":
    sys.exit(main())
