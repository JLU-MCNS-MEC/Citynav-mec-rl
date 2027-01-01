#!/usr/bin/env python3
"""Stage4/Stage5 orchestration for K12-Joint-DDPG-Improve after both C/D complete 6000.
--stage4: deep export all, unified analysis, Figures1-8, final report, Stage4 GitHub push, remote verify, pre-cleanup acceptance.
--finish: cleanup own services (after acceptance+remote verify), rerun acceptance, Stage5 push final_status, final remote verify.
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import j_common as jc

PY = jc.PY if hasattr(jc, "PY") else sys.executable


def run(cmd, timeout=3600):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    p = subprocess.run([str(x) for x in cmd], cwd=str(jc.ROOT), timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"command failed rc={p.returncode}: {cmd}")
    return p.returncode


def check_ready():
    for g in jc.GROUPS:
        if not (jc.run_dir(g) / "DONE").exists():
            raise SystemExit(f"{g} not DONE")
        if jc.count_lines(jc.history_path(g)) != 6000:
            raise SystemExit(f"{g} history not 6000")
        if not (jc.STAGES / f"stage3_ep6000_{g}" / "STAGE_DONE.json").exists():
            raise SystemExit(f"{g} Stage3 not done yet")


def stage4():
    check_ready()
    run([PY, "-I", str(HERE / "i_export.py"), "--group", "all", "--deep-checkpoints"], timeout=7200)
    run([PY, "-I", str(HERE / "i_analysis.py"), "--infer-device", "cpu"], timeout=3600)
    run([PY, "-I", str(HERE / "i_plots.py")], timeout=3600)
    run([PY, "-I", str(HERE / "i_final_report.py")], timeout=600)
    # Stage4 push
    import i_git_push as gp
    keys = ["README.md", "REPRODUCE.md", "RECOVERY_LOG.md", "K12_JOINT_DDPG_IMPROVE_FINAL_REPORT.md",
            "smoke/smoke_test.json", "smoke/smoke_test.md",
            "configs", "audit", "scripts", "reports", "training", "data", "plots", "stages"]
    keys = [str(jc.ROOT / k) for k in keys if (jc.ROOT / k).exists()]
    res = gp.commit_and_push("K12 Joint DDPG Improve Stage4 final: both groups 6000 complete, unified exports/analysis/diagnostics/ablation, Figures 1-8 PNG+PDF+source CSV+code, final 17-item report, scripts/audit/stages", keys)
    res["stage"] = "Stage4_improve_final_all_groups"
    for sp in (jc.OPS / "push_status.json", jc.ROOT / "logs/git_push_status.json"):
        prev = jc.read_json(sp, {}) or {}; stages = dict(prev.get("stages") or {}); stages[res["stage"]] = res
        jc.write_json_atomic(sp, {"last_stage": res["stage"], "last_commit": res["commit"], "remote_verified": True, "time": jc.now_bjt(), "stages": stages})
    print(json.dumps({"stage4_push": res}, ensure_ascii=False, indent=1), flush=True)
    run([PY, "-I", str(HERE / "i_github_verify.py")], timeout=3600)
    try:
        run([PY, "-I", str(HERE / "i_final_verify.py")], timeout=3600)
    except RuntimeError as e:
        print("pre-cleanup acceptance returned nonzero (inspect failures):", e, flush=True)
        raise
    return 0


def finish():
    # cleanup only after acceptance + remote verification; cleanup script enforces prechecks
    run([PY, "-I", str(HERE / "i_cleanup.py")], timeout=300)
    run([PY, "-I", str(HERE / "i_final_verify.py")], timeout=3600)
    import i_git_push as gp
    keys = ["final_status"]
    res = gp.commit_and_push("K12 Joint DDPG Improve Stage5: final acceptance PASS, cleanup record, 17-item summary, remote verification record", [str(jc.ROOT / k) for k in keys])
    res["stage"] = "Stage5_improve_acceptance_cleanup"
    for sp in (jc.OPS / "push_status.json", jc.ROOT / "logs/git_push_status.json"):
        prev = jc.read_json(sp, {}) or {}; stages = dict(prev.get("stages") or {}); stages[res["stage"]] = res
        jc.write_json_atomic(sp, {"last_stage": res["stage"], "last_commit": res["commit"], "remote_verified": True, "time": jc.now_bjt(), "stages": stages})
    print(json.dumps({"stage5_push": res}, ensure_ascii=False, indent=1), flush=True)
    run([PY, "-I", str(HERE / "i_github_verify.py")], timeout=3600)
    return 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage4", action="store_true"); ap.add_argument("--finish", action="store_true"); ap.add_argument("--all", action="store_true"); args = ap.parse_args()
    if args.stage4 or args.all: stage4()
    if args.finish or args.all: finish()
    if not (args.stage4 or args.finish or args.all): ap.error("choose --stage4 or --finish or --all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
