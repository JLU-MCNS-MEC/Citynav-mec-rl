#!/usr/bin/env python3
"""Staged GitHub pipeline for K12-Joint-A (Stage2 start, Stage3 milestones, Stage4 analysis, Stage5 final)."""
from __future__ import annotations
import argparse, fcntl, json, os, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc
import j_git_push as gp
import j_export as je
import j_train_export as jte

ALGOS = jc.ALGO_IDS
OPS = jc.OPS; LOG = jc.SERVER_LOG; PY = jc.PY
STATE = OPS / "pipeline_state.json"; PUSH = OPS / "push_status.json"


def now(): return jc.now_bjt()
def log(m):
    with open(LOG / "pipeline.log", "a", encoding="utf-8") as f: f.write(f"{now()} {m}\n")
def load(): return jc.read_json(STATE, {}) or {"stages": {}, "errors": []}
def save(st): jc.write_json_atomic(STATE, st)
def run(cmd, timeout=3600):
    log("RUN " + " ".join(str(x) for x in cmd))
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    log(f"RUN_DONE rc={r.returncode} out={(r.stdout or '')[-300:]} err={(r.stderr or '')[-300:]}")
    if r.returncode != 0:
        raise RuntimeError(f"cmd failed {cmd} rc={r.returncode} err={(r.stderr or '')[-600:]}")
    return r

def push_stage(stage, message, keys, verify):
    if stage in ["Stage2_training_start_configs_and_manifest", "Stage2b_all_six_launch_records"]:
        pass
    st = load()
    if st["stages"].get(stage, {}).get("status") == "done":
        return st["stages"][stage]
    keys = [k for k in keys if (ROOT / k).exists() or (ROOT / k).is_dir()]
    verify = [v for v in verify if (ROOT / v).exists()]
    if not keys:
        raise RuntimeError(f"no existing key files for {stage}")
    res = gp.commit_and_push(message, keys, verify_files=verify)
    pr = jc.read_json(PUSH, {}) or {}
    pr.setdefault("stages", {})[stage] = {"status": "done", "commit": res.get("commit"), "time": now(),
                                          "remote_verified": bool(res.get("remote_verified")),
                                          "experiment": "k12_joint_a"}
    pr["last_stage"] = stage; pr["last_commit"] = res.get("commit")
    pr["remote_verified"] = bool(res.get("remote_verified")); pr["time"] = now()
    jc.write_json_atomic(PUSH, pr)
    st = load(); st["stages"][stage] = {"status": "done", "time": now(), "commit": res.get("commit"),
                                        "remote_verified": bool(res.get("remote_verified"))}; save(st)
    log(f"PUSH_OK stage={stage} commit={res.get('commit')} verified={res.get('remote_verified')} files={res.get('files_count')}")
    return st["stages"][stage]

def counts():
    return {aid: len(je.load_rows(jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]["run_dir"])) for aid in ALGOS}

def make_run_manifest():
    ops = jc.read_json(OPS / "ops_state.json", {}) or {}
    jobs = ops.get("jobs", {}) or {}
    recs = {}
    for aid in ALGOS:
        tid = jc.CONFIG["algorithms"][aid]["id"]
        out = Path(jc.TASK_BY_ID[tid]["run_dir"])
        ec = out / "effective_config.json"
        dst = jc.TRAINING / f"effective_config_{aid}.json"
        if ec.exists():
            jc.TRAINING.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ec, dst)
        ent = jobs.get(aid, {}) or {}
        rows = je.load_rows(out)
        recs[aid] = {
            "algorithm": aid, "label": jc.ALGO_LABEL[aid], "task_id": tid, "task_name": jc.TASK_BY_ID[tid]["task_name"],
            "run_dir": str(out), "status": ent.get("status", "PENDING"), "pid": ent.get("pid"), "gpu": ent.get("gpu"),
            "attempts": ent.get("attempts", 0), "started": ent.get("started"), "last_launch": ent.get("last_launch"),
            "history_rows": len(rows), "last_episode": rows[-1].get("episode") if rows else None,
            "effective_config": str(dst) if dst.exists() else None,
            "config_sha256": jc.sha256_file(dst) if dst.exists() else None,
        }
    manifest = {
        "schema": "k12_joint_a_training_run_manifest_v1", "time": now(), "experiment": jc.EXP,
        "config": str(ROOT / "configs" / "config.json"), "config_sha256": jc.sha256_file(ROOT / "configs" / "config.json"),
        "tasks_file": jc.CONFIG["training_data"]["tasks_file"], "tasks_sha256": jc.CONFIG["training_data"]["tasks_sha256"],
        "mapping_file": jc.CONFIG["training_data"]["mapping_file"], "mapping_sha256": jc.CONFIG["training_data"]["mapping_sha256"],
        "baseline": "historical formal 1000x6 fixed-resource six algorithms (read-only), same task sequence verified",
        "jobs": recs,
        "target_episodes_per_algorithm": int(jc.TARGET_EPISODES), "target_total_episodes": int(jc.TARGET_TOTAL_EPISODES),
        "target_change_note": "revised from 6000 to 4000 per user directive 2026-12-30 13:23 BJT; first 4000 rows of unchanged 1000x6 mapping = 1000 tasks x 4 complete rounds",
        "note": "Six algorithms each fresh Ep0 seed42 to 4000 episodes (24000 total); training-only, no closed-loop evaluation.",
    }
    jc.write_json_atomic(jc.TRAINING / "run_manifest.json", manifest)
    return manifest

def stage2(st):
    if st["stages"].get("Stage2_training_start_configs_and_manifest", {}).get("status") == "done": return
    ops = jc.read_json(OPS / "ops_state.json", {}) or {}
    jobs = ops.get("jobs", {}) or {}
    if not jobs: log("STAGE2_NOT_READY_NO_OPS"); return
    started = [a for a in ALGOS if int((jobs.get(a, {}) or {}).get("attempts", 0)) >= 1 or (jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"] and Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"], "history.jsonl").exists())]
    if not started: log("STAGE2_NOT_READY"); return
    make_run_manifest()
    keys = ["configs", "scripts/j_ops.py", "scripts/j_train.py", "scripts/j_env.py", "scripts/j_action.py",
            "scripts/j_nets.py", "scripts/j_buffers.py", "scripts/j_common.py", "training/run_manifest.json"]
    keys += [f"training/effective_config_{a}.json" for a in ALGOS if (ROOT / "training" / f"effective_config_{a}.json").exists()]
    push_stage("Stage2_training_start_configs_and_manifest",
               "K12-Joint-A Stage2: formal training start - resolved configs, exact 1000x6 task mapping, independent six-algorithm launch manifest and effective configs",
               keys, ["training/run_manifest.json", "configs/config.json", "configs/episode_task_mapping_6000.csv"])

def stage2b(st):
    if st["stages"].get("Stage2b_all_six_launch_records", {}).get("status") == "done": return
    ops = jc.read_json(OPS / "ops_state.json", {}) or {}; jobs = ops.get("jobs", {}) or {}
    if len(jobs) < 6: log("STAGE2B_NOT_READY_JOBS"); return
    all_started = all(int((jobs.get(a, {}) or {}).get("attempts", 0)) >= 1 or Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"], "history.jsonl").exists() for a in ALGOS)
    if not all_started: log("STAGE2B_NOT_READY"); return
    make_run_manifest()
    push_stage("Stage2b_all_six_launch_records", "K12-Joint-A Stage2b: all six algorithm launch records confirmed with effective configs and task mapping",
               ["training/run_manifest.json", "scripts/j_ops.py", "configs/config.json", "configs/episode_task_mapping_6000.csv"],
               ["training/run_manifest.json"])

def stage3(st, ms):
    name = f"Stage3_stage_ep{ms}"
    if st["stages"].get(name, {}).get("status") == "done": return
    c = counts()
    if not all(c[a] >= ms for a in ALGOS):
        log(f"STAGE3_EP{ms}_WAIT counts={c}"); return
    make_run_manifest()
    if not (jc.STAGES / f"stage_ep{ms}" / "STAGE_DONE.json").exists():
        run([PY, "-I", str(ROOT / "scripts" / "j_train_export.py"), "--milestone", str(ms)], 3600)
    keys = ["training", "stages", f"stages/stage_ep{ms}", "data", "plots", "reports", "configs", "scripts", "TARGET_CHANGE_4000.md"]
    push_stage(name,
               f"K12-Joint-A Stage3: intermediate training milestone ep{ms} for six joint-action algorithms (per-episode exports, rolling windows, resource saturation, stage report and curves)",
               keys,
               [f"stages/stage_ep{ms}/STAGE_REPORT.md", f"stages/stage_ep{ms}/stage_metrics.csv",
                f"plots/stage_ep{ms}_reward_m100_m150_m200.png", f"plots/stage_ep{ms}_resource_m200.png"])

def stage4(st):
    """Lightweight final push after all six reach target 4000 (diagnostics deferred per user directive)."""
    name = "Stage4_training_complete_results_export"
    if st["stages"].get(name, {}).get("status") == "done": return
    c = counts()
    if not all(c[a] >= int(jc.TARGET_EPISODES) for a in ALGOS):
        log(f"STAGE4_WAIT counts={c} target={int(jc.TARGET_EPISODES)}"); return
    if not all((Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"]) / "DONE").exists() for a in ALGOS):
        log("STAGE4_WAIT_DONE"); return
    make_run_manifest()
    run([PY, "-I", str(ROOT / "scripts" / "j_train_export.py"), "--final"], 1800)
    run([PY, "-I", str(ROOT / "scripts" / "j_export_final_summary.py")], 900)
    keys = ["scripts", "configs", "training", "audit", "stages", "docs", "README.md", "REPRODUCE.md",
            "TARGET_CHANGE_4000.md", "RECOVERY_LOG.md", "STATE_SEMANTICS_AUDIT.md", "BASELINE_CONFIG_AUDIT.md",
            "ACTION_SPACE_CHANGELOG.md", "PRETRAIN_VALIDATION_REPORT.md", "baseline_config_registry.json",
            "baseline_vs_joint_config.csv", "plots"]
    res = push_stage(name,
               f"K12-Joint-A Stage4 training complete at target {int(jc.TARGET_EPISODES)} episodes/algorithm (user-revised from 6000; 1000 tasks x 4 complete rounds): six algorithms final histories/rolling exports, completion summary, code/configs/docs, checkpoint references; diagnostic analysis/figures/final report temporarily deferred per user directive",
               keys,
               ["training/final_training_completion.json", "training/final_training_summary.csv",
                "training/run_manifest.json", "TARGET_CHANGE_4000.md", "README.md", "REPRODUCE.md"])
    if res.get("remote_verified"):
        jc.write_json_atomic(OPS / "PIPELINE_DONE.json", {"time": now(), "all_done": True, "light_final": True,
                                                          "analysis_deferred": True,
                                                          "stage": name, "commit": res.get("commit"),
                                                          "remote_verified": True,
                                                          "note": "Training results/code pushed and remote verified; 90-min diagnostic analysis package deferred per user directive 2026-12-30."})
        log("PIPELINE_DONE (light training results push; diagnostics deferred) written")

def stage5(st):
    name = "Stage5_final_figures_report_acceptance"
    if st["stages"].get(name, {}).get("status") == "done": return
    if st["stages"].get("Stage4_final_training_diagnostics_and_counterfactual", {}).get("status") != "done":
        log("STAGE5_WAIT_STAGE4"); return
    if not (ROOT / "scripts" / "j_plots.py").exists() or not (ROOT / "scripts" / "j_final_report.py").exists():
        log("STAGE5_SCRIPTS_MISSING"); return
    make_run_manifest()
    run([PY, "-I", str(ROOT / "scripts" / "j_plots.py")], 7200)
    run([PY, "-I", str(ROOT / "scripts" / "j_final_report.py")], 1800)
    keys = ["scripts", "configs", "audit", "data", "reports", "plots", "training", "final_status",
            "docs", "README.md", "REPRODUCE.md", "K12_JOINT_A_FINAL_REPORT.md", "monitor",
            "STATE_SEMANTICS_AUDIT.md", "BASELINE_CONFIG_AUDIT.md", "ACTION_SPACE_CHANGELOG.md",
            "PRETRAIN_VALIDATION_REPORT.md", "RECOVERY_LOG.md", "baseline_config_registry.json", "baseline_vs_joint_config.csv", "TARGET_CHANGE_4000.md"]
    push_stage(name, "K12-Joint-A Stage5 FINAL: all six joint-action 1000x4-prefix (ep4000 target per user directive) training results, fixed-resource comparison, resource saturation/dynamics/counterfactual diagnostics, Figures 1-10 + sources, final report, acceptance checklist, manifests and reproduce guide",
               keys, ["K12_JOINT_A_FINAL_REPORT.md", "final_status/acceptance_checklist.json",
                      "final_status/checkpoint_manifest.csv", "plots/plots_manifest.json",
                      "final_status/final_audit.json", "final_status/completion_manifest.json", "final_status/REPRODUCE.md"])
    res = load()["stages"].get(name, {})
    jc.write_json_atomic(jc.FINAL / "GITHUB_VERIFY.json", {"time": now(), "stage": name, "commit": res.get("commit"),
                                                         "remote_verified": bool(res.get("remote_verified"))})
    run([PY, "-I", str(ROOT / "scripts" / "j_final_report.py"), "--post-push"], 1800)
    keys2 = ["K12_JOINT_A_FINAL_REPORT.md", "final_status/GITHUB_VERIFY.json", "final_status/acceptance_checklist.json",
             "final_status/final_audit.json", "final_status/checkpoint_manifest.csv", "final_status/checkpoint_manifest.json",
             "final_status/completion_manifest.json", "final_status/REPRODUCE.md"]
    push_stage("Stage5b_remote_verification_record", "K12-Joint-A Stage5b: record remote-verified final delivery commit, post-push acceptance/audit/checkpoint manifest status",
               keys2, ["K12_JOINT_A_FINAL_REPORT.md", "final_status/GITHUB_VERIFY.json", "final_status/acceptance_checklist.json"])
    # after Stage5b verified write PIPELINE_DONE (cleanup executed separately / Stage6)
    st2 = load(); res2 = st2["stages"].get("Stage5b_remote_verification_record", {})
    if res.get("remote_verified") and res2.get("remote_verified"):
        jc.write_json_atomic(jc.FINAL / "GITHUB_VERIFY.json", {"time": now(), "stage": name,
                                                             "stage5_commit": res.get("commit"), "stage5b_commit": res2.get("commit"),
                                                             "commit": res.get("commit"), "remote_verified": True,
                                                             "stage5_remote_verified": True, "stage5b_remote_verified": True,
                                                             "stages_verified": ["Stage0", "Stage1", "Stage2", "Stage2b", "Stage3_1500", "Stage3_3000", "Stage4", "Stage5", "Stage5b"]})
        jc.write_json_atomic(OPS / "PIPELINE_DONE.json", {"time": now(), "all_done": True,
                                                          "stage5_commit": res.get("commit"),
                                                          "stage5b_commit": res2.get("commit"),
                                                          "remote_verified": True})
        log("PIPELINE_DONE written after Stage5b verification")
        try:
            run([PY, "-I", str(ROOT / "scripts" / "j_final_report.py"), "--post-push"], 1800)
            log("FINAL_REPORT_POSTPUSH_REFRESHED after Stage5b verification")
        except Exception as e:
            log(f"FINAL_REPORT_POSTPUSH_REFRESH_ERR {type(e).__name__}: {e}")

def run_once():
    jc.ensure_dirs(); lf = open(OPS / "pipeline.lock", "w")
    try: fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: log("ANOTHER PIPELINE HOLDS LOCK"); return 3
    st = load(); st["time"] = now(); save(st)
    for fn in (lambda: stage2(st), lambda: stage2b(st),
               lambda: stage3(st, 1500), lambda: stage3(st, 3000),
               lambda: stage4(st)):
        try: fn()
        except Exception as e:
            log(f"STAGE_EXC {type(e).__name__}: {e}")
            st = load(); st.setdefault("errors", []).append({"time": now(), "error": str(e)[:400]}); save(st)
    jc.write_json_atomic(OPS / "pipeline_heartbeat.json", {"time": now(), "epoch": time.time(), "pid": os.getpid()})
    return 0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--once", action="store_true"); args = ap.parse_args()
    if args.once: return run_once()
    while True:
        run_once(); time.sleep(60)

if __name__ == "__main__":
    sys.exit(main())
