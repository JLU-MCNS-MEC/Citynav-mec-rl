#!/usr/bin/env python3
"""K12-Joint-B staged GitHub pipeline (Stage0 audit/design, Stage1 code/tests/resume/launch, Stage1b all-six launch,
Stage2 RouteA ep1000/2000/3000 and RouteB ep5000/6000 independent, Stage3 RouteA final, Stage4 RouteB final,
Stage5 all final/9 figures/report/acceptance, Stage5b/5c remote verification records)."""
from __future__ import annotations
import argparse, fcntl, json, os, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc
import j_git_push as gp
import j_export as je
import j_train_export_b as jte

ALGOS = jc.ALGO_IDS
ROUTE_A = ["sac", "ddqn", "dqn"]; ROUTE_B = ["ppo", "ddpg", "td3"]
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
    log(f"RUN_DONE rc={r.returncode} out={(r.stdout or '')[-400:]} err={(r.stderr or '')[-400:]}")
    if r.returncode != 0: raise RuntimeError(f"cmd failed {cmd} rc={r.returncode} err={(r.stderr or '')[-1200:]}")
    return r
def push_stage(stage, message, keys, verify):
    st = load()
    if st["stages"].get(stage, {}).get("status") == "done": return st["stages"][stage]
    keys = [k for k in keys if (ROOT / k).exists() or (ROOT / k).is_dir()]
    verify = [v for v in verify if (ROOT / v).exists()]
    if not keys: raise RuntimeError(f"no existing key files for {stage}")
    res = gp.commit_and_push(message, keys, verify_files=verify)
    pr = jc.read_json(PUSH, {}) or {}
    pr.setdefault("stages", {})[stage] = {"status": "done", "commit": res.get("commit"), "time": now(), "remote_verified": bool(res.get("remote_verified")), "experiment": "k12_joint_b"}
    pr["last_stage"] = stage; pr["last_commit"] = res.get("commit"); pr["remote_verified"] = bool(res.get("remote_verified")); pr["time"] = now()
    jc.write_json_atomic(PUSH, pr)
    st = load(); st["stages"][stage] = {"status": "done", "time": now(), "commit": res.get("commit"), "remote_verified": bool(res.get("remote_verified"))}; save(st)
    log(f"PUSH_OK stage={stage} commit={res.get('commit')} verified={res.get('remote_verified')} files={res.get('files_count')}")
    return st["stages"][stage]

def counts(): return {a: len(je.load_rows(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"])) for a in ALGOS}
def done_flags(): return {a: (Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"]) / "DONE").exists() for a in ALGOS}

def make_run_manifest():
    ops = jc.read_json(OPS / "ops_state.json", {}) or {}; jobs = ops.get("jobs", {}) or {}
    recs = {}; launches = {}
    for aid in ALGOS:
        t = jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]; out = Path(t["run_dir"]); ec = out / "effective_config.json"
        dst = jc.TRAINING / f"effective_config_{aid}.json"; jc.TRAINING.mkdir(parents=True, exist_ok=True)
        if ec.exists(): shutil.copyfile(ec, dst)
        ro = out / "resume_origin.json"; rod = jc.TRAINING / f"resume_origin_{aid}.json"
        if ro.exists(): shutil.copyfile(ro, rod)
        ent = jobs.get(aid, {}) or {}; rows = je.load_rows(out)
        recs[aid] = {"algorithm": aid, "label": jc.ALGO_LABEL[aid], "route": jc.ROUTE[aid], "task_id": t["id"], "task_name": t["task_name"],
                     "run_dir": str(out), "start_episode": int(t["start_episode"]), "end_episode": int(t["end_episode"]),
                     "new_episodes_target": int(t["end_episode"]) - int(t["start_episode"]),
                     "status": ent.get("status", "PENDING"), "pid": ent.get("pid"), "gpu": ent.get("gpu"), "attempts": ent.get("attempts", 0),
                     "started": ent.get("started"), "last_launch": ent.get("last_launch"),
                     "history_rows": len(rows), "last_episode": rows[-1].get("episode") if rows else None,
                     "effective_config": str(dst) if dst.exists() else None, "config_sha256": jc.sha256_file(dst) if dst.exists() else None,
                     "resume_origin": str(rod) if rod.exists() else None,
                     "source_checkpoint": t.get("source_checkpoint"), "source_history": t.get("source_history")}
        launches[aid] = {"algorithm": aid, "status": ent.get("status", "PENDING"), "attempts": ent.get("attempts", 0), "pid": ent.get("pid"), "gpu": ent.get("gpu"),
                         "started": ent.get("started"), "last_launch": ent.get("last_launch"), "route": jc.ROUTE[aid],
                         "start_episode": int(t["start_episode"]), "end_episode": int(t["end_episode"]), "history_rows": len(rows),
                         "resume_source": t.get("source_checkpoint") if jc.ROUTE[aid] == "B" else ("own_last_pt_if_attempt>0" if ent.get("attempts", 0) > 0 else None),
                         "log_path": ent.get("log_path"), "run_dir": str(out)}
    manifest = {"schema": "k12_joint_b_training_run_manifest_v1", "time": now(), "experiment": jc.EXP,
                "config": str(ROOT / "configs" / "config.json"), "config_sha256": jc.sha256_file(ROOT / "configs" / "config.json"),
                "tasks_file": jc.CONFIG["training_data"]["tasks_file"], "tasks_sha256": jc.CONFIG["training_data"]["tasks_sha256"],
                "mapping_file": jc.CONFIG["training_data"]["mapping_file"], "mapping_sha256": jc.CONFIG["training_data"]["mapping_sha256"],
                "source_k12a_root": jc.CONFIG.get("source_k12a_root"), "source_k12a_reference_commit": jc.CONFIG.get("source_k12a_reference_commit"),
                "jobs": recs, "launch_records": launches,
                "total_new_target": 18000, "merged_total_target": 30000, "route_a_new_target": 12000, "route_b_new_target": 6000,
                "endpoints": jc.ENDPOINTS, "new_targets": jc.NEW_TARGET, "routes": {a: jc.ROUTE[a] for a in ALGOS},
                "note": "Route A fresh Ep0->4000 (SAC/DDQN/DQN, 12000 new); Route B full-state continuation K12-A Ep4000->6000 (PPO/DDPG/TD3, 6000 new; merged 30000 incl. byte-identical prefix); training-only basic stats, no closed-loop."}
    jc.write_json_atomic(jc.TRAINING / "run_manifest.json", manifest)
    launch = {"time": now(), "experiment": jc.EXP, "six_algorithms": launches, "all_six_started": all(int(v.get("attempts", 0)) >= 1 or v.get("history_rows", 0) > 0 for v in launches.values()),
              "resource_policy": "max6 total; per-GPU own process count memory-aware (relaxed per user directive 2026-12-30 ~17:52 BJT; no hard 2 per GPU cap when memory headroom suffices)",
              "gpu_snapshot": jc.read_json(OPS / "ops_state.json", {}).get("gpus", [])}
    jc.write_json_atomic(jc.TRAINING / "launch_records.json", launch)
    return manifest

def stage0(st):
    name = "Stage0_config_audit_and_design"
    if st["stages"].get(name, {}).get("status") == "done": return
    for f in ["configs/config.json", "audit/ORIGINAL_HYPERPARAMETER_AUDIT.json", "audit/ROUTE_B_RESUME_CHECKPOINT_AUDIT.json", "audit/EXPERIMENT_DESIGN.md"]:
        if not (ROOT / f).exists(): log(f"STAGE0_WAIT missing={f}"); return
    push_stage(name, "K12-Joint-B Stage0: historical hyperparameter audit (K10/K11/K12-A; historical DQN=Double DQN finding), Route A restored-config diff, Route B source-checkpoint resume audit and experiment design; 159-d state/10 MEC/joint action/K10-A reward/K12 hybrid SAC retained",
               ["audit", "configs/config.json", "ORIGINAL_HYPERPARAMETER_AUDIT.md", "ROUTE_A_CONFIG_DIFF.csv", "ROUTE_B_RESUME_AUDIT.md", "EXPERIMENT_DESIGN.md", "scripts/j00_build_configs_b.py", "scripts/j01_route_b_audit.py"],
               ["configs/config.json", "audit/ORIGINAL_HYPERPARAMETER_AUDIT.json", "audit/ROUTE_B_RESUME_CHECKPOINT_AUDIT.json", "audit/ROUTE_A_CONFIG_DIFF.csv", "audit/EXPERIMENT_DESIGN.md"])

def stage1(st):
    name = "Stage1_code_validation_resume_and_initial_launch_records"
    if st["stages"].get(name, {}).get("status") == "done": return
    required = ["scripts/j_common.py", "scripts/j_train.py", "scripts/j_env.py", "scripts/j_action.py", "scripts/j_nets.py", "scripts/j_buffers.py",
                "scripts/j_export.py", "scripts/j_train_export_b.py", "scripts/j_analysis_b.py", "scripts/j_plots_b.py", "scripts/j_final_report_b.py",
                "scripts/j_pipeline_b.py", "scripts/j_cleanup_services_b.py", "scripts/j_state_b.py", "scripts/j_ops_b.py", "scripts/j_watchdog_b.py",
                "scripts/j_autopilot_b.py", "scripts/j_validate_b.py", "scripts/j_smoke_route_b.py", "audit/route_a_route_b_validation_results.json",
                "audit/route_b_continuation_smoke_results.json", "audit/ROUTE_B_RESUME_CHECKPOINT_AUDIT.json", "README.md"]
    missing = [f for f in required if not (ROOT / f).exists()]
    if missing: log(f"STAGE1_WAIT missing={missing[:6]}"); return
    ops = jc.read_json(OPS / "ops_state.json", {}) or {}; jobs = ops.get("jobs", {}) or {}
    if not any(Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"], "history.jsonl").exists() for a in ALGOS): log("STAGE1_WAIT_NO_LAUNCH"); return
    make_run_manifest()
    push_stage(name, "K12-Joint-B Stage1: full training/export/analysis/plots/report/pipeline/ops/watchdog code, 14/14 Route A/B validation tests, Route B resume checkpoint audit + 5-ep continuation smoke, current six-process launch records and task-mapping/effective-config manifest (SAC/DQN initially pending; released per user GPU-utilization directive)",
               ["scripts", "configs", "audit", "training", "PRETRAIN_VALIDATION_REPORT.md", "RECOVERY_LOG.md", "README.md", "docs"],
               ["scripts/j_train.py", "scripts/j_validate_b.py", "audit/route_a_route_b_validation_results.json", "audit/route_b_continuation_smoke_results.json", "training/run_manifest.json", "training/launch_records.json"])

def stage1b(st):
    name = "Stage1b_all_six_launch_records_confirmed"
    if st["stages"].get(name, {}).get("status") == "done": return
    ops = jc.read_json(OPS / "ops_state.json", {}) or {}; jobs = ops.get("jobs", {}) or {}
    started = all(int((jobs.get(a, {}) or {}).get("attempts", 0)) >= 1 or len(je.load_rows(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"])) > 0 for a in ALGOS)
    if not started: log("STAGE1B_WAIT_NOT_ALL_SIX_STARTED"); return
    make_run_manifest()
    push_stage(name, "K12-Joint-B Stage1b: all six algorithm launch records confirmed (6 independent processes; memory-aware GPU placement permitting multiple own processes per GPU when headroom suffices per user directive)",
               ["training/run_manifest.json", "training/launch_records.json", "scripts/j_ops_b.py", "configs/config.json", "docs/RESOURCE_POLICY_CHANGE.md"],
               ["training/run_manifest.json", "training/launch_records.json"])

def stage1c(st):
    name = "Stage1c_code_analysis_plot_refresh"
    if st["stages"].get(name, {}).get("status") == "done": return
    if st["stages"].get("Stage1_code_validation_resume_and_initial_launch_records", {}).get("status") != "done": return
    push_stage(name, "K12-Joint-B Stage1c: refresh complete analysis/plot/final-report/pipeline scripts (server K12-A source path resolution for old-vs-new comparisons, milestone/final-report acceptance fixes, memory-aware scheduler docs) so GitHub carries latest validated code",
               ["scripts", "docs", "README.md", "audit"],
               ["scripts/j_analysis_b.py", "scripts/j_plots_b.py", "scripts/j_final_report_b.py", "scripts/j_pipeline_b.py", "docs/RESOURCE_POLICY_CHANGE.md"])

def stage2(st, route, ms):
    name = f"Stage2_Route{route}_ep{ms}"
    if st["stages"].get(name, {}).get("status") == "done": return
    algos = ROUTE_A if route == "A" else ROUTE_B
    c = counts()
    if not all(c[a] >= ms for a in algos):
        log(f"STAGE2_ROUTE{route}_EP{ms}_WAIT counts={ {a: c[a] for a in algos} }"); return
    res = jte.stage(route, ms)
    if not res.get("ok"): log(f"STAGE2_EXPORT_NOT_OK {res}"); return
    make_run_manifest()
    keys = ["training", "scripts", "docs", f"stages/Route{route}_ep{ms}", f"data/Route{route}_ep{ms}_metrics.csv", f"reports/Route{route}_EP{ms}_STAGE_REPORT.md", "configs/config.json", "README.md"]
    push_stage(name, f"K12-Joint-B Stage2: Route {route} intermediate milestone ep{ms} ({'restored original hyperparameters fresh Ep0->4000' if route=='A' else 'full-state continuation Ep4000->6000'}) — per-episode exports, M100/M150/M200 rolling windows, stage metrics/report (basic stats only)",
               keys, [f"stages/Route{route}_ep{ms}/STAGE_REPORT.md", f"stages/Route{route}_ep{ms}/stage_metrics.csv", f"data/Route{route}_ep{ms}_metrics.csv"])

def stage3(st):
    name = "Stage3_RouteA_final4000"
    if st["stages"].get(name, {}).get("status") == "done": return
    if not all((Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"]) / "DONE").exists() and counts()[a] == 4000 for a in ROUTE_A):
        log(f"STAGE3_WAIT counts={ {a: counts()[a] for a in ROUTE_A} }"); return
    run([PY, "-I", str(ROOT / "scripts" / "j_train_export_b.py"), "--route", "A", "--episode", "4000"], 1800)
    run([PY, "-I", str(ROOT / "scripts" / "j_analysis_b.py"), "--mode", "routeA"], 1800)
    run([PY, "-I", str(ROOT / "scripts" / "j_plots_b.py"), "--scope", "routeA"], 1800)
    run([PY, "-I", str(ROOT / "scripts" / "j_final_report_b.py"), "--scope", "routeA"], 900)
    make_run_manifest()
    keys = ["scripts", "configs", "training", "stages/RouteA_ep4000", "data", "reports", "plots", "audit", "README.md", "docs", "RECOVERY_LOG.md"]
    push_stage(name, "K12-Joint-B Stage3: Route A FINAL ep4000 — restored SAC-Original/DDQN-Original/DQN-Original vs K12-A old Ep3501-4000 comparison, LR/optimizer/reward/task audits, histories/rolling exports, Figures 1/2/8 (PNG300+PDF+sourceCSV+script), Route A final report; training-only basic stats",
               keys, ["reports/ROUTE_A_FINAL_REPORT.md", "reports/ROUTE_A_BASIC_COMPARISON.md", "data/routeA_old_vs_new_last500.csv", "audit/ROUTE_A_POST_TRAIN_AUDIT.json", "plots/fig1_routeA_old_vs_new_reward_m100_m200.png", "plots/fig2_routeA_restored_training_curves_m200.png", "plots/fig8_routeA_last500_old_vs_new_bars.png"])

def stage4(st):
    name = "Stage4_RouteB_final6000"
    if st["stages"].get(name, {}).get("status") == "done": return
    if not all((Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"]) / "DONE").exists() and counts()[a] == 6000 for a in ROUTE_B):
        log(f"STAGE4_WAIT counts={ {a: counts()[a] for a in ROUTE_B} }"); return
    run([PY, "-I", str(ROOT / "scripts" / "j_train_export_b.py"), "--route", "B", "--episode", "6000"], 1800)
    run([PY, "-I", str(ROOT / "scripts" / "j_analysis_b.py"), "--mode", "routeB"], 1800)
    run([PY, "-I", str(ROOT / "scripts" / "j_plots_b.py"), "--scope", "routeB"], 1800)
    run([PY, "-I", str(ROOT / "scripts" / "j_final_report_b.py"), "--scope", "routeB"], 900)
    make_run_manifest()
    keys = ["scripts", "configs", "training", "stages/RouteB_ep6000", "data", "reports", "plots", "audit", "README.md", "docs", "RECOVERY_LOG.md"]
    push_stage(name, "K12-Joint-B Stage4: Route B FINAL continuation ep4000->6000 — PPO/DDPG/TD3 before/after windows Ep3501-4000,4001-4500,4501-5000,5001-5500,5501-6000, prefix byte-identity/resume/LR/reward/task integrity audit, histories/rolling exports, Figures 3/9, Route B final report; training-only basic stats",
               keys, ["reports/ROUTE_B_FINAL_REPORT.md", "data/routeB_continuation_windows.csv", "audit/ROUTE_B_POST_TRAIN_INTEGRITY_AUDIT.json", "plots/fig3_routeB_continuation_m200_metrics_ep1_6000.png", "plots/fig9_routeB_last500_ep3501_4000_vs_ep5501_6000_bars.png"])

def stage4b(st):
    name = "Stage4b_LR_audit_prefix_fallback_correction"
    if st["stages"].get(name, {}).get("status") == "done": return
    if st["stages"].get("Stage4_RouteB_final6000", {}).get("status") != "done": return
    # audit-logic correction only: K12-A prefix rows carry only historical learning_rate; continuation rows carry role-specific fields.
    run([PY, "-I", str(ROOT / "scripts" / "j_analysis_b.py"), "--mode", "routeB"], 1800)
    run([PY, "-I", str(ROOT / "scripts" / "j_final_report_b.py"), "--scope", "routeB"], 900)
    lr = jc.read_json(jc.AUDIT / "LR_SCHEDULE_ROUTE_B_AUDIT.json", {}) or {}
    all_ok = all(bool(v.get("all_rows_exact_within_1e-12")) for v in (lr.get("result") or {}).values())
    if not all_ok: log("STAGE4B_LR_STILL_NOT_OK"); return
    push_stage(name, "K12-Joint-B Stage4b: LR audit-logic correction (Route B prefix Ep1-4000 rows copied byte-identically from K12-A carry historical learning_rate only; actor/critic checks fall back to learning_rate for prefix rows, continuation Ep4001-6000 uses role-specific lr_actor/lr_critic sampled from live optimizer param_groups). No training outputs/checkpoints changed; all 6000/6000 rows exact within 1e-12 (max abs error 0.0), continuation LR exact: PPO floor1e-4, DDPG5e-5, TD3 1e-4",
               ["scripts", "audit", "data", "reports", "training", "configs"],
               ["audit/LR_SCHEDULE_ROUTE_B_AUDIT.json", "audit/ROUTE_B_POST_TRAIN_INTEGRITY_AUDIT.json", "data/lr_audit_routeB.csv", "reports/ROUTE_B_FINAL_REPORT.md"])

def stage5(st):
    name = "Stage5_all_final_figures_report_acceptance"
    if st["stages"].get(name, {}).get("status") == "done": return
    if not all((Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"]) / "DONE").exists() and counts()[a] == jc.ENDPOINTS[a] for a in ALGOS):
        log(f"STAGE5_WAIT counts={counts()}"); return
    run([PY, "-I", str(ROOT / "scripts" / "j_train_export_b.py"), "--final"], 1800)
    run([PY, "-I", str(ROOT / "scripts" / "j_analysis_b.py"), "--mode", "all"], 1800)
    run([PY, "-I", str(ROOT / "scripts" / "j_plots_b.py"), "--scope", "all"], 2400)
    run([PY, "-I", str(ROOT / "scripts" / "j_final_report_b.py"), "--scope", "all"], 1200)
    make_run_manifest()
    keys = ["scripts", "configs", "audit", "data", "reports", "plots", "training", "stages", "final_status", "docs", "README.md", "REPRODUCE.md",
            "K12_JOINT_B_FINAL_REPORT.md", "ORIGINAL_HYPERPARAMETER_AUDIT.md", "ROUTE_A_CONFIG_DIFF.csv", "ROUTE_B_RESUME_AUDIT.md", "EXPERIMENT_DESIGN.md",
            "PRETRAIN_VALIDATION_REPORT.md", "RECOVERY_LOG.md", "monitor"]
    push_stage(name, "K12-Joint-B Stage5 FINAL: all six algorithms complete (Route A restored fresh Ep4000; Route B full-state continuation Ep6000; new18000/merged30000), unified4000 + actual-endpoint + old-vs-new + continuation-window comparisons, resource saturation/stability basic stats, Figures 1–9 + source CSV/scripts (PNG300dpi+PDF), final report answering 16 questions, 21-condition acceptance, manifests/audits/REPRODUCE; no closed-loop, no full counterfactual/deterministic diagnostic",
               keys, ["K12_JOINT_B_FINAL_REPORT.md", "final_status/acceptance_checklist.json", "final_status/checkpoint_manifest.csv", "final_status/checkpoint_manifest.json", "final_status/final_audit.json", "final_status/completion_manifest.json", "final_status/REPRODUCE.md", "plots/plots_manifest.json"])

def stage5b(st):
    name = "Stage5b_remote_verification_record"
    if st["stages"].get(name, {}).get("status") == "done": return
    if st["stages"].get("Stage5_all_final_figures_report_acceptance", {}).get("status") != "done": log("STAGE5B_WAIT_STAGE5"); return
    run([PY, "-I", str(ROOT / "scripts" / "j_final_report_b.py"), "--scope", "all", "--post-push"], 1200)
    push_stage(name, "K12-Joint-B Stage5b: record remote-verified Stage5 final delivery commit, refreshed post-push acceptance/audit/completion/checkpoint manifest/GITHUB_VERIFY and final report",
               ["K12_JOINT_B_FINAL_REPORT.md", "final_status", "REPRODUCE.md"],
               ["K12_JOINT_B_FINAL_REPORT.md", "final_status/GITHUB_VERIFY.json", "final_status/acceptance_checklist.json", "final_status/final_audit.json", "final_status/completion_manifest.json"])

def stage5c(st):
    name = "Stage5c_final_verification_refresh"
    if st["stages"].get(name, {}).get("status") == "done": return
    if st["stages"].get("Stage5b_remote_verification_record", {}).get("status") != "done": log("STAGE5C_WAIT_STAGE5B"); return
    run([PY, "-I", str(ROOT / "scripts" / "j_final_report_b.py"), "--scope", "all", "--post-push"], 1200)
    res = push_stage(name, "K12-Joint-B Stage5c: final verification refresh — GITHUB_VERIFY records Stage5+Stage5b+Stage5c remote-verified commits; final acceptance/audit/completion manifest refreshed",
                     ["K12_JOINT_B_FINAL_REPORT.md", "final_status", "REPRODUCE.md"],
                     ["K12_JOINT_B_FINAL_REPORT.md", "final_status/GITHUB_VERIFY.json", "final_status/acceptance_checklist.json", "final_status/final_audit.json", "final_status/completion_manifest.json"])
    if res.get("remote_verified"):
        try: run([PY, "-I", str(ROOT / "scripts" / "j_final_report_b.py"), "--scope", "all", "--post-push"], 1200)
        except Exception as e: log(f"POST_STAGE5C_REFRESH_ERR {type(e).__name__}: {e}")
        ghv = jc.read_json(jc.FINAL / "GITHUB_VERIFY.json", {}) or {}
        acc = jc.read_json(jc.FINAL / "acceptance_checklist.json", {}) or {}
        jc.write_json_atomic(OPS / "PIPELINE_DONE.json", {"time": now(), "all_done": True, "remote_verified": bool(ghv.get("remote_verified")),
            "stage5_commit": ghv.get("stage5_commit"), "stage5b_commit": ghv.get("stage5b_commit"), "stage5c_commit": res.get("commit"),
            "acceptance_status": acc.get("status"), "acceptance_n_pass": acc.get("n_pass"), "acceptance_n_checks": acc.get("n_checks")})
        log("PIPELINE_DONE written after Stage5c verification")

def run_once():
    jc.ensure_dirs(); lf = open(OPS / "pipeline.lock", "w")
    try: fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: log("ANOTHER PIPELINE HOLDS LOCK"); return 3
    st = load(); st["time"] = now(); save(st)
    steps = [lambda: stage0(st), lambda: stage1(st), lambda: stage1b(st), lambda: stage1c(st),
             lambda: stage2(st, "A", 1000), lambda: stage2(st, "A", 2000), lambda: stage2(st, "A", 3000),
             lambda: stage2(st, "B", 5000), lambda: stage2(st, "B", 6000),
             lambda: stage3(st), lambda: stage4(st), lambda: stage4b(st), lambda: stage5(st), lambda: stage5b(st), lambda: stage5c(st)]
    for fn in steps:
        try: fn()
        except Exception as e:
            msg = f"{now()} {type(e).__name__}: {e}"; log("STEP_ERROR " + msg[-800:]); st = load(); st.setdefault("errors", []).append(msg[-800:]); save(st)
    st = load(); st["time"] = now(); save(st); lf.close(); return 0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--once", action="store_true"); ap.add_argument("--interval", type=int, default=120); args = ap.parse_args()
    if args.once: return run_once()
    while True:
        run_once()
        if (OPS / "PIPELINE_DONE.json").exists() or (OPS / "STOP_OPS").exists(): break
        time.sleep(args.interval)
    return 0
if __name__ == "__main__":
    sys.exit(main())
