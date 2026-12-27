#!/usr/bin/env python3
"""Autopilot for K11-A-Baseline-Final: stages 2-5 pipeline, GitHub pushes, final stop.

Only manages own K11-A-Baseline-Final files/processes. Never touches other
experiments/users. Stage1 already pushed; stages2/3/4/5 sequential with
remote verification; finalization + stop of own ops/watchdog/cron.
"""
from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bl_common as bl

ROOT = bl.ROOT; OPS = bl.OPS; LOGS = bl.LOGS
LOCK_P = OPS / "autopilot.lock"; PID_P = OPS / "autopilot.pid"
HB_P = OPS / "autopilot_heartbeat.json"; STATE_P = OPS / "autopilot_state.json"
MAIN_LOG = LOGS / "autopilot.log"
REL = str(ROOT.relative_to(bl.REPO))
MAX_STEP_ATTEMPTS = 6


def log(msg):
    line = f"{bl.now_bjt()} {msg}"
    print(line, flush=True)
    try:
        bl.append_text(MAIN_LOG, line + "\n")
    except Exception:
        pass


def rec(msg):
    try:
        bl.append_text(OPS / "RECOVERY_LOG.md", f"{bl.now_bjt()} AUTOPILOT {msg}\n")
    except Exception:
        pass
    log(msg)


def run_step(name, cmd, timeout=3600):
    logf = open(LOGS / f"autopilot_step_{name}.log", "a", encoding="utf-8")
    logf.write(f"\n===== {bl.now_bjt()} run {' '.join(cmd)} =====\n"); logf.flush()
    try:
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
        logf.write(r.stdout[-12000:] + "\nSTDERR:\n" + r.stderr[-6000:] + f"\nRC={r.returncode}\n")
        logf.close()
        return r.returncode, (r.stdout or ""), (r.stderr or "")
    except Exception as e:
        logf.write(f"EXCEPTION {type(e).__name__}: {e}\n"); logf.close()
        return 124, "", f"{type(e).__name__}: {e}"


def push_stage(stage, message, keys, verify_keys):
    cmd = [bl.PY, "-I", str(HERE / "bl_git_push.py"), "--stage", str(stage),
           "--message", message]
    for k in keys:
        cmd += ["--key", k]
    for k in verify_keys:
        cmd += ["--verify-key", k]
    rc, out, err = run_step(f"push_{stage}", cmd, timeout=1800)
    if rc != 0:
        log(f"push stage {stage} failed rc={rc}: {(err or out)[-800:]}")
        return None
    try:
        j = json.loads(out[out.find("{"):])
    except Exception as e:
        log(f"push stage {stage} JSON parse fail: {e}; tail={out[-500:]}")
        return None
    if not j.get("remote_verified"):
        log(f"push stage {stage} not remote verified: {str(j)[:500]}")
        return None
    rec(f"PUSHED stage {stage} commit={j.get('commit')} remote_verified=True files={j.get('files_count')}")
    return j


def step_once(state, name, cmd, timeout=3600):
    if state.get("steps", {}).get(name) == "done":
        return True
    att = state.setdefault("attempts", {})
    if att.get(name, 0) >= MAX_STEP_ATTEMPTS:
        log(f"step {name} exceeded attempts; waiting for manual/monitor")
        return False
    att[name] = att.get(name, 0) + 1
    state.setdefault("steps", {})[name] = "running"
    save_state(state)
    log(f"STEP {name} start attempt={att[name]} cmd={' '.join(cmd)}")
    rc, out, err = run_step(name, cmd, timeout)
    if rc == 0:
        state["steps"][name] = "done"
        save_state(state)
        log(f"STEP {name} done")
        return True
    state["steps"][name] = "failed"
    state.setdefault("step_errors", {})[name] = (err or out)[-1000:]
    save_state(state)
    log(f"STEP {name} failed rc={rc}: {(err or out)[-600:]}")
    return False


def save_state(state):
    bl.write_json_atomic(STATE_P, state)


def own_alive(pid, marker):
    return bl.pid_alive(pid, marker)


def stop_services_and_cron(state):
    rec("FINAL: verifying no own residual processes; writing STOP flags and removing own 30-min cron entry")
    for f in ("STOP_OPS", "STOP_WATCHDOG", "STOP_AUTOPILOT"):
        bl.append_text(OPS / f, bl.now_bjt() + "\n")
    # Remove only our tagged crontab line; preserve all other lines exactly.
    try:
        r = subprocess.run(["crontab", "-l"], capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            kept = [ln for ln in r.stdout.splitlines() if "K11-A-Baseline-Final-report" not in ln]
            new = "\n".join(kept) + ("\n" if kept else "")
            r2 = subprocess.run(["crontab", "-"], input=new, capture_output=True, text=True, timeout=30)
            rec(f"cron cleanup rc={r2.returncode} kept_lines={len(kept)} (other lines preserved)")
    except Exception as e:
        rec(f"cron cleanup exception: {type(e).__name__}: {e}")
    # Wait for own ops/watchdog to exit gracefully; terminate only own verified processes if stuck.
    deadline = time.time() + 120
    while time.time() < deadline:
        alive = []
        for fn, marker in (("ops.pid", "bl_ops.py"), ("watchdog.pid", "bl_watchdog.py")):
            try:
                pid = int((OPS / fn).read_text().strip())
                if own_alive(pid, marker) and str(ROOT) in bl.proc_cmdline(pid):
                    alive.append((pid, marker))
            except Exception:
                pass
        if not alive:
            break
        time.sleep(3)
    for pid, marker in alive:
        try:
            os.kill(pid, signal.SIGTERM)
            rec(f"terminated own leftover {marker} pid={pid} after STOP flags")
        except Exception:
            pass
    status = {"time": bl.now_bjt(), "stop_flags_written": ["STOP_OPS", "STOP_WATCHDOG", "STOP_AUTOPILOT"],
              "cron_removed": True, "own_ops_watchdog_exit_checked": True,
              "finalized": (bl.FINAL / "finalized.json").exists()}
    bl.write_json_atomic(OPS / "stop_status.json", status)
    state["final_stopped"] = True
    state["final_stopped_at"] = bl.now_bjt()
    save_state(state)
    log("FINAL: own ops/watchdog/autopilot STOP flags set; cron removed; autopilot exiting")


def main():
    bl.ensure_dirs(); OPS.mkdir(parents=True, exist_ok=True)
    lf = open(LOCK_P, "w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER AUTOPILOT HOLDS LOCK", flush=True); return 3
    PID_P.write_text(str(os.getpid()) + "\n")
    state = bl.read_json(STATE_P, {}) or {}
    state.setdefault("steps", {})
    state.setdefault("stage_pushes", {})
    state.setdefault("attempts", {})
    save_state(state)
    log(f"AUTOPILOT START pid={os.getpid()}")
    last_hb = 0.0
    while True:
        if (OPS / "STOP_AUTOPILOT").exists() and state.get("final_stopped"):
            break
        if state.get("final_stopped"):
            break
        now = time.time()
        # Stage1 status from push_status
        pst = bl.read_json(OPS / "push_status.json", {}) or {}
        stages = pst.get("stages", {})
        if stages.get("1", {}).get("remote_verified"):
            state["stage_pushes"]["1"] = {"commit": stages["1"].get("commit"), "remote_verified": True}
        # ----- Stage2: training complete -> export/analysis/stage2 report -> push -----
        if (OPS / "ALL_TRAIN_DONE.json").exists() and not state["stage_pushes"].get("2", {}).get("remote_verified"):
            ok = True
            for name, script, to in [("train_export", "bl_train_export.py", 3600),
                                     ("train_analysis", "bl_train_analysis.py", 3600),
                                     ("stage2_report", "bl_stage2_report.py", 1800)]:
                if not step_once(state, name, [bl.PY, "-I", str(HERE / script)], to):
                    ok = False; break
            if ok:
                keys = [f"{REL}/training", f"{REL}/data", f"{REL}/scripts",
                        f"{REL}/CHECKPOINT_RESUME_AUDIT.md", f"{REL}/checkpoint_resume_audit.csv",
                        f"{REL}/LR_CONSISTENCY_AUDIT.md", f"{REL}/lr_consistency_summary.csv",
                        f"{REL}/lr_audit_per_episode.csv", f"{REL}/checkpoint_manifest.csv"]
                keys = [k for k in keys if (bl.REPO / k).exists()]
                verify = [f"{REL}/training/STAGE2_TRAINING_REPORT.md", f"{REL}/LR_CONSISTENCY_AUDIT.md",
                          f"{REL}/lr_consistency_summary.csv", f"{REL}/data/training_window_metrics.csv"]
                j = push_stage("2", "stage2: K11-A-Baseline-Final strict-resume training results (4x1000 new episodes, merged histories 1..6000, LR audit, stage2 report/loss curves)",
                               keys, verify)
                if j:
                    state["stage_pushes"]["2"] = {"commit": j["commit"], "remote_verified": True}
                    save_state(state)
                else:
                    state["attempts"]["stage2_push"] = state["attempts"].get("stage2_push", 0) + 1
        # ----- Stage3: Dev-300 C1 done -> export per-task -> push -----
        c1_ready = (ROOT / "checkpoint_selection_manifest.json").exists() and (ROOT / "DEV300_C1_SELECTION_REPORT.md").exists()
        if c1_ready and not state["stage_pushes"].get("3", {}).get("remote_verified"):
            ok = True
            if not step_once(state, "export_dev300_per_task", [bl.PY, "-I", str(HERE / "bl_export_per_task.py"), "--dev300-only"], 1800):
                ok = False
            if ok:
                keys = [f"{REL}/DEV300_C1_SELECTION_REPORT.md", f"{REL}/dev300_c1_all_candidates.csv",
                        f"{REL}/dev300_c1_selected_checkpoints.csv", f"{REL}/checkpoint_selection_manifest.json",
                        f"{REL}/dev300", f"{REL}/scripts"]
                keys = [k for k in keys if (bl.REPO / k).exists()]
                verify = [f"{REL}/DEV300_C1_SELECTION_REPORT.md", f"{REL}/dev300_c1_all_candidates.csv",
                          f"{REL}/dev300_c1_selected_checkpoints.csv", f"{REL}/checkpoint_selection_manifest.json"]
                j = push_stage("3", "stage3: K11-A-Baseline-Final Dev-300 C1 screening (44 candidates x300 tasks, all candidates + selected checkpoints)",
                               keys, verify)
                if j:
                    state["stage_pushes"]["3"] = {"commit": j["commit"], "remote_verified": True}
                    save_state(state)
                else:
                    state["attempts"]["stage3_push"] = state["attempts"].get("stage3_push", 0) + 1
        # ----- Stage4: per-algorithm Val-Seen done -> push each -----
        all_eval = (OPS / "ALL_EVAL_DONE.json").exists()
        for algo in bl.ALGO_ORDER:
            st4 = state["stage_pushes"].get(f"4_{algo}", {})
            if st4.get("remote_verified"):
                continue
            out = bl.VAL_SEEN_ROOT / algo
            comp = bl.read_json(out / "complete.json", {}) or {}
            if (out / "DONE").exists() and comp.get("audit_pass") and bl.count_lines(out / "journal.jsonl") == 2498:
                step_name = f"stage4_{algo}"
                if state["steps"].get(step_name) != "done":
                    if state["attempts"].get(step_name, 0) >= MAX_STEP_ATTEMPTS:
                        continue
                    state["attempts"][step_name] = state["attempts"].get(step_name, 0) + 1
                    state["steps"][step_name] = "running"; save_state(state)
                    rc, out_s, err_s = run_step(step_name, [bl.PY, "-I", str(HERE / "bl_stage4_push.py"), "--algorithm", algo], 1800)
                    if rc == 0:
                        state["steps"][step_name] = "done"
                        try:
                            jj = json.loads(out_s[out_s.find("{"):])
                        except Exception:
                            jj = {}
                        st4_p = bl.read_json(OPS / f"stage4_{algo}_push.json", {}) or {}
                        state["stage_pushes"][f"4_{algo}"] = {"commit": st4_p.get("commit") or jj.get("commit"), "remote_verified": bool(st4_p.get("remote_verified") or jj.get("stage4_pushed"))}
                        save_state(state)
                        rec(f"STAGE4 {algo} pushed commit={state['stage_pushes'][f'4_{algo}']['commit']}")
                    else:
                        state["steps"][step_name] = "failed"
                        state.setdefault("step_errors", {})[step_name] = (err_s or out_s)[-1000:]
                        save_state(state)
                        log(f"stage4 {algo} failed rc={rc}: {(err_s or out_s)[-500:]}")
        # ----- Stage5: all eval done + all stage4 pushed -----
        s4_ok = all(state["stage_pushes"].get(f"4_{a}", {}).get("remote_verified") for a in bl.ALGO_ORDER)
        if all_eval and s4_ok and not state["stage_pushes"].get("5", {}).get("remote_verified"):
            steps5 = [("export_per_task", [bl.PY, "-I", str(HERE / "bl_export_per_task.py")], 1800),
                      ("train_export_refresh", [bl.PY, "-I", str(HERE / "bl_train_export.py")], 3600),
                      ("val_analysis", [bl.PY, "-I", str(HERE / "bl_val_analysis.py")], 3600),
                      ("bootstrap", [bl.PY, "-I", str(HERE / "bl_bootstrap.py")], 1800),
                      ("plots", [bl.PY, "-I", str(HERE / "bl_plots.py")], 3600),
                      ("report", [bl.PY, "-I", str(HERE / "bl_report.py")], 1800),
                      ("finalize_prepare", [bl.PY, "-I", str(HERE / "bl_finalize.py"), "--prepare"], 1800)]
            ok = True
            for name, cmd, to in steps5:
                if not step_once(state, name, cmd, to):
                    ok = False; break
            if ok:
                root_files = ["README.md", "CHECKPOINT_RESUME_AUDIT.md", "checkpoint_resume_audit.csv",
                              "LR_CONSISTENCY_AUDIT.md", "lr_consistency_summary.csv", "lr_audit_per_episode.csv",
                              "DEV300_C1_SELECTION_REPORT.md", "dev300_c1_all_candidates.csv",
                              "dev300_c1_selected_checkpoints.csv", "checkpoint_selection_manifest.json",
                              "CLOSED_LOOP_METRICS_AUDIT.md", "val_seen_completeness_audit.csv",
                              "reward_consistency_audit.csv", "sle_consistency_audit.csv",
                              "checkpoint_manifest.csv", "K11A_BASELINE_FINAL_REPORT.md",
                              "K11A_BASELINE_FINAL_COMPLETION_MANIFEST.json", "ACCEPTANCE_CHECKLIST.md",
                              "progress.json"]
                keys = [f"{REL}/{x}" for x in root_files if (ROOT / x).exists()] + \
                       [f"{REL}/{d}" for d in ("configs", "scripts", "audit", "training", "dev300",
                                                "val_seen", "data", "plots", "reports", "monitor")
                        if (ROOT / d).exists()]
                verify = [f"{REL}/K11A_BASELINE_FINAL_REPORT.md", f"{REL}/K11A_BASELINE_FINAL_COMPLETION_MANIFEST.json",
                          f"{REL}/ACCEPTANCE_CHECKLIST.md", f"{REL}/plots/plot_manifest.json",
                          f"{REL}/data/val_seen_8strategies_metrics.csv"]
                j = push_stage("5", "stage5: K11-A-Baseline-Final final 8-strategy comparison, original-vs-new, figures 1-8, full report, completion manifest and acceptance checklist",
                               keys, verify)
                if j:
                    c5 = j["commit"]
                    state["stage_pushes"]["5"] = {"commit": c5, "remote_verified": True}
                    save_state(state)
                    rc, out_s, err_s = run_step("finalize_record_results_commit",
                                                [bl.PY, "-I", str(HERE / "bl_finalize.py"),
                                                 "--record-results-commit", c5, "--remote-verified"], 600)
                    if rc != 0:
                        log(f"record results commit failed: {(err_s or out_s)[-500:]}")
                    else:
                        keys2 = [f"{REL}/K11A_BASELINE_FINAL_COMPLETION_MANIFEST.json",
                                 f"{REL}/ACCEPTANCE_CHECKLIST.md", f"{REL}/final_status",
                                 f"{REL}/reports/acceptance_checklist.json",
                                 f"{REL}/reports/ACCEPTANCE_CHECKLIST.md"]
                        keys2 = [k for k in keys2 if (bl.REPO / k).exists()]
                        # include final_status even if newly created (pre_finalize exists)
                        verify2 = [f"{REL}/final_status/finalized.json",
                                   f"{REL}/K11A_BASELINE_FINAL_COMPLETION_MANIFEST.json"]
                        j2 = push_stage("5_finalize", "stage5b: K11-A-Baseline-Final record verified Stage5 results commit and finalization status/acceptance checklist",
                                        keys2, verify2)
                        if j2:
                            c6 = j2["commit"]
                            state["stage_pushes"]["5_finalize"] = {"commit": c6, "remote_verified": True}
                            save_state(state)
                            rc, out_s, err_s = run_step("finalize_record_final_commit",
                                                        [bl.PY, "-I", str(HERE / "bl_finalize.py"),
                                                         "--record-final-commit", c6, "--remote-verified"], 600)
                            if rc != 0:
                                log(f"record final commit failed: {(err_s or out_s)[-500:]}")
                            else:
                                keys3 = [f"{REL}/K11A_BASELINE_FINAL_COMPLETION_MANIFEST.json",
                                         f"{REL}/ACCEPTANCE_CHECKLIST.md", f"{REL}/final_status",
                                         f"{REL}/reports/acceptance_checklist.json",
                                         f"{REL}/reports/ACCEPTANCE_CHECKLIST.md"]
                                keys3 = [k for k in keys3 if (bl.REPO / k).exists()]
                                verify3 = [f"{REL}/final_status/finalized.json",
                                           f"{REL}/final_status/final_commit.json",
                                           f"{REL}/ACCEPTANCE_CHECKLIST.md"]
                                j3 = push_stage("5_finalize_head",
                                                "stage5c: K11-A-Baseline-Final finalization commit record + final acceptance checklist (remote verified)",
                                                keys3, verify3)
                                if j3:
                                    state["stage_pushes"]["5_finalize_head"] = {"commit": j3["commit"], "remote_verified": True}
                                    save_state(state)
                                    # write local info outside tracked tree? keep tracked final_status accurate:
                                    fo = bl.read_json(bl.FINAL / "final_status_push.json" if False else bl.FINAL / "final_commit.json", {}) or {}
                                    stop_services_and_cron(state)
                                    break
        if now - last_hb > 10:
            bl.write_json_atomic(HB_P, {"time": bl.now_bjt(), "epoch": now, "pid": os.getpid(),
                                        "status": "done" if state.get("final_stopped") else "running",
                                        "stage_pushes": state.get("stage_pushes"),
                                        "steps": state.get("steps")})
            last_hb = now
        save_state(state)
        time.sleep(20)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
