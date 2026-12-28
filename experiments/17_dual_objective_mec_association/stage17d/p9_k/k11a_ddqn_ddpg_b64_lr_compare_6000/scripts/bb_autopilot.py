#!/usr/bin/env python3
"""Independent autopilot for K11-A-DDQN-DDPG-B64-LR5e5.

Stage2: push milestone snapshots at ep1000/2000/3000/4000 once both algorithms
reach the milestone. Stage3: after all training done, run final audit/analysis/
plots/report/finalize, selective GitHub pushes with remote verification, record
commits in manifest/acceptance checklist, then stop ONLY this experiment's
ops/watchdog/cron/reporting. Never touches Baseline-Final or other users.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bb_common as bb

ROOT = bb.ROOT; DATA = bb.DATA; OPS = bb.OPS; LOGS = bb.LOGS
PY = bb.PY
STATE_P = OPS / "autopilot_state.json"
HB_P = OPS / "autopilot_heartbeat.json"
AUTO_LOG = LOGS / "autopilot.log"
MILESTONES = [1000, 2000, 3000, 4000]
CRON_TAG = "# K11-A-DDQN-DDPG-B64-LR5e5-report"


def log(msg):
    line = f"{bb.now_bjt()} {msg}"
    try:
        with open(AUTO_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass
    print(line, flush=True)


def load_state():
    return bb.read_json(STATE_P, {}) or {}


def save_state(st):
    st["updated_at"] = bb.now_bjt()
    bb.write_json_atomic(STATE_P, st)
    bb.write_json_atomic(HB_P, {"time": bb.now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                                "status": st.get("status"), "heartbeat": True})


def run_cmd(args, name, timeout=2400):
    log(f"RUN {name}: {' '.join(str(a) for a in args)}")
    lp = LOGS / f"{name}.log"
    t0 = time.time()
    try:
        r = subprocess.run([PY, "-I"] + [str(a) for a in args], cwd=str(ROOT),
                           capture_output=True, text=True, timeout=timeout)
        out = (r.stdout or "") + ("\n[stderr]\n" + r.stderr if r.stderr else "")
        with open(lp, "a", encoding="utf-8") as f:
            f.write(f"\n==== {bb.now_bjt()} rc={r.returncode} elapsed={time.time()-t0:.1f}s ====\n" + out[-20000:])
        log(f"END {name} rc={r.returncode} elapsed={time.time()-t0:.1f}s")
        return r.returncode, out
    except subprocess.TimeoutExpired as e:
        log(f"TIMEOUT {name} after {timeout}s")
        with open(lp, "a", encoding="utf-8") as f:
            f.write(f"\n==== {bb.now_bjt()} TIMEOUT {timeout}s ====\n")
        return 124, "timeout"
    except Exception as e:
        log(f"ERROR {name}: {type(e).__name__}: {e}")
        return 1, f"{type(e).__name__}: {e}"


def push_stage(stage, message, keys, timeout=1800):
    args = [ROOT / "scripts/bb_git_push.py", "--stage", stage, "--message", message]
    for k in keys:
        args += ["--key", k]
    rc, out = run_cmd(args, f"git_push_{stage}", timeout=timeout)
    ps = bb.read_json(OPS / "push_status.json", {}) or {}
    st = (ps.get("stages") or {}).get(str(stage)) or {}
    if rc == 0 and st.get("commit") and st.get("remote_verified"):
        log(f"PUSH OK stage={stage} commit={st.get('commit')} remote_verified={st.get('remote_verified')} files={st.get('files_count')} tree_match={st.get('tree_match')}")
        return True, st.get("commit"), st
    log(f"PUSH FAIL stage={stage} rc={rc} status={st.get('commit') if st else None}/{st.get('remote_verified') if st else None} tail={out[-400:]}")
    return False, None, st


def rows_for(algo):
    rd = Path(bb.TASK_BY_ALGO[algo]["run_dir"])
    if not (rd / "history.jsonl").exists():
        return 0
    return bb.count_lines(rd / "history.jsonl")


def all_train_ready():
    if not (OPS / "ALL_TRAIN_DONE.json").exists():
        return False
    for a in bb.ALGO_ORDER:
        rd = Path(bb.TASK_BY_ALGO[a]["run_dir"])
        if not (rd / "DONE").exists():
            return False
        if rows_for(a) != 5000:
            return False
    return True


def remove_own_cron():
    removed = []
    try:
        r = subprocess.run(["crontab", "-l"], capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            return {"ok": False, "error": (r.stderr or r.stdout)[-300:]}
        lines = r.stdout.splitlines()
        keep = []
        for ln in lines:
            if CRON_TAG in ln:
                removed.append(ln)
            else:
                keep.append(ln)
        if removed:
            new = "\n".join(keep) + ("\n" if keep else "")
            tmp = Path(f"/tmp/bb_crontab_{os.getpid()}.txt")
            tmp.write_text(new, encoding="utf-8")
            r2 = subprocess.run(["crontab", str(tmp)], capture_output=True, text=True, timeout=30)
            try: tmp.unlink()
            except Exception: pass
            if r2.returncode != 0:
                return {"ok": False, "removed": len(removed), "error": (r2.stderr or r2.stdout)[-300:]}
        return {"ok": True, "removed_count": len(removed), "removed_lines": removed}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def do_stage2(st, M):
    st.setdefault("stage2", {})
    key = f"2_ep{M}"
    if key in (bb.read_json(OPS / "push_status.json", {}) or {}).get("stages", {}):
        return True
    if rows_for("ddqn") < M or rows_for("ddpg") < M:
        return False
    rc, out = run_cmd([ROOT / "scripts/bb_stage2_report.py", "--milestone", M], f"stage2_report_ep{M}", timeout=600)
    if rc != 0:
        log(f"STAGE2 report ep{M} failed rc={rc}; retry next loop")
        st["stage2"][str(M)] = {"report_rc": rc, "time": bb.now_bjt()}
        return False
    keys = ["reports/STAGE2_PROGRESS_REPORT.md", f"stages/milestone_ep{M}.json",
            f"stages/milestone_ep{M}_windows.csv", "data/stage2_milestones.csv",
            "plots/stage2_training_curves.png", "plots/stage2_training_curves.pdf",
            "plots/source/stage2_training_curves_source.csv",
            "scripts/bb_stage2_report.py"]
    ok, commit, info = push_stage(key, f"K11-A-DDQN-DDPG-B64-LR5e5 Stage2 ep{M}: training progress, stats and curves", keys)
    st["stage2"][str(M)] = {"report_rc": rc, "pushed": ok, "commit": commit, "time": bb.now_bjt()}
    save_state(st)
    return ok


def stop_own_services(st):
    log("STOPPING own services only (ops/watchdog/autopilot/cron); Baseline-Final untouched")
    bb.write_text_atomic(OPS / "STOP_OPS", f"stop after completion {bb.now_bjt()}\n")
    bb.write_text_atomic(OPS / "STOP_WATCHDOG", f"stop after completion {bb.now_bjt()}\n")
    cr = remove_own_cron()
    log(f"CRON cleanup: {json.dumps(cr, ensure_ascii=False)[:600]}")
    # wait for own ops/watchdog to exit gracefully (do not kill anything else)
    own_markers = (str(ROOT / "scripts/bb_ops.py"), str(ROOT / "scripts/bb_watchdog.py"))
    t0 = time.time()
    while time.time() - t0 < 150:
        procs = [p for p in bb.own_processes(("bb_ops.py", "bb_watchdog.py"))
                 if "bb_autopilot.py" not in p["cmd"]]
        if not procs:
            break
        time.sleep(3)
    alive = [p["cmd"][:160] for p in bb.own_processes(("bb_ops.py", "bb_watchdog.py")) if "bb_autopilot.py" not in p["cmd"]]
    if alive:
        # Only own processes; ops/watchdog have STOP flags; send SIGTERM to own pids only.
        for p in bb.own_processes(("bb_ops.py", "bb_watchdog.py")):
            cmd = p["cmd"]
            if "bb_autopilot.py" in cmd or str(ROOT) not in cmd:
                continue
            if "bb_ops.py" in cmd or "bb_watchdog.py" in cmd:
                try:
                    os.kill(int(p["pid"]), 15)
                    log(f"SIGTERM own pid={p['pid']} {cmd[:120]}")
                except Exception as e:
                    log(f"SIGTERM own failed pid={p.get('pid')}: {e}")
        time.sleep(3)
    alive2 = [p["cmd"][:160] for p in bb.own_processes(("bb_ops.py", "bb_watchdog.py")) if "bb_autopilot.py" not in p["cmd"]]
    stop_info = {"time": bb.now_bjt(), "cron": cr, "own_ops_watchdog_alive_after_stop": alive2,
                 "stop_flags": [str(OPS / "STOP_OPS"), str(OPS / "STOP_WATCHDOG"), str(OPS / "STOP_AUTOPILOT")],
                 "baseline_untouched": True}
    bb.write_json_atomic(OPS / "stop_status.json", stop_info)
    try:
        bb.append_text(LOGS / "RECOVERY_LOG.md",
                       f"- {bb.now_bjt()} COMPLETED K11-A-DDQN-DDPG-B64-LR5e5: final audit/plots/report pushed; own ops/watchdog/cron stopped; cron_removed={cr.get('removed_count')}; Baseline-Final untouched.\n")
    except Exception:
        pass
    bb.write_text_atomic(OPS / "STOP_AUTOPILOT", f"completed {bb.now_bjt()}\n")
    return stop_info


def main():
    bb.ensure_dirs()
    st = load_state()
    st.setdefault("started_at", bb.now_bjt())
    st["pid"] = os.getpid()
    st["status"] = "running"
    log(f"AUTOPILOT START pid={os.getpid()} experiment={bb.EXP}")
    save_state(st)
    loops = 0
    while True:
        loops += 1
        if (OPS / "STOP_AUTOPILOT").exists() and st.get("status") == "completed":
            log("STOP_AUTOPILOT flag detected; exiting"); break
        try:
            ps = bb.read_json(OPS / "push_status.json", {}) or {}
            stages = ps.get("stages") or {}
            # ---------- Stage2 milestones ----------
            for M in MILESTONES:
                if f"2_ep{M}" not in stages or not (stages.get(f"2_ep{M}") or {}).get("remote_verified"):
                    if rows_for("ddqn") >= M and rows_for("ddpg") >= M:
                        do_stage2(st, M)
                        save_state(st)
                        ps = bb.read_json(OPS / "push_status.json", {}) or {}
                        stages = ps.get("stages") or {}
            # ---------- Stage3 ----------
            stage3_done = str(ps.get("last_stage", "")).startswith("3_final") and (stages.get("3_final") or {}).get("remote_verified")
            if stage3_done:
                st["status"] = "completed"
                save_state(st)
                info = stop_own_services(st)
                st["finished_at"] = bb.now_bjt()
                st["stop_status"] = info
                st["status"] = "completed"
                save_state(st)
                log("AUTOPILOT COMPLETED AND EXITING")
                break
            if all_train_ready() and not st.get("stage3_running"):
                st["stage3_running"] = True
                st["status"] = "stage3_pipeline"
                save_state(st)
                log("ALL_TRAIN_DONE verified; starting Stage3 audit/analysis/plots/report/finalize pipeline")
                # 1) final audit
                rc, out = run_cmd([ROOT / "scripts/bb_audit.py"], "bb_audit_final", timeout=2400)
                if rc != 0:
                    log(f"bb_audit failed rc={rc}; will retry")
                    st["stage3_running"] = False; st["status"] = "stage3_audit_retry"; save_state(st); time.sleep(20); continue
                # 2) analysis
                rc, out = run_cmd([ROOT / "scripts/bb_analysis.py"], "bb_analysis_final", timeout=1800)
                if rc != 0:
                    log(f"bb_analysis failed rc={rc}; will retry")
                    st["stage3_running"] = False; st["status"] = "stage3_analysis_retry"; save_state(st); time.sleep(20); continue
                # 3) plots
                rc, out = run_cmd([ROOT / "scripts/bb_plots.py"], "bb_plots_final", timeout=1200)
                if rc != 0:
                    log(f"bb_plots failed rc={rc}; will retry")
                    st["stage3_running"] = False; st["status"] = "stage3_plots_retry"; save_state(st); time.sleep(20); continue
                # 4) report
                rc, out = run_cmd([ROOT / "scripts/bb_report.py"], "bb_report_final", timeout=1200)
                if rc != 0:
                    log(f"bb_report failed rc={rc}; will retry")
                    st["stage3_running"] = False; st["status"] = "stage3_report_retry"; save_state(st); time.sleep(20); continue
                # 5) finalize prepare
                rc, out = run_cmd([ROOT / "scripts/bb_finalize.py", "--prepare"], "bb_finalize_prepare", timeout=1200)
                if rc != 0:
                    log(f"bb_finalize --prepare failed rc={rc}: {out[-800:]}; will retry")
                    st["stage3_running"] = False; st["status"] = "stage3_finalize_prepare_retry"; save_state(st); time.sleep(30); continue
                # 6) Stage3 push all final artifacts
                keys3 = ["README.md", "configs/config.json", "CONFIG_CONSISTENCY_AUDIT.md", "config_consistency_audit.csv",
                         "LR_BATCHSIZE_AUDIT.md", "lr_batchsize_audit.csv", "checkpoint_manifest.csv",
                         "ACCEPTANCE_CHECKLIST.md", "K11A_DDQN_DDPG_B64_LR5E5_COMPLETION_MANIFEST.json",
                         "K11A_DDQN_DDPG_B64_LR5E5_FINAL_REPORT.md",
                         "audit", "ddqn", "ddpg", "data", "plots", "reports", "stages",
                         "scripts/bb_common.py", "scripts/bb_nets.py", "scripts/bb_train.py", "scripts/bb_config_audit.py",
                         "scripts/bb_metrics.py", "scripts/bb_audit.py", "scripts/bb_analysis.py", "scripts/bb_plots.py",
                         "scripts/bb_git_push.py", "scripts/bb_ops.py", "scripts/bb_watchdog.py", "scripts/bb_state.py",
                         "scripts/bb_stage2_report.py", "scripts/bb_report.py", "scripts/bb_finalize.py", "scripts/bb_autopilot.py"]
                ok, c3, info = push_stage("3", "K11-A-DDQN-DDPG-B64-LR5e5 Stage3: final training results, audits, CSVs, figures 1-5, report, completion manifest", keys3, timeout=2400)
                if not ok:
                    st["stage3_running"] = False; st["status"] = "stage3_push_retry"; save_state(st); time.sleep(30); continue
                st["stage3_commit"] = c3; save_state(st)
                # 7) record results commit and push manifest update
                rc, out = run_cmd([ROOT / "scripts/bb_finalize.py", "--record-results-commit", c3], "bb_finalize_record_results", timeout=600)
                if rc != 0:
                    st["status"] = "record_results_retry"; st["stage3_running"] = False; save_state(st); time.sleep(20); continue
                keys3m = ["K11A_DDQN_DDPG_B64_LR5E5_COMPLETION_MANIFEST.json", "ACCEPTANCE_CHECKLIST.md",
                          "reports/acceptance_checklist.json", "final_status"]
                ok, c3b, info = push_stage("3_manifest", "K11-A-DDQN-DDPG-B64-LR5e5 Stage3: record verified results commit in manifest/acceptance checklist", keys3m, timeout=900)
                if not ok:
                    st["status"] = "stage3_manifest_push_retry"; st["stage3_running"] = False; save_state(st); time.sleep(30); continue
                # 8) record finalization commit and push final_status
                rc, out = run_cmd([ROOT / "scripts/bb_finalize.py", "--record-final-commit", c3b], "bb_finalize_record_final", timeout=600)
                if rc != 0:
                    st["status"] = "record_final_retry"; st["stage3_running"] = False; save_state(st); time.sleep(20); continue
                keys3f = ["K11A_DDQN_DDPG_B64_LR5E5_COMPLETION_MANIFEST.json", "ACCEPTANCE_CHECKLIST.md",
                          "reports/acceptance_checklist.json", "final_status"]
                ok, c3c, info = push_stage("3_final", "K11-A-DDQN-DDPG-B64-LR5e5 Stage3 final: completion manifest & acceptance checklist final status", keys3f, timeout=900)
                if not ok:
                    st["status"] = "stage3_final_push_retry"; st["stage3_running"] = False; save_state(st); time.sleep(30); continue
                # write final remote verification record (local final_status; included in stop status)
                ps_fin = bb.read_json(OPS / "push_status.json", {}) or {}
                stg = (ps_fin.get("stages") or {})
                bb.write_json_atomic(bb.FINAL / "final_remote_verified.json", {
                    "time": bb.now_bjt(), "experiment": bb.EXP,
                    "stage1": stg.get("1"), "stage2": {k: v for k, v in stg.items() if str(k).startswith("2")},
                    "stage3": stg.get("3"), "stage3_manifest": stg.get("3_manifest"), "stage3_final": stg.get("3_final"),
                    "all_remote_verified": all((stg.get(k) or {}).get("remote_verified") for k in ["1", "3", "3_manifest", "3_final"]),
                    "final_commit": c3c})
                st["stage3_manifest_commit"] = c3b
                st["stage3_final_commit"] = c3c
                st["status"] = "completed"
                save_state(st)
                log(f"STAGE3 ALL PUSHED: stage3={c3} stage3_manifest={c3b} stage3_final={c3c}")
                # loop top will see stage3_done and stop own services
            save_state(st)
        except Exception as e:
            log(f"LOOP EXCEPTION: {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
            st["last_error"] = f"{bb.now_bjt()} {type(e).__name__}: {e}"
            save_state(st)
        time.sleep(20)


if __name__ == "__main__":
    main()
