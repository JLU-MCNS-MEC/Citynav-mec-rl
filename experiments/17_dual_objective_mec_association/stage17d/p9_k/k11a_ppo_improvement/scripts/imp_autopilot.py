#!/usr/bin/env python3
"""Post-training autopilot for K11-A PPO improvement.

Waits for real milestone conditions and performs staged export, analysis,
plotting, reports, GitHub stage 2/3/4/5 pushes, then final stage-6 finalize.
Never touches other users' processes; stops only after finalizer verifies push.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import imp_common as ic

PY = "/home/zhangty/envs/citynav-mec/bin/python"
OPS = ic.SERVER_ROOT / "ops"
LOGS = ic.SERVER_LOG
STATE = OPS / "autopilot_state.json"
LOG = LOGS / "autopilot.log"
LOCK = OPS / "autopilot.lock"
# User instruction 2026-12-25: only training is required; skip Dev-300 C1 and
# Val-Seen closed-loop validation entirely and finalize training artifacts.
TRAINING_ONLY = True


def now():
    return ic.now_bjt()


def log(msg):
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def write_state(**kw):
    st = read_json(STATE, {}) or {}
    st.update(kw)
    st["updated_at"] = now()
    ic.write_json_atomic(STATE, st)
    return st


def count_hist(v):
    p = ic.SERVER_ROOT / "runs" / v / "history.jsonl"
    try:
        with open(p, encoding="utf-8") as f:
            return sum(1 for ln in f if ln.strip())
    except Exception:
        return 0


def push_done(stage):
    ps = read_json(OPS / "push_status.json", {}) or {}
    st = (ps.get("stages") or {}).get(str(stage)) or {}
    return bool(st.get("remote_verified"))


def run(cmd, timeout=1800, label=""):
    log(f"RUN {label}: {' '.join(cmd)}")
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(ic.ROOT), capture_output=True, text=True, timeout=timeout)
    ok = r.returncode == 0
    tail = ((r.stdout or "") + "\n" + (r.stderr or ""))[-3000:]
    log(f"END {label} rc={r.returncode} elapsed={time.time()-t0:.1f}s\n{tail}")
    return ok, tail


def call_push(stage):
    ok, tail = run([PY, "-I", str(HERE / "imp_git_push.py"), "--stage", str(stage)], timeout=1800,
                   label=f"git_push_stage{stage}")
    return ok and push_done(stage), tail


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    lockf = open(LOCK, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER AUTOPILOT HOLDS LOCK", flush=True)
        return 3
    (OPS / "autopilot.pid").write_text(str(os.getpid()) + "\n")
    log(f"AUTOPILOT started pid={os.getpid()}")
    start = read_json(OPS / "start.json", {}) or {}
    t_start = float(start.get("started_epoch", time.time()))
    write_state(pid=os.getpid(), started=now(), status="running")
    while True:
        try:
            if (OPS / "FINAL_ALL_DONE.json").exists() or (ic.ROOT / "final_status" / "FINAL_ALL_DONE.json").exists():
                # only stop if finalizer verified final all done
                fad = read_json(ic.ROOT / "final_status" / "FINAL_ALL_DONE.json", {}) or {}
                if fad.get("all_experiments_done"):
                    log("FINAL_ALL_DONE present; autopilot exiting")
                    write_state(status="done", finished=now())
                    break
            # Stage 2: interim training export + push
            if not push_done(2):
                nb, nc = count_hist("B"), count_hist("C")
                elapsed = time.time() - t_start
                if min(nb, nc) >= 300 and elapsed >= 1700:
                    log(f"Stage2 trigger: B={nb} C={nc} elapsed={elapsed:.0f}s")
                    # refresh status/report if stale
                    rp = LOGS / "reports" / "last_report.json"
                    rep = read_json(rp, {}) or {}
                    if not rp.exists() or time.time() - float(rep.get("epoch", 0)) > 900:
                        run([PY, "-I", str(HERE / "imp_state.py"), "--report", "--trigger", "autopilot_stage2"],
                            timeout=300, label="state_report_stage2")
                    ok, tail = run([PY, "-I", str(HERE / "imp_export_training.py"), "--mode", "interim"],
                                   timeout=1800, label="export_interim")
                    if ok:
                        # milestone summary dir expected by stage2 plan
                        inter = read_json(ic.ROOT / "data" / "training_interim_summary.json", {}) or {}
                        md = ic.ROOT / "data" / "training_milestone"; md.mkdir(parents=True, exist_ok=True)
                        ic.write_json_atomic(md / "milestone_summary.json", {
                            "generated_at": now(), "source": "training_interim_summary.json",
                            "groups": {k: {"episodes": v.get("episodes"), "last_episode": v.get("last_episode"),
                                           "m100": v.get("m100")} for k, v in (inter.get("groups") or {}).items()}})
                        okp, _ = call_push(2)
                        if okp:
                            log("Stage2 pushed and verified")
                        else:
                            log("Stage2 push failed; will retry")
                    else:
                        log("Stage2 export failed; will retry")
                    time.sleep(60)
                    continue
            # Stage 3: full training export + report + push
            if push_done(2) and not push_done(3):
                done = all((ic.SERVER_ROOT / "runs" / v / "DONE").exists() for v in ("A", "B", "C"))
                if done:
                    log("Stage3 trigger: all training DONE")
                    ok, _ = run([PY, "-I", str(HERE / "imp_export_training.py"), "--mode", "full"],
                                timeout=1800, label="export_full")
                    if ok:
                        ok2, _ = run([PY, "-I", str(HERE / "imp_report.py"), "--mode", "training"],
                                     timeout=600, label="report_training")
                        if ok2:
                            okp, _ = call_push(3)
                            log("Stage3 pushed and verified" if okp else "Stage3 push failed; will retry")
                        else:
                            log("Stage3 training report failed; will retry")
                    else:
                        log("Stage3 export full failed; will retry")
                    time.sleep(60)
                    continue
            # Training-only finalization (user instruction 2026-12-25: no closed-loop validation)
            if TRAINING_ONLY:
                if push_done(3):
                    log("Training-only stage: all training exported; generating training-only plots/reports and finalizing")
                    okp, _ = run([PY, "-I", str(HERE / "imp_plot.py"), "--mode", "training_only"],
                                 timeout=1800, label="plots_training_only")
                    okr = False
                    if okp:
                        okr, _ = run([PY, "-I", str(HERE / "imp_report_training_only.py")],
                                     timeout=900, label="report_training_only")
                    if okp and okr:
                        ok, tail = run([PY, "-I", str(HERE / "imp_finalize_training.py"), "--stop"],
                                       timeout=3600, label="finalize_training")
                        if ok and (ic.ROOT / "final_status" / "FINAL_ALL_DONE.json").exists():
                            log("Training-only finalize completed; autopilot exiting")
                            write_state(status="done_training_only", finished=now())
                            break
                        else:
                            log("Training-only finalize failed; will retry")
                            write_state(status="finalize_training_retry", last_tail=tail[-1000:])
                    else:
                        log(f"Training-only postprocessing failed ok_plots={okp} ok_report={okr}")
                    time.sleep(60)
                    continue
                write_state(status="waiting_training_done", b_ep=count_hist("B"), c_ep=count_hist("C"),
                            a_ep=count_hist("A"), stage2=push_done(2), stage3=push_done(3),
                            training_only=True)
                time.sleep(20)
                continue
            # Stage 4: C1 combined tables + report + push
            if push_done(3) and not push_done(4):
                sels = [ic.ROOT / "dev300" / f"{ic.VARIANT_MAP[v]}_selected_checkpoint.json" for v in ("A", "B", "C")]
                screens = [(ic.SERVER_ROOT / "dev300" / v / "SCREEN_DONE").exists() for v in ("A", "B", "C")]
                if all(p.exists() for p in sels) and all(screens):
                    log("Stage4 trigger: all C1 selected & screens done")
                    ok, _ = run([PY, "-I", str(HERE / "imp_analysis.py"), "--mode", "c1"],
                                timeout=900, label="analysis_c1")
                    if ok:
                        ok2, _ = run([PY, "-I", str(HERE / "imp_report.py"), "--mode", "c1"],
                                     timeout=600, label="report_c1")
                        if ok2:
                            okp, _ = call_push(4)
                            log("Stage4 pushed and verified" if okp else "Stage4 push failed; will retry")
                        else:
                            log("Stage4 report failed")
                    else:
                        log("Stage4 analysis c1 failed")
                    time.sleep(60)
                    continue
            # Stage 5: full val analysis, plots, report, push
            if push_done(4) and not push_done(5):
                vdone = all((ic.SERVER_ROOT / "val_seen" / v / "DONE").exists() for v in ("A", "B", "C"))
                all_ev = (OPS / "ALL_EVAL_DONE.json").exists()
                if vdone and all_ev:
                    log("Stage5 trigger: all Val-Seen done")
                    ok, _ = run([PY, "-I", str(HERE / "imp_analysis.py"), "--mode", "full"],
                                timeout=3600, label="analysis_full")
                    ok2 = False; ok3 = False
                    if ok:
                        ok2, _ = run([PY, "-I", str(HERE / "imp_plot.py")], timeout=1800, label="plots")
                        if ok2:
                            ok3, _ = run([PY, "-I", str(HERE / "imp_report.py"), "--mode", "all"],
                                         timeout=900, label="reports_all")
                    if ok and ok2 and ok3:
                        okp, _ = call_push(5)
                        log("Stage5 pushed and verified" if okp else "Stage5 push failed; will retry")
                    else:
                        log(f"Stage5 postprocessing failed ok_analysis={ok} ok_plots={ok2} ok_report={ok3}")
                    time.sleep(60)
                    continue
            # Stage 6: finalize (checks + push + stop ops/watchdog)
            if push_done(5):
                log("Stage6 trigger: running finalizer")
                ok, tail = run([PY, "-I", str(HERE / "imp_finalize.py"), "--stop"],
                               timeout=3600, label="finalize")
                if ok and (ic.ROOT / "final_status" / "FINAL_ALL_DONE.json").exists():
                    log("Finalize completed; autopilot exiting")
                    write_state(status="done", finished=now())
                    break
                else:
                    log("Finalize failed; will retry after delay")
                    write_state(status="finalize_retry", last_tail=tail[-1000:])
                    time.sleep(120)
                    continue
            write_state(status="waiting", b_ep=count_hist("B"), c_ep=count_hist("C"), a_ep=count_hist("A"),
                        stage2=push_done(2), stage3=push_done(3), stage4=push_done(4), stage5=push_done(5))
        except Exception as e:
            log(f"AUTOPILOT exception {type(e).__name__}: {e}")
        time.sleep(20)


if __name__ == "__main__":
    main()
