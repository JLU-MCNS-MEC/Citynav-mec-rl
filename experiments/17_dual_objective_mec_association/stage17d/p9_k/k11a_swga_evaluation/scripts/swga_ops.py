#!/usr/bin/env python3
"""Persistent supervisor for the single SWGA Val-Seen continuous job.
Starts/adopts the worker on GPU2, resumes from journal if it exits, avoids
duplicate workers, and writes STATUS.md/progress.json/30-min reports."""
from __future__ import annotations
import fcntl, json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from swga_common import *  # noqa
import swga_state as st
OPS = st.OPS; LOCK_P = OPS / "ops.lock"; PID_P = OPS / "ops.pid"; HB_P = OPS / "ops_heartbeat.json"
STOP_FLAG = OPS / "STOP_OPS"; EVENTS = OPS / "ops_events.jsonl"
OUT = st.SWGA_OUT; LOGP = SERVER_LOG_ROOT / "swga_val_seen.log"; PYP = "/home/zhangty/envs/citynav-mec/bin/python"


def log_event(kind, detail):
    with open(EVENTS, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": now_bjt(), "epoch": time.time(), "kind": kind, "detail": detail}, ensure_ascii=False) + "\n")


def worker_active():
    return [p for p in st.scan_swga_proc() if str(Path(p["out"]).resolve()) == str(OUT.resolve())]


def launch_worker():
    OUT.mkdir(parents=True, exist_ok=True)
    LOGP.parent.mkdir(parents=True, exist_ok=True)
    cmd = [PYP, "-I", str(HERE / "swga_eval_worker.py"), "--split", "val_seen",
           "--device", "cuda:2", "--out", str(OUT), "--job-id", "VAL_SEEN_K11-A_swga", "--seed", "42"]
    env = os.environ.copy(); env["S17C_THREADS"] = env.get("S17C_THREADS", "4"); env["PYTHONUNBUFFERED"] = "1"
    env["MEC_POSITIONS_FILE"] = str(DEPLOYMENT_FILE)
    with open(LOGP, "ab") as lf:
        p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                             start_new_session=True, close_fds=True)
    (OPS / "worker.pid").write_text(str(p.pid) + "\n")
    log_event("launch_worker", f"pid={p.pid} out={OUT}")
    return p.pid


def main():
    OPS.mkdir(parents=True, exist_ok=True)
    lf = open(LOCK_P, "w")
    try: fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another ops holds lock", flush=True); return 3
    PID_P.write_text(str(os.getpid()) + "\n"); log_event("ops_start", f"pid={os.getpid()}")
    last_fail = 0.0; fail_log = None
    while not STOP_FLAG.exists():
        t0 = time.time()
        try:
            done = (OUT / "DONE").exists() and (OUT / "complete.json").exists()
            procs = worker_active()
            launched = None
            if not done and not procs:
                # check for recent fast crash loop; if same worker fails twice quickly, quarantine partial and restart full SWGA
                if 0 < (OUT / "journal.jsonl").stat().st_size if (OUT / "journal.jsonl").exists() else False:
                    pass
                if fail_log and time.time() - last_fail < 90 and (OUT / "journal.jsonl").exists():
                    # second quick failure: preserve partial and restart clean SWGA only
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    q = ROOT / "diagnostics" / f"swga_quarantine_{ts}"
                    q.mkdir(parents=True, exist_ok=True)
                    for nm in ("journal.jsonl", "state.json", "run_meta.json", "complete.json", "DONE", "worker.lock"):
                        src = OUT / nm
                        if src.exists(): src.replace(q / nm)
                    st.log_recovery("swga_restart_clean_after_failed_resume",
                                    f"Partial output quarantined to {q}; restarting full SWGA (only new strategy, historical untouched).",
                                    cause="Resume failed twice rapidly", fix="quarantine invalid partial journal and fresh full SWGA run", recovered=True)
                pid = launch_worker(); launched = pid; last_fail = time.time(); fail_log = LOGP
            st.write_status_and_report(trigger="ops_loop")
            write_json_atomic(HB_P, {"time": now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                                     "state": "running", "worker_active": bool(procs), "launched": launched})
            # clear fail_log if worker has run >90s or progress >0
            if fail_log and procs and st.collect_progress()["swga"]["completed_tasks"] > 0:
                fail_log = None
        except Exception as e:
            st.log_recovery("ops_error", f"{type(e).__name__}: {e}", cause="ops loop exception", fix="continue", recovered=False)
            log_event("ops_error", f"{type(e).__name__}: {e}")
        time.sleep(max(2.0, 15.0 - (time.time() - t0)))
    log_event("ops_stop", f"pid={os.getpid()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
