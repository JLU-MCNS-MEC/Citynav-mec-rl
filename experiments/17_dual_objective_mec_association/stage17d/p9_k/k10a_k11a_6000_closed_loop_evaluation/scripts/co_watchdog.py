#!/usr/bin/env python3
"""5-minute watchdog for persistent evaluation scheduler/workers/reports/push.
Only monitors and auto-recovers our own processes; never touches other users.
Logs every anomaly/action into ops/recovery_log.jsonl and watchdog_events.jsonl."""
from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from co_common import *  # noqa: E402,F403
import co_state as st  # noqa: E402

REPO = Path(CONFIG["repo_root"])
OPS = st.OPS_DIR
LOCK_P = OPS / "watchdog.lock"
PID_P = OPS / "watchdog.pid"
HB_P = OPS / "watchdog_heartbeat.json"
STATE_P = OPS / "watchdog_state.json"
EVENTS = OPS / "watchdog_events.jsonl"
STOP_FLAG = OPS / "STOP_WATCHDOG"
SCHED_PID = OPS / "scheduler.pid"
SCHED_HB = OPS / "scheduler_heartbeat.json"
PUSH_PID = OPS / "push_daemon.pid"
PUSH_HB = OPS / "push_daemon_heartbeat.json"
LAST_REPORT = OPS / "last_report.json"
CHECK_INTERVAL = float(os.environ.get("CO_WATCHDOG_INTERVAL", "300"))
REPORT_STALE_SEC = 2700.0
NO_PROGRESS_WARN_SEC = 1800.0
PY_BIN = "/home/zhangty/envs/citynav-mec/bin/python"


def log_event(kind, detail):
    OPS.mkdir(parents=True, exist_ok=True)
    rec = {"time": now_bjt(), "epoch": time.time(), "kind": kind, "detail": detail}
    with open(EVENTS, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def pid_alive(pid, marker):
    if not pid:
        return False
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
        args = raw.decode("utf-8", "replace").split("\x00")
        stat = Path(f"/proc/{int(pid)}/stat").read_text().split()
        return stat[2] != "Z" and any(marker in a for a in args)
    except Exception:
        return False


def read_pid(p):
    try:
        return int(Path(p).read_text().strip())
    except Exception:
        return None


def start_process(script, log_name):
    logp = st.SERVER_LOG_ROOT / log_name
    logp.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    with open(logp, "ab") as lf:
        p = subprocess.Popen([PY_BIN, "-I", str(HERE / script)], cwd=str(ROOT), env=env,
                             stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                             start_new_session=True, close_fds=True)
    return p.pid, str(logp)


def ensure_daemon(name, script, pid_file, hb_file, log_name, max_hb_age=180):
    pid = read_pid(pid_file)
    alive = pid_alive(pid, script)
    hb_age = None
    if hb_file.exists():
        try:
            hb = json.loads(hb_file.read_text())
            hb_age = time.time() - float(hb.get("epoch", 0))
        except Exception:
            hb_age = None
    if alive and (hb_age is None or hb_age <= max_hb_age):
        return {"ok": True, "pid": pid, "hb_age": hb_age, "restarted": False}
    # stale heartbeat but process alive: do not kill blindly; let next checks see progress
    if alive and hb_age is not None and hb_age > max_hb_age:
        # heartbeat stale for >max_hb_age: restart only our daemon, log recovery
        try:
            os.kill(pid, signal.SIGTERM)
            time.sleep(2)
        except Exception:
            pass
        cause = f"heartbeat stale {hb_age:.0f}s"
    elif alive:
        return {"ok": False, "pid": pid, "hb_age": hb_age, "restarted": False}
    else:
        cause = "process not alive"
    new_pid, logp = start_process(script, log_name)
    st.log_recovery("watchdog_restart_daemon", f"{name} pid={new_pid} log={logp}", cause=cause,
                    fix=f"relaunch {script} without affecting others", recovered=True)
    log_event("restart_daemon", f"{name}: {cause} -> new pid {new_pid}")
    return {"ok": True, "pid": new_pid, "hb_age": None, "restarted": True}


def kill_own_worker(pid, reason):
    """Kill only a confirmed co_eval_worker process owned by us (same user)."""
    try:
        uid = os.stat(f"/proc/{int(pid)}").st_uid
        if uid != os.getuid():
            return False
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode("utf-8", "replace")
        if "co_eval_worker.py" not in raw:
            return False
        os.kill(int(pid), signal.SIGTERM)
        st.log_recovery("watchdog_terminate_stuck_worker", f"pid={pid} reason={reason}",
                        cause=reason, fix="SIGTERM own stuck eval worker; scheduler will resume same job from journal",
                        recovered=True)
        log_event("kill_worker", f"pid={pid}: {reason}")
        time.sleep(2)
        if Path(f"/proc/{int(pid)}").exists():
            try:
                os.kill(int(pid), signal.SIGKILL)
            except Exception:
                pass
        return True
    except Exception:
        return False


def ensure_final_pipeline():
    if (ROOT / "final_status/FINAL_ALL_DONE").exists():
        return {"ok": True, "skipped": "final_done"}
    pid_file = st.SERVER_LOG_ROOT / "final_pipeline.pid"
    pid = read_pid(pid_file)
    if pid_alive(pid, "co_finalize.py"):
        return {"ok": True, "pid": pid, "restarted": False}
    logp = st.SERVER_LOG_ROOT / "final_pipeline_restart.log"
    env = os.environ.copy(); env["PYTHONUNBUFFERED"] = "1"
    with open(logp, "ab") as lf:
        p = subprocess.Popen([PY_BIN, "-I", str(HERE / "co_finalize.py"), "--wait-run"],
                             cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
                             stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    pid_file.write_text(str(p.pid) + "\n")
    st.log_recovery("watchdog_restart_final_pipeline", f"pid={p.pid} log={logp}",
                    cause="final pipeline waiter not alive", fix="relaunch co_finalize.py --wait-run",
                    recovered=True)
    log_event("restart_final_pipeline", f"pid={p.pid}")
    return {"ok": True, "pid": p.pid, "restarted": True}


def check_report():
    last = None
    if LAST_REPORT.exists():
        try:
            last = json.loads(LAST_REPORT.read_text())
        except Exception:
            last = None
    age = None
    if last and last.get("last_success_epoch"):
        age = time.time() - float(last["last_success_epoch"])
    if age is None or age > REPORT_STALE_SEC:
        try:
            st.write_status_and_report(trigger="watchdog_report_recovery", force_report=True)
            st.log_recovery("watchdog_report_recovery",
                            f"report age {age if age is not None else 'missing'} -> regenerated",
                            cause="last report missing or older than 45 min",
                            fix="regenerated STATUS.md/progress.json and report only; experiments untouched",
                            recovered=True)
            return {"ok": True, "recovered": True, "previous_age": age}
        except Exception as e:
            st.log_recovery("watchdog_report_recovery_fail", f"{type(e).__name__}: {e}",
                            cause="report regeneration error", fix="retry next watchdog cycle",
                            recovered=False)
            return {"ok": False, "error": str(e), "previous_age": age}
    return {"ok": True, "recovered": False, "age": age}


def check_progress(prev):
    """Check task growth across checks from active worker state/journals."""
    procs = st.scan_worker_processes()
    now_epoch = time.time()
    snap = {}
    stall = []
    for p in procs:
        out = Path(p["out"])
        state = st._read_state(out) or {}
        rows = int(state.get("completed_tasks", 0) or 0)
        jp = out / "journal.jsonl"
        jm = st.read_journal_metrics_cached(jp)
        if jm["n_rows"] > rows:
            rows = jm["n_rows"]
        last_ts = state.get("last_update_time") or (jm["last_ts"] if jm.get("last_ts") else None)
        if last_ts is None and jp.exists():
            last_ts = jp.stat().st_mtime
        snap[str(p["pid"])] = {
            "pid": p["pid"], "out": p["out"], "job_id": p.get("job_id"),
            "rows": rows, "last_ts": last_ts, "state": p.get("state"),
            "log_mtime": _worker_log_mtime(p.get("job_id")),
        }
    prev_snap = (prev or {}).get("workers", {})
    for pid_s, s in snap.items():
        # If alive with no row growth AND no state update for > 30 min -> stuck
        last_activity = s.get("last_ts")
        if last_activity and (now_epoch - float(last_activity)) > NO_PROGRESS_WARN_SEC:
            # avoid killing during initial model loading (no state file yet)
            if s["rows"] == 0:
                continue
            p = next((x for x in procs if str(x["pid"]) == pid_s), None)
            if p:
                killed = kill_own_worker(int(pid_s), f"no task progress for {now_epoch-float(last_activity):.0f}s")
                stall.append({"pid": int(pid_s), "killed": killed, "job_id": s.get("job_id"),
                              "idle_sec": now_epoch - float(last_activity)})
    return {"workers": snap, "stalls": stall, "n_workers": len(procs)}


def _worker_log_mtime(job_id):
    if not job_id:
        return None
    p = st.SERVER_LOG_ROOT / f"{job_id}.log"
    return p.stat().st_mtime if p.exists() else None


def check_logs_and_disk():
    anomalies = []
    # disk
    try:
        du = subprocess.check_output(["df", "-P", "/data"], text=True).splitlines()
        parts = du[1].split()
        free_gb = int(parts[3]) * 1024 / (1024 * 1024) if len(parts) > 4 else None
        pct = parts[4] if len(parts) > 4 else None
        if pct and pct.rstrip("%").isdigit() and int(pct.rstrip("%")) > 95:
            anomalies.append(f"disk /data usage {pct}")
    except Exception:
        free_gb = None; pct = None
    # scan recent logs for OOM / traceback
    oom = []
    for p in sorted(st.SERVER_LOG_ROOT.glob("*.log"), key=lambda x: x.stat().st_mtime, reverse=True)[:20]:
        try:
            txt = p.read_text(errors="replace")[-20000:]
            if "CUDA out of memory" in txt or "OutOfMemoryError" in txt or "torch.OutOfMemoryError" in txt:
                oom.append(str(p))
        except Exception:
            pass
    if oom:
        anomalies.append("CUDA OOM detected in logs: " + ",".join(oom[:3]))
    return {"disk_free_gb_data": free_gb, "disk_use_pct_data": pct, "oom_logs": oom, "anomalies": anomalies}


def main():
    OPS.mkdir(parents=True, exist_ok=True)
    lockf = open(LOCK_P, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another watchdog holds lock", flush=True)
        return 3
    PID_P.write_text(str(os.getpid()) + "\n")
    prev = {}
    if STATE_P.exists():
        try:
            prev = json.loads(STATE_P.read_text())
        except Exception:
            prev = {}
    log_event("watchdog_start", f"pid={os.getpid()} interval={CHECK_INTERVAL}")
    while not STOP_FLAG.exists():
        t0 = time.time()
        try:
            result = {"time": now_bjt(), "epoch": t0, "pid": os.getpid()}
            # ensure scheduler and push daemon
            sched = ensure_daemon("scheduler", "co_scheduler.py", SCHED_PID, SCHED_HB, "scheduler_restart.log",
                                  max_hb_age=180)
            push = ensure_daemon("push_daemon", "co_push_daemon.py", PUSH_PID, PUSH_HB, "push_restart.log",
                                 max_hb_age=900)
            final_pipe = ensure_final_pipeline()
            prog = check_progress(prev)
            rep = check_report()
            logs = check_logs_and_disk()
            # optional stop scheduler/push when final STOP_ALL exists
            result.update({"scheduler": sched, "push_daemon": push, "final_pipeline": final_pipe,
                           "progress": prog, "report": rep, "logs_disk": logs})
            anomalies = logs.get("anomalies", []) + [f"stall worker {s}" for s in prog.get("stalls", [])]
            if anomalies:
                st.write_json_atomic(OPS / "anomaly_latest.json", {
                    "time": now_bjt(), "anomalies": anomalies,
                    "progress": prog, "logs_disk": logs,
                })
            else:
                st.write_json_atomic(OPS / "anomaly_latest.json", {"time": now_bjt(), "anomalies": []})
            st.write_json_atomic(STATE_P, {"last_check_epoch": t0, "last_check_time": now_bjt(), "last": result})
            st.write_json_atomic(HB_P, {"time": now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                                        "state": "running", "last_check": result.get("time")})
            # stop daemons automatically at final complete?
            if (ROOT / "final_status/FINAL_ALL_DONE").exists() and (OPS / "STOP_SCHEDULER_SIGNAL").exists():
                pass
        except Exception as e:
            st.log_recovery("watchdog_error", f"{type(e).__name__}: {e}", cause="unexpected watchdog error",
                            fix="continue monitoring", recovered=False)
            log_event("watchdog_error", f"{type(e).__name__}: {e}")
        dt = time.time() - t0
        time.sleep(max(5.0, CHECK_INTERVAL - dt))
    log_event("watchdog_stop", f"pid={os.getpid()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
