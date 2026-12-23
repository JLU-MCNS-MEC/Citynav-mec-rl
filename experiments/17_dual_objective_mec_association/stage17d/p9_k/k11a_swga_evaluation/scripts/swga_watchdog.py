#!/usr/bin/env python3
"""5-minute independent watchdog: ops alive, SWGA worker/progress, logs, GPU,
report freshness (>45 min), disk and GitHub status; recover only own daemons."""
from __future__ import annotations
import fcntl, json, os, signal, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from swga_common import *  # noqa
import swga_state as st
OPS = st.OPS; LOCK_P = OPS / "watchdog.lock"; PID_P = OPS / "watchdog.pid"; HB_P = OPS / "watchdog_heartbeat.json"
STATE_P = OPS / "watchdog_state.json"; EVENTS = OPS / "watchdog_events.jsonl"; STOP = OPS / "STOP_WATCHDOG"
OPS_PID = OPS / "ops.pid"; OPS_HB = OPS / "ops_heartbeat.json"
LAST_REPORT = OPS / "last_report.json"; INTERVAL = float(os.environ.get("SWGA_WATCHDOG_INTERVAL", "300"))
PYP = "/home/zhangty/envs/citynav-mec/bin/python"


def log_event(kind, detail):
    with open(EVENTS, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": now_bjt(), "epoch": time.time(), "kind": kind, "detail": detail}, ensure_ascii=False) + "\n")


def pid_alive(pid, marker):
    if not pid: return False
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode("utf-8", "replace")
        stat = Path(f"/proc/{int(pid)}/stat").read_text().split()
        return stat[2] != "Z" and marker in raw
    except Exception: return False


def read_pid(p):
    try: return int(Path(p).read_text().strip())
    except Exception: return None


def ensure_ops():
    pid = read_pid(OPS_PID); alive = pid_alive(pid, "swga_ops.py")
    hb_age = None
    if OPS_HB.exists():
        try: hb_age = time.time() - float(json.loads(OPS_HB.read_text()).get("epoch", 0))
        except Exception: hb_age = None
    if alive and (hb_age is None or hb_age <= 180):
        return {"ok": True, "pid": pid, "hb_age": hb_age, "restarted": False}
    if alive and hb_age is not None and hb_age > 180:
        try: os.kill(pid, signal.SIGTERM); time.sleep(2)
        except Exception: pass
        cause = f"heartbeat stale {hb_age:.0f}s"
    elif alive:
        return {"ok": False, "pid": pid, "hb_age": hb_age, "restarted": False}
    else:
        cause = "ops process not alive"
    if (ROOT / "final_status/FINAL_ALL_DONE").exists():
        return {"ok": True, "skipped": "final_done"}
    logp = SERVER_LOG_ROOT / "ops_restart.log"; logp.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy(); env["PYTHONUNBUFFERED"] = "1"
    with open(logp, "ab") as lf:
        p = subprocess.Popen([PYP, "-I", str(HERE / "swga_ops.py")], cwd=str(ROOT), env=env,
                             stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                             start_new_session=True, close_fds=True)
    OPS_PID.write_text(str(p.pid) + "\n")
    st.log_recovery("watchdog_restart_ops", f"pid={p.pid} log={logp}", cause=cause,
                    fix="relaunch swga_ops.py (does not duplicate active worker)", recovered=True)
    log_event("restart_ops", f"{cause} -> pid {p.pid}")
    return {"ok": True, "pid": p.pid, "restarted": True}


def ensure_finalizer():
    if (ROOT / "final_status/FINAL_ALL_DONE").exists():
        return {"ok": True, "skipped": "final_done"}
    pf = OPS / "finalize.pid"
    pid = read_pid(pf)
    if pid_alive(pid, "swga_finalize.py"):
        return {"ok": True, "pid": pid, "restarted": False}
    logp = SERVER_LOG_ROOT / "swga_final_pipeline.log"; logp.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy(); env["PYTHONUNBUFFERED"] = "1"
    with open(logp, "ab") as lf:
        p = subprocess.Popen([PYP, "-I", str(HERE / "swga_finalize.py"), "--wait-run"], cwd=str(ROOT), env=env,
                             stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    st.log_recovery("watchdog_restart_finalizer", f"pid={p.pid} log={logp}", cause="finalizer waiter not alive",
                    fix="relaunch swga_finalize.py --wait-run", recovered=True)
    log_event("restart_finalizer", f"pid={p.pid}")
    return {"ok": True, "pid": p.pid, "restarted": True}


def check_all():
    t0 = time.time(); res = {"time": now_bjt(), "epoch": t0}
    fin = ensure_finalizer(); res["finalizer"] = fin
    ops = ensure_ops(); res["ops"] = ops
    procs = st.scan_swga_proc(); jp = st.SWGA_OUT / "journal.jsonl"
    n = 0; last_ts = None
    if jp.exists():
        try:
            lines = [l for l in jp.read_bytes().split(b"\n") if l.strip()]
            n = len(lines)
            for l in lines[-1:]:
                try: last_ts = float(json.loads(l.decode()).get("timestamp", jp.stat().st_mtime))
                except Exception: last_ts = jp.stat().st_mtime
        except Exception: pass
    done = (st.SWGA_OUT / "DONE").exists() and (st.SWGA_OUT / "complete.json").exists()
    res["worker"] = {"active": bool(procs), "pids": [p["pid"] for p in procs], "completed_tasks": n,
                     "journal_mtime": jp.stat().st_mtime if jp.exists() else None, "last_row_ts": last_ts,
                     "done": done}
    # anomaly: worker dead not done for >120s (ops will restart, log observation)
    anomalies = []
    if not done and not procs:
        anomalies.append("worker not active while not done")
    if last_ts and not done and (t0 - float(last_ts)) > 1800:
        anomalies.append(f"no task progress for {t0-float(last_ts):.0f}s")
    # OOM/traceback in recent log
    oom = False; traceback_tail = ""
    if (SERVER_LOG_ROOT / "swga_val_seen.log").exists():
        try:
            txt = (SERVER_LOG_ROOT / "swga_val_seen.log").read_text(errors="replace")[-20000:]
            oom = ("CUDA out of memory" in txt or "OutOfMemoryError" in txt)
            if "Traceback (most recent call last)" in txt:
                traceback_tail = txt[-500:]
        except Exception: pass
    if oom: anomalies.append("CUDA OOM detected in worker log")
    # report freshness >45 min => regenerate only report
    last_rep = None
    if LAST_REPORT.exists():
        try: last_rep = float(json.loads(LAST_REPORT.read_text()).get("last_success_epoch", 0))
        except Exception: last_rep = None
    report_age = (t0 - last_rep) if last_rep else None
    report_recovered = False
    if report_age is None or report_age > 2700:
        try:
            st.write_status_and_report(trigger="watchdog_report_recovery", force_report=True)
            st.log_recovery("watchdog_report_recovery", f"report age {report_age} -> regenerated",
                            cause="report older than 45 minutes or missing", fix="regenerated status/report only; worker untouched", recovered=True)
            report_recovered = True
        except Exception as e:
            st.log_recovery("watchdog_report_recovery_fail", f"{type(e).__name__}: {e}", cause="report regeneration failed", fix="retry next cycle", recovered=False)
            anomalies.append(f"report recovery failed: {e}")
    res["report"] = {"age_sec": report_age, "recovered": report_recovered}
    # disk
    try:
        df = subprocess.check_output(["df", "-P", "/data"], text=True).splitlines()[1].split()
        res["disk_data"] = {"use_pct": df[4], "free_kb": int(df[3])}
        if int(df[4].rstrip("%")) > 95: anomalies.append(f"disk usage {df[4]}")
    except Exception: pass
    res["gpu"] = st.gpu_snapshot({p["pid"] for p in procs})
    res["anomalies"] = anomalies
    if traceback_tail: res["log_tail"] = traceback_tail
    return res


def main():
    OPS.mkdir(parents=True, exist_ok=True)
    lf = open(LOCK_P, "w")
    try: fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another watchdog holds lock", flush=True); return 3
    PID_P.write_text(str(os.getpid()) + "\n"); log_event("watchdog_start", f"pid={os.getpid()}")
    while not STOP.exists():
        t0 = time.time()
        try:
            r = check_all()
            write_json_atomic(STATE_P, {"last_check_epoch": t0, "last_check_time": now_bjt(), "last": r})
            write_json_atomic(OPS / "anomaly_latest.json", {"time": now_bjt(), "anomalies": r.get("anomalies", []), "worker": r.get("worker")})
            write_json_atomic(HB_P, {"time": now_bjt(), "epoch": time.time(), "pid": os.getpid(), "state": "running"})
        except Exception as e:
            st.log_recovery("watchdog_error", f"{type(e).__name__}: {e}", cause="watchdog loop exception", fix="continue", recovered=False)
        time.sleep(max(5.0, INTERVAL - (time.time() - t0)))
    log_event("watchdog_stop", f"pid={os.getpid()}"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
