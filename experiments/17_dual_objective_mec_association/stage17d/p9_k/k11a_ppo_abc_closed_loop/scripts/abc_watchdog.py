#!/usr/bin/env python3
"""Independent watchdog for K11-A-PPO-ABC-ClosedLoop only."""
from __future__ import annotations

import argparse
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
import abc_common as ic
import abc_state as st

PY = "/home/zhangty/envs/citynav-mec/bin/python"
ROOT = ic.ROOT
RUN_ROOT = Path(ic.CONFIG["server_root"])
LOG_ROOT = Path(ic.CONFIG["server_log_root"])
OPS = RUN_ROOT / "ops"
DEV_DIRS = {v: RUN_ROOT / "dev300" / v for v in ("A", "B", "C")}
VAL_DIRS = {v: RUN_ROOT / "val_seen" / v for v in ("A", "B", "C")}
WSTATE = OPS / "watchdog_state.json"
RECOVERY_LOG = OPS / "RECOVERY_LOG.md"
ANOM = LOG_ROOT / "watchdog_anomalies.jsonl"


def log(msg):
    line = f"[{ic.now_bjt()}] {msg}"
    print(line, flush=True)
    with open(LOG_ROOT / "watchdog.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def anomaly(kind, detail, action=""):
    rec = {"time": ic.now_bjt(), "epoch": time.time(), "kind": kind, "detail": detail, "action": action}
    with open(ANOM, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(RECOVERY_LOG, "a", encoding="utf-8") as f:
        f.write(f"{ic.now_bjt()} WATCHDOG {kind}: {detail} | action={action}\n")
    log(f"ANOMALY {kind}: {detail} | {action}")


def _own_pid_alive(pid, marker):
    try:
        p = Path(f"/proc/{int(pid)}")
        if not p.exists() or p.stat().st_uid != os.getuid():
            return False
        raw = (p / "cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ")
        return marker in raw
    except Exception:
        return False


def restart_ops(reason):
    try:
        old = int((OPS / "ops.pid").read_text().strip())
        if _own_pid_alive(old, "abc_ops.py"):
            os.kill(old, signal.SIGTERM); time.sleep(2)
    except Exception:
        pass
    lf = open(LOG_ROOT / "ops.log", "ab")
    env = os.environ.copy(); env["PYTHONUNBUFFERED"] = "1"
    p = subprocess.Popen([PY, "-I", str(HERE / "abc_ops.py")], cwd=str(ROOT), env=env,
                         stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    lf.close()
    anomaly("ops_restart", reason, f"new_ops_pid={p.pid}")
    return p.pid


def check_ops_report():
    hb = st.read_json(OPS / "ops_heartbeat.json", {}) or {}
    pid = hb.get("pid"); age_hb = time.time() - float(hb.get("epoch", 0))
    alive = bool(pid and _own_pid_alive(pid, "abc_ops.py"))
    if not alive:
        restart_ops(f"ops process dead pid={pid}"); return
    if age_hb > 300:
        restart_ops(f"ops heartbeat stale {age_hb:.0f}s"); return
    rep = st.read_json(ROOT / "monitor" / "report_state.json", None)
    if rep is None:
        start = st.read_json(OPS / "start.json", {}) or {}
        if time.time() - float(start.get("started_epoch", time.time())) > 2700:
            anomaly("report_missing_45min", "no 30-min report within 45min", "generate fresh report; keep running eval")
            subprocess.run([PY, "-I", str(HERE / "abc_state.py"), "--report", "--trigger", "watchdog_recovery"], timeout=300)
    else:
        age = time.time() - float(rep.get("epoch", 0))
        if age > 2700:
            anomaly("report_stale_45min", f"report age {age:.0f}s", "generate fresh report; keep running eval")
            subprocess.run([PY, "-I", str(HERE / "abc_state.py"), "--report", "--trigger", "watchdog_recovery"], timeout=300)


def restart_autopilot(reason):
    if (ROOT / "final_status" / "finalized.json").exists() or (OPS / "STOP_AUTOPILOT").exists() or (OPS / "STOP_WATCHDOG").exists():
        return None
    try:
        old = int((OPS / "autopilot.pid").read_text().strip())
        if _own_pid_alive(old, "abc_autopilot.py"):
            os.kill(old, signal.SIGTERM); time.sleep(2)
    except Exception:
        pass
    lf = open(LOG_ROOT / "autopilot_console.log", "ab")
    env = os.environ.copy(); env["PYTHONUNBUFFERED"] = "1"
    env.pop("CUDA_VISIBLE_DEVICES", None)
    p = subprocess.Popen([PY, "-I", str(HERE / "abc_autopilot.py")], cwd=str(ROOT), env=env,
                         stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    lf.close()
    anomaly("autopilot_restart", reason, f"new_autopilot_pid={p.pid}")
    return p.pid


def check_autopilot():
    if (ROOT / "final_status" / "finalized.json").exists() or (OPS / "STOP_AUTOPILOT").exists() or (OPS / "STOP_WATCHDOG").exists():
        return
    hb = st.read_json(OPS / "autopilot_heartbeat.json", {}) or {}
    pid = hb.get("pid"); age = time.time() - float(hb.get("epoch", 0))
    alive = bool(pid and _own_pid_alive(pid, "abc_autopilot.py"))
    if not alive:
        restart_autopilot(f"autopilot process dead pid={pid}")
    elif age > 300:
        restart_autopilot(f"autopilot heartbeat stale {age:.0f}s")


def _scan_formal():
    out = {"screen": {}, "val": {}}
    for o in st.own_proc_scan():
        cmd = o["cmd"]
        for v in ("A", "B", "C"):
            if f"--variant {v} " in cmd or f"--variant={v}" in cmd:
                if "abc_dev300_screen.py" in cmd and str(DEV_DIRS[v]) in cmd:
                    out["screen"].setdefault(v, []).append(o)
                if "abc_eval_worker.py" in cmd and str(VAL_DIRS[v]) in cmd:
                    out["val"].setdefault(v, []).append(o)
    return out


def check_duplicates_and_progress():
    procs = _scan_formal()
    for kind in ("screen", "val"):
        for v, lst in procs[kind].items():
            if len(lst) > 1:
                lst_s = sorted(lst, key=lambda x: x["pid"])
                for o in lst_s[1:]:
                    try:
                        os.kill(o["pid"], signal.SIGTERM)
                    except Exception:
                        pass
                anomaly("duplicate_process", f"{kind} {v}: {[o['pid'] for o in lst]}",
                        f"terminated newer own duplicates {[o['pid'] for o in lst_s[1:]]}")
    state = st.read_json(OPS / "state.json", {}) or {}
    for v in ("A", "B", "C"):
        # screen progress check
        if not (DEV_DIRS[v] / "SCREEN_DONE").exists():
            lst = procs["screen"].get(v, [])
            if lst:
                pid = lst[0]["pid"]
                times = []
                for p in (DEV_DIRS[v] / "screen_progress.json", LOG_ROOT / f"dev300_{v}.log",
                          LOG_ROOT / "dev300" / f"{v}.log"):
                    if p.exists():
                        times.append(p.stat().st_mtime)
                # include journal mtimes of candidate dirs
                for c in DEV_DIRS[v].glob("ep*/journal.jsonl"):
                    times.append(c.stat().st_mtime)
                age = time.time() - (max(times) if times else 0)
                tstate = (state.get("pipeline") or {}).get(v, {})
                start_age = time.time() - float(tstate.get("screen_started_epoch", time.time()))
                if age > 900 and start_age > 900:
                    tail = _tail(LOG_ROOT / f"dev300_{v}.log")
                    if "Traceback (most recent call last)" in tail or "CUDA out of memory" in tail:
                        anomaly("screen_error_log", f"{v} pid={pid} error in log", "SIGTERM own screen -> ops resumes journals")
                        _term(pid)
                    elif age > 1200:
                        anomaly("screen_stalled", f"{v} pid={pid} no progress for {age:.0f}s", "SIGTERM own screen -> ops resumes journals")
                        _term(pid)
        # val progress check
        if not (VAL_DIRS[v] / "DONE").exists():
            lst = procs["val"].get(v, [])
            if lst:
                pid = lst[0]["pid"]
                times = []
                for p in (VAL_DIRS[v] / "journal.jsonl", VAL_DIRS[v] / "state.json", LOG_ROOT / f"val_seen_{v}.log"):
                    if p.exists():
                        times.append(p.stat().st_mtime)
                age = time.time() - (max(times) if times else 0)
                tstate = (state.get("pipeline") or {}).get(v, {})
                start_age = time.time() - float(tstate.get("val_started_epoch", time.time()))
                if age > 900 and start_age > 900:
                    tail = _tail(LOG_ROOT / f"val_seen_{v}.log")
                    if "Traceback (most recent call last)" in tail or "CUDA out of memory" in tail:
                        anomaly("val_error_log", f"{v} pid={pid} error in log", "SIGTERM own val worker -> ops resumes/clean recovery")
                        _term(pid)
                    elif age > 1200:
                        anomaly("val_stalled", f"{v} pid={pid} no progress for {age:.0f}s", "SIGTERM own val worker -> ops resumes journal")
                        _term(pid)
        # checks failure flags / history continuity final row vs state
        for kind, d in (("screen", DEV_DIRS[v]), ("val", VAL_DIRS[v])):
            for jp in ([d / "journal.jsonl"] if kind == "val" else list(d.glob("ep*/journal.jsonl"))):
                if jp.exists():
                    try:
                        lines = ic.tail_lines if hasattr(ic, "tail_lines") else None
                    except Exception:
                        pass
    return procs


def _tail(p):
    try:
        with open(p, "rb") as f:
            f.seek(0, 2); sz = f.tell(); f.seek(max(0, sz - 12000))
            return f.read().decode("utf-8", "replace")
    except Exception:
        return ""


def _term(pid):
    try:
        os.kill(int(pid), signal.SIGTERM)
    except Exception:
        pass


def check_resources():
    try:
        import shutil
        free_gb = shutil.disk_usage("/data").free / 1e9
        if free_gb < 50:
            anomaly("disk_low", f"/data free {free_gb:.1f} GB", "no action")
    except Exception:
        pass
    snap = st.gpu_snapshot()
    if snap.get("error"):
        anomaly("gpu_query_error", snap["error"], "retry next cycle")
    state = st.read_json(OPS / "state.json", {}) or {}
    waiting = [v for v in ("A", "B", "C") if (state.get("pipeline") or {}).get(v, {}).get("status") in ("waiting_gpu", "queued")]
    max_free = max((float(g["mem_free_mib"]) for g in snap.get("gpus", [])), default=0.0)
    if waiting and max_free >= 10000:
        anomaly("resource_available", f"waiting={waiting} max_free={max_free:.0f}MiB", "ops will launch next check")
    return snap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--full-every", type=float, default=180.0)
    args = ap.parse_args()
    for d in (RUN_ROOT, LOG_ROOT, OPS):
        d.mkdir(parents=True, exist_ok=True)
    lockf = open(OPS / "watchdog.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER ABC WATCHDOG HOLDS LOCK", flush=True); return 3
    (OPS / "watchdog.pid").write_text(str(os.getpid()) + "\n")
    log(f"ABC WATCHDOG started pid={os.getpid()}")
    last_full = 0.0
    while True:
        if (OPS / "STOP_WATCHDOG").exists():
            log("STOP_WATCHDOG flag detected; exiting")
            break
        try:
            now = time.time()
            check_ops_report()
            check_autopilot()
            if now - last_full >= args.full_every or last_full == 0.0:
                procs = check_duplicates_and_progress()
                snap = check_resources()
                last_full = now
                prev = st.read_json(WSTATE, {}) or {}
                ic.write_json_atomic(WSTATE, {"time": ic.now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                                              "full_checks": int(prev.get("full_checks", 0)) + 1,
                                              "own_processes": st.own_proc_scan(),
                                              "gpu_free_mib": {str(g["index"]): g["mem_free_mib"] for g in snap.get("gpus", [])},
                                              "last_full_check_epoch": last_full})
        except Exception as e:
            anomaly("watchdog_loop_exception", f"{type(e).__name__}: {e}", "continue")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
