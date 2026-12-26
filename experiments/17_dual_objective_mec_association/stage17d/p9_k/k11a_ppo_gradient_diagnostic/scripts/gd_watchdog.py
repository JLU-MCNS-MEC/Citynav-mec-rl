#!/usr/bin/env python3
"""Independent watchdog for K11-A-PPO-Gradient-Diagnostic only.

Checks training process, episode/gradient progress, GPU/OOM/NaN, disk, duplicate
launches, 45-min report staleness, and recovers only this experiment's training
from latest checkpoint. Never touches other users' or other experiments' processes.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gd_common as gd

ROOT = gd.ROOT
RUN_DIR = gd.RUN_DIR
LOGS = gd.LOGS
SERVER_LOG = gd.SERVER_LOG
OPS = gd.OPS
WSTATE = gd.MONITOR / "watchdog_state.json"
ANOM = gd.LOGS / "watchdog_anomalies.jsonl"
TRAIN_LOG = SERVER_LOG / "train_console.log"


def log(msg):
    line = f"[{gd.now_bjt()}] {msg}"
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / "watchdog.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def anomaly(kind, detail, action=""):
    rec = {"time": gd.now_bjt(), "epoch": time.time(), "kind": kind, "detail": detail, "action": action}
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(ANOM, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log(f"ANOMALY {kind}: {detail} | {action}")


def tail_text(path, n=120):
    try:
        return "\n".join(gd.tail_lines(path, n, chunk=1024 * 256))
    except Exception:
        return ""


def start_training_resume(reason):
    if (OPS / "STOP_TRAIN").exists() or (RUN_DIR / "DONE").exists():
        return None
    # avoid duplicate: locked wrapper + check own processes
    own = gd.own_processes("gd_train.py")
    if own:
        return own[0]["pid"]
    lf = open(SERVER_LOG / "watchdog_restart.log", "ab")
    p = subprocess.Popen(["bash", str(HERE / "run_formal_train.sh")], cwd=str(ROOT),
                         stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    lf.close()
    anomaly("training_restart", reason, f"wrapper_pid={p.pid}")
    return p.pid


def check_report_stale():
    rep = gd.read_json(gd.MONITOR / "report_state.json", None) or {}
    age = time.time() - float(rep.get("epoch", 0) or 0)
    if rep and age <= gd.CONFIG["reporting"]["stale_report_seconds"]:
        return
    # also allow recent first-hour if no report yet
    start = gd.read_json(OPS / "start.json", {}) or {}
    t0 = float(start.get("started_epoch", time.time()))
    if not rep and time.time() - t0 < 2700:
        return
    anomaly("report_stale_45min", f"report age={age:.0f}s", "regenerate report; keep training running")
    try:
        subprocess.run([gd.PY, "-I", str(HERE / "gd_state.py"), "--report", "--trigger", "watchdog_recovery"],
                       cwd=str(ROOT), timeout=300)
    except Exception as e:
        anomaly("report_regen_error", f"{type(e).__name__}: {e}", "continue")


def check_training(full=True):
    own = gd.own_processes("gd_train.py")
    # duplicates: keep oldest
    if len(own) > 1:
        own_sorted = sorted(own, key=lambda x: x["pid"])
        keep = own_sorted[0]
        for p in own_sorted[1:]:
            try:
                os.kill(p["pid"], signal.SIGTERM)
            except Exception:
                pass
        anomaly("duplicate_training_process", f"pids={[p['pid'] for p in own]}",
                f"terminated newer own duplicates, kept {keep['pid']}")
        own = [keep]
    done = (RUN_DIR / "DONE").exists()
    pid = None
    try:
        pid = int((OPS / "train.pid").read_text().strip())
    except Exception:
        pass
    alive = gd.pid_alive(pid, "gd_train.py") if pid else False
    hist = RUN_DIR / "history.jsonl"
    n_hist = gd.count_lines(hist)
    udir = RUN_DIR / "gradient_logs" / "updates"
    ups = sorted(udir.glob("update_*.json"), key=lambda p: p.stat().st_mtime) if udir.exists() else []
    n_up = len(ups)
    st = gd.read_json(RUN_DIR / "status_runtime.json", {}) or {}
    logt = tail_text(TRAIN_LOG, 160)
    has_oom = ("CUDA out of memory" in logt or "OutOfMemoryError" in logt)
    has_err = ("Traceback (most recent call last)" in logt or "nonfinite" in logt.lower() or
               "FloatingPointError" in logt or "SystemExit" in logt)
    if done:
        pass
    elif (not own) or (pid and not alive and not done):
        # check if wrapper still starting (last START near) or process dead
        last_hb = float(st.get("epoch", 0) or 0)
        age_status = time.time() - last_hb if last_hb else 9999
        if has_oom or has_err or age_status > 90:
            anomaly("training_not_running", f"pid={pid} alive={alive} done={done} hist_rows={n_hist} updates={n_up} oom={has_oom} err={has_err} status_age={age_status:.0f}s",
                    "archive log tail; resume from latest checkpoint via wrapper (own experiment only)")
            diag = {"time": gd.now_bjt(), "pid": pid, "hist_rows": n_hist, "updates": n_up,
                    "oom": has_oom, "err": has_err, "log_tail": logt[-5000:]}
            gd.write_json_atomic(OPS / f"diagnostics_train_exit_{time.strftime('%Y%m%d_%H%M%S')}.json", diag)
            start_training_resume(f"dead pid={pid} oom={has_oom} err={has_err} hist={n_hist} upd={n_up}")
    else:
        # liveness/stall checks while running
        if full:
            times = [p.stat().st_mtime for p in [hist, TRAIN_LOG] if p.exists()]
            if ups:
                times.append(ups[-1].stat().st_mtime)
            age = time.time() - (max(times) if times else 0)
            if age > 900:
                anomaly("training_progress_stalled", f"no history/log/update progress for {age:.0f}s hist={n_hist} updates={n_up}",
                        "record diagnostics; do not kill running training unless confirmed error/deadlock")
            if has_oom or "Traceback (most recent call last)" in logt:
                # only if likely current failure and not progressing
                if age > 300:
                    anomaly("training_log_error", f"OOM/Traceback detected and progress age {age:.0f}s; hist={n_hist}",
                            "SIGTERM own training; wrapper resumes from last checkpoint")
                    try:
                        os.kill(int(pid), signal.SIGTERM)
                    except Exception:
                        pass
        # gradient log health: check latest update identity errors
        if ups:
            d = gd.read_json(ups[-1], None) or {}
            u = d.get("update", {})
            if float(u.get("grad_identity_max_err_m1", 0) or 0) > 1e-3 or float(u.get("adv_used_identity_max_err_m1", 0) or 0) > 1e-4:
                anomaly("gradient_identity_error_high", f"update={u.get('update_id')} grad_err={u.get('grad_identity_max_err_m1')} adv_err={u.get('adv_used_identity_max_err_m1')}",
                        "monitor; diagnostics must not affect training; investigate before finalize")
            if u.get("shadow_errors"):
                anomaly("shadow_optimizer_errors", f"update={u.get('update_id')} errors={u.get('shadow_errors')}",
                        "monitor; isolate diagnostics if persistent")
    # disk / mem / gpu
    try:
        free_gb = shutil.disk_usage("/data").free / 1e9
        if free_gb < 80:
            anomaly("disk_low", f"/data free {free_gb:.1f} GB", "monitor; do not delete data")
    except Exception:
        pass
    try:
        mem = {}
        for ln in Path("/proc/meminfo").read_text().splitlines():
            k, v = ln.split(":", 1)
            mem[k.strip()] = float(v.strip().split()[0]) / 1024.0
        if mem.get("MemAvailable", 1e9) < 3000:
            anomaly("host_mem_low", f"MemAvailable={mem.get('MemAvailable'):.0f}MiB", "monitor")
    except Exception:
        pass
    snap = gd.gpu_snapshot()
    if snap.get("error"):
        anomaly("gpu_query_error", snap["error"], "retry")
    for g in snap.get("gpus", []):
        if g["mem_free_mib"] < 500 and g["mem_used_mib"] / max(1.0, g["mem_total_mib"]) > 0.98:
            anomaly("gpu_memory_pressure", f"GPU{g['index']} free={g['mem_free_mib']:.0f}MiB", "no new launches; monitor own process")
    check_report_stale()
    return {"time": gd.now_bjt(), "epoch": time.time(), "pid": os.getpid(), "full_checks": 0,
            "training_pids": [p["pid"] for p in own], "training_alive": bool(own),
            "done": done, "history_rows": n_hist, "updates_logged": n_up,
            "status": st, "report_state": gd.read_json(gd.MONITOR / "report_state.json", {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=90.0)
    ap.add_argument("--full-every", type=float, default=180.0)
    args = ap.parse_args()
    gd.ensure_dirs()
    lockf = open(gd.MONITOR / "watchdog.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER GD WATCHDOG HOLDS LOCK", flush=True); return 3
    (OPS / "watchdog.pid").write_text(str(os.getpid()) + "\n")
    log(f"GD WATCHDOG started pid={os.getpid()}")
    last_full = 0.0
    while True:
        if (gd.MONITOR / "STOP_WATCHDOG").exists() or (OPS / "STOP_WATCHDOG").exists():
            log("STOP_WATCHDOG detected; exiting"); break
        try:
            now = time.time()
            full = (now - last_full >= args.full_every) or last_full == 0.0
            info = check_training(full=full)
            if full:
                last_full = now
                prev = gd.read_json(WSTATE, {}) or {}
                info["full_checks"] = int(prev.get("full_checks", 0)) + 1
                info["last_full_check_epoch"] = last_full
                gd.write_json_atomic(WSTATE, info)
                gd.write_json_atomic(gd.MONITOR / "watchdog_state.json", info)
            gd.write_json_atomic(gd.OPS / "watchdog_heartbeat.json", {"time": gd.now_bjt(), "epoch": time.time(), "pid": os.getpid()})
        except Exception as e:
            anomaly("watchdog_loop_exception", f"{type(e).__name__}: {e}", "continue")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
