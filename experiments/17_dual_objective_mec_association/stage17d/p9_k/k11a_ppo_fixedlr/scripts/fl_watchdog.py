#!/usr/bin/env python3
"""Independent watchdog for K11-A-PPO-FixedLR.

Only inspects/manages own K11-A-PPO-FixedLR processes/files. Never touches other
users/experiments. Monitors PIDs, episode progress, history/checkpoint mtimes,
GPU utilization/memory, OOM/NaN/nonfinite logs, disk, duplicate processes,
ops/watchdog/report liveness. If report is stale >45 min it refreshes the
report only; if a training process exits, pd_ops performs checkpoint recovery.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fl_common as fl

LOCK_PATH = fl.OPS / "watchdog.lock"
PID_PATH = fl.OPS / "watchdog.pid"
HB_PATH = fl.OPS / "watchdog_heartbeat.json"
STATUS_PATH = fl.OPS / "watchdog_status.json"
RECOVERY = fl.OPS / "RECOVERY_LOG.md"
MAIN_LOG = fl.LOGS / "watchdog.log"
STALE_REPORT_SEC = 2700
NO_PROGRESS_SEC = 600
CKPT_STALE_SEC = 1500
LOG_PATTERNS = re.compile(r"CUDA out of memory|OutOfMemoryError|nonfinite|FloatingPointError|Traceback \(most recent call last\)|NaN detected", re.I)


def log(msg):
    line = f"{fl.now_bjt()} {msg}"
    print(line, flush=True)
    try:
        with open(MAIN_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def rec(msg):
    try:
        fl.append_text(RECOVERY, f"{fl.now_bjt()} WATCHDOG {msg}\n")
    except Exception:
        pass
    log(msg)


def spawn_own(script, logname):
    env = os.environ.copy()
    logf = open(fl.LOGS / logname, "a", encoding="utf-8")
    logf.write(f"\n===== WATCHDOG RESTART {fl.now_bjt()} {script} =====\n")
    logf.flush()
    p = subprocess.Popen([fl.PY, "-I", str(HERE / script)], cwd=str(fl.REPO), env=env,
                         stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    logf.close()
    return p


def read_pid(path):
    try:
        return int(Path(path).read_text().strip())
    except Exception:
        return None


def main():
    fl.ensure_dirs()
    lf = open(LOCK_PATH, "w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except Exception:
        log("another pd_watchdog is already running; exit")
        return
    PID_PATH.write_text(str(os.getpid()) + "\n")
    log(f"START fl_watchdog pid={os.getpid()}")
    mem = {"counts": {}, "last_change_epoch": {}, "seen_anomalies": {}, "last_report_refresh": 0.0,
           "last_log_scan": {}}
    while True:
        if (fl.OPS / "STOP_WATCHDOG").exists():
            log("STOP_WATCHDOG detected; watchdog exiting")
            break
        now = time.time()
        active = []
        details = {}
        # 1. ops liveness (restart own ops if dead)
        ops_pid = read_pid(fl.OPS / "ops.pid")
        ops_alive = bool(ops_pid and fl.pid_alive(ops_pid, "fl_ops.py"))
        if not ops_alive and not (fl.OPS / "STOP_OPS").exists():
            active.append("ops_not_running_restarted")
            rec(f"ops process dead (pid={ops_pid}); restarting own fl_ops.py")
            p = spawn_own("fl_ops.py", "ops.log")
            details["ops_restart_pid"] = p.pid
        # 2. training processes/progress/checkpoints/logs
        state = fl.read_json(fl.OPS / "state.json", {}) or {}
        snap = fl.gpu_snapshot()
        disk = fl.disk_status(("/data", "/home/zhangty"))
        details["gpu"] = snap
        details["disk"] = disk
        for d, v in disk.items():
            if isinstance(v, dict) and v.get("free_gb") is not None and float(v["free_gb"]) < 10.0:
                active.append(f"low_disk_{d}_{v['free_gb']}GB")
        procs = fl.own_training_processes()
        # duplicate detection
        by_var = {}
        for p in procs:
            for t in fl.TASKS:
                if f"--variant {t['variant']}" in p["cmd"]:
                    by_var.setdefault(t["variant"], []).append(p)
        for v, lst in by_var.items():
            if len(lst) > 1:
                active.append(f"duplicate_train_process_{v}_{len(lst)}")
        for t in fl.TASKS:
            v = t["variant"]
            out = Path(t["run_dir"])
            done = (out / "DONE").exists()
            hist = out / "history.jsonl"
            n = fl.count_lines(hist) if hist.exists() else 0
            proc_list = by_var.get(v, [])
            task_info = {"episode_rows": n, "history_mtime_age_sec": None, "last_pt_age_sec": None,
                         "runs": len(proc_list), "done": done, "pids": [p["pid"] for p in proc_list]}
            try:
                task_info["history_mtime_age_sec"] = round(now - hist.stat().st_mtime, 1) if hist.exists() else None
            except Exception:
                pass
            last_pt = out / "last.pt"
            try:
                task_info["last_pt_age_sec"] = round(now - last_pt.stat().st_mtime, 1) if last_pt.exists() else None
            except Exception:
                pass
            # progress tracking
            prev_n = mem["counts"].get(v)
            if prev_n is None or n > prev_n:
                mem["counts"][v] = n
                mem["last_change_epoch"][v] = now
            no_prog_sec = now - float(mem["last_change_epoch"].get(v, now))
            task_info["seconds_since_history_progress"] = round(no_prog_sec, 1)
            if not done:
                if not proc_list:
                    # ops should recover; report separately
                    st = (state.get("tasks") or {}).get(v) or {}
                    if st.get("status") != "running" and now - float(st.get("last_launch_epoch", 0) or 0) < 30:
                        pass
                    elif not ops_alive:
                        active.append(f"train_missing_{v}_and_ops_dead")
                    else:
                        active.append(f"train_missing_{v}_pending_ops_recovery")
                else:
                    if n > 0 and no_prog_sec > NO_PROGRESS_SEC:
                        active.append(f"no_progress_{v}_{int(no_prog_sec)}s")
                    if task_info["last_pt_age_sec"] is not None and task_info["last_pt_age_sec"] > CKPT_STALE_SEC:
                        active.append(f"checkpoint_stale_{v}_{int(task_info['last_pt_age_sec'])}s")
                    # log scan new content (tail last 16KB)
                    logf = fl.LOGS / f"train_{v}.log"
                    try:
                        lines = fl.tail_lines(logf, n=40, chunk=32768)
                        txt = "\n".join(lines)
                        mm = LOG_PATTERNS.search(txt)
                        if mm:
                            sig = mm.group(0)
                            # ignore harmless warning lines containing NaN in audit only
                            if not any(("UserWarning" in ln and "NaN" in ln) for ln in lines):
                                if mem["seen_anomalies"].get(v) != sig:
                                    active.append(f"log_pattern_{v}_{sig}")
                                    mem["seen_anomalies"][v] = sig
                    except Exception:
                        pass
                # history last row finite & fixed-LR check
                try:
                    rows = fl.tail_lines(hist, n=2) if hist.exists() else []
                    for ln in rows[-2:]:
                        r = json.loads(ln)
                        vals = [r.get("episode_reward"), r.get("avg_single_step_latency_ms"), r.get("learning_rate")]
                        if any(isinstance(x, (int, float)) and (not (x == x) or abs(float(x)) == float("inf")) for x in vals):
                            active.append(f"nonfinite_history_{v}")
                        lr = r.get("learning_rate")
                        target = float(t.get("fixed_lr", -1))
                        if lr is not None and abs(float(lr) - target) > 1e-12:
                            active.append(f"lr_deviation_{v}_{float(lr):.6g}_expected_{target:.6g}")
                except Exception:
                    pass
                # GPU process visibility for its assigned gpu (grace 120s after launch)
                st = (state.get("tasks") or {}).get(v) or {}
                gpu = st.get("gpu")
                if proc_list and gpu is not None:
                    uuid = next((g.get("uuid") for g in snap.get("gpus", []) if int(g["index"]) == int(gpu)), None)
                    apps = [a for a in snap.get("apps", []) if a.get("gpu_uuid") == uuid]
                    own_pids = {p["pid"] for p in proc_list}
                    if not any(a.get("pid") in own_pids or a.get("owner_uid") == os.getuid() for a in apps):
                        if now - float(st.get("last_launch_epoch", 0) or 0) > 180:
                            active.append(f"train_not_visible_on_gpu{gpu}_{v}")
            details.setdefault("tasks", {})[v] = task_info
        # 3. report staleness >45min => refresh reporting only (never restart healthy training)
        hb = fl.read_json(fl.MONITOR / "report_heartbeat.json", {}) or {}
        hb_epoch = hb.get("epoch")
        report_age = (now - float(hb_epoch)) if hb_epoch else None
        details["report_age_sec"] = report_age
        if report_age is None or report_age > STALE_REPORT_SEC:
            if now - mem["last_report_refresh"] > 300:
                mem["last_report_refresh"] = now
                rec(f"report stale age={report_age} (>45min or missing); refreshing report program only (training untouched)")
                try:
                    r = subprocess.run([fl.PY, "-I", str(HERE / "fl_state.py"), "--report", "--trigger", "watchdog_stale_report"],
                                       cwd=str(fl.REPO), capture_output=True, text=True, timeout=120)
                    if r.returncode != 0:
                        active.append(f"report_refresh_failed_rc_{r.returncode}")
                        rec(f"report refresh failed rc={r.returncode}: {(r.stderr or r.stdout)[-300:]}")
                except Exception as e:
                    active.append(f"report_refresh_exception_{type(e).__name__}")
                    rec(f"report refresh exception: {type(e).__name__}: {e}")
        # 4. autopilot liveness if enabled file exists
        ap_pid_path = fl.OPS / "autopilot.pid"
        if (fl.OPS / "AUTOPILOT_ENABLED").exists() and not (fl.OPS / "STOP_AUTOPILOT").exists():
            ap_pid = read_pid(ap_pid_path)
            if not (ap_pid and fl.pid_alive(ap_pid, "fl_autopilot.py")):
                active.append("autopilot_not_running_restarted")
                rec(f"autopilot dead (pid={ap_pid}); restarting own fl_autopilot.py")
                p = spawn_own("fl_autopilot.py", "autopilot.log")
                details["autopilot_restart_pid"] = p.pid
        # write status
        active = sorted(set(active))
        status = {"time": fl.now_bjt(), "epoch": now, "pid": os.getpid(),
                  "ops_alive": ops_alive, "active_anomalies": active,
                  "details": details, "report_age_sec": report_age}
        fl.write_json_atomic(STATUS_PATH, status)
        fl.write_json_atomic(HB_PATH, {"time": fl.now_bjt(), "epoch": now, "pid": os.getpid(),
                                       "status": "ok", "anomaly_count": len(active)})
        if active:
            log(f"ANOMALIES {active}")
        else:
            log(f"OK tasks={ {v: (d.get('episode_rows'), d.get('runs')) for v, d in details.get('tasks', {}).items()} } "
                f"report_age={round(report_age, 1) if report_age is not None else None}")
        time.sleep(int(fl.CONFIG.get("reporting", {}).get("watchdog_interval_sec", 120)))


if __name__ == "__main__":
    main()
