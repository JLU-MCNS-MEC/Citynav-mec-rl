#!/usr/bin/env python3
"""Independent 5-minute watchdog for K11-A-PPO-Diagnostic.

Checks ops/workers/GPU/disk/memory/report age >45min; restarts only own ops
(and report generation), never other users' processes and never normal work
just because reporting failed. Logs anomalies for diagnosis.
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_common as dc
import diag_state as st

PY = "/home/zhangty/envs/citynav-mec/bin/python"


def proc_cmd(pid):
    try:
        return Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ")
    except Exception:
        return ""


def alive(pid, marker):
    try:
        if not Path(f"/proc/{int(pid)}").exists():
            return False
        if os.stat(f"/proc/{int(pid)}").st_uid != os.getuid():
            return False
        return marker in proc_cmd(pid)
    except Exception:
        return False


def log_recovery(kind, detail, fix, recovered):
    dc.append_jsonl(dc.SLOG / "watchdog_events.jsonl", {
        "time": dc.now_bjt(), "epoch": time.time(), "kind": kind, "detail": detail, "fix": fix, "recovered": recovered,
    }, fsync=True)


def main():
    dc.OPS.mkdir(parents=True, exist_ok=True)
    lockf = open(dc.OPS / "watchdog.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another watchdog holds lock", flush=True)
        return 3
    (dc.OPS / "watchdog.pid").write_text(str(os.getpid()) + "\n")
    while True:
        if (dc.OPS / "STOP_WATCHDOG").exists():
            break
        now = time.time()
        anomalies = []
        fixes = []
        try:
            # ops process
            ops_pid = None
            try:
                ops_pid = int((dc.OPS / "ops.pid").read_text().strip())
            except Exception:
                pass
            ops_ok = bool(ops_pid and alive(ops_pid, "diag_ops.py"))
            if not ops_ok and not (dc.OPS / "STOP_OPS").exists():
                logf = open(dc.SLOG / "ops.log", "a", encoding="utf-8")
                p = subprocess.Popen([PY, "-I", str(HERE / "diag_ops.py")], stdout=logf, stderr=logf,
                                     stdin=subprocess.DEVNULL, cwd=str(dc.ROOT), start_new_session=True)
                anomalies.append(f"ops not alive (pid={ops_pid}); relaunched pid={p.pid}")
                fixes.append("relaunch diag_ops.py")
                log_recovery("ops_restart", f"ops pid={ops_pid} inactive", "relaunched ops", True)
            # ops heartbeat
            hb = dc.load_json(dc.OPS / "ops_heartbeat.json", {}) or {}
            hb_age = now - float(hb.get("epoch", 0.0))
            # report freshness
            lr = dc.load_json(dc.SLOG / "last_report.json", {}) or {}
            lr_age = now - float(lr.get("epoch", 0.0))
            if lr_age > 2700.0:
                anomalies.append(f"no valid report for {lr_age/60:.1f} min (>45min)")
                if ops_ok:
                    try:
                        st.build_status(report_text=True, trigger="watchdog_45min")
                        fixes.append("re-generated report via diag_state (did not restart workers)")
                        log_recovery("report_stale", f"report age {lr_age:.0f}s", "regenerated report only", True)
                    except Exception as e:
                        log_recovery("report_stale_error", f"{type(e).__name__}: {e}", "no restart", False)
            # workers: log progress, detect duplicates/errors/OOM/NaN; do not kill normal jobs
            procs = st.proc_scan()
            by_job = {}
            for o in procs:
                cmd = o["cmd"]
                if "diag_traj_worker.py" in cmd:
                    jid = None
                    parts = cmd.split()
                    if "--job-id" in parts:
                        k = parts.index("--job-id")
                        if k + 1 < len(parts):
                            jid = parts[k + 1]
                    by_job.setdefault(jid, []).append(o["pid"])
            for jid, pids in by_job.items():
                if len(pids) > 1:
                    anomalies.append(f"duplicate traj workers for {jid}: {pids}")
                    log_recovery("duplicate_worker", f"{jid}: {pids}", "no kill (inspect)", False)
            # logs containing errors recently
            for jid in by_job:
                lp = dc.SLOG / f"{jid}.log"
                if lp.exists():
                    tail = lp.read_text(errors="ignore")[-5000:]
                    for pat in ("CUDA out of memory", "Traceback (most recent call last)", "nan", "NaN"):
                        if pat in tail:
                            anomalies.append(f"log pattern {pat!r} in {jid}.log tail")
                            break
            # disk/memory
            du = shutil.disk_usage(str(dc.ROOT))
            if du.free / (1 << 30) < 1.0:
                anomalies.append(f"low disk free {du.free/(1<<30):.2f} GiB")
            meminfo = {}
            try:
                for ln in Path("/proc/meminfo").read_text().splitlines():
                    k, v = ln.split(":", 1)
                    if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                        meminfo[k] = int(v.strip().split()[0]) / 1024.0
            except Exception:
                pass
            if meminfo.get("MemAvailable", 99999) < 2048:
                anomalies.append(f"low MemAvailable {meminfo.get('MemAvailable'):.0f} MiB")
            # GPU snapshot
            gpu = st.gpu_snapshot()
            gpu_err = gpu.get("error")
            if gpu_err:
                anomalies.append(f"nvidia-smi error {gpu_err}")
            # report stats
            for j in (dc.load_plan() if hasattr(dc, "load_plan") else []):
                pass
            jobs_plan = dc.load_json(dc.OPS / "jobs_plan.json", []) or []
            for j in jobs_plan:
                jid = j["job_id"]
                out = dc.JOBS / jid
                if (out / "DONE").exists():
                    continue
                # if worker not active and not launched recently, log stale (ops will relaunch)
                if not by_job.get(jid) and not (dc.OPS / "STOP_OPS").exists():
                    # only flag if journal has not been updated for >5min and no process
                    jp = out / "journal.jsonl"
                    mtime = jp.stat().st_mtime if jp.exists() else 0.0
                    if now - mtime > 300.0:
                        anomalies.append(f"job {jid} inactive with journal age {(now-mtime)/60:.1f}min")
            wd_state = {
                "time": dc.now_bjt(), "epoch": now, "pid": os.getpid(),
                "ops_pid": ops_pid, "ops_alive": ops_ok, "ops_heartbeat_age_sec": hb_age,
                "report_age_sec": lr_age, "anomalies": anomalies, "fixes": fixes,
                "own_procs": [{"pid": o["pid"], "cmd": o["cmd"][:220]} for o in procs],
                "gpu": gpu, "meminfo": meminfo,
                "disk_free_gb": du.free / (1 << 30),
            }
            dc.write_json_atomic(dc.SLOG / "watchdog_state.json", wd_state)
            dc.write_json_atomic(dc.OPS / "watchdog_heartbeat.json", {"time": dc.now_bjt(), "epoch": now, "pid": os.getpid()})
        except Exception as e:
            try:
                log_recovery("watchdog_error", f"{type(e).__name__}: {e}", "continue loop", False)
            except Exception:
                pass
        time.sleep(300)


if __name__ == "__main__":
    raise SystemExit(main())
