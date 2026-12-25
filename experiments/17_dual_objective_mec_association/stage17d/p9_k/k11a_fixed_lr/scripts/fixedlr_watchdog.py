#!/usr/bin/env python3
"""Independent watchdog for K11-A-FixedLR only (never touches PPO or other users)."""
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
import fixedlr_common as fc

PY = fc.PY
OPS = fc.OPS
LOGS = fc.LOGS
MON = fc.ROOT / "monitor"
WSTATE = OPS / "watchdog_state.json"
RECOVERY_LOG = OPS / "RECOVERY_LOG.md"
ANOM_LOG = LOGS / "watchdog_anomalies.jsonl"


def log(msg):
    line = f"[{fc.now_bjt()}] {msg}"
    print(line, flush=True)
    with open(LOGS / "watchdog.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def anomaly(kind, detail, action=""):
    rec = {"time": fc.now_bjt(), "epoch": time.time(), "kind": kind, "detail": detail, "action": action}
    with open(ANOM_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(RECOVERY_LOG, "a", encoding="utf-8") as f:
        f.write(f"{fc.now_bjt()} WATCHDOG {kind}: {detail} | action={action}\n")
    log(f"ANOMALY {kind}: {detail} | {action}")


def restart_ops(reason):
    pid_p = OPS / "ops.pid"
    try:
        old = int(pid_p.read_text().strip())
        if fc.pid_alive(old, "fixedlr_ops.py"):
            os.kill(old, signal.SIGTERM); time.sleep(2)
    except Exception:
        pass
    lf = open(LOGS / "ops.log", "ab")
    p = subprocess.Popen([PY, "-I", str(HERE / "fixedlr_ops.py")], cwd=str(fc.ROOT), env=fc_env(),
                         stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    lf.close()
    anomaly("ops_restart", reason, f"new_ops_pid={p.pid}")
    return p.pid


def fc_env():
    env = os.environ.copy()
    env.update({"PYTHONUNBUFFERED": "1",
                "MEC_POSITIONS_FILE": "/home/zhangty/workspaces/Citynav-mec-rl/experiments/mec_deployment_feasibility/results/mec_positions_k10.json",
                "CITYNAV_DATA": "/data/citynav_mec/datasets/citynav_data"})
    return env


def check_ops_and_report():
    hb = fc.read_json(OPS / "ops_heartbeat.json", {}) or {}
    pid = hb.get("pid")
    age_hb = time.time() - float(hb.get("epoch", 0))
    alive = bool(pid and fc.pid_alive(pid, "fixedlr_ops.py"))
    if not alive:
        restart_ops(f"FixedLR ops process dead (pid={pid})")
        return
    if age_hb > 300:
        restart_ops(f"FixedLR ops heartbeat stale {age_hb:.0f}s")
        return
    rep = fc.read_json(MON / "report_state.json", None)
    if rep is None:
        st = fc.read_json(OPS / "start.json", {}) or {}
        if time.time() - float(st.get("started_epoch", time.time())) > 2700:
            anomaly("report_missing_45min", "no 30-min report within 45min", "generate report and keep ops")
            subprocess.run([PY, "-I", str(HERE / "fixedlr_state.py"), "--report", "--trigger", "watchdog_recovery"], timeout=300)
    else:
        age = time.time() - float(rep.get("epoch", 0))
        if age > 2700:
            anomaly("report_stale_45min", f"report age {age:.0f}s", "generate fresh report (do not restart training)")
            subprocess.run([PY, "-I", str(HERE / "fixedlr_state.py"), "--report", "--trigger", "watchdog_recovery"], timeout=300)


def check_duplicates():
    by_algo = {}
    for o in fc.own_proc_scan():
        cmd = o["cmd"]
        if "fixed_lr_train.py" not in cmd:
            continue
        for a in fc.ALGOS:
            if f"--algorithm {a}" in cmd and str(fc.RUNS[a]) in cmd:
                by_algo.setdefault(a, []).append(o)
    for a, lst in by_algo.items():
        if len(lst) > 1:
            lst_sorted = sorted(lst, key=lambda x: x["pid"])
            for o in lst_sorted[1:]:
                try:
                    os.kill(o["pid"], signal.SIGTERM)
                except Exception:
                    pass
            anomaly("duplicate_process", f"{a}: {[o['pid'] for o in lst]}", f"terminated newer {[o['pid'] for o in lst_sorted[1:]]}")
    return by_algo


def check_training():
    state = fc.read_json(OPS / "state.json", {}) or {}
    procs = check_duplicates()
    for a in fc.ALGOS:
        run = fc.RUNS[a]
        if (run / "DONE").exists():
            continue
        for f in ("LR_FAILURE.json", "NUMERIC_FAILURE.json"):
            if (run / f).exists():
                anomaly(f"failure_flag_{a}", f"{f} exists in {run}", "ops will not auto-restart; diagnose")
        lst = procs.get(a, [])
        if not lst:
            continue
        pid = lst[0]["pid"]
        # update freshness: history mtime, log mtime, checkpoint mtime
        times = []
        for p in (run / "history.jsonl", run / "last.pt", LOGS / f"train_{a}.log"):
            if p.exists():
                times.append(p.stat().st_mtime)
        age = time.time() - (max(times) if times else 0)
        tstate = (state.get("tasks") or {}).get(a, {})
        start_age = time.time() - float(tstate.get("started_epoch", time.time()))
        if age > 900 and start_age > 900:
            tail = ""
            try:
                with open(LOGS / f"train_{a}.log", "rb") as f:
                    f.seek(0, 2); sz = f.tell(); f.seek(max(0, sz - 8000))
                    tail = f.read().decode("utf-8", "replace")
            except Exception:
                pass
            if "Traceback (most recent call last)" in tail or "CUDA out of memory" in tail:
                anomaly("training_error_log", f"{a} pid={pid} error in log; terminating own process for ops resume",
                        "SIGTERM own process")
                try:
                    os.kill(pid, signal.SIGTERM)
                except Exception:
                    pass
            else:
                anomaly("training_stalled", f"{a} pid={pid} no progress for {age:.0f}s", "SIGTERM own stalled process -> ops resume")
                try:
                    os.kill(pid, signal.SIGTERM)
                except Exception:
                    pass


def check_lr():
    # fast rolling check (last 200 rows) on all available history files
    for a in fc.ALGOS:
        hp = fc.RUNS[a] / "history.jsonl"
        if not hp.exists():
            continue
        try:
            lines = fc.tail_lines(hp, n=200)
            bad = 0
            for ln in lines:
                try:
                    r = json.loads(ln)
                except Exception:
                    continue
                ok = (r.get("actor_lr") == 1e-4 and r.get("critic_lr") == 1e-4 and r.get("lr_check_ok") is not False)
                if a == "sac":
                    ok = ok and r.get("alpha_lr") == 3e-4
                if not ok:
                    bad += 1
            if bad:
                anomaly("lr_inconsistency", f"{a}: {bad} bad rows in last 200", "no config change; diagnose")
        except Exception as e:
            anomaly("lr_check_error", f"{a}: {e}", "retry next cycle")


def check_resources():
    try:
        import shutil
        free_gb = shutil.disk_usage("/data").free / 1e9
        if free_gb < 50:
            anomaly("disk_low", f"/data free {free_gb:.1f} GB", "no action")
    except Exception:
        pass
    snap = fc.gpu_snapshot()
    info = fc.classify_apps(snap)
    state = fc.read_json(OPS / "state.json", {}) or {}
    waiting = [a for a in fc.ALGOS if (state.get("tasks") or {}).get(a, {}).get("status") in ("waiting_gpu", "queued", "waiting_retry")
               and not (fc.RUNS[a] / "DONE").exists()]
    max_free = max((d["mem_free_mib"] for d in info.values()), default=0.0)
    if waiting and max_free >= 10000:
        anomaly("resource_available", f"waiting={waiting} max_free={max_free:.0f}MiB", "ops will launch on next check")
    return snap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--full-every", type=float, default=180.0)
    args = ap.parse_args()
    fc.ensure_dirs()
    lockf = open(OPS / "watchdog.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER FIXEDLR WATCHDOG HOLDS LOCK", flush=True); return 3
    (OPS / "watchdog.pid").write_text(str(os.getpid()) + "\n")
    log(f"FIXEDLR WATCHDOG started pid={os.getpid()}")
    last_full = 0.0
    while True:
        if (OPS / "STOP_WATCHDOG").exists():
            log("STOP_WATCHDOG flag detected; exiting")
            break
        try:
            now = time.time()
            check_ops_and_report()
            if now - last_full >= args.full_every or last_full == 0.0:
                check_training()
                check_lr()
                snap = check_resources()
                last_full = now
                fc.write_json_atomic(WSTATE, {
                    "time": fc.now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                    "full_checks": int((fc.read_json(WSTATE, {}) or {}).get("full_checks", 0)) + 1,
                    "own_processes": fc.own_proc_scan(),
                    "gpu_free_mib": {str(g["index"]): g["mem_free_mib"] for g in snap.get("gpus", [])},
                    "last_full_check_epoch": last_full})
        except Exception as e:
            anomaly("watchdog_loop_exception", f"{type(e).__name__}: {e}", "continue")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
