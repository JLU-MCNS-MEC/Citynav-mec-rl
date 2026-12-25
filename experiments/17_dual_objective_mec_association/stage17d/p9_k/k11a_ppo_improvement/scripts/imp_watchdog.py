#!/usr/bin/env python3
"""Independent 5-minute watchdog for K11-A PPO improvement experiments.

Checks ops/training/screen/val process liveness, progress freshness, checkpoint
saving, GPU memory/logs, NaN markers, duplicate own processes, disk space and
30-min report heartbeat. Recovers only actual execution anomalies (process
death, stalled worker, OOM, stale report), never restarts on normal training
fluctuation or poor performance, and never touches other users' processes.
"""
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
import imp_common as ic
import imp_state as st

PY = "/home/zhangty/envs/citynav-mec/bin/python"
OPS = ic.SERVER_ROOT / "ops"
LOGS = ic.SERVER_LOG
WSTATE = OPS / "watchdog_state.json"
RECOVERY_LOG = OPS / "RECOVERY_LOG.md"
ANOM_LOG = LOGS / "watchdog_anomalies.jsonl"


def log(msg):
    line = f"[{ic.now_bjt()}] {msg}"
    print(line, flush=True)
    with open(LOGS / "watchdog.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def anomaly(kind, detail, action=""):
    rec = {"time": ic.now_bjt(), "epoch": time.time(), "kind": kind, "detail": detail, "action": action}
    with open(ANOM_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(RECOVERY_LOG, "a", encoding="utf-8") as f:
        f.write(f"{ic.now_bjt()} WATCHDOG {kind}: {detail} | action={action}\n")
    log(f"ANOMALY {kind}: {detail} | {action}")


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def restart_ops(reason):
    pid_p = OPS / "ops.pid"
    old = None
    try:
        old = int(pid_p.read_text().strip())
    except Exception:
        pass
    if old and st.pid_alive(old, "imp_ops.py"):
        try:
            os.kill(old, signal.SIGTERM)
            time.sleep(2)
        except Exception:
            pass
    logp = LOGS / "ops.log"
    lf = open(logp, "ab")
    env = os.environ.copy()
    env.update({"PYTHONUNBUFFERED": "1", "MEC_POSITIONS_FILE": str(ic.CONFIG["training_data"]["deployment_file"]),
                "CITYNAV_DATA": "/data/citynav_mec/datasets/citynav_data"})
    p = subprocess.Popen([PY, "-I", str(HERE / "imp_ops.py")], cwd=str(ic.ROOT), env=env,
                         stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    lf.close()
    anomaly("ops_restart", reason, f"new_ops_pid={p.pid}")
    return p.pid


def check_ops_and_report():
    hb = read_json(OPS / "ops_heartbeat.json", {}) or {}
    pid = hb.get("pid")
    age_hb = time.time() - float(hb.get("epoch", 0))
    alive = bool(pid and st.pid_alive(pid, "imp_ops.py"))
    if not alive:
        restart_ops(f"ops process dead (pid={pid})")
        return
    if age_hb > 300:
        restart_ops(f"ops heartbeat stale {age_hb:.0f}s")
        return
    rep = read_json(LOGS / "reports" / "last_report.json", None)
    if rep is None:
        if time.time() - float((read_json(OPS / "start.json", {}) or {}).get("started_epoch", time.time())) > 2700:
            restart_ops("no 30-min report found within 45min")
    else:
        age_rep = time.time() - float(rep.get("epoch", 0))
        if age_rep > 2700:
            restart_ops(f"report stale {age_rep:.0f}s (>45min)")


def check_duplicates():
    procs = st.own_proc_scan()
    by_key = {}
    for o in procs:
        cmd = o["cmd"]
        key = None
        for marker, prefix in (("imp_train.py", "train"), ("imp_dev300_screen.py", "screen"), ("imp_eval_worker.py", "val")):
            if marker in cmd:
                for v in ("A", "B", "C"):
                    if f" --variant {v} " in cmd or f"--variant {ic.VARIANT_MAP[v]}" in cmd:
                        key = (prefix, v); break
        if key:
            by_key.setdefault(key, []).append(o)
    for key, lst in by_key.items():
        if len(lst) > 1:
            # keep oldest pid, terminate newer own duplicate only
            lst_sorted = sorted(lst, key=lambda x: x["pid"])
            for o in lst_sorted[1:]:
                try:
                    os.kill(o["pid"], signal.SIGTERM)
                except Exception:
                    pass
            anomaly("duplicate_process", f"{key}: {[o['pid'] for o in lst]}", f"terminated newer {[o['pid'] for o in lst_sorted[1:]]}")
    return procs


def check_training_progress(procs):
    for v in ("A", "B", "C"):
        hdir = st.TRAIN_DIRS[v]
        if (hdir / "DONE").exists():
            continue
        tr = next((o for o in procs if "imp_train.py" in o["cmd"] and
                   (f" --variant {v} " in o["cmd"] or f"--variant {ic.VARIANT_MAP[v]}" in o["cmd"])), None)
        if tr is None:
            continue
        # determine last activity: history mtime, progress mtime, log mtime
        mtimes = []
        for p in (hdir / "history.jsonl", hdir / "progress.json", LOGS / f"train_{v}.log", hdir / "last.pt"):
            if p.exists():
                mtimes.append(p.stat().st_mtime)
        last_act = max(mtimes) if mtimes else 0
        age = time.time() - last_act
        # startup loads frozen pool (~2-4 min); allow 12 min grace for loading stall
        start_age = None
        for pf in (OPS / "state.json",):
            s = read_json(pf, {}) or {}
            t = s.get("train", {}).get(v, {})
            if t.get("pid") == tr["pid"]:
                start_age = time.time() - float(t.get("started_epoch", time.time()))
        if age > 720 and (start_age is None or start_age > 720):
            # check log for errors
            tail = ""
            try:
                with open(LOGS / f"train_{v}.log", "rb") as f:
                    f.seek(0, 2); sz = f.tell(); f.seek(max(0, sz - 8000))
                    tail = f.read().decode("utf-8", "replace")
            except Exception:
                pass
            if "Traceback" in tail or "CUDA out of memory" in tail:
                anomaly("training_error_log", f"{v} pid={tr['pid']} log has error; killing own process for ops resume",
                        "SIGTERM own stalled/error process")
                try:
                    os.kill(tr["pid"], signal.SIGTERM)
                except Exception:
                    pass
            elif last_act > 0 and age > 900:
                anomaly("training_stalled", f"{v} pid={tr['pid']} no progress/log/checkpoint update for {age:.0f}s",
                        "SIGTERM own stalled process -> ops resumes from last.pt")
                try:
                    os.kill(tr["pid"], signal.SIGTERM)
                except Exception:
                    pass
        if (hdir / "NUMERIC_FAILURE.json").exists():
            anomaly("numeric_failure", f"{v} NUMERIC_FAILURE.json present", "ops will not auto-restart; needs diagnosis")


def check_other_stages(procs):
    for v in ("A", "B", "C"):
        for prefix, marker, outroot in (("screen", "imp_dev300_screen.py", st.DEV_DIRS[v]),
                                        ("val", "imp_eval_worker.py", st.VAL_DIRS[v])):
            proc = next((o for o in procs if marker in o["cmd"] and
                         (f" --variant {v} " in o["cmd"] or f"--variant {ic.VARIANT_MAP[v]}" in o["cmd"])), None)
            if proc is None:
                continue
            # freshness: state/screen_progress/journal/log
            paths = [LOGS / (f"dev300_{v}.log" if prefix == "screen" else f"val_seen_{v}.log")]
            if prefix == "screen":
                paths += [outroot / "screen_progress.json"]
            else:
                paths += [outroot / "state.json", outroot / "journal.jsonl"]
            mtimes = [p.stat().st_mtime for p in paths if p.exists()]
            age = time.time() - (max(mtimes) if mtimes else 0)
            if age > 720:
                anomaly(f"{prefix}_stalled", f"{v} pid={proc['pid']} no progress for {age:.0f}s",
                        "SIGTERM own worker -> ops resumes from journal")
                try:
                    os.kill(proc["pid"], signal.SIGTERM)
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
    # detect own process OOM in logs already covered; record GPU free snapshot
    return snap


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--full-every", type=float, default=300.0)
    args = ap.parse_args()
    lockf = open(OPS / "watchdog.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER WATCHDOG HOLDS LOCK", flush=True); return 3
    (OPS / "watchdog.pid").write_text(str(os.getpid()) + "\n")
    last_full = 0.0
    log(f"WATCHDOG started pid={os.getpid()}")
    while True:
        if (OPS / "STOP_WATCHDOG").exists():
            log("STOP_WATCHDOG flag detected; exiting")
            break
        try:
            now = time.time()
            check_ops_and_report()
            if now - last_full >= args.full_every or last_full == 0.0:
                procs = check_duplicates()
                check_training_progress(procs)
                check_other_stages(procs)
                snap = check_resources()
                last_full = now
                state = {"time": ic.now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                         "full_checks": int((read_json(WSTATE, {}) or {}).get("full_checks", 0)) + 1,
                         "own_processes": procs,
                         "gpu_free_mib": {str(g["index"]): g["mem_free_mib"] for g in snap.get("gpus", [])},
                         "last_full_check_epoch": last_full}
                ic.write_json_atomic(WSTATE, state)
        except Exception as e:
            anomaly("watchdog_loop_exception", f"{type(e).__name__}: {e}", "continue")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
