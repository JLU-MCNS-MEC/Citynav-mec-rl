#!/usr/bin/env python3
"""Persistent supervisor and 30-minute report writer for K11-A-PPO-Diagnostic.

- keeps trajectory job queue filled (frozen Dev-300 workers, resume-safe)
- writes STATUS.md/progress.json and periodic reports without inventing data
- does not modify rewards, models, checkpoints or historical data
- only manages processes created by this experiment (own logs/dirs)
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
import diag_common as dc
import diag_state as st

PY = "/home/zhangty/envs/citynav-mec/bin/python"
MAX_CONCURRENT_TRAJ = 1
MIN_FREE_MIB = 7000.0


def pid_matches(pid, marker):
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode("utf-8", "replace")
        return marker in raw
    except Exception:
        return False


def job_proc_pids(job_id):
    pids = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            raw = (p / "cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ")
            if "diag_traj_worker.py" in raw and job_id in raw and "diag_ops.py" not in raw:
                pids.append(int(p.name))
        except Exception:
            pass
    return pids


def load_plan():
    p = dc.OPS / "jobs_plan.json"
    if not p.exists():
        return []
    return dc.load_json(p, []) or []


def active_plan_jobs(plan):
    act = 0
    for j in plan:
        if (dc.JOBS / j["job_id"] / "DONE").exists():
            continue
        if job_proc_pids(j["job_id"]):
            act += 1
    return act


def launch_job(j):
    jid = j["job_id"]
    out = dc.JOBS / jid
    out.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-I", str(HERE / "diag_traj_worker.py"), "--mode", j["mode"], "--checkpoint", str(j["checkpoint"]),
           "--seed", str(j["seed"]), "--device", j.get("device", "cuda:0"), "--max-tasks", str(j.get("max_tasks", 300)),
           "--out", str(out), "--job-id", jid]
    if j.get("store_state_full"):
        cmd.append("--store-state-full")
    env = os.environ.copy()
    env["S17C_THREADS"] = str(j.get("threads", 4))
    logp = dc.SLOG / f"{jid}.log"
    with open(logp, "a", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=lf, stdin=subprocess.DEVNULL, cwd=str(dc.ROOT),
                             start_new_session=True, env=env)
    dc.append_jsonl(dc.SLOG / "ops_events.jsonl", {
        "time": dc.now_bjt(), "event": "launch_job", "job_id": jid, "pid": p.pid, "cmd": " ".join(cmd),
    }, fsync=True)
    return p.pid


def write_heartbeat(extra=None):
    hb = {"time": dc.now_bjt(), "epoch": time.time(), "pid": os.getpid()}
    if extra:
        hb.update(extra)
    dc.write_json_atomic(dc.OPS / "ops_heartbeat.json", hb)


def main():
    dc.OPS.mkdir(parents=True, exist_ok=True)
    lockf = open(dc.OPS / "ops.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another ops holds lock", flush=True)
        return 3
    (dc.OPS / "ops.pid").write_text(str(os.getpid()) + "\n")
    if not (dc.OPS / "jobs_plan.json").exists():
        plan = []
        plan.append({"job_id": "det_ep6000_s42", "mode": "deterministic", "checkpoint": 6000, "seed": 42,
                     "store_state_full": True, "max_tasks": 300, "device": "cuda:0"})
        plan.append({"job_id": "seml_ep6000_s42", "mode": "seml", "checkpoint": 6000, "seed": 42,
                     "store_state_full": False, "max_tasks": 300, "device": "cuda:0"})
        for ep in [1000, 2000, 3000, 4000, 5000]:
            plan.append({"job_id": f"det_ep{ep}_s42", "mode": "deterministic", "checkpoint": ep, "seed": 42,
                         "store_state_full": False, "max_tasks": 300, "device": "cuda:0"})
        for seed in [101, 102, 103]:
            plan.append({"job_id": f"stoch_ep6000_s{seed}", "mode": "stochastic", "checkpoint": 6000, "seed": seed,
                         "store_state_full": False, "max_tasks": 300, "device": "cuda:0"})
        dc.write_json_atomic(dc.OPS / "jobs_plan.json", plan)
    launches = {}
    last_report_epoch = 0.0
    last_status_epoch = 0.0
    last_supervise_epoch = 0.0
    write_heartbeat({"status": "started"})
    while True:
        if (dc.OPS / "STOP_OPS").exists():
            break
        now = time.time()
        try:
            if now - last_supervise_epoch >= 20:
                last_supervise_epoch = now
                plan = load_plan()
                # launch pending jobs if resources allow
                gpu = st.gpu_snapshot()
                g0_free = None
                for g in gpu.get("gpus", []):
                    if int(g["index"]) == 0:
                        g0_free = float(g["mem_free_mib"])
                active = active_plan_jobs(plan)
                for j in plan:
                    if active >= MAX_CONCURRENT_TRAJ:
                        break
                    jid = j["job_id"]
                    out = dc.JOBS / jid
                    if (out / "DONE").exists():
                        launches.pop(jid, None); continue
                    procs = job_proc_pids(jid)
                    if procs:
                        launches[jid] = procs[0]; continue
                    # not active: check GPU free memory before launching; avoid race with our own launches
                    if g0_free is not None and g0_free < MIN_FREE_MIB:
                        continue
                    n_att = int(launches.get(jid + "_attempts", 0))
                    if n_att >= 4:
                        dc.log_event("job_abandoned", f"{jid} exceeded restart attempts; inspect log", recovered=False)
                        continue
                    pid = launch_job(j)
                    launches[jid] = pid; launches[jid + "_attempts"] = n_att + 1
                    active += 1
                    if g0_free is not None:
                        g0_free -= 4500.0
            if now - last_status_epoch >= 30:
                last_status_epoch = now
                status = st.build_status(report_text=False, trigger="heartbeat")
                write_heartbeat({"status": "running", "traj_done": status["trajectory_progress"]["completed_tasks"],
                                 "overall_pct": status["overall_progress_pct"]})
            last_report = dc.load_json(dc.SLOG / "last_report.json", {}) or {}
            lr_epoch = float(last_report.get("epoch", 0.0))
            if now - lr_epoch >= 1800.0:
                st.build_status(report_text=True, trigger="30min" if lr_epoch > 0 else "startup")
                last_report_epoch = now
        except Exception as e:
            try:
                dc.log_event("ops_error", f"{type(e).__name__}: {e}", recovered=False)
                write_heartbeat({"status": "error", "error": f"{type(e).__name__}: {e}"})
            except Exception:
                pass
        time.sleep(10)


if __name__ == "__main__":
    raise SystemExit(main())
