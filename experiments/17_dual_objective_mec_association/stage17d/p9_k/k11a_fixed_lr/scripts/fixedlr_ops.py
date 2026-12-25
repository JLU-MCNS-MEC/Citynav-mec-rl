#!/usr/bin/env python3
"""Independent dynamic scheduler/ops for K11-A-FixedLR.

Runs DDPG -> TD3 -> SAC (priority order) 5000 episodes each, starting a task
whenever a GPU has safe free memory. Never touches PPO or other users'
processes. Separate state/lock/report/watchdog from the PPO experiment.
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
import fixedlr_common as fc
import fixedlr_state as fs

PY = fc.PY
OPS = fc.OPS
LOGS = fc.LOGS
STATE_P = OPS / "state.json"
RECOVERY_LOG = OPS / "RECOVERY_LOG.md"
REPORT_EVERY = 1800.0
RESOURCE_INTERVAL = 180.0
REQUIRED_FREE_MIB = 10000.0
THREADS = 4
MAX_RECOVERY_ATTEMPTS = 5
PRIORITY = fc.CONFIG["launch_priority"]


def log(msg):
    line = f"[{fc.now_bjt()}] {msg}"
    print(line, flush=True)
    with open(LOGS / "ops.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def append_recovery(msg):
    with open(RECOVERY_LOG, "a", encoding="utf-8") as f:
        f.write(f"{fc.now_bjt()} {msg}\n")


def read_state():
    try:
        s = json.loads(STATE_P.read_text())
        s.setdefault("tasks", {})
        return s
    except Exception:
        return {"tasks": {}, "started": fc.now_bjt()}


def save_state(s):
    fc.write_json_atomic(STATE_P, s)


def base_env(gpu):
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu), "S17C_THREADS": str(THREADS),
        "OMP_NUM_THREADS": str(THREADS), "MKL_NUM_THREADS": str(THREADS),
        "OPENBLAS_NUM_THREADS": str(THREADS), "PYTHONUNBUFFERED": "1",
        "MEC_POSITIONS_FILE": "/home/zhangty/workspaces/Citynav-mec-rl/experiments/mec_deployment_feasibility/results/mec_positions_k10.json",
        "CITYNAV_DATA": "/data/citynav_mec/datasets/citynav_data",
    })
    return env


def find_task_proc(algo):
    marker = f"--algorithm {algo}"
    for o in fc.own_proc_scan():
        if "fixed_lr_train.py" in o["cmd"] and marker in o["cmd"]:
            # verify output dir matches to avoid ambiguity
            if str(fc.RUNS[algo]) in o["cmd"]:
                return o
    return None


def proc_gpu(pid):
    try:
        env = Path(f"/proc/{int(pid)}/environ").read_bytes().decode("utf-8", "replace").split("\x00")
        for kv in env:
            if kv.startswith("CUDA_VISIBLE_DEVICES="):
                v = kv.split("=", 1)[1].split(",")[0].strip()
                return int(v) if v.isdigit() else None
    except Exception:
        pass
    return None


def tail_log(path, n=120):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2); sz = f.tell(); f.seek(max(0, sz - 20000))
            lines = f.read().decode("utf-8", "replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception:
        return ""


def log_for(algo):
    return LOGS / f"train_{algo}.log"


def spawn_train(algo, gpu, state, resume=False):
    run = fc.RUNS[algo]
    run.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-I", str(HERE / "fixed_lr_train.py"), "--variant", "K11-A", "--algorithm", algo,
           "--episodes", "5000", "--seed", "42", "--device", "cuda:0", "--out", str(run),
           "--save-every", "100"]
    mode = "fresh"
    if resume or (run / "last.pt").exists():
        if (run / "last.pt").exists():
            cmd += ["--resume", str(run / "last.pt")]
            mode = "resume"
    if mode == "fresh":
        # fresh run requires empty directory; only clean known stale config-only files if no history/checkpoint
        if run.exists() and any(run.iterdir()):
            if not (run / "last.pt").exists() and not (run / "history.jsonl").exists():
                for x in run.iterdir():
                    if x.is_file():
                        x.unlink()
            if any(run.iterdir()):
                t = state["tasks"].setdefault(algo, {})
                t.update({"status": "blocked_error", "last_error": "non-empty out dir without last.pt/history",
                          "last_error_time": fc.now_bjt()})
                append_recovery(f"{algo} blocked: non-empty out dir without last.pt/history")
                log(f"{algo} blocked non-empty out dir")
                return None
    logp = log_for(algo)
    with open(logp, "a", encoding="utf-8") as f:
        f.write(f"\n===== [{fc.now_bjt()}] OPS LAUNCH {algo} {mode} gpu={gpu} =====\n")
    lf = open(logp, "ab")
    p = subprocess.Popen(cmd, cwd=str(fc.ROOT), env=base_env(gpu), stdout=lf,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    lf.close()
    t = state["tasks"].setdefault(algo, {})
    t.update({"status": "running", "pid": p.pid, "gpu": int(gpu), "mode": mode,
              "started_at": fc.now_bjt(), "started_epoch": time.time(),
              "attempts": int(t.get("attempts", 0)) + 1, "last_error": None})
    fc.write_text_atomic(LOGS / f"command_{algo}.txt", " ".join(cmd) + "\n")
    append_recovery(f"{algo} launched {mode} pid={p.pid} gpu={gpu} attempts={t['attempts']}")
    log(f"LAUNCH {algo} {mode} pid={p.pid} gpu={gpu}")
    return p.pid


def adopt_existing(state):
    for algo in fc.ALGOS:
        proc = find_task_proc(algo)
        if proc:
            t = state["tasks"].setdefault(algo, {})
            if t.get("pid") != proc["pid"] or t.get("status") != "running":
                gpu = proc_gpu(proc["pid"])
                t.update({"status": "running", "pid": proc["pid"], "gpu": gpu,
                          "started_at": t.get("started_at") or fc.now_bjt(),
                          "started_epoch": t.get("started_epoch") or time.time()})
                log(f"adopted existing {algo} pid={proc['pid']} gpu={gpu}")


def handle_exited(algo, state):
    run = fc.RUNS[algo]
    t = state["tasks"].setdefault(algo, {})
    pid = t.get("pid")
    if (run / "DONE").exists():
        t.update({"status": "done", "pid": None, "done_at": fc.now_bjt(), "eta_sec": 0})
        append_recovery(f"{algo} DONE detected; GPU released")
        log(f"{algo} DONE")
        return
    if pid and fc.pid_alive(pid, "fixed_lr_train.py"):
        t["status"] = "running"
        return
    if not pid and not t.get("started_epoch"):
        t.setdefault("status", "queued")
        return
    # process exited without DONE
    flags = [f for f in ("LR_FAILURE.json", "NUMERIC_FAILURE.json") if (run / f).exists()]
    if flags:
        t.update({"status": "invalid_failure", "pid": None, "last_error": f"failure flags {flags}",
                  "last_error_time": fc.now_bjt()})
        append_recovery(f"{algo} failure flags {flags}; NOT auto-restarting (needs diagnosis)")
        log(f"{algo} invalid_failure {flags}")
        return
    tail = tail_log(log_for(algo))
    err = "exited_without_DONE"
    if "CUDA out of memory" in tail or "OutOfMemoryError" in tail:
        err = "cuda_oom"
    elif "Traceback (most recent call last)" in tail:
        lines = [ln for ln in tail.splitlines() if ln.strip()]
        err = "traceback:" + (lines[-1][:300] if lines else "")
    t["last_error"] = err; t["last_error_time"] = fc.now_bjt(); t["pid"] = None
    attempts = int(t.get("attempts", 0))
    if attempts >= MAX_RECOVERY_ATTEMPTS:
        t["status"] = "blocked_error"
        append_recovery(f"{algo} exited ({err}); max recovery attempts {attempts} reached -> blocked")
        log(f"{algo} blocked after {attempts} attempts: {err}")
        return
    if (run / "last.pt").exists():
        t["status"] = "waiting_retry"; t["pending_resume"] = True
        append_recovery(f"{algo} exited ({err}); will auto-resume from last.pt when GPU safe (attempt {attempts+1})")
        log(f"{algo} exited ({err}); queued resume from last.pt")
    else:
        if attempts >= 1:
            t["status"] = "blocked_error"
            append_recovery(f"{algo} exited ({err}) with no checkpoint; attempts={attempts} -> blocked")
            log(f"{algo} blocked no checkpoint: {err}")
        else:
            t["status"] = "waiting_retry"; t["pending_fresh"] = True
            append_recovery(f"{algo} exited ({err}) before first checkpoint; will retry fresh if empty dir")
            log(f"{algo} exited before checkpoint; retry queued")


def choose_gpu(snap, algo):
    info = fc.classify_apps(snap)
    # priority order from config, then any remaining GPU sorted by free memory desc
    order = []
    for x in fc.CONFIG["gpu_scheduler"].get("prefer_gpu_order", ["0", "2", "1"]):
        gi = int(x)
        if gi in info and gi not in order:
            order.append(gi)
    for gi in sorted(info, key=lambda g: info[g]["free_mib"], reverse=True):
        if gi not in order:
            order.append(gi)
    for gi in order:
        free = info[gi]["free_mib"]
        if free >= REQUIRED_FREE_MIB:
            return gi, free, info
    return None, None, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=30.0)
    args = ap.parse_args()
    fc.ensure_dirs()
    lockf = open(OPS / "ops.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER FIXEDLR OPS HOLDS LOCK", flush=True); return 3
    (OPS / "ops.pid").write_text(str(os.getpid()) + "\n")
    if not (OPS / "start.json").exists():
        fc.write_json_atomic(OPS / "start.json", {"started_at": fc.now_bjt(), "started_epoch": time.time()})
    state = read_state()
    for algo in fc.ALGOS:
        state["tasks"].setdefault(algo, {"status": "queued", "attempts": 0})
    adopt_existing(state)
    save_state(state)
    last_report_epoch = 0.0
    rs = fc.read_json(fs.MON / "report_state.json", {}) or {}
    last_report_epoch = float(rs.get("epoch", 0.0))
    last_resource_check = 0.0
    last_minute_log = 0.0
    log(f"FIXEDLR OPS started pid={os.getpid()}")
    try:
        while True:
            if (OPS / "STOP_OPS").exists():
                log("STOP_OPS flag detected; exiting cleanly")
                break
            try:
                now = time.time()
                adopt_existing(state)
                # update status for existing/dead tasks
                for algo in fc.ALGOS:
                    t = state["tasks"].setdefault(algo, {"status": "queued", "attempts": 0})
                    if (fc.RUNS[algo] / "DONE").exists():
                        if t.get("status") != "done":
                            t.update({"status": "done", "pid": None, "done_at": fc.now_bjt(), "eta_sec": 0})
                            append_recovery(f"{algo} DONE detected; GPU released")
                            log(f"{algo} DONE")
                        continue
                    if t.get("status") == "running" and t.get("pid"):
                        if not fc.pid_alive(t["pid"], "fixed_lr_train.py"):
                            handle_exited(algo, state)
                    elif t.get("pid") and not fc.pid_alive(t["pid"], "fixed_lr_train.py"):
                        handle_exited(algo, state)
                # resource check / launch at most one task per RESOURCE_INTERVAL
                if now - last_resource_check >= RESOURCE_INTERVAL:
                    snap = fc.gpu_snapshot()
                    for algo in PRIORITY:
                        t = state["tasks"].setdefault(algo, {"status": "queued", "attempts": 0})
                        if (fc.RUNS[algo] / "DONE").exists():
                            continue
                        if t.get("status") == "running" and t.get("pid") and fc.pid_alive(t["pid"], "fixed_lr_train.py"):
                            continue
                        if t.get("status") in ("invalid_failure", "blocked_error", "code_error"):
                            continue
                        proc = find_task_proc(algo)
                        if proc:
                            continue
                        gi, free, info = choose_gpu(snap, algo)
                        if gi is None:
                            if t.get("status") not in ("waiting_gpu", "waiting_retry"):
                                t["status"] = "waiting_gpu"
                            best_free = max((d["free_mib"] for d in info.values()), default=0.0)
                            t["waiting_free_mib"] = best_free
                            continue
                        if t.get("status") == "waiting_retry" and t.get("pending_resume") and not (fc.RUNS[algo] / "last.pt").exists():
                            t["pending_resume"] = False; t["pending_fresh"] = True
                        resume = bool((fc.RUNS[algo] / "last.pt").exists())
                        # launch one per resource check
                        spawn_train(algo, gi, state, resume=resume)
                        t.pop("pending_resume", None); t.pop("pending_fresh", None)
                        last_resource_check = time.time()
                        save_state(state)
                        # give new process time to allocate before checking next task
                        break
                    else:
                        last_resource_check = time.time()
                # write lightweight minute progress log
                if now - last_minute_log >= 60.0:
                    st, _ = fs.build_status(report_text=False, trigger="minute")
                    with open(fs.MON / "progress_minute.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"time": fc.now_bjt(), "tasks": {a: {"status": st["tasks"][a]["status"],
                                               "episode": st["tasks"][a]["episode"],
                                               "m100_reward": st["tasks"][a]["m100_reward"],
                                               "m100_sr": st["tasks"][a]["m100_sr"],
                                               "m100_l_succ_ms": st["tasks"][a]["m100_l_succ_ms"],
                                               "actor_lr": st["tasks"][a]["actor_lr"],
                                               "critic_lr": st["tasks"][a]["critic_lr"],
                                               "alpha_lr": st["tasks"][a]["alpha_lr"],
                                               "eta_sec": st["tasks"][a]["eta_sec"]} for a in fc.ALGOS}},
                                              ensure_ascii=False) + "\n")
                    last_minute_log = now
                if all((fc.RUNS[a] / "DONE").exists() for a in fc.ALGOS):
                    if not (OPS / "ALL_TRAINING_DONE.json").exists():
                        fc.write_json_atomic(OPS / "ALL_TRAINING_DONE.json", {
                            "time": fc.now_bjt(), "all_training_done": True,
                            "note": "DDPG/TD3/SAC each 5000 episodes complete; no closed-loop validation per instruction"})
                        append_recovery("ALL THREE FixedLR TRAINING DONE")
                        log("ALL FIXEDLR TRAINING DONE")
                fc.write_json_atomic(OPS / "ops_heartbeat.json", {"time": fc.now_bjt(), "epoch": time.time(),
                                                                  "pid": os.getpid(), "stage_status": "alive"})
                save_state(state)
                if last_report_epoch == 0.0 or (now - last_report_epoch >= REPORT_EVERY):
                    trig = "ops_start" if last_report_epoch == 0.0 else "ops30min"
                    fs.build_status(report_text=True, trigger=trig)
                    last_report_epoch = time.time()
                    log(f"REPORT written trigger={trig}")
            except Exception as e:
                append_recovery(f"FIXEDLR OPS loop exception {type(e).__name__}: {e}")
                log(f"FIXEDLR OPS exception {type(e).__name__}: {e}")
            time.sleep(args.interval)
    finally:
        save_state(state)


if __name__ == "__main__":
    main()
