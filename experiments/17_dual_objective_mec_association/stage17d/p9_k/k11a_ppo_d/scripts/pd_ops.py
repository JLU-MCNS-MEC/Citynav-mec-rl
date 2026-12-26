#!/usr/bin/env python3
"""Independent scheduler/launcher/recovery loop for K11-A-PPO-D.

Owns only the three K11-A-PPO-D training processes and their server run dirs.
Never touches other users/experiments. One training process per variant; three
GPUs dynamic parallel allocation (preferred GPU0/1/2, fallback only if memory
is safely free and no other-user training occupies it).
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
import pd_common as pd

LOCK_PATH = pd.OPS / "ops.lock"
PID_PATH = pd.OPS / "ops.pid"
STATE_PATH = pd.OPS / "state.json"
HB_PATH = pd.OPS / "ops_heartbeat.json"
RECOVERY = pd.OPS / "RECOVERY_LOG.md"
MAIN_LOG = pd.LOGS / "ops.log"
MAX_ATTEMPTS = 30


def log(msg):
    line = f"{pd.now_bjt()} {msg}"
    print(line, flush=True)
    try:
        with open(MAIN_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def rec(msg):
    line = f"{pd.now_bjt()} {msg}\n"
    try:
        pd.append_text(RECOVERY, line)
    except Exception:
        pass
    log(msg)


def gpu_info():
    snap = pd.gpu_snapshot()
    out = {}
    for g in snap.get("gpus", []):
        out[int(g["index"])] = g
    return snap, out


def gpu_available(gpu_idx, snap=None):
    snap = snap or pd.gpu_snapshot()
    g = next((x for x in snap.get("gpus", []) if int(x["index"]) == int(gpu_idx)), None)
    if not g or g.get("memory_free_mib") is None:
        return False, "no_gpu_info"
    if float(g["memory_free_mib"]) < 12000.0:
        return False, f"low_free_mem_{g['memory_free_mib']}"
    # check any non-own compute process > 2GiB on this GPU (avoid other-user training)
    uuid = g.get("uuid")
    for app in snap.get("apps", []):
        if app.get("gpu_uuid") != uuid:
            continue
        if app.get("owner_uid") != os.getuid() and float(app.get("used_memory_mib") or 0) > 2048:
            return False, f"other_user_process_pid_{app.get('pid')}"
    return True, "free"


def choose_gpu(task, state, snap=None):
    snap = snap or pd.gpu_snapshot()
    pref = int(task.get("preferred_gpu", 0))
    cur = state["tasks"].get(task["variant"], {})
    if cur.get("gpu") is not None and cur.get("mode") == "running":
        ok, why = gpu_available(int(cur["gpu"]), snap)
        if ok:
            return int(cur["gpu"])
    # try preferred then other GPUs; avoid GPU already assigned to another own task
    assigned = {int(v.get("gpu")) for k, v in state["tasks"].items()
                if k != task["variant"] and v.get("status") == "running" and v.get("gpu") is not None}
    order = [pref] + [i for i in range(3) if i != pref]
    for gi in order:
        if gi in assigned:
            continue
        ok, why = gpu_available(gi, snap)
        if ok:
            return gi
    for gi in range(3):
        if gi not in assigned:
            ok, why = gpu_available(gi, snap)
            if ok:
                return gi
    return None


def find_task_proc(task):
    out = str(Path(task["run_dir"]).resolve())
    cands = []
    for p in pd.own_training_processes():
        cmd = p["cmd"]
        if f"--variant {task['variant']}" in cmd and out in cmd:
            cands.append(p)
    return cands


def launch(task, state, resume_ckpt=None):
    out = Path(task["run_dir"])
    gpu = choose_gpu(task, state)
    if gpu is None:
        log(f"LAUNCH_DEFER {task['task_name']}: no GPU with >=12GiB free and clear of other-user compute")
        return None
    out.mkdir(parents=True, exist_ok=True)
    cmd = [pd.PY, "-I", str(HERE / "pd_train.py"),
           "--variant", task["variant"], "--episodes", "5000", "--schedule", "4000",
           "--ppo-rollout", "2048", "--run-tag", "formal", "--device", "cuda",
           "--gpu-idx", str(gpu), "--out", str(out), "--save-every", "100"]
    if resume_ckpt:
        cmd += ["--resume", str(resume_ckpt)]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["S17C_THREADS"] = "4"
    env["CITYNAV_DATA"] = env.get("CITYNAV_DATA", "/data/citynav_mec/datasets/citynav_data")
    logf = pd.LOGS / f"train_{task['variant']}.log"
    lf = open(logf, "a", encoding="utf-8")
    lf.write(f"\n===== LAUNCH {pd.now_bjt()} gpu={gpu} resume={resume_ckpt or 'fresh'} cmd={' '.join(cmd)} =====\n")
    lf.flush()
    p = subprocess.Popen(cmd, cwd=str(pd.REPO), env=env, stdout=lf, stderr=subprocess.STDOUT,
                         start_new_session=True)
    lf.close()
    mode = "resume" if resume_ckpt else "fresh"
    st = state["tasks"].setdefault(task["variant"], {"attempts": 0, "resume_count": 0})
    st.update({"status": "running", "pid": int(p.pid), "gpu": int(gpu), "mode": mode,
               "started_at": st.get("started_at") or pd.now_bjt(),
               "last_launch_at": pd.now_bjt(), "last_launch_epoch": time.time(),
               "last_error": None})
    if mode == "resume":
        st["resume_count"] = int(st.get("resume_count", 0)) + 1
    st["attempts"] = int(st.get("attempts", 0)) + 1
    pd.write_json_atomic(STATE_PATH, state)
    rec(f"LAUNCH {task['id']} {task['task_name']} mode={mode} pid={p.pid} gpu={gpu} "
        f"resume_from={resume_ckpt or 'none'} attempts={st['attempts']}")
    return p


def tail_log(path, n=15):
    try:
        lines = pd.tail_lines(path, n=n)
        return " | ".join(lines[-n:])[-1200:]
    except Exception:
        return ""


def main():
    pd.ensure_dirs()
    lf = open(LOCK_PATH, "w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except Exception:
        log("another pd_ops is already running; exit")
        return
    PID_PATH.write_text(str(os.getpid()) + "\n")
    log(f"START pd_ops pid={os.getpid()} root={pd.ROOT}")
    state = pd.read_json(STATE_PATH, {}) or {}
    state.setdefault("experiment", "K11-A-PPO-D")
    state.setdefault("started", pd.now_bjt())
    state.setdefault("tasks", {})
    for t in pd.TASKS:
        state["tasks"].setdefault(t["variant"], {"attempts": 0, "resume_count": 0, "status": "pending"})
        state["tasks"][t["variant"]].setdefault("task_name", t["task_name"])
    pd.write_json_atomic(STATE_PATH, state)
    done_logged = set()
    run_start = time.time()
    last_hb = 0.0
    while True:
        if (pd.OPS / "STOP_OPS").exists():
            rec("STOP_OPS detected; scheduler loop exiting (training processes not killed)")
            state["stopped_at"] = pd.now_bjt()
            pd.write_json_atomic(STATE_PATH, state)
            break
        snap, _ = gpu_info()
        all_done = True
        for t in pd.TASKS:
            v = t["variant"]
            st = state["tasks"][v]
            out = Path(t["run_dir"])
            done_file = out / "DONE"
            hist = out / "history.jsonl"
            proc = find_task_proc(t)
            if done_file.exists():
                if v not in done_logged:
                    rows = pd.count_lines(hist)
                    st.update({"status": "done", "pid": None, "done_at": pd.now_bjt(),
                               "finished_epoch": time.time(), "history_rows": rows})
                    rec(f"DONE {t['id']} {t['task_name']} verified history_rows={rows}")
                    done_logged.add(v)
                    pd.write_json_atomic(STATE_PATH, state)
                continue
            all_done = False
            if len(proc) > 1:
                rec(f"ANOMALY duplicate own training processes for {t['task_name']}: {[p['pid'] for p in proc]}")
            if proc:
                p0 = proc[0]["pid"]
                if st.get("pid") != p0:
                    st["pid"] = p0
                st["status"] = "running"
                if st.get("gpu") is None:
                    # infer from cmd/env not stored; keep current
                    pass
                continue
            # not running: check if state pid just died or never started
            st["pid"] = None
            if st.get("status") == "done":
                continue
            # avoid racing right after launch
            if time.time() - float(st.get("last_launch_epoch", 0) or 0) < 8:
                continue
            logf = pd.LOGS / f"train_{v}.log"
            err_tail = tail_log(logf, n=10)
            # decide resume/fresh
            last_ckpt = out / "last.pt"
            # truncate/resume history handled by trainer; if no ckpt but partial history, back it up and start fresh
            if last_ckpt.exists():
                st["last_error"] = err_tail[-500:]
                st["status"] = "restarting"
                pd.write_json_atomic(STATE_PATH, state)
                rec(f"RECOVER {t['id']} {t['task_name']} process exited without DONE; restart from durable {last_ckpt} "
                    f"(attempt {int(st.get('attempts', 0)) + 1}/{MAX_ATTEMPTS}); log_tail={err_tail[:300]}")
                launch(t, state, resume_ckpt=last_ckpt)
            else:
                if hist.exists() and hist.stat().st_size > 0:
                    bak = out / f"history.jsonl.crash_bak_{pd.now_bjt_compact()}"
                    try:
                        hist.rename(bak)
                        rec(f"RECOVER {t['id']} partial history without checkpoint backed up to {bak.name}; relaunch fresh")
                    except Exception as e:
                        rec(f"RECOVER {t['id']} partial history backup failed: {type(e).__name__}: {e}")
                if int(st.get("attempts", 0)) >= MAX_ATTEMPTS:
                    st["status"] = "failed"
                    st["last_error"] = err_tail[-800:]
                    rec(f"FAILED {t['id']} {t['task_name']} exceeded max attempts; log_tail={err_tail[:300]}")
                    pd.write_json_atomic(STATE_PATH, state)
                    continue
                st["last_error"] = err_tail[-500:]
                st["status"] = "restarting"
                pd.write_json_atomic(STATE_PATH, state)
                rec(f"LAUNCH_FRESH {t['id']} {t['task_name']} no checkpoint yet; log_tail={err_tail[:300]}")
                launch(t, state, resume_ckpt=None)
        # all done stamp
        if all_done:
            if not (pd.OPS / "ALL_TRAIN_DONE.json").exists():
                total_rows = sum(pd.count_lines(Path(t["run_dir"]) / "history.jsonl") for t in pd.TASKS)
                pd.write_json_atomic(pd.OPS / "ALL_TRAIN_DONE.json", {
                    "time": pd.now_bjt(), "epoch": time.time(), "experiment": "K11-A-PPO-D",
                    "tasks": {t["variant"]: {"task_name": t["task_name"],
                                             "history_rows": pd.count_lines(Path(t["run_dir"]) / "history.jsonl"),
                                             "run_dir": t["run_dir"]} for t in pd.TASKS},
                    "total_episodes": total_rows,
                    "elapsed_since_launch_sec": time.time() - run_start})
                rec(f"ALL_TRAIN_DONE variant tasks={len(pd.TASKS)} total_episodes={total_rows}")
            state["status"] = "all_done"
        else:
            state["status"] = "running"
        if time.time() - last_hb > 10:
            pd.write_json_atomic(HB_PATH, {"time": pd.now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                                           "status": state.get("status")})
            pd.write_json_atomic(STATE_PATH, state)
            last_hb = time.time()
        time.sleep(10)


if __name__ == "__main__":
    main()
