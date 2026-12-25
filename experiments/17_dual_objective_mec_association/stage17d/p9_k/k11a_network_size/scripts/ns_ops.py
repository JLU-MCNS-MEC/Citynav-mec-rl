#!/usr/bin/env python3
"""Independent three-GPU scheduler/ops for K11-A-NetSize.

- max 2 new NetSize tasks/GPU, max 6 concurrent, 8 tasks total
- dynamic resource launch/refill every 3 min, immediate refill on completion
- strict PPO closed-loop priority reserve: while PPO eval active, launch only if
  target GPU free >= required_free_mib AND at least one GPU still keeps
  >= ppo_eval_required_free_mib free after launch
- never touches PPO or other users' processes; only own Netsize tasks
- auto resume from latest last.pt (same task/algo/hidden dims) after crash/OOM;
  archives failed pre-checkpoint dirs before retry; no duplicate launches.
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
import ns_common as ns
import ns_state as st

PY = ns.PY
ROOT = ns.ROOT
SERVER_ROOT = ns.SERVER_ROOT
LOGS = ns.SERVER_LOG
OPS = ns.OPS
RUNS = ns.RUNS_ROOT
STATE_P = OPS / "state.json"
REC_LOG = OPS / "RECOVERY_LOG.md"
DIAG_DIR = OPS / "diagnostics"
PID_DIR = OPS / "pids"
ALGOS = ns.ALGOS
TASKS = ns.TASKS
TASK_BY_ID = ns.TASK_BY_ID
CFG = ns.CONFIG
GS = CFG["gpu_scheduler"]
REQUIRED_FREE_MIB = float(GS.get("required_free_mib", 10000))
RESERVE_FREE_MIB = float(GS.get("ppo_eval_required_free_mib", 10000))
EST_TASK_MIB = float(GS.get("estimated_task_memory_mib", 8400))
MAX_PER_GPU = int(GS.get("max_per_gpu", 2))
MAX_CONCURRENT = int(GS.get("max_concurrent", 6))
CHECK_INTERVAL = float(GS.get("check_interval_sec", 180))
REPORT_EVERY = float(GS.get("report_every_sec", 1800))
MAX_ATTEMPTS = 5


def log(msg):
    line = f"[{ns.now_bjt()}] {msg}"
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / "ops.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def recovery(msg):
    OPS.mkdir(parents=True, exist_ok=True)
    with open(REC_LOG, "a", encoding="utf-8") as f:
        f.write(f"{ns.now_bjt()} {msg}\n")
    log("RECOVERY " + msg)


def read_state():
    s = ns.read_json(STATE_P, None)
    if not isinstance(s, dict):
        s = {"tasks": {}, "started": ns.now_bjt()}
    s.setdefault("tasks", {})
    s.setdefault("recovered_tasks", [])
    for t in TASKS:
        tid = t["id"]
        d = s["tasks"].setdefault(tid, {"status": "queued", "attempts": 0, "resume_count": 0})
        for k, v in (("attempts", 0), ("resume_count", 0)):
            d.setdefault(k, v)
        if (Path(t["run_dir"]) / "DONE").exists() and st.hist_count(t) == 4000:
            if d.get("status") != "done":
                d.update({"status": "done", "pid": None, "done_at": d.get("done_at") or ns.now_bjt()})
                if d.get("finished_epoch") is None:
                    d["finished_epoch"] = time.time()
    return s


def save_state(s):
    ns.write_json_atomic(STATE_P, s)


def base_env(gpu):
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "S17C_THREADS": "4", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "MEC_POSITIONS_FILE": "/home/zhangty/workspaces/Citynav-mec-rl/experiments/mec_deployment_feasibility/results/mec_positions_k10.json",
        "CITYNAV_DATA": "/data/citynav_mec/datasets/citynav_data",
    })
    return env


def proc_cuda_gpu(pid):
    try:
        env = Path(f"/proc/{int(pid)}/environ").read_bytes().decode("utf-8", "replace").split("\x00")
        for kv in env:
            if kv.startswith("CUDA_VISIBLE_DEVICES="):
                return kv.split("=", 1)[1].strip()
    except Exception:
        return None
    return None


def find_task_procs(tid):
    t = TASK_BY_ID[tid]
    return [p for p in ns.own_running_training() if t["task_name"] in p["cmd"]]


def pid_alive_marker(pid, marker):
    return ns.pid_alive(pid, marker)


def adopt_existing(state):
    changed = False
    for t in TASKS:
        tid = t["id"]
        d = state["tasks"][tid]
        if d.get("status") == "done":
            continue
        procs = find_task_procs(tid)
        if procs:
            procs_s = sorted(procs, key=lambda x: x["pid"])
            p = procs_s[0]
            if len(procs_s) > 1:
                recovery(f"duplicate own training procs for {tid}: {[x['pid'] for x in procs_s]} (will not spawn; watchdog terminates newer)")
            if d.get("pid") != p["pid"] or d.get("status") != "running":
                gpu = proc_cuda_gpu(p["pid"])
                d.update({"status": "running", "pid": p["pid"], "gpu": int(gpu) if gpu is not None and str(gpu).isdigit() else d.get("gpu"),
                          "adopted_at": ns.now_bjt()})
                if d.get("started_epoch") is None:
                    try:
                        d["started_epoch"] = Path(f"/proc/{p['pid']}").stat().st_mtime
                    except Exception:
                        d["started_epoch"] = time.time()
                d["started_at"] = d.get("started_at") or ns.now_bjt()
                changed = True
                log(f"ADOPT {tid} pid={p['pid']} gpu={gpu}")
        else:
            if d.get("status") == "running" or (d.get("pid") and not pid_alive_marker(d.get("pid"), "netsize_train.py")):
                changed = True
    if changed:
        save_state(state)
    return state


def _log_tail(task, n=120):
    p = LOGS / f"train_{task['id']}_{task['task_name']}.log"
    try:
        lines = ns.tail_lines(p, n)
        return "\n".join(lines)
    except Exception:
        return ""


def _archive_failed_dir(task, attempt):
    rd = Path(task["run_dir"])
    backup = RUNS / f"_failed_backup_{task['id']}_attempt{attempt}_{time.strftime('%Y%m%d_%H%M%S')}"
    backup.mkdir(parents=True, exist_ok=True)
    moved = []
    if rd.exists():
        for p in list(rd.iterdir()):
            try:
                shutil.move(str(p), str(backup / p.name))
                moved.append(p.name)
            except Exception:
                pass
    return str(backup), moved


def handle_exit(tid, state):
    t = TASK_BY_ID[tid]; d = state["tasks"][tid]; rd = Path(t["run_dir"])
    if (rd / "DONE").exists() and st.hist_count(t) == 4000:
        d.update({"status": "done", "pid": None, "done_at": d.get("done_at") or ns.now_bjt(),
                  "finished_epoch": d.get("finished_epoch") or time.time()})
        recovery(f"{tid} {t['task_name']} DONE verified (history=4000, DONE file)")
        return True
    tail = _log_tail(t)
    reasons = []
    if "CUDA out of memory" in tail or "OutOfMemoryError" in tail:
        reasons.append("cuda_oom")
    if "non-finite" in tail or "nonfinite" in tail or "NaN" in tail or "Inf" in tail:
        reasons.append("nan_or_inf")
    if "Traceback (most recent call last)" in tail:
        reasons.append("traceback")
    if "SystemExit" in tail:
        reasons.append("system_exit")
    if not reasons:
        reasons.append("process_exited_without_done")
    attempt = int(d.get("attempts", 1))
    diag = {"time": ns.now_bjt(), "task_id": tid, "task_name": t["task_name"],
            "reasons": reasons, "history_rows": st.hist_count(t), "last_pt": (rd / "last.pt").exists(),
            "log_tail": tail[-4000:], "state_snapshot": d}
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    ns.write_json_atomic(DIAG_DIR / f"{tid}_exit_{time.strftime('%Y%m%d_%H%M%S')}.json", diag)
    if int(d.get("attempts", 0)) >= MAX_ATTEMPTS or int(d.get("resume_attempts", 0)) >= MAX_ATTEMPTS:
        d.update({"status": "blocked_error", "pid": None, "last_error": reasons,
                  "last_error_at": ns.now_bjt()})
        recovery(f"{tid} exited ({reasons}) attempts={attempt} resume_attempts={d.get('resume_attempts',0)} >= {MAX_ATTEMPTS} -> blocked_error")
        return True
    last_ckpt = rd / "last.pt"
    if not last_ckpt.exists():
        stage_cks = sorted(rd.glob("stage_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if stage_cks:
            last_ckpt = stage_cks[0]
    if last_ckpt.exists():
        d.update({"status": "waiting_retry", "pid": None, "pending_resume": True,
                  "resume_checkpoint": str(last_ckpt), "resume_count": int(d.get("resume_count", 0)) + 1,
                  "last_error": reasons, "last_error_at": ns.now_bjt(),
                  "resume_attempts": int(d.get("resume_attempts", 0)) + 1})
        if tid not in state["recovered_tasks"]:
            state["recovered_tasks"].append(tid)
        recovery(f"{tid} exited ({reasons}); queued resume from {last_ckpt} (resume #{d['resume_count']})")
    else:
        backup, moved = _archive_failed_dir(t, attempt)
        d.update({"status": "waiting_retry", "pid": None, "pending_fresh": True,
                  "failed_backup": backup, "last_error": reasons, "last_error_at": ns.now_bjt()})
        if tid not in state["recovered_tasks"]:
            state["recovered_tasks"].append(tid)
        recovery(f"{tid} exited before any checkpoint ({reasons}); archived {len(moved)} entries to {backup}; queued fresh retry")
    return True


def refresh_state(state):
    changed = False
    for t in TASKS:
        tid = t["id"]; d = state["tasks"][tid]; rd = Path(t["run_dir"])
        if (rd / "DONE").exists() and st.hist_count(t) == 4000:
            if d.get("status") != "done":
                d.update({"status": "done", "pid": None, "done_at": d.get("done_at") or ns.now_bjt(),
                          "finished_epoch": d.get("finished_epoch") or time.time()})
                state["_need_resource_check"] = True
                save_state(state); recovery(f"{tid} DONE verified")
            continue
        if d.get("status") == "running":
            pid = d.get("pid")
            if not (pid and pid_alive_marker(pid, "netsize_train.py") and t["task_name"] in ns.proc_cmdline(pid)):
                changed = handle_exit(tid, state) or changed
                changed = True
                state["_need_resource_check"] = True
    return changed


def ppo_active():
    return st.ppo_status().get("active", False)


GPU_UTIL_HIST = OPS / "gpu_util_history.json"


def update_util_history(snapshot):
    hist = ns.read_json(GPU_UTIL_HIST, {}) or {}
    now = time.time()
    for g in snapshot.get("gpus", []):
        k = str(g["index"])
        arr = hist.get(k, [])
        arr.append({"epoch": now, "util": float(g.get("util_pct", 0.0))})
        arr = [x for x in arr if now - float(x.get("epoch", 0)) <= 900][-30:]
        hist[k] = arr
    ns.write_json_atomic(GPU_UTIL_HIST, hist)
    return hist


def ppo_gpu_set(snapshot):
    s = set()
    for a in (snapshot.get("apps") or []):
        cmd = a.get("cmdline", "") or ""
        if "k11a_ppo_abc_closed_loop" in cmd and ("abc_dev300_screen.py" in cmd or "abc_eval_worker.py" in cmd):
            if a.get("gpu_index") is not None:
                s.add(int(a["gpu_index"]))
    return s


def gpu_other_user_mem(snapshot, gi):
    tot = 0.0
    for a in (snapshot.get("apps") or []):
        if a.get("gpu_index") != gi:
            continue
        cmd = a.get("cmdline", "") or ""
        if "netsize_train.py" in cmd or ("k11a_ppo_abc_closed_loop" in cmd and ("abc_dev300_screen.py" in cmd or "abc_eval_worker.py" in cmd)):
            continue
        tot += float(a.get("used_memory_mib", 0.0))
    return tot


def select_gpu(snapshot, own_counts, ppo_act, free_override=None):
    """Return (gpu_index, free_mib) satisfying NetSize memory + PPO reserve; else None."""
    gpus = snapshot.get("gpus") or []
    if not gpus:
        return None
    free = {}
    for g in gpus:
        gi = int(g["index"])
        free[gi] = float(free_override[gi]) if free_override and gi in free_override else float(g["mem_free_mib"])
    ppo_gpus = ppo_gpu_set(snapshot)
    util_hist = ns.read_json(GPU_UTIL_HIST, {}) or {}
    nowt = time.time()
    cands = sorted(free.keys(), key=lambda gi: free[gi], reverse=True)
    for gi in cands:
        if own_counts.get(gi, 0) >= MAX_PER_GPU:
            continue
        if free[gi] < REQUIRED_FREE_MIB:
            continue
        if ppo_act and gi in ppo_gpus:
            # PPO-priority sharing gate (sustained, not single snapshot):
            # 1) after launching our task this GPU must STILL keep >= PPO reserve free (and >=10000 for PPO scheduling)
            post_this = free[gi] - EST_TASK_MIB
            if post_this < RESERVE_FREE_MIB:
                continue
            # 2) no heavy other-user process competing on same GPU (<=2000 MiB non-PPO/non-ours)
            if gpu_other_user_mem(snapshot, gi) > 2000.0:
                continue
            # 3) sustained GPU utilization (last <=900s samples incl current) must be <=60% and at least 2 samples
            recent = [x for x in util_hist.get(str(gi), []) if nowt - float(x.get("epoch", 0)) <= 900]
            samples = [float(x.get("util", 100.0)) for x in recent]
            span = (max(float(x.get("epoch", 0)) for x in recent) - min(float(x.get("epoch", 0)) for x in recent)) if len(recent) >= 2 else 0.0
            if len(samples) < 2 or span < 60.0 or (sum(samples) / len(samples)) > 60.0:
                continue
        if ppo_act:
            post = dict(free)
            post[gi] = post[gi] - EST_TASK_MIB
            if max(post.values()) < RESERVE_FREE_MIB:
                continue
        return gi, free[gi]
    return None


def spawn_task(tid, gpu, state, resume=False):
    t = TASK_BY_ID[tid]; d = state["tasks"][tid]; rd = Path(t["run_dir"]); rd.mkdir(parents=True, exist_ok=True)
    h = t["hidden_dims"]
    cmd = [PY, "-I", str(ROOT / "scripts" / "netsize_train.py"),
           "--variant", "K11-A", "--algorithm", t["algorithm"],
           "--hidden-dims", f"{h[0]},{h[1]}", "--task-name", t["task_name"],
           "--episodes", "4000", "--seed", "42", "--device", "cuda", "--out", str(rd),
           "--save-every", "100", "--schedule", "4000"]
    mode = "fresh"
    if resume:
        ck = d.get("resume_checkpoint")
        if not ck or not Path(ck).exists():
            ck = str(rd / "last.pt")
        if not Path(ck).exists():
            resume = False; mode = "fresh"
        else:
            cmd += ["--resume", str(ck)]; mode = "resume"
    if mode == "fresh" and rd.exists() and any(rd.iterdir()):
        # should have been archived by handle_exit; refuse silent overwrite
        recovery(f"{tid} fresh launch refused: run dir non-empty {rd}")
        d.update({"status": "blocked_error", "last_error": "fresh_dir_nonempty", "last_error_at": ns.now_bjt()})
        return None
    logp = LOGS / f"train_{tid}_{t['task_name']}.log"
    lf = open(logp, "ab")
    with open(logp, "a", encoding="utf-8") as f:
        f.write(f"\n===== [{ns.now_bjt()}] NETSIZE OPS LAUNCH {tid} {t['task_name']} mode={mode} gpu={gpu} cmd={' '.join(cmd)} =====\n")
    p = subprocess.Popen(cmd, cwd=str(ROOT), env=base_env(gpu), stdout=lf, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    lf.close()
    PID_DIR.mkdir(parents=True, exist_ok=True)
    (PID_DIR / f"{tid}.pid").write_text(str(p.pid) + "\n")
    (LOGS / f"cmd_{tid}_{t['task_name']}.txt").write_text(" ".join(cmd) + "\n")
    d.update({"status": "running", "pid": p.pid, "gpu": int(gpu), "mode": mode,
              "started_at": d.get("started_at") if mode == "resume" else ns.now_bjt(),
              "started_epoch": d.get("started_epoch") if mode == "resume" and d.get("started_epoch") else time.time(),
              "last_launch_at": ns.now_bjt(), "last_launch_epoch": time.time(),
              "attempts": int(d.get("attempts", 0)) + (0 if mode == "resume" else 1)})
    for k in ("pending_resume", "pending_fresh", "resume_checkpoint"):
        d.pop(k, None)
    recovery(f"{tid} {t['task_name']} launched {mode} pid={p.pid} gpu={gpu} attempts={d['attempts']}")
    return p.pid


def launch_available(state):
    snap = ns.gpu_snapshot()
    if snap.get("error"):
        log(f"gpu snapshot error: {snap['error']}")
        return []
    update_util_history(snap)
    own_counts = {}
    running_ids = set()
    for t in TASKS:
        tid = t["id"]; d = state["tasks"][tid]
        if d.get("status") == "running":
            g = d.get("gpu")
            if g is not None:
                own_counts[int(g)] = own_counts.get(int(g), 0) + 1
            running_ids.add(tid)
    total_running = len(running_ids)
    ppo_act = ppo_active()
    free_override = None
    launched = []
    prio = CFG.get("launch_priority") or [t["id"] for t in TASKS]
    for tid in prio:
        if total_running >= MAX_CONCURRENT:
            break
        t = TASK_BY_ID[tid]; d = state["tasks"][tid]
        if d.get("status") in ("running", "done", "blocked_error"):
            continue
        if int(d.get("attempts", 0)) >= MAX_ATTEMPTS:
            d.update({"status": "blocked_error", "last_error": "max_attempts_reached", "last_error_at": ns.now_bjt()})
            continue
        rd = Path(t["run_dir"])
        # determine resume/fresh
        resume = bool(d.get("pending_resume")) or ((rd / "last.pt").exists() and st.hist_count(t) < 4000 and int(d.get("attempts", 0)) > 0)
        if resume and not (rd / "last.pt").exists():
            cks = sorted(rd.glob("stage_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
            if cks:
                d["resume_checkpoint"] = str(cks[0])
            else:
                resume = False
        # if dir has history but no checkpoint and attempts>0 and not pending_resume? handle via archive
        if not resume and rd.exists() and any(rd.iterdir()) and int(d.get("attempts", 0)) > 0:
            backup, moved = _archive_failed_dir(t, int(d.get("attempts", 0)))
            recovery(f"{tid} pre-launch archive of non-resumable dir -> {backup} ({len(moved)} entries)")
        if d.get("status") not in ("waiting_retry", "queued"):
            pass
        sel = select_gpu(snap, own_counts, ppo_act, free_override)
        if sel is None:
            d.update({"status": "waiting_gpu" if d.get("status") not in ("waiting_retry",) else "waiting_retry",
                      "last_resource_check": ns.now_bjt(),
                      "waiting_max_free_mib": max((g["mem_free_mib"] for g in snap.get("gpus", [])), default=None)})
            if not ppo_act and len(launched) == 0 and d.get("last_wait_log") != ns.now_bjt()[:16]:
                log(f"{tid} waiting_gpu; max_free={d['waiting_max_free_mib']}")
                d["last_wait_log"] = ns.now_bjt()[:16]
            continue
        gi, free = sel
        pid = spawn_task(tid, gi, state, resume=resume)
        if pid:
            launched.append(tid)
            own_counts[gi] = own_counts.get(gi, 0) + 1
            total_running += 1
            # update local free estimate for next candidate in same loop
            if free_override is None:
                free_override = {int(g["index"]): float(g["mem_free_mib"]) for g in snap.get("gpus", [])}
            free_override[gi] = max(0.0, free - EST_TASK_MIB)
            save_state(state)
    if launched:
        recovery(f"LAUNCH batch {launched} (running={total_running}, ppo_active={ppo_act})")
    return launched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=30.0)
    args = ap.parse_args()
    ns.ensure_dirs()
    OPS.mkdir(parents=True, exist_ok=True)
    lockf = open(OPS / "ops.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER NETSIZE OPS HOLDS LOCK", flush=True)
        return 3
    (OPS / "ops.pid").write_text(str(os.getpid()) + "\n")
    if not (OPS / "start.json").exists():
        ns.write_json_atomic(OPS / "start.json", {"started_at": ns.now_bjt(), "started_epoch": time.time()})
    state = read_state()
    adopt_existing(state)
    save_state(state)
    log(f"NETSIZE OPS started pid={os.getpid()}")
    last_resource_check = 0.0
    last_report = 0.0
    last_minute = 0.0
    while True:
        if (OPS / "STOP_OPS").exists():
            log("STOP_OPS flag detected; exiting cleanly")
            break
        try:
            now = time.time()
            refresh_state(state)
            # immediate resource check if any task completed/failed or interval elapsed
            need_check = (now - last_resource_check >= CHECK_INTERVAL) or last_resource_check == 0.0
            # if a task is waiting_retry and resource safe, check sooner (within 30s loop when interval elapsed? dynamic check every loop for waiting_retry if last launch > 30s)
            launched = []
            if need_check:
                launched = launch_available(state)
                last_resource_check = now
            else:
                # allow immediate refill when a task just completed/failed or retry queued
                if any(v.get("status") in ("waiting_retry", "queued") for v in state["tasks"].values()) and any(
                        k == "done" for k in [v.get("status") for v in state["tasks"].values()]):
                    pass
                # explicit trigger flag written by refresh_state
                if state.pop("_need_resource_check", False):
                    launched = launch_available(state)
                    last_resource_check = now
            # all done?
            all_done = all(state["tasks"][t["id"]].get("status") == "done" for t in TASKS)
            if all_done and not (OPS / "ALL_TRAIN_DONE.json").exists():
                ns.write_json_atomic(OPS / "ALL_TRAIN_DONE.json", {
                    "time": ns.now_bjt(), "epoch": time.time(), "all_done": True,
                    "tasks": 8, "episodes": 32000, "history_rows": 32000})
                recovery("ALL 8 NetSize training tasks DONE (32000 episodes)")
                log("ALL TRAIN DONE")
            if now - last_minute >= 60.0:
                st.build_status(report_text=False, trigger="minute")
                last_minute = now
            ns.write_json_atomic(OPS / "ops_heartbeat.json", {
                "time": ns.now_bjt(), "epoch": time.time(), "pid": os.getpid(), "stage_status": "alive",
                "running": [t["id"] for t in TASKS if state["tasks"][t["id"]].get("status") == "running"],
                "done": [t["id"] for t in TASKS if state["tasks"][t["id"]].get("status") == "done"]})
            save_state(state)
            if last_report == 0.0 or now - last_report >= REPORT_EVERY:
                trig = "ops_start" if last_report == 0.0 else "ops30min"
                st.build_status(report_text=True, trigger=trig)
                last_report = time.time()
                log(f"REPORT written trigger={trig} launched={launched}")
        except Exception as e:
            recovery(f"NETSIZE OPS loop exception {type(e).__name__}: {e}")
        time.sleep(args.interval)
    save_state(state)


if __name__ == "__main__":
    main()
