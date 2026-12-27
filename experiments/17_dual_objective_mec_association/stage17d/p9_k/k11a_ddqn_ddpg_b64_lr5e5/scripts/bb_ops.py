#!/usr/bin/env python3
"""Independent scheduler/launcher/recovery for K11-A-DDQN-DDPG-B64-LR5e5.

Owns ONLY the two new training processes (DDQN/DDPG fresh Ep0, 5000 episodes,
batch64, fixed LR 5e-5). Never touches Baseline-Final, other experiments/users.
Dynamically uses free GPU memory with conservative reservation; waits/queues
when resources insufficient; auto-resumes from own latest durable checkpoint.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bb_common as bb

CFG = bb.CONFIG; GS = CFG["gpu_scheduler"]
OPS = bb.OPS; LOGS = bb.LOGS
STATE_P = OPS / "state.json"; HB_P = OPS / "ops_heartbeat.json"
REC_LOG = OPS / "RECOVERY_LOG.md"; LOCK_P = OPS / "ops.lock"; PID_P = OPS / "ops.pid"
REQUIRED = float(GS.get("required_free_mib", 12000))
EST = float(GS.get("estimated_task_memory_mib", 9000))
RESERVE = float(GS.get("reserve_for_other_users_mib", 3000))
MAX_PER_GPU = int(GS.get("max_per_gpu", 2))
MAX_CONCURRENT = int(GS.get("max_concurrent", 2))
INTERVAL = float(GS.get("check_interval_sec", 60))
MAX_ATTEMPTS = 12
TARGET = 5000


def log(msg):
    line = f"{bb.now_bjt()} {msg}"
    print(line, flush=True)
    try:
        bb.append_text(LOGS / "ops.log", line + "\n")
    except Exception:
        pass


def rec(msg):
    try:
        bb.append_text(REC_LOG, f"{bb.now_bjt()} {msg}\n")
    except Exception:
        pass
    log("RECOVERY " + msg)


def base_env(gpu):
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu), "S17C_THREADS": "4",
        "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
        "PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "MEC_POSITIONS_FILE": CFG["environment"]["deployment_file"],
        "CITYNAV_DATA": "/data/citynav_mec/datasets/citynav_data",
    })
    return env


def read_state():
    s = bb.read_json(STATE_P, None)
    if not isinstance(s, dict):
        s = {"started": bb.now_bjt(), "tasks": {}, "recovered_tasks": []}
    s.setdefault("tasks", {}); s.setdefault("recovered_tasks", [])
    for t in bb.TASKS:
        d = s["tasks"].setdefault(t["id"], {"status": "queued", "attempts": 0, "resume_count": 0})
        d.setdefault("attempts", 0); d.setdefault("resume_count", 0)
        rd = Path(t["run_dir"])
        if (rd / "DONE").exists() and bb.count_lines(rd / "history.jsonl") == TARGET:
            if d.get("status") != "done":
                d.update({"status": "done", "pid": None, "done_at": d.get("done_at") or bb.now_bjt(),
                          "finished_epoch": d.get("finished_epoch") or time.time()})
    return s


def save_state(s):
    bb.write_json_atomic(STATE_P, s)


def own_train_procs(task):
    out = []
    for p in bb.own_processes(("bb_train.py",)):
        cmd = p["cmd"]
        if f"--algorithm {task['algorithm']}" in cmd and str(task["run_dir"]) in cmd:
            out.append(p)
    return sorted(out, key=lambda x: x["pid"])


def proc_env_gpu(pid):
    try:
        pts = Path(f"/proc/{int(pid)}/environ").read_bytes().decode("utf-8", "replace").split("\x00")
        for kv in pts:
            if kv.startswith("CUDA_VISIBLE_DEVICES="):
                return kv.split("=", 1)[1].strip()
    except Exception:
        pass
    return None


def own_counts_by_gpu(snap):
    pids = {p["pid"] for p in bb.own_processes(("bb_train.py",))}
    c = {}
    for a in snap.get("apps", []):
        if a.get("pid") in pids and a.get("gpu_index") is not None:
            gi = int(a["gpu_index"]); c[gi] = c.get(gi, 0) + 1
    return c


def select_gpu(snap, own_counts, task, free_override=None):
    gpus = snap.get("gpus") or []
    if not gpus:
        return None
    free = {}
    for g in gpus:
        if g.get("mem_free_mib") is None:
            continue
        gi = int(g["index"])
        free[gi] = float(free_override[gi]) if free_override and gi in free_override else float(g["mem_free_mib"])
    pref = task.get("preferred_gpu")
    order = []
    if pref is not None and int(pref) in free:
        order.append(int(pref))
    for gi in sorted(free.keys(), key=lambda i: (own_counts.get(i, 0), -free[i])):
        if gi not in order:
            order.append(gi)
    for gi in order:
        if own_counts.get(gi, 0) >= MAX_PER_GPU:
            continue
        if free[gi] < REQUIRED:
            continue
        if free[gi] - EST < RESERVE:
            continue
        return gi, free[gi]
    return None


def launch_training(t, gpu, state, resume_src=None):
    tid = t["id"]; algo = t["algorithm"]; d = state["tasks"][tid]; rd = Path(t["run_dir"])
    rd.mkdir(parents=True, exist_ok=True)
    cmd = [bb.PY, "-I", str(HERE / "bb_train.py"),
           "--variant", "K11-A", "--algorithm", algo, "--hidden-dims", "256,256,256",
           "--task-name", t["task_name"], "--episodes", str(TARGET), "--seed", "42",
           "--device", "cuda", "--out", str(rd), "--save-every", "100",
           "--schedule", "4000", "--batch", "64"]
    if resume_src:
        cmd += ["--resume", str(resume_src)]
    logp = LOGS / f"train_{tid}_{t['task_name']}.log"
    with open(logp, "a", encoding="utf-8") as f:
        f.write(f"\n===== [{bb.now_bjt()}] B64-LR5E5 OPS LAUNCH {tid} {t['task_name']} gpu={gpu} mode={'resume' if resume_src else 'fresh'} cmd={' '.join(cmd)} =====\n")
    lf = open(logp, "ab")
    p = subprocess.Popen(cmd, cwd=str(bb.REPO), env=base_env(gpu), stdout=lf, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    lf.close()
    d.update({"status": "running", "pid": int(p.pid), "gpu": int(gpu),
              "mode": "resume" if resume_src else "fresh",
              "last_launch_at": bb.now_bjt(), "last_launch_epoch": time.time(),
              "started_at": d.get("started_at") or bb.now_bjt(),
              "started_epoch": d.get("started_epoch") or time.time(),
              "resume_checkpoint": str(resume_src) if resume_src else None})
    d["attempts"] = int(d.get("attempts", 0)) + 1
    if resume_src:
        d["resume_count"] = int(d.get("resume_count", 0)) + 1
    save_state(state)
    rec(f"LAUNCH {tid} {t['task_name']} mode={'resume' if resume_src else 'fresh'} pid={p.pid} gpu={gpu} from={resume_src or 'fresh_ep0'}")
    return int(p.pid)


def archive_failed_dir(t, attempt):
    rd = Path(t["run_dir"])
    backup = Path(bb.RUNS_ROOT) / f"_failed_backup_{t['id']}_attempt{attempt}_{bb.now_bjt_compact()}"
    backup.mkdir(parents=True, exist_ok=True)
    moved = []
    if rd.exists():
        for p in list(rd.iterdir()):
            try:
                p.replace(backup / p.name); moved.append(p.name)
            except Exception:
                pass
    return str(backup), moved


def handle_exit(t, state):
    tid = t["id"]; d = state["tasks"][tid]; rd = Path(t["run_dir"])
    rows = bb.count_lines(rd / "history.jsonl")
    if (rd / "DONE").exists() and rows == TARGET:
        d.update({"status": "done", "pid": None, "done_at": bb.now_bjt(), "finished_epoch": time.time()})
        rec(f"DONE {tid} {t['task_name']} verified history_rows={rows}")
        return True
    logp = LOGS / f"train_{tid}_{t['task_name']}.log"
    tail = "\n".join(bb.tail_lines(logp, 40))
    reasons = []
    if "CUDA out of memory" in tail or "OutOfMemoryError" in tail:
        reasons.append("cuda_oom")
    if "non-finite" in tail or "nonfinite" in tail:
        reasons.append("nan_or_inf")
    if "Traceback (most recent call last)" in tail:
        reasons.append("traceback")
    if "SystemExit" in tail:
        reasons.append("system_exit")
    if not reasons:
        reasons.append("process_exited_without_done")
    diag = {"time": bb.now_bjt(), "task_id": tid, "algorithm": t["algorithm"], "reasons": reasons,
            "history_rows": rows, "log_tail": tail[-4000:], "state": d}
    dd = OPS / "diagnostics"; dd.mkdir(parents=True, exist_ok=True)
    bb.write_json_atomic(dd / f"{tid}_exit_{bb.now_bjt_compact()}.json", diag)
    if int(d.get("attempts", 0)) >= MAX_ATTEMPTS:
        d.update({"status": "blocked_error", "pid": None, "last_error": reasons, "last_error_at": bb.now_bjt()})
        rec(f"BLOCKED {tid} reasons={reasons} attempts={d.get('attempts')}")
        return True
    last_ck = rd / "last.pt"
    if last_ck.exists():
        d.update({"status": "waiting_retry", "pid": None, "last_error": reasons, "last_error_at": bb.now_bjt(),
                  "resume_checkpoint": str(last_ck)})
        if tid not in state["recovered_tasks"]:
            state["recovered_tasks"].append(tid)
        rec(f"EXIT {tid} reasons={reasons} rows={rows}; queued resume from durable {last_ck}")
    else:
        backup, moved = archive_failed_dir(t, int(d.get("attempts", 0)))
        d.update({"status": "waiting_retry", "pid": None, "last_error": reasons, "last_error_at": bb.now_bjt(),
                  "pending_fresh": True, "failed_backup": backup})
        if tid not in state["recovered_tasks"]:
            state["recovered_tasks"].append(tid)
        rec(f"EXIT {tid} reasons={reasons} no checkpoint; archived {len(moved)} entries to {backup}; queued fresh seed42 retry")
    return True


def adopt_and_refresh(state):
    changed = False; snap = bb.gpu_snapshot()
    for t in bb.TASKS:
        tid = t["id"]; d = state["tasks"][tid]; rd = Path(t["run_dir"])
        if (rd / "DONE").exists() and bb.count_lines(rd / "history.jsonl") == TARGET:
            if d.get("status") != "done":
                d.update({"status": "done", "pid": None, "done_at": bb.now_bjt(), "finished_epoch": time.time()})
                rec(f"DONE {tid} verified rows={TARGET}")
                changed = True
            continue
        procs = own_train_procs(t)
        if len(procs) > 1:
            rec(f"ANOMALY duplicate own procs {tid}: {[p['pid'] for p in procs]}")
        if procs:
            p0 = procs[0]; gpu = proc_env_gpu(p0["pid"])
            if d.get("pid") != p0["pid"] or d.get("status") != "running":
                d.update({"status": "running", "pid": p0["pid"],
                          "gpu": int(gpu) if gpu is not None and str(gpu).isdigit() else d.get("gpu"),
                          "adopted_at": bb.now_bjt()})
                changed = True
                log(f"ADOPT {tid} pid={p0['pid']} gpu={gpu}")
        else:
            if d.get("status") == "running":
                handle_exit(t, state); changed = True
    if changed:
        save_state(state)
    return state, snap


def launch_available(state, snap):
    changed = False; launched = []
    own_counts = own_counts_by_gpu(snap)
    running = sum(1 for d in state["tasks"].values() if d.get("status") == "running")
    free_override = None
    for t in bb.TASKS:
        if running >= MAX_CONCURRENT:
            break
        tid = t["id"]; d = state["tasks"][tid]
        if d.get("status") in ("running", "done", "blocked_error"):
            continue
        if int(d.get("attempts", 0)) >= MAX_ATTEMPTS:
            d.update({"status": "blocked_error", "last_error": "max_attempts", "last_error_at": bb.now_bjt()})
            changed = True; continue
        rd = Path(t["run_dir"])
        resume_src = None
        if d.get("pending_resume") and d.get("resume_checkpoint") and Path(d["resume_checkpoint"]).exists():
            resume_src = Path(d["resume_checkpoint"])
        elif d.get("resume_checkpoint") and Path(d["resume_checkpoint"]).exists():
            resume_src = Path(d["resume_checkpoint"])
        elif (rd / "last.pt").exists():
            resume_src = rd / "last.pt"
        if not resume_src:
            if (rd / "history.jsonl").exists() and bb.count_lines(rd / "history.jsonl") > 0 and not d.get("pending_fresh"):
                # partial history without checkpoint; archive before fresh retry
                backup, moved = archive_failed_dir(t, int(d.get("attempts", 0)))
                rec(f"PRELAUNCH {tid} partial history without checkpoint archived {len(moved)} entries to {backup}")
        # Re-snapshot just before selection to coordinate with other experiments releasing/using memory.
        snap = bb.gpu_snapshot()
        sel = select_gpu(snap, own_counts, t, free_override)
        if sel is None:
            d.update({"status": "waiting_gpu", "last_resource_check": bb.now_bjt(),
                      "waiting_max_free_mib": max((g.get("mem_free_mib") or 0 for g in snap.get("gpus", [])), default=None)})
            changed = True; continue
        gi, free = sel
        # short stability check: re-read nvidia-smi after 2s to avoid racing another scheduler's launch
        time.sleep(2)
        snap2 = bb.gpu_snapshot()
        g2 = next((g for g in snap2.get("gpus", []) if int(g["index"]) == gi), None)
        if not g2 or float(g2.get("mem_free_mib") or 0) < max(REQUIRED, EST + RESERVE):
            d.update({"status": "waiting_gpu", "last_resource_check": bb.now_bjt(),
                      "last_reselect_reason": "free_memory_changed_during_prelaunch_check"})
            changed = True; continue
        pid = launch_training(t, gi, state, resume_src=resume_src)
        if pid:
            own_counts[gi] = own_counts.get(gi, 0) + 1; running += 1; launched.append(tid)
            free_override = dict(free_override or {int(g["index"]): float(g.get("mem_free_mib") or 0) for g in snap2.get("gpus", [])})
            free_override[gi] = max(0.0, float(g2["mem_free_mib"]) - EST)
            for k in ("resume_checkpoint", "pending_resume", "pending_fresh"):
                d.pop(k, None)
            changed = True; save_state(state)
    if launched:
        rec(f"LAUNCH_BATCH {launched} running={running} gpu_counts={own_counts}")
    return changed


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=float, default=INTERVAL); ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    bb.ensure_dirs(); OPS.mkdir(parents=True, exist_ok=True)
    lf = open(LOCK_P, "w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER B64-LR5E5 OPS HOLDS LOCK", flush=True); return 3
    PID_P.write_text(str(os.getpid()) + "\n")
    state = read_state(); state.setdefault("started_epoch", time.time()); state["ops_started_at"] = bb.now_bjt()
    save_state(state)
    log(f"OPS START pid={os.getpid()} experiment={bb.EXP} two_tasks=DDQN/DDPG fresh_ep0 batch=64 lr=5e-5")
    last_hb = 0.0
    while True:
        if (OPS / "STOP_OPS").exists():
            rec("STOP_OPS detected; ops exiting (training processes not killed)")
            break
        state, snap = adopt_and_refresh(state)
        launch_available(state, snap)
        all_done = all(d.get("status") == "done" for d in state["tasks"].values())
        if all_done:
            state["status"] = "all_train_done"
            if not (OPS / "ALL_TRAIN_DONE.json").exists():
                bb.write_json_atomic(OPS / "ALL_TRAIN_DONE.json", {
                    "time": bb.now_bjt(), "epoch": time.time(),
                    "tasks": {t["algorithm"]: {"task_name": t["task_name"],
                                               "history_rows": bb.count_lines(Path(t["run_dir"]) / "history.jsonl"),
                                               "run_dir": t["run_dir"]} for t in bb.TASKS},
                    "total_episodes": 2 * TARGET})
                rec("ALL_TRAIN_DONE verified 2 algorithms x 5000 episodes")
        else:
            state["status"] = "training" if any(d.get("status") == "running" for d in state["tasks"].values()) else "waiting_gpu_or_queued"
        now = time.time()
        if now - last_hb > 10:
            gpus = [{"index": g["index"], "util_pct": g.get("util_pct"), "mem_used_mib": g.get("mem_used_mib"),
                     "mem_free_mib": g.get("mem_free_mib")} for g in snap.get("gpus", [])]
            bb.write_json_atomic(HB_P, {"time": bb.now_bjt(), "epoch": now, "pid": os.getpid(),
                                        "status": state.get("status"), "gpus": gpus, "tasks": state.get("tasks")})
            last_hb = now
        save_state(state)
        if args.once:
            break
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
