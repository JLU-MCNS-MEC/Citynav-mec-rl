#!/usr/bin/env python3
"""Independent scheduler / launcher / recovery loop for K11-A-Baseline-Final.

Manages ONLY own K11-A-Baseline-Final processes and server run dirs.
Never touches other users, other experiments or historical NetDepth dirs.
Phase 1: strict-resume four training tasks 5000->6000 (dynamic 3-GPU 2+1+1).
Phase 2+: Dev-300 C1 queue and Val-Seen queue are launched when their
worker scripts exist; otherwise ops waits and records state.
"""
from __future__ import annotations

import argparse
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
import bl_common as bl

CFG = bl.CONFIG
GS = CFG["gpu_scheduler"]
OPS = bl.OPS
LOGS = bl.LOGS
STATE_P = OPS / "state.json"
HB_P = OPS / "ops_heartbeat.json"
REC_LOG = OPS / "RECOVERY_LOG.md"
LOCK_P = OPS / "ops.lock"
PID_P = OPS / "ops.pid"
MAX_ATTEMPTS = 12
TRAIN_FREE = float(GS.get("training_required_free_mib", 5500))
TRAIN_EST = float(GS.get("training_estimated_task_memory_mib", 3000))
EVAL_FREE = float(GS.get("eval_required_free_mib", 4500))
EVAL_EST = float(GS.get("eval_estimated_task_memory_mib", 2500))
RESERVE = float(GS.get("reserve_for_other_users_mib", 2000))
MAX_PER_GPU = int(GS.get("max_per_gpu", 2))
MAX_CONCURRENT = int(GS.get("max_concurrent", 4))
CHECK_INTERVAL = float(GS.get("check_interval_sec", 60))


def log(msg):
    line = f"{bl.now_bjt()} {msg}"
    print(line, flush=True)
    try:
        bl.append_text(LOGS / "ops.log", line + "\n")
    except Exception:
        pass


def rec(msg):
    try:
        bl.append_text(REC_LOG, f"{bl.now_bjt()} {msg}\n")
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
    s = bl.read_json(STATE_P, None)
    if not isinstance(s, dict):
        s = {"started": bl.now_bjt(), "tasks": {}, "eval_jobs": {}, "recovered_tasks": []}
    s.setdefault("tasks", {})
    s.setdefault("eval_jobs", {})
    s.setdefault("recovered_tasks", [])
    for t in bl.TASKS:
        tid = t["id"]
        d = s["tasks"].setdefault(tid, {"status": "queued", "attempts": 0, "resume_count": 0})
        d.setdefault("attempts", 0); d.setdefault("resume_count", 0)
        rd = Path(t["run_dir"])
        if (rd / "DONE").exists() and bl.count_lines(rd / "history.jsonl") == 6000:
            if d.get("status") != "done":
                d.update({"status": "done", "pid": None, "done_at": d.get("done_at") or bl.now_bjt()})
                if d.get("finished_epoch") is None:
                    d["finished_epoch"] = time.time()
    return s


def save_state(s):
    bl.write_json_atomic(STATE_P, s)


def own_train_procs_for(algo, task_name):
    out = []
    for p in bl.own_processes(("bl_train.py",)):
        cmd = p["cmd"]
        if f"--algorithm {algo}" in cmd and task_name in cmd:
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


def own_apps(snapshot):
    """Return set of (gpu_index,pid) for own K11-A-Baseline-Final processes."""
    out = set()
    own_pids = {p["pid"] for p in bl.own_processes(("bl_train.py", "bl_eval_worker.py"))}
    for a in snapshot.get("apps", []):
        if a.get("pid") in own_pids and a.get("gpu_index") is not None:
            out.add((int(a["gpu_index"]), int(a["pid"])))
    return out


def own_counts_by_gpu(snapshot):
    c = {}
    for gi, _pid in own_apps(snapshot):
        c[gi] = c.get(gi, 0) + 1
    return c


def select_gpu(snapshot, own_counts, task=None, free_override=None, required=TRAIN_FREE,
               est=TRAIN_EST, reserve=RESERVE):
    gpus = snapshot.get("gpus") or []
    if not gpus:
        return None
    free = {}
    for g in gpus:
        gi = int(g["index"])
        if g.get("mem_free_mib") is None:
            continue
        free[gi] = float(free_override[gi]) if free_override and gi in free_override else float(g["mem_free_mib"])
    pref = (task or {}).get("preferred_gpu")
    order = []
    if pref is not None and int(pref) in free:
        order.append(int(pref))
    # spread load: fewer own tasks first, then more free memory
    for gi in sorted(free.keys(), key=lambda i: (own_counts.get(i, 0), -free[i])):
        if gi not in order:
            order.append(gi)
    for gi in order:
        if own_counts.get(gi, 0) >= MAX_PER_GPU:
            continue
        if free[gi] < required:
            continue
        if free[gi] - est < reserve:
            continue
        return gi, free[gi]
    return None


def launch_training(t, gpu, state, resume_src, resume_sha=None):
    tid = t["id"]; algo = t["algorithm"]; d = state["tasks"][tid]; rd = Path(t["run_dir"])
    rd.mkdir(parents=True, exist_ok=True)
    cmd = [bl.PY, "-I", str(HERE / "bl_train.py"),
           "--variant", "K11-A", "--algorithm", algo, "--hidden-dims", "256,256,256",
           "--task-name", t["task_name"], "--episodes", "6000", "--seed", "42",
           "--device", "cuda", "--out", str(rd), "--save-every", "100",
           "--schedule", "4000", "--resume", str(resume_src)]
    if resume_sha:
        cmd += ["--resume-source-sha256", str(resume_sha)]
    logp = LOGS / f"train_{tid}_{t['task_name']}.log"
    with open(logp, "a", encoding="utf-8") as f:
        f.write(f"\n===== [{bl.now_bjt()}] BASELINE-FINAL OPS LAUNCH {tid} {t['task_name']} gpu={gpu} cmd={' '.join(cmd)} =====\n")
    lf = open(logp, "ab")
    p = subprocess.Popen(cmd, cwd=str(bl.REPO), env=base_env(gpu), stdout=lf, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    lf.close()
    mode = "resume_historical_5000" if d.get("attempts", 0) == 0 and str(resume_src) == str(Path(t["historical_run_dir"]) / "last.pt") else "resume_new_checkpoint"
    d.update({"status": "running", "pid": int(p.pid), "gpu": int(gpu), "mode": mode,
              "last_launch_at": bl.now_bjt(), "last_launch_epoch": time.time(),
              "started_at": d.get("started_at") or bl.now_bjt(),
              "started_epoch": d.get("started_epoch") or time.time(),
              "resume_checkpoint": str(resume_src)})
    d["attempts"] = int(d.get("attempts", 0)) + 1
    if mode == "resume_new_checkpoint":
        d["resume_count"] = int(d.get("resume_count", 0)) + 1
    save_state(state)
    rec(f"LAUNCH_TRAIN {tid} {t['task_name']} mode={mode} pid={p.pid} gpu={gpu} from={resume_src}")
    return p.pid


def handle_train_exit(t, state):
    tid = t["id"]; d = state["tasks"][tid]; rd = Path(t["run_dir"])
    rows = bl.count_lines(rd / "history.jsonl")
    if (rd / "DONE").exists() and rows == 6000:
        d.update({"status": "done", "pid": None, "done_at": bl.now_bjt(), "finished_epoch": time.time()})
        rec(f"DONE_TRAIN {tid} {t['task_name']} verified history_rows={rows}")
        return True
    tail = "\n".join(bl.tail_lines(LOGS / f"train_{tid}_{t['task_name']}.log", 30))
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
    diag = {"time": bl.now_bjt(), "task_id": tid, "algorithm": t["algorithm"], "reasons": reasons,
            "history_rows": rows, "log_tail": tail[-4000:], "state": d}
    dd = OPS / "diagnostics"; dd.mkdir(parents=True, exist_ok=True)
    bl.write_json_atomic(dd / f"{tid}_exit_{bl.now_bjt_compact()}.json", diag)
    if int(d.get("attempts", 0)) >= MAX_ATTEMPTS:
        d.update({"status": "blocked_error", "pid": None, "last_error": reasons, "last_error_at": bl.now_bjt()})
        rec(f"TRAIN_BLOCKED {tid} reasons={reasons} attempts={d.get('attempts')} -> manual review required")
        return True
    new_last = rd / "last.pt"
    if new_last.exists():
        # Resume from newest durable new checkpoint; trainer truncates history to checkpoint episode.
        d.update({"status": "waiting_retry", "pid": None, "last_error": reasons, "last_error_at": bl.now_bjt(),
                  "resume_checkpoint": str(new_last)})
        if tid not in state["recovered_tasks"]:
            state["recovered_tasks"].append(tid)
        rec(f"TRAIN_EXIT {tid} reasons={reasons} rows={rows}; queued resume from new durable {new_last}")
    else:
        # No new checkpoint yet: resume from original historical Episode-5000 source (strict).
        src = Path(t["historical_run_dir"]) / "last.pt"
        audit = bl.read_json(bl.AUDIT / "checkpoint_resume_audit.json", {}) or {}
        sha = None
        for x in audit.get("algorithms", []):
            if x.get("algorithm") == t["algorithm"]:
                sha = x["last"]["sha256"]
        d.update({"status": "waiting_retry", "pid": None, "last_error": reasons, "last_error_at": bl.now_bjt(),
                  "resume_checkpoint": str(src), "resume_sha256": sha})
        if tid not in state["recovered_tasks"]:
            state["recovered_tasks"].append(tid)
        rec(f"TRAIN_EXIT {tid} reasons={reasons} rows={rows} no new last.pt; queued strict resume from historical {src}")
    return True


def adopt_and_refresh_train(state):
    changed = False
    snap = bl.gpu_snapshot()
    for t in bl.TASKS:
        tid = t["id"]; d = state["tasks"][tid]; rd = Path(t["run_dir"])
        if (rd / "DONE").exists() and bl.count_lines(rd / "history.jsonl") == 6000:
            if d.get("status") != "done":
                d.update({"status": "done", "pid": None, "done_at": bl.now_bjt(), "finished_epoch": time.time()})
                rec(f"DONE_TRAIN {tid} verified rows=6000")
                changed = True
            continue
        procs = own_train_procs_for(t["algorithm"], t["task_name"])
        if len(procs) > 1:
            rec(f"ANOMALY duplicate own training procs for {tid}: {[p['pid'] for p in procs]} (not spawning; watchdog will clean)")
        if procs:
            p0 = procs[0]
            gpu = proc_env_gpu(p0["pid"])
            if d.get("pid") != p0["pid"] or d.get("status") != "running":
                d.update({"status": "running", "pid": p0["pid"],
                          "gpu": int(gpu) if gpu is not None and str(gpu).isdigit() else d.get("gpu"),
                          "adopted_at": bl.now_bjt()})
                changed = True
                log(f"ADOPT_TRAIN {tid} pid={p0['pid']} gpu={gpu}")
        else:
            if d.get("status") == "running":
                handle_train_exit(t, state); changed = True
    if changed:
        save_state(state)
    return state, snap


def launch_train_available(state, snap):
    changed = False
    own_counts = own_counts_by_gpu(snap)
    running = {tid for tid, d in state["tasks"].items() if d.get("status") == "running"}
    total_running = len(running)
    free_override = None
    launched = []
    prio = [t["id"] for t in bl.TASKS]
    for tid in prio:
        if total_running >= MAX_CONCURRENT:
            break
        t = bl.TASK_BY_ID[tid]; d = state["tasks"][tid]
        if d.get("status") in ("running", "done", "blocked_error"):
            continue
        if int(d.get("attempts", 0)) >= MAX_ATTEMPTS:
            d.update({"status": "blocked_error", "last_error": "max_attempts", "last_error_at": bl.now_bjt()})
            changed = True; continue
        # Determine resume source.
        rd = Path(t["run_dir"])
        src = None; sha = None
        if d.get("resume_checkpoint") and Path(d["resume_checkpoint"]).exists():
            src = Path(d["resume_checkpoint"]); sha = d.get("resume_sha256")
        elif (rd / "last.pt").exists():
            src = rd / "last.pt"
            sha = None
        else:
            src = Path(t["historical_run_dir"]) / "last.pt"
            audit = bl.read_json(bl.AUDIT / "checkpoint_resume_audit.json", {}) or {}
            for x in audit.get("algorithms", []):
                if x.get("algorithm") == t["algorithm"]:
                    sha = x["last"]["sha256"]
        if not src or not src.exists():
            d.update({"status": "blocked_error", "last_error": "resume_source_missing", "last_error_at": bl.now_bjt()})
            rec(f"BLOCKED {tid} resume source missing"); changed = True; continue
        if int(d.get("attempts", 0)) == 0 and not sha:
            d.update({"status": "blocked_error", "last_error": "missing_source_sha", "last_error_at": bl.now_bjt()})
            rec(f"BLOCKED {tid} missing source sha for initial strict resume"); changed = True; continue
        sel = select_gpu(snap, own_counts, task=t, free_override=free_override,
                         required=TRAIN_FREE, est=TRAIN_EST, reserve=RESERVE)
        if sel is None:
            d.update({"status": "waiting_gpu", "last_resource_check": bl.now_bjt(),
                      "waiting_max_free_mib": max((g.get("mem_free_mib") or 0 for g in snap.get("gpus", [])), default=None)})
            changed = True; continue
        gi, free = sel
        # Record initial attempt once per real launch (including after retries)
        pid = launch_training(t, gi, state, src, sha)
        if pid:
            own_counts[gi] = own_counts.get(gi, 0) + 1
            total_running += 1
            launched.append(tid)
            free_override = dict(free_override or {int(g["index"]): float(g.get("mem_free_mib") or 0) for g in snap.get("gpus", [])})
            free_override[gi] = max(0.0, free - TRAIN_EST)
            d.pop("resume_checkpoint", None); d.pop("resume_sha256", None)
            changed = True
            save_state(state)
    if launched:
        rec(f"LAUNCH_BATCH_TRAIN {launched} running={total_running} gpu_counts={own_counts}")
    return changed


def eval_job_expected(split):
    return 300 if split == "dev300" else 2498


def init_dev300_jobs(state):
    if state.get("dev300_initialized"):
        return True
    jobs = state.setdefault("eval_jobs", {})
    missing = []
    cand = []
    for algo in bl.ALGO_ORDER:
        t = bl.TASK_BY_ALGO[algo]
        for ep in bl.CANDIDATE_EPISODES:
            ck = (Path(t["historical_run_dir"]) if ep <= 5000 else Path(t["run_dir"])) / f"stage_{ep}.pt"
            if not ck.exists():
                missing.append(str(ck))
            else:
                cand.append((algo, ep, ck))
    if missing:
        state["dev300_missing_checkpoints"] = missing[:20]
        return False
    for algo, ep, ck in cand:
        key = f"dev300:{algo}:ep{ep}"
        if key in jobs:
            continue
        jobs[key] = {
            "job_id": key, "split": "dev300", "algorithm": algo, "label": bl.LABEL[algo],
            "episode": int(ep), "checkpoint_path": str(ck),
            "checkpoint_sha256": bl.sha256_file(ck),
            "out_dir": str(bl.DEV300_ROOT / algo / f"ep{ep}"),
            "status": "queued", "attempts": 0, "gpu": None, "pid": None,
            "created_at": bl.now_bjt(),
        }
    state["dev300_initialized"] = True
    state["dev300_n_jobs"] = len([k for k in jobs if k.startswith("dev300:")])
    rec(f"DEV300 queue initialized jobs={state['dev300_n_jobs']} (44 expected)")
    return True


def init_valseen_jobs(state):
    if state.get("valseen_initialized"):
        return True
    man = bl.read_json(bl.ROOT / "checkpoint_selection_manifest.json", None)
    if not man:
        state["valseen_wait_reason"] = "missing checkpoint_selection_manifest.json"
        return False
    sel = man.get("selected")
    if not isinstance(sel, list) or len(sel) != 4:
        state["valseen_wait_reason"] = f"invalid selected list len={len(sel) if isinstance(sel,list) else None}"
        return False
    jobs = state.setdefault("eval_jobs", {})
    for s in sel:
        algo = s.get("algorithm_key") or s.get("algorithm")
        if algo not in bl.ALGO_ORDER:
            state["valseen_wait_reason"] = f"unknown selected algo {algo}"
            return False
        ck = Path(s["checkpoint_path"])
        sha = s["checkpoint_sha256"]
        if not ck.exists() or bl.sha256_file(ck) != sha:
            state["valseen_wait_reason"] = f"selected checkpoint missing/sha mismatch {algo}"
            return False
        key = f"val_seen:{algo}"
        jobs.setdefault(key, {
            "job_id": key, "split": "val_seen", "algorithm": algo, "label": bl.LABEL[algo],
            "episode": int(s["selected_episode"]), "checkpoint_path": str(ck),
            "checkpoint_sha256": sha,
            "out_dir": str(bl.VAL_SEEN_ROOT / algo),
            "model_name": s.get("model_name") or f"{bl.LABEL[algo]}-NetDepth-FixedLR-C1",
            "status": "queued", "attempts": 0, "gpu": None, "pid": None,
            "created_at": bl.now_bjt(),
        })
    state["valseen_initialized"] = True
    state["valseen_n_jobs"] = len([k for k in jobs if k.startswith("val_seen:")])
    rec(f"VALSEEN queue initialized jobs={state['valseen_n_jobs']} (4 expected) from C1 manifest")
    return True


def own_eval_procs_for(out_dir):
    out = []
    for p in bl.own_processes(("bl_eval_worker.py",)):
        if str(out_dir) in p["cmd"]:
            out.append(p)
    return sorted(out, key=lambda x: x["pid"])


def eval_proc_gpu(pid):
    g = proc_env_gpu(pid)
    return int(g) if g is not None and str(g).isdigit() else None


def eval_job_count(out_dir):
    jp = Path(out_dir) / "journal.jsonl"
    return bl.count_lines(jp)


def launch_eval_job(job, gpu, state):
    out = Path(job["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    cmd = [bl.PY, "-I", str(HERE / "bl_eval_worker.py"),
           "--split", job["split"], "--algorithm", job["algorithm"],
           "--episode", str(job["episode"]), "--checkpoint", str(job["checkpoint_path"]),
           "--checkpoint-sha256", job["checkpoint_sha256"], "--out", str(out),
           "--device", "cuda", "--seed", "42"]
    logp = LOGS / f"eval_{job['split']}_{job['algorithm']}_ep{job['episode']}.log"
    with open(logp, "a", encoding="utf-8") as f:
        f.write(f"\n===== [{bl.now_bjt()}] BASELINE-FINAL OPS LAUNCH EVAL {job['job_id']} gpu={gpu} "
                f"attempt={int(job.get('attempts',0))+1} cmd={' '.join(cmd)} =====\n")
    lf = open(logp, "ab")
    p = subprocess.Popen(cmd, cwd=str(bl.REPO), env=base_env(gpu), stdout=lf, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    lf.close()
    job.update({"status": "running", "pid": int(p.pid), "gpu": int(gpu),
                "attempts": int(job.get("attempts", 0)) + 1,
                "last_launch_at": bl.now_bjt(), "last_launch_epoch": time.time(),
                "started_at": job.get("started_at") or bl.now_bjt()})
    job.pop("last_error", None)
    rec(f"LAUNCH_EVAL {job['job_id']} pid={p.pid} gpu={gpu} attempt={job['attempts']} ckpt={Path(job['checkpoint_path']).name}")
    return int(p.pid)


def handle_eval_exit(job, state):
    out = Path(job["out_dir"])
    rows = eval_job_count(out)
    exp = eval_job_expected(job["split"])
    if (out / "DONE").exists() and rows == exp:
        comp = bl.read_json(out / "complete.json", {}) or {}
        if comp.get("audit_pass"):
            job.update({"status": "done", "pid": None, "done_at": bl.now_bjt(),
                        "finished_epoch": time.time(), "completed_tasks": rows,
                        "metrics_summary": {k: (comp.get("metrics") or {}).get(k) for k in
                                            ("avg_reward", "sr", "success_avg_single_step_latency_ms",
                                             "success_avg_cumulative_latency_ms", "swse")}})
            rec(f"EVAL_DONE {job['job_id']} verified rows={rows} avg_reward={(comp.get('metrics') or {}).get('avg_reward')}")
            return True
    logp = LOGS / f"eval_{job['split']}_{job['algorithm']}_ep{job['episode']}.log"
    tail = "\n".join(bl.tail_lines(logp, 30))
    reasons = []
    if "CUDA out of memory" in tail or "OutOfMemoryError" in tail:
        reasons.append("cuda_oom")
    if "checkpoint validation failed" in tail:
        reasons.append("checkpoint_validation_failed")
    if "Traceback (most recent call last)" in tail:
        reasons.append("traceback")
    if not reasons:
        reasons.append("process_exited_without_done")
    diag = {"time": bl.now_bjt(), "job_id": job["job_id"], "reasons": reasons, "rows": rows,
            "log_tail": tail[-4000:], "job": job}
    dd = OPS / "diagnostics"; dd.mkdir(parents=True, exist_ok=True)
    safe = job["job_id"].replace(":", "_")
    bl.write_json_atomic(dd / f"eval_{safe}_exit_{bl.now_bjt_compact()}.json", diag)
    if int(job.get("attempts", 0)) >= MAX_ATTEMPTS:
        job.update({"status": "blocked_error", "pid": None, "last_error": reasons, "last_error_at": bl.now_bjt()})
        rec(f"EVAL_BLOCKED {job['job_id']} reasons={reasons} attempts={job.get('attempts')} rows={rows}")
        return True
    job.update({"status": "waiting_retry", "pid": None, "last_error": reasons,
                "last_error_at": bl.now_bjt(), "completed_tasks": rows})
    rec(f"EVAL_EXIT {job['job_id']} reasons={reasons} rows={rows}/{exp}; queued strict resume from journal (attempt {job.get('attempts')})")
    return True


def refresh_eval_jobs(state, snap=None):
    changed = False
    jobs = state.get("eval_jobs") or {}
    for key, job in jobs.items():
        out = Path(job["out_dir"])
        exp = eval_job_expected(job["split"])
        rows = eval_job_count(out)
        if (out / "DONE").exists() and rows == exp:
            comp = bl.read_json(out / "complete.json", {}) or {}
            if comp.get("audit_pass"):
                if job.get("status") != "done":
                    job.update({"status": "done", "pid": None, "done_at": job.get("done_at") or bl.now_bjt(),
                                "finished_epoch": job.get("finished_epoch") or time.time(),
                                "completed_tasks": rows,
                                "metrics_summary": {k: (comp.get("metrics") or {}).get(k) for k in
                                                    ("avg_reward", "sr", "success_avg_single_step_latency_ms",
                                                     "success_avg_cumulative_latency_ms", "swse")}})
                    rec(f"EVAL_DONE {key} verified rows={rows} avg_reward={(comp.get('metrics') or {}).get('avg_reward')}")
                changed = True
                continue
        procs = own_eval_procs_for(job["out_dir"])
        if len(procs) > 1:
            rec(f"ANOMALY duplicate own eval procs for {key}: {[p['pid'] for p in procs]}")
        if procs:
            p0 = procs[0]
            if job.get("pid") != p0["pid"] or job.get("status") != "running":
                job.update({"status": "running", "pid": p0["pid"], "gpu": eval_proc_gpu(p0["pid"]),
                            "adopted_at": bl.now_bjt()})
                changed = True
                log(f"ADOPT_EVAL {key} pid={p0['pid']} gpu={job.get('gpu')}")
            job["completed_tasks"] = rows
        else:
            job["completed_tasks"] = rows
            if job.get("status") == "running":
                handle_eval_exit(job, state); changed = True
    if changed:
        save_state(state)
    return changed


def launch_eval_available(state, snap):
    jobs = state.get("eval_jobs") or {}
    if not jobs:
        return False
    # Gate: Val-Seen only after C1_DONE; Dev-300 only before C1.
    c1_done = bool(state.get("c1_done"))
    candidates = []
    for key, job in jobs.items():
        if job.get("status") not in ("queued", "waiting_gpu", "waiting_retry"):
            continue
        if job["split"] == "val_seen" and not c1_done:
            continue
        if job["split"] == "dev300" and c1_done:
            # all dev300 must be done before C1; any leftover would be anomaly, still allow
            pass
        if int(job.get("attempts", 0)) >= MAX_ATTEMPTS:
            job.update({"status": "blocked_error", "last_error": "max_attempts", "last_error_at": bl.now_bjt()})
            continue
        candidates.append(job)
    if not candidates:
        return False
    # priority: dev300 queued order as inserted; valseen by algo order
    order_key = lambda j: (0 if j["split"] == "dev300" else 1, bl.ALGO_ORDER.index(j["algorithm"]), int(j["episode"]))
    candidates.sort(key=order_key)
    own_counts = own_counts_by_gpu(snap)
    running = sum(1 for j in jobs.values() if j.get("status") == "running")
    free_override = None
    launched = False
    for job in candidates:
        if running >= MAX_CONCURRENT:
            break
        t = {"preferred_gpu": None}
        sel = select_gpu(snap, own_counts, task=t, free_override=free_override,
                         required=EVAL_FREE, est=EVAL_EST, reserve=RESERVE)
        if sel is None:
            job.update({"status": "waiting_gpu", "last_resource_check": bl.now_bjt()})
            continue
        gi, free = sel
        pid = launch_eval_job(job, gi, state)
        if pid:
            own_counts[gi] = own_counts.get(gi, 0) + 1
            running += 1
            launched = True
            if free_override is None:
                free_override = {int(g["index"]): float(g.get("mem_free_mib") or 0) for g in snap.get("gpus", [])}
            free_override[gi] = max(0.0, free - EVAL_EST)
            save_state(state)
    return launched


def run_c1_if_ready(state):
    if state.get("c1_done"):
        return False
    jobs = state.get("eval_jobs") or {}
    dev_jobs = [j for j in jobs.values() if j["split"] == "dev300"]
    if not dev_jobs or not all(j.get("status") == "done" for j in dev_jobs):
        return False
    if not (HERE / "bl_c1.py").exists():
        state["c1_wait_reason"] = "bl_c1.py missing"
        return False
    logf = LOGS / "c1_selection.log"
    with open(logf, "a", encoding="utf-8") as f:
        f.write(f"\n===== [{bl.now_bjt()}] OPS run bl_c1.py =====\n")
    try:
        r = subprocess.run([bl.PY, "-I", str(HERE / "bl_c1.py")], cwd=str(bl.ROOT),
                           capture_output=True, text=True, timeout=600)
        with open(logf, "a", encoding="utf-8") as f:
            f.write(r.stdout[-8000:] + "\nSTDERR:\n" + r.stderr[-4000:] + f"\nRC={r.returncode}\n")
        if r.returncode == 0 and (bl.ROOT / "checkpoint_selection_manifest.json").exists():
            state["c1_done"] = True
            state["c1_done_at"] = bl.now_bjt()
            rec("C1 selection done (44 candidates -> 4 selected; manifest written)")
            return True
        state["c1_error"] = (r.stderr or r.stdout)[-1000:]
        rec(f"C1 selection failed rc={r.returncode}: {state['c1_error'][:300]}")
    except Exception as e:
        state["c1_error"] = f"{type(e).__name__}: {e}"
        rec(f"C1 selection exception: {state['c1_error']}")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=CHECK_INTERVAL)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    bl.ensure_dirs()
    OPS.mkdir(parents=True, exist_ok=True)
    lf = open(LOCK_P, "w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER BASELINE-FINAL OPS HOLDS LOCK", flush=True)
        return 3
    PID_P.write_text(str(os.getpid()) + "\n")
    state = read_state()
    state.setdefault("started_epoch", time.time())
    state["ops_started_at"] = bl.now_bjt()
    save_state(state)
    log(f"OPS START pid={os.getpid()} phase=train4 strict_resume_5000_6000")
    last_hb = 0.0
    while True:
        if (OPS / "STOP_OPS").exists():
            rec("STOP_OPS detected; scheduler exiting (training processes not killed)")
            break
        state, snap = adopt_and_refresh_train(state)
        launch_train_available(state, snap)
        all_train = all(state["tasks"][t["id"]].get("status") == "done" for t in bl.TASKS) or \
                    all((Path(t["run_dir"]) / "DONE").exists() and bl.count_lines(Path(t["run_dir"]) / "history.jsonl") == 6000 for t in bl.TASKS)
        if all_train:
            state["all_train_done"] = True
            if not (OPS / "ALL_TRAIN_DONE.json").exists():
                bl.write_json_atomic(OPS / "ALL_TRAIN_DONE.json", {
                    "time": bl.now_bjt(), "epoch": time.time(),
                    "tasks": {t["algorithm"]: {"task_name": t["task_name"],
                                               "history_rows": bl.count_lines(Path(t["run_dir"]) / "history.jsonl"),
                                               "run_dir": t["run_dir"]} for t in bl.TASKS},
                    "total_episodes": 4 * 6000, "new_episodes": 4 * 1000})
                rec("ALL_TRAIN_DONE verified 4 algorithms x 6000 episodes")
            if not state.get("train_done_logged"):
                state["train_done_logged"] = True
                rec("Train phase complete; entering Dev-300 C1 evaluation phase")
            # Dev-300 -> C1 -> Val-Seen scheduling
            if not state.get("dev300_initialized"):
                init_dev300_jobs(state)
            refresh_eval_jobs(state, snap)
            run_c1_if_ready(state)
            if state.get("c1_done"):
                init_valseen_jobs(state)
            launch_eval_available(state, snap)
            # Refresh again to record immediate state; check completion gates
            dev_jobs = [j for j in (state.get("eval_jobs") or {}).values() if j["split"] == "dev300"]
            vs_jobs = [j for j in (state.get("eval_jobs") or {}).values() if j["split"] == "val_seen"]
            if dev_jobs and len(dev_jobs) == 44 and all(j.get("status") == "done" for j in dev_jobs):
                state["dev300_all_done"] = True
            if vs_jobs and len(vs_jobs) == 4 and all(j.get("status") == "done" for j in vs_jobs):
                if not (OPS / "ALL_EVAL_DONE.json").exists():
                    bl.write_json_atomic(OPS / "ALL_EVAL_DONE.json", {
                        "time": bl.now_bjt(), "epoch": time.time(),
                        "dev300_jobs_done": len(dev_jobs), "val_seen_jobs_done": len(vs_jobs),
                        "dev300_tasks": 44 * 300, "val_seen_tasks": 4 * 2498,
                        "val_seen_jobs": {j["algorithm"]: {
                            "episode": j["episode"], "checkpoint_path": j["checkpoint_path"],
                            "checkpoint_sha256": j["checkpoint_sha256"], "out_dir": j["out_dir"],
                            "metrics_summary": j.get("metrics_summary")} for j in vs_jobs}})
                    rec("ALL_EVAL_DONE verified Dev-300 44x300 and Val-Seen 4x2498")
                state["status"] = "all_eval_done"
            elif vs_jobs and any(j.get("status") in ("running", "queued", "waiting_gpu", "waiting_retry") for j in vs_jobs):
                state["status"] = "val_seen_running"
            elif state.get("c1_done"):
                state["status"] = "c1_done_val_seen_queued"
            else:
                state["status"] = "dev300_running"
        else:
            state["status"] = "training"
        now = time.time()
        if now - last_hb > 10:
            gpus = []
            for g in snap.get("gpus", []):
                gpus.append({"index": g["index"], "util_pct": g.get("util_pct"),
                             "mem_used_mib": g.get("mem_used_mib"), "mem_free_mib": g.get("mem_free_mib")})
            bl.write_json_atomic(HB_P, {"time": bl.now_bjt(), "epoch": now, "pid": os.getpid(),
                                        "status": state.get("status"), "gpus": gpus,
                                        "tasks": state.get("tasks"), "eval_jobs": state.get("eval_jobs")})
            last_hb = now
        save_state(state)
        if args.once:
            break
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
