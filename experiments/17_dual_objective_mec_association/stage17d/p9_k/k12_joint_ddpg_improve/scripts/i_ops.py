#!/usr/bin/env python3
"""Independent GPU-safe scheduler/ops for K12-Joint-DDPG-Improve (DDPG-C, DDPG-D).

- Launches C and D as independent processes as soon as a GPU has sustained safe free memory.
- Never waits for H3/other experiments, never touches other processes, never alters hyperparameters.
- Detects DONE from DONE file + 6000 history rows; auto-resumes its own crashed process from the latest valid checkpoint.
"""
from __future__ import annotations
import argparse, fcntl, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import j_common as jc
from datetime import datetime as _dt

STATE_PATH = jc.OPS / "ops_state.json"; HEARTBEAT = jc.OPS / "heartbeat.json"; LOCK_PATH = jc.OPS / "ops.lock"
LOG_PATH = jc.SERVER_LOG / "ops.log"
SCHED = jc.CONFIG["scheduler"]
INTERVAL = float(SCHED.get("resource_check_interval_sec", 10))
PRELAUNCH = float(SCHED.get("prelaunch_free_mib_required", 14000))
SUSTAINED = int(SCHED.get("sustained_checks", 3))
MAX_PER_GPU = int(SCHED.get("max_per_gpu", 1))
MAX_WORKERS = int(SCHED.get("max_workers", 2))
PRIORITY = list(SCHED.get("priority", ["ddpg_c", "ddpg_d"]))
PREFERRED = SCHED.get("preferred_gpu", {}) or {}
WAIT_LOG_INT = float(SCHED.get("wait_log_interval_sec", 300))


def log(msg): jc.log_line(LOG_PATH, msg)


def init_state():
    st = jc.read_json(STATE_PATH, None)
    if isinstance(st, dict) and isinstance(st.get("jobs"), dict):
        return st
    st = {"experiment": jc.EXP, "time": jc.now_bjt(), "started": jc.now_bjt(), "stage": "training", "jobs": {}, "events": [], "alerts": [],
          "gpu_ok_counts": {}, "waiting_logged_epoch": 0.0, "waiting_since": None}
    for algo in jc.GROUPS:
        cfg = jc.CONFIG["algorithms"][algo]
        st["jobs"][algo] = {"algorithm": algo, "variant": cfg["variant"].lower(), "task_name": cfg["task_name"], "job_id": f"K12-Improve-{cfg['variant']}",
                            "run_dir": cfg["run_dir"], "log_path": str(jc.SERVER_LOG / f"train_{algo}.log"),
                            "status": "pending", "pid": None, "gpu": None, "attempts": 0, "restart_count": 0,
                            "started": None, "started_epoch": None, "completed_at": None, "last_progress_epoch": None,
                            "last_update": jc.now_bjt(), "last_episode": 0, "last_error": None, "progress": {}, "not_before_epoch": 0.0}
    return st


def add_event(st, msg, alert=False):
    st.setdefault("events", []).append({"time": jc.now_bjt(), "msg": msg})
    st["events"] = st["events"][-2000:]
    log(msg)
    if alert:
        st.setdefault("alerts", []).append({"time": jc.now_bjt(), "msg": msg})
        st["alerts"] = st["alerts"][-200:]


def tail_text(path, n=30, max_bytes=16000):
    try:
        p = Path(path)
        with open(p, "rb") as f:
            f.seek(max(0, p.stat().st_size - max_bytes)); txt = f.read().decode("utf-8", "replace")
        return "\n".join(txt.splitlines()[-n:])
    except Exception: return ""


def job_progress(job):
    rd = Path(job["run_dir"]); out = {}
    try:
        hp = rd / "history.jsonl"
        if hp.exists():
            out["history_bytes"] = hp.stat().st_size
            rows = jc.tail_jsonl(hp, n=2, max_bytes=500000)
            if rows:
                r = rows[-1]
                out.update({"episode": int(r.get("episode", 0) or 0), "global_step": int(r.get("global_step", 0) or 0),
                            "updates": int(r.get("updates", 0) or 0), "last_task_id": r.get("task_id"),
                            "last_reward": r.get("actual_episode_reward"), "last_success": r.get("success"),
                            "throughput_ep_per_min": r.get("throughput_ep_per_min"), "cumulative_elapsed_sec": r.get("cumulative_elapsed_sec")})
        dp = rd / "DONE"
        if dp.exists():
            try: out["DONE"] = json.loads(dp.read_text())
            except Exception: out["DONE"] = True
        out["checkpoints"] = sorted([p.name for p in rd.glob("stage_*.pt")])
        out["last_pt"] = bool((rd / "last.pt").exists())
    except Exception as e:
        out["progress_error"] = f"{type(e).__name__}: {e}"
    return out


def valid_ckpt(path):
    try:
        p = Path(path)
        return p.exists() and p.stat().st_size > 1_000_000 and zipfile.is_zipfile(p)
    except Exception: return False


def latest_checkpoint(rd):
    rd = Path(rd); cand = []
    lp = rd / "last.pt"
    if valid_ckpt(lp): cand.append((10**9, lp))
    for p in rd.glob("stage_*.pt"):
        try: ep = int(p.stem.split("_")[1]); cand.append((ep, p))
        except Exception: continue
    cand = [x for x in cand if valid_ckpt(x[1])]
    if not cand: return None
    ep, p = max(cand, key=lambda x: (x[0], x[1].name == "last.pt"))
    return str(p)


def launch_job(st, algo, gpu_idx):
    job = st["jobs"][algo]; cfg = jc.CONFIG["algorithms"][algo]; rd = Path(job["run_dir"])
    job["attempts"] = int(job.get("attempts", 0)) + 1
    resume = None
    if (rd / "history.jsonl").exists():
        resume = latest_checkpoint(rd)
        if resume is None:
            msg = f"ALERT {algo} history exists but no valid checkpoint for resume; cannot fresh restart safely: {rd}"
            add_event(st, msg, alert=True); job["last_error"] = msg; job["status"] = "error"; job["not_before_epoch"] = time.time() + 60
            return False
    cmd = [jc.PY, "-I", "-u", str(HERE / "j_train.py"), "--algorithm", algo, "--variant", job["variant"],
           "--episodes", "6000", "--seed", "42", "--device", f"cuda:{int(gpu_idx)}", "--out", str(rd), "--save-every", "100"]
    if resume: cmd += ["--resume", resume]
    logp = Path(job["log_path"]); logp.parent.mkdir(parents=True, exist_ok=True)
    lf = open(logp, "a", encoding="utf-8")
    env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(jc.ROOT), env=env, start_new_session=True)
    job.update({"status": "running", "pid": p.pid, "gpu": int(gpu_idx), "started": jc.now_bjt(), "started_epoch": time.time(),
                "last_progress_epoch": time.time(), "last_update": jc.now_bjt(), "last_error": None, "resume_checkpoint": resume,
                "command": " ".join(cmd)})
    if int(job.get("attempts", 0)) > 1 or resume:
        jc.append_recovery(f"## {jc.now_bjt()} K12-Joint-DDPG-Improve recovery: own {algo} relaunched by i_ops from checkpoint\n- resume={resume}; attempt={job['attempts']}; gpu=cuda:{gpu_idx}; pid={p.pid}. Formal hyperparameters unchanged; no other process touched.")
    add_event(st, f"LAUNCHED {algo} pid={p.pid} gpu=cuda:{gpu_idx} attempt={job['attempts']} resume={resume} cmd={' '.join(cmd)}")
    return True


def step_once(st):
    gpus_snap = jc.get_gpu_snapshot(); gpu_map = {g["index"]: g for g in gpus_snap}
    nowt = time.time()
    # update jobs
    for algo in jc.GROUPS:
        job = st["jobs"][algo]; rd = Path(job["run_dir"]); hp = rd / "history.jsonl"
        rows_n = jc.count_lines(hp) if hp.exists() else 0
        if (rd / "DONE").exists() and rows_n >= 6000:
            if job.get("status") != "completed":
                job["status"] = "completed"; job["completed_at"] = jc.now_bjt(); job["pid"] = None; job["last_episode"] = 6000
                add_event(st, f"{algo} COMPLETED: DONE exists, history rows={rows_n}")
            job["progress"] = job_progress(job); job["last_update"] = jc.now_bjt()
            continue
        if job.get("status") == "running":
            alive = jc.pid_alive(job.get("pid"), marker="j_train.py")
            prog = job_progress(job); job["progress"] = prog
            ep = int(prog.get("episode", 0) or 0)
            if alive:
                if ep > int(job.get("last_episode", 0) or 0) or float(prog.get("history_bytes", 0) or 0) != float(job.get("last_history_bytes", 0) or 0):
                    job["last_progress_epoch"] = nowt; job["last_episode"] = ep
                    job["last_history_bytes"] = prog.get("history_bytes")
                job["last_update"] = jc.now_bjt()
            else:
                # crashed before DONE
                job["status"] = "retry"; job["pid"] = None; job["not_before_epoch"] = nowt + 20.0
                job["restart_count"] = int(job.get("restart_count", 0)) + 1
                job["last_error"] = f"process not alive without DONE (last_ep={ep}); tail: {tail_text(job['log_path'], 20)}"
                msg = f"ALERT {algo} process not alive without DONE (last_ep={ep}); restart #{job['restart_count']} will resume latest valid checkpoint; tail: {tail_text(job['log_path'], 12)}"
                add_event(st, msg, alert=True)
                jc.append_recovery(f"## {jc.now_bjt()} K12-Joint-DDPG-Improve anomaly: {algo} process exited before DONE\n- last_ep={ep}, rows={rows_n}; latest_valid_ckpt={latest_checkpoint(rd)}; auto-restart scheduled from latest valid checkpoint; hyperparameters unchanged.")
                continue
        job["last_update"] = jc.now_bjt()
    # launch pending/retry jobs
    running = [j for j in st["jobs"].values() if j.get("status") == "running" and jc.pid_alive(j.get("pid"), marker="j_train.py")]
    own_by_gpu = {}
    for j in running: own_by_gpu[int(j["gpu"])] = own_by_gpu.get(int(j["gpu"]), 0) + 1
    # sustained free counts
    ok_counts = {}
    for gi, g in gpu_map.items():
        free = float(g.get("memory_free_mib") or 0.0)
        prev = int((st.get("gpu_ok_counts") or {}).get(str(gi), 0) or 0)
        cnt = prev + 1 if free >= PRELAUNCH else 0
        ok_counts[str(gi)] = cnt
    st["gpu_ok_counts"] = ok_counts
    eligible = [gi for gi in sorted(gpu_map.keys()) if ok_counts.get(str(gi), 0) >= SUSTAINED and own_by_gpu.get(gi, 0) < MAX_PER_GPU]
    pending = []
    for algo in PRIORITY:
        j = st["jobs"].get(algo, {})
        if j.get("status") in ("pending", "retry", "error") and float(j.get("not_before_epoch", 0) or 0) <= nowt and jc.pid_alive(j.get("pid")) is False:
            pending.append(algo)
    if pending and eligible and len(running) < MAX_WORKERS:
        for algo in list(pending):
            if len(running) >= MAX_WORKERS or not eligible: break
            j = st["jobs"][algo]; pref = PREFERRED.get(algo)
            gi = pref if (pref in eligible) else max(eligible, key=lambda x: float(gpu_map[x].get("memory_free_mib") or 0))
            if own_by_gpu.get(gi, 0) >= MAX_PER_GPU: continue
            if launch_job(st, algo, gi):
                running.append(st["jobs"][algo]); own_by_gpu[gi] = own_by_gpu.get(gi, 0) + 1; eligible.remove(gi)
        st["waiting_since"] = None
    elif pending:
        if nowt - float(st.get("waiting_logged_epoch", 0) or 0) >= WAIT_LOG_INT:
            st["waiting_logged_epoch"] = nowt
            if not st.get("waiting_since"): st["waiting_since"] = jc.now_bjt()
            free = {str(gi): gpu_map[gi].get("memory_free_mib") for gi in gpu_map}
            add_event(st, f"WAITING_GPU pending={pending} free_mib={free} required_per_gpu={PRELAUNCH} sustained={SUSTAINED} ok_counts={ok_counts}")
    else:
        st["waiting_since"] = None
    # stage
    if all(j.get("status") == "completed" for j in st["jobs"].values()):
        if st.get("stage") != "pipeline_done":
            st["stage"] = "pipeline_done"
            add_event(st, "All DDPG-C/DDPG-D 6000/6000 training completed; pipeline_done=True")
            done_obj = {"time": jc.now_bjt(), "experiment": jc.EXP, "stage": "training_completed",
                        "jobs": {a: {"status": st["jobs"][a].get("status"), "task_name": st["jobs"][a].get("task_name"),
                                     "run_dir": st["jobs"][a].get("run_dir"), "last_episode": st["jobs"][a].get("last_episode"),
                                     "progress": st["jobs"][a].get("progress", {})} for a in jc.GROUPS}}
            jc.write_json_atomic(jc.OPS / "PIPELINE_DONE.json", done_obj)
    else:
        st["stage"] = "training"
    st["time"] = jc.now_bjt()
    return st


def write_state(st):
    try:
        now_dt = _dt.strptime(jc.now_bjt(), "%Y-%m-%d %H:%M:%S"); keep = []
        for a in (st.get("alerts") or []):
            try:
                at = _dt.strptime(str(a.get("time", "")), "%Y-%m-%d %H:%M:%S")
                if (now_dt - at).total_seconds() <= 1800: keep.append(a)
            except Exception: keep.append(a)
        st["alerts"] = keep[-100:]
    except Exception: pass
    jc.write_json_atomic(STATE_PATH, st)
    jc.write_json_atomic(HEARTBEAT, {"pid": os.getpid(), "timestamp": time.time(), "time": jc.now_bjt(), "stage": st.get("stage"),
                                     "pipeline_done": st.get("stage") == "pipeline_done"})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=float, default=INTERVAL); ap.add_argument("--once", action="store_true"); args = ap.parse_args()
    jc.ensure_dirs(); lockf = open(LOCK_PATH, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another i_ops holds lock", flush=True); return 3
    st = init_state(); log(f"i_ops started pid={os.getpid()} interval={args.interval}s prelaunch_free={PRELAUNCH}MiB sustained={SUSTAINED} max_per_gpu={MAX_PER_GPU} max_workers={MAX_WORKERS}")
    if args.once:
        st = step_once(st); write_state(st); print(json.dumps({"stage": st.get("stage"), "jobs": {k: {"status": v.get("status"), "pid": v.get("pid"), "gpu": v.get("gpu"), "ep": (v.get("progress") or {}).get("episode")} for k, v in st["jobs"].items()}}, ensure_ascii=False, indent=1)); return 0
    while True:
        try:
            if (jc.OPS / "STOP_OPS").exists():
                log("STOP_OPS found; exiting cleanly"); break
            st = step_once(st); write_state(st)
        except Exception as e:
            log(f"ops loop error: {type(e).__name__}: {e}")
            try:
                st.setdefault("alerts", []).append({"time": jc.now_bjt(), "msg": f"ops loop error {e}"}); write_state(st)
            except Exception: pass
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
