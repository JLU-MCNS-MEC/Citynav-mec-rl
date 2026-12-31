#!/usr/bin/env python3
"""K12-Joint-E memory-aware scheduler with strict K12-Joint-D priority and cooperative yield.

- Four independent fresh runs: SAC-Hybrid, DDQN-Branch (4000 ep), DDPG-A, DDPG-B (6000 ep).
- Launch priority: sac_hybrid > ddqn_branch > ddpg_a > ddpg_b.
- Never launches until PRE-TRAIN validation passed.
- K12-Joint-D priority: while D has any pending/retry job, missing Val-Seen jobs, incomplete dev300 set,
  a dead D worker, or stale D ops heartbeat with remaining work, E sets OPS/E_YIELD_FOR_D and does not
  launch; running E workers yield only at complete episode boundaries (exit 77, last.pt saved), then
  resume from last.pt after D is clear.
- Memory check uses nvidia-smi free memory, own running E workers, loading reservation, safety margin.
- Only own E scripts/state touched. Logs at SERVER_LOG; state at OPS/ops_state.json.
"""
from __future__ import annotations
import argparse, fcntl, json, math, os, signal, subprocess, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc

D_OPS_STATE = Path("/data/citynav_mec/runs/p9_k/k12_joint_d/ops/ops_state.json")
D_OPS_HEARTBEAT = Path("/data/citynav_mec/runs/p9_k/k12_joint_d/ops/heartbeat.json")
D_ROOT = Path("/data/citynav_mec/runs/p9_k/k12_joint_d")
PRIORITY = ["sac_hybrid", "ddqn_branch", "ddpg_a", "ddpg_b"]
LABEL = {"sac_hybrid": "SAC-Hybrid", "ddqn_branch": "DDQN-Branch", "ddpg_a": "DDPG-A", "ddpg_b": "DDPG-B"}
YIELD_FLAG = jc.OPS / "E_YIELD_FOR_D"
STATE_PATH = jc.OPS / "ops_state.json"
HEARTBEAT = jc.OPS / "heartbeat.json"
LOCK_PATH = jc.OPS / "ops.lock"
LOG_PATH = jc.SERVER_LOG / "ops.log"


def now(): return jc.now_bjt()
def ensure_dirs():
    for p in (jc.OPS, jc.SERVER_LOG, jc.SMOKE_ROOT, jc.RUNS_ROOT): p.mkdir(parents=True, exist_ok=True)


def log(msg):
    line = f"{now()} {msg}"
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f: f.write(line + "\n")
    except Exception: pass
    print(line, flush=True)


def append_recovery(text):
    try:
        p = ROOT / "RECOVERY_LOG.md"
        if p.exists():
            with open(p, "a", encoding="utf-8") as f:
                f.write("\n" + text.rstrip() + "\n")
    except Exception:
        pass


def pid_alive(pid):
    try:
        return pid is not None and int(pid) > 0 and Path(f"/proc/{int(pid)}").exists()
    except Exception:
        return False


def gpu_snapshot():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        out = []
        for ln in q.splitlines():
            if not ln.strip(): continue
            p = [x.strip() for x in ln.split(",")]
            out.append({"index": int(p[0]), "name": p[1], "memory_total_mib": float(p[2]), "memory_used_mib": float(p[3]),
                        "memory_free_mib": float(p[4]), "utilization_pct": float(p[5])})
        return out
    except Exception:
        return []


def d_priority_status(state):
    """Return dict describing whether K12-Joint-D needs/deserves exclusive launch priority."""
    st = jc.read_json(D_OPS_STATE, None)
    hb = jc.read_json(D_OPS_HEARTBEAT, None) or {}
    out = {"state_readable": st is not None, "d_ops_alive": pid_alive(hb.get("pid")), "time": now()}
    if not isinstance(st, dict):
        # D directory exists or not: conservative if D work may exist
        out.update({"needs_gpu": bool(D_ROOT.exists()), "reason": "D state missing while D root exists" if D_ROOT.exists() else "D absent"})
        return out
    jobs = st.get("jobs", {}) or {}
    statuses = Counter(str(v.get("status")) for v in jobs.values())
    dev_jobs = [v for v in jobs.values() if v.get("kind") == "dev300"]
    val_jobs = [v for v in jobs.values() if v.get("kind") == "val_seen"]
    dev_completed = sum(1 for v in dev_jobs if v.get("status") == "completed")
    val_completed = sum(1 for v in val_jobs if v.get("status") == "completed")
    pending = [k for k, v in jobs.items() if v.get("status") not in ("running", "completed")]
    dead_running = []
    for k, v in jobs.items():
        if v.get("status") == "running" and not pid_alive(v.get("pid")):
            dead_running.append(k)
    prog = st.get("progress") or {}
    total_tasks = int(prog.get("total_tasks", 12894) or 12894)
    total_completed = int(prog.get("total_tasks_completed", 0) or 0)
    pipeline_done = bool(st.get("pipeline_done")) or (dev_completed >= 18 and val_completed >= 3)
    needs = False; reasons = []
    if pipeline_done:
        needs = False; reasons.append("D pipeline done")
    elif not out["d_ops_alive"]:
        needs = True; reasons.append("D ops heartbeat process not alive with remaining work")
    else:
        if dev_completed < 18: needs = True; reasons.append(f"D dev jobs {dev_completed}/18")
        if len(val_jobs) < 3: needs = True; reasons.append(f"D val jobs created {len(val_jobs)}/3")
        if pending: needs = True; reasons.append(f"D pending/retry jobs {len(pending)}")
        if dead_running: needs = True; reasons.append(f"D running workers not alive {dead_running[:3]}")
        if total_completed < total_tasks and not (dev_completed >= 18 and len(val_jobs) >= 3 and not pending):
            # still allow only when all D remaining jobs are running/completed and no launch needed
            if pending or len(val_jobs) < 3: needs = True
    # When all 3 val jobs exist and have been launched (status running/completed) and no pending:
    # D has no further launches unless a worker dies; needs_gpu False so E may use spare headroom.
    if not needs and not pipeline_done:
        running_val = sum(1 for v in val_jobs if v.get("status") == "running")
        completed_val = sum(1 for v in val_jobs if v.get("status") == "completed")
        if dev_completed >= 18 and len(val_jobs) >= 3 and sum(1 for v in val_jobs if v.get("status") in ("running", "completed")) >= 3 and not pending and not dead_running:
            reasons.append(f"D in final Val-Seen phase: dev 18/18, val running={running_val} completed={completed_val}, pending=0; no D launch needed")
        else:
            needs = True; reasons.append("D launch state not final-phase safe")
    out.update({"needs_gpu": bool(needs), "reason": "; ".join(reasons), "dev_completed": dev_completed,
                "val_created": len(val_jobs), "val_completed": val_completed, "pending": pending,
                "dead_running": dead_running, "status_counts": dict(statuses), "pipeline_done": pipeline_done,
                "d_progress": {k: prog.get(k) for k in ("dev300_completed_jobs", "dev300_tasks_completed", "val_seen_completed_jobs", "val_seen_tasks_completed", "total_tasks_completed", "total_tasks")}})
    return out


def read_tail_jsonl(path, max_bytes=200000):
    try:
        p = Path(path)
        if not p.exists(): return None
        sz = p.stat().st_size
        with open(p, "rb") as f:
            f.seek(max(0, sz - max_bytes))
            data = f.read().decode("utf-8", "replace").splitlines()
        for ln in reversed(data):
            ln = ln.strip()
            if not ln: continue
            try: return json.loads(ln)
            except Exception: continue
    except Exception: return None
    return None


def job_progress(job):
    rd = Path(job["run_dir"])
    done_p = rd / "DONE"; yp = rd / "yield_state.json"
    out = {}
    if done_p.exists():
        d = jc.read_json(done_p, {}) or {}
        out["done_file"] = d; out["episode"] = int(d.get("episode", out.get("episode", 0)) or 0)
        out["updates"] = int(d.get("updates", out.get("updates", 0)) or 0)
    if yp.exists():
        y = jc.read_json(yp, {}) or {}
        out["yield_state"] = y
        if y.get("episode") is not None: out["episode"] = int(y.get("episode"))
        if y.get("updates") is not None: out["updates"] = int(y.get("updates"))
    row = read_tail_jsonl(rd / "history.jsonl")
    if row:
        out["last_history_time"] = row.get("time") or row.get("timestamp")
        out["time_bjt"] = row.get("time_bjt")
        out["episode_latest"] = int(row.get("episode", out.get("episode", 0)) or 0)
        if out.get("episode") is None or out["episode_latest"] > out.get("episode", 0): out["episode"] = out["episode_latest"]
        if row.get("updates") is not None: out["updates"] = int(row.get("updates"))
        out["cumulative_elapsed_sec"] = row.get("cumulative_elapsed_sec")
        out["last_episode_reward"] = row.get("episode_reward")
        out["last_success"] = row.get("success")
        out["last_avg_single_step_latency_ms"] = row.get("avg_single_step_latency_ms")
    st_path = rd / "yield_state.json"
    if job.get("started_epoch") and out.get("episode"):
        el = max(time.time() - float(job["started_epoch"]), 1.0)
        out["avg_ep_per_min"] = float(out["episode"]) / el * 60.0
    return out


def tail_log(path, n=25):
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - 8000))
            lines = f.read().decode("utf-8", "replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception:
        return ""


def validation_ok():
    v = jc.read_json(jc.AUDIT / "PRETRAIN_VALIDATION.json", {}) or {}
    return bool(v.get("all_passed") and int(v.get("n_checks", 0)) == 17 and int(v.get("n_failed", 1)) == 0)


def init_state():
    st = jc.read_json(STATE_PATH, None)
    if isinstance(st, dict) and isinstance(st.get("jobs"), dict):
        # reconcile with DONE files
        for aid, j in st["jobs"].items():
            if (Path(j["run_dir"]) / "DONE").exists() and j.get("status") != "completed":
                j["status"] = "completed"; j["completed_at"] = j.get("completed_at") or now()
                j["pid"] = None; j["gpu"] = None
        return st
    st = {"experiment": jc.EXP, "time": now(), "started": now(), "jobs": {}, "events": [], "pipeline_done": False}
    for aid in PRIORITY:
        cfg = jc.CONFIG["algorithms"][aid]
        st["jobs"][aid] = {"job_id": f"K12E_{aid}", "algorithm": aid, "label": LABEL[aid], "kind": "train",
                           "run_dir": str(cfg["run_dir"]), "episodes": int(cfg["episodes"]),
                           "log_path": str(jc.SERVER_LOG / f"train_{aid}.log"),
                           "status": "pending", "pid": None, "gpu": None, "device": None,
                           "attempts": 0, "resume_count": 0, "yield_count": 0,
                           "started": None, "started_epoch": None, "completed_at": None,
                           "last_update": now(), "last_error": None, "progress": {}}
        if (Path(cfg["run_dir"]) / "DONE").exists(): st["jobs"][aid]["status"] = "completed"
    return st


def add_event(st, msg):
    st.setdefault("events", []).append({"time": now(), "msg": msg})
    st["events"] = st["events"][-500:]
    log(msg)


def choose_launch(st, gpus, dstat, sched):
    max_per_gpu = int(sched.get("max_per_gpu", 2))
    max_total = int(sched.get("max_workers", sched.get("max_own_e_workers", 4)))
    est = float(sched.get("worker_memory_estimate_mib", 8400))
    safety = float(sched.get("min_free_after_launch_mib", sched.get("min_free_mib_after_launch", 5000)))
    startup_s = float(sched.get("startup_reserve_seconds", 90))
    sustained = max(1, int(sched.get("sustained_checks", 3)))
    fhist = st.get("gpu_free_history", {}) or {}
    nowt_chk = time.time()
    running = [j for j in st["jobs"].values() if j.get("status") == "running" and pid_alive(j.get("pid"))]
    if len(running) >= max_total: return None
    own = Counter(int(j["gpu"]) for j in running if j.get("gpu") is not None)
    nowt = time.time()
    loading = Counter()
    for j in running:
        if j.get("gpu") is not None and j.get("started_epoch") and (nowt - float(j["started_epoch"])) < startup_s:
            loading[int(j["gpu"])] += 1
    # pending job by priority
    pending_jobs = [st["jobs"][a] for a in PRIORITY if st["jobs"][a].get("status") in ("pending", "yielded", "retry")
                    and nowt_chk >= float(st["jobs"][a].get("not_before_epoch", 0) or 0)]
    if not pending_jobs: return None
    job = pending_jobs[0]
    cands = []
    for g in gpus:
        gi = int(g["index"])
        if own.get(gi, 0) >= max_per_gpu: continue
        cur_free = float(g.get("memory_free_mib", 0))
        hist_g = fhist.get(str(gi), []) or []
        if len(hist_g) >= sustained:
            sustained_free = min(float(x) for x in hist_g[-sustained:])
        else:
            sustained_free = cur_free
        eff_free = sustained_free - float(loading.get(gi, 0) * est)
        if eff_free < est + safety: continue
        cands.append((own.get(gi, 0), -eff_free, float(g.get("utilization_pct", 0)), gi, g))
    if not cands: return None
    cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    return job, cands[0][3]


def launch_job(st, job, device, dstat, gpus, sched):
    aid = job["algorithm"]; rd = Path(job["run_dir"])
    rd.mkdir(parents=True, exist_ok=True)
    logp = Path(job["log_path"]); logp.parent.mkdir(parents=True, exist_ok=True)
    last_pt = rd / "last.pt"
    hist = rd / "history.jsonl"
    resumed = False; resume_from = None
    if last_pt.exists() and hist.exists():
        resumed = True; resume_from = str(last_pt)
    elif (not last_pt.exists()) and (hist.exists() or (rd / "steps.jsonl.gz").exists() or (rd / "updates.jsonl.gz").exists()):
        # crashed before first checkpoint: preserve partial evidence, do not append duplicate episodes to old history
        tag = f".failed_partial_attempt{job.get('attempts', 0)}_{int(time.time())}"
        for fn in ("history.jsonl", "steps.jsonl.gz", "updates.jsonl.gz", "offline_states.jsonl", "effective_config.json", "fresh_origin.json"):
            src = rd / fn
            if src.exists():
                try: os.replace(src, rd / (fn + tag))
                except Exception: pass
        log(f"ARCHIVED_PARTIAL {job['job_id']} tag={tag}")
    try:
        yf = jc.OPS / f"E_YIELD_{aid}"
        if yf.exists(): yf.unlink()
    except Exception: pass
    cmd = [jc.PY, "-I", str(HERE / "e_train.py"), "--algorithm", aid, "--episodes", str(int(job["episodes"])),
           "--seed", "42", "--device", f"cuda:{device}", "--out", str(rd), "--save-every", "100"]
    if resumed: cmd += ["--resume", resume_from]
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("S17C_THREADS", "4")
    job["attempts"] = int(job.get("attempts", 0)) + 1
    if resumed: job["resume_count"] = int(job.get("resume_count", 0)) + 1
    f = open(logp, "ab")
    p = subprocess.Popen(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         env=env, start_new_session=True)
    f.close()
    job["pid"] = p.pid; job["gpu"] = int(device); job["device"] = f"cuda:{int(device)}"
    job["status"] = "running"; job["started"] = now(); job["started_epoch"] = time.time()
    job["last_update"] = now(); job["last_error"] = None
    job["last_resume_from"] = resume_from if resumed else None
    add_event(st, f"LAUNCH {job['job_id']} pid={p.pid} gpu={device} attempt={job['attempts']} resumed={resumed} out={rd}")
    return p


def resume_retried_pid(st, job, code, logp):
    job["pid"] = None; job["gpu"] = None; job["last_update"] = now()
    if code == 77:
        job["status"] = "yielded"; job["yield_count"] = int(job.get("yield_count", 0)) + 1
        job["yielded_at"] = now(); job["last_error"] = None
        try:
            job["not_before_epoch"] = time.time() + float(jc.CONFIG.get("scheduler", {}).get("yield_cooldown_sec", 600))
        except Exception:
            job["not_before_epoch"] = time.time() + 600
        try:
            yf = jc.OPS / f"E_YIELD_{job['algorithm']}"
            if yf.exists(): yf.unlink()
        except Exception: pass
        add_event(st, f"YIELDED {job['job_id']} code=77 at episode boundary; last.pt saved")
        return
    DONE = Path(job["run_dir"]) / "DONE"
    if DONE.exists():
        d = jc.read_json(DONE, {}) or {}
        job["status"] = "completed"; job["completed_at"] = now(); job["last_error"] = None
        job["episode"] = d.get("episode"); job["updates"] = d.get("updates")
        add_event(st, f"JOB_COMPLETED {job['job_id']} episode={d.get('episode')} updates={d.get('updates')} gpu={job.get('gpu')}")
        return
    job["status"] = "retry"
    job["last_error"] = f"exit_code={code}; tail={tail_log(logp, 8)[-600:]}"
    job["failed_at"] = now()
    add_event(st, f"JOB_FAILED_RETRY {job['job_id']} code={code} attempt={job['attempts']} err={job['last_error'][:200]}")
    append_recovery(f"## {now()} — Auto recovery: {job['job_id']} exited abnormally (attempt {job['attempts']})\n\n"
                    f"- Exit code: {code}\n- Run dir: `{job['run_dir']}`\n- Log: `{job['log_path']}`\n"
                    f"- Error tail: `{job['last_error'][:350]}`\n- Action: scheduler will resume from `last.pt` if present after D-priority clear; no hyperparameter/reward/network changes.\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=10.0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--max-attempts", type=int, default=8)
    args = ap.parse_args()
    ensure_dirs()
    lockf = open(LOCK_PATH, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except Exception:
        print("another e_ops holds lock", flush=True); return 2
    sched = jc.CONFIG.get("scheduler", {})
    st = init_state(); st["pid"] = os.getpid(); st["interval"] = args.interval
    STALE_SEC = 45 * 60
    procs = {}
    def write_heartbeat():
        jc.write_json_atomic(HEARTBEAT, {"time": now(), "pid": os.getpid(), "timestamp": time.time()})
    write_heartbeat()
    log(f"OPS_START pid={os.getpid()} interval={args.interval} jobs={list(st['jobs'].keys())}")
    while True:
        try:
            st["time"] = now(); st["pid"] = os.getpid()
            gpus = gpu_snapshot()
            fh = st.setdefault("gpu_free_history", {})
            for g in gpus:
                arr = fh.setdefault(str(int(g["index"])), [])
                arr.append(round(float(g.get("memory_free_mib", 0)), 1))
                fh[str(int(g["index"]))] = arr[-6:]
            dstat = d_priority_status(st)
            st["d_priority"] = dstat
            st["gpus"] = gpus
            # Emergency per-worker GPU memory protection: if external/D memory leaves too little headroom
            # on a running E worker's GPU, signal that worker to yield at its next episode boundary.
            sch = sched
            em_free = float(sch.get("emergency_free_mib", 1800)); em_rec = float(sch.get("emergency_recover_free_mib", 3500))
            gfree = {int(g["index"]): float(g.get("memory_free_mib", 0)) for g in gpus}
            for aid in PRIORITY:
                j = st["jobs"][aid]
                if j.get("status") == "running" and j.get("gpu") is not None and pid_alive(j.get("pid")):
                    fr = gfree.get(int(j["gpu"]), 0.0); yf = jc.OPS / f"E_YIELD_{aid}"
                    if fr < em_free and not yf.exists():
                        jc.write_text_atomic(yf, json.dumps({"time": now(), "reason": f"GPU{j['gpu']} free {fr:.0f}MiB < {em_free:.0f}MiB"}, ensure_ascii=False) + "\n")
                        add_event(st, f"EMERGENCY_YIELD_SIGNAL {aid} gpu={j['gpu']} free={fr:.0f}MiB pid={j.get('pid')}")
                    elif yf.exists() and fr >= em_rec and j.get("status") == "running":
                        # pressure recovered before episode boundary; clear transient flag
                        try: yf.unlink(); add_event(st, f"EMERGENCY_YIELD_CLEAR {aid} gpu={j['gpu']} free={fr:.0f}MiB")
                        except Exception: pass
            # D priority flag
            if dstat.get("needs_gpu"):
                jc.write_text_atomic(YIELD_FLAG, json.dumps({"time": now(), "reason": dstat.get("reason")}, ensure_ascii=False) + "\n")
            else:
                try:
                    if YIELD_FLAG.exists(): YIELD_FLAG.unlink()
                except Exception: pass
            # reconcile running jobs
            for aid in PRIORITY:
                job = st["jobs"][aid]
                logp = Path(job.get("log_path", ""))
                if job.get("status") == "running":
                    p = procs.get(aid)
                    if p is not None:
                        rc = p.poll()
                        if rc is not None:
                            procs.pop(aid, None)
                            resume_retried_pid(st, job, rc, logp)
                    else:
                        if not pid_alive(job.get("pid")):
                            # daemon restarted or process died; infer from artifacts
                            if (Path(job["run_dir"]) / "DONE").exists():
                                resume_retried_pid(st, job, 0, logp)
                            elif (Path(job["run_dir"]) / "yield_state.json").exists() and YIELD_FLAG.exists():
                                resume_retried_pid(st, job, 77, logp)
                            else:
                                resume_retried_pid(st, job, -9, logp)
                if job.get("status") == "retry" and int(job.get("attempts", 0)) >= args.max_attempts:
                    job["status"] = "failed"
                job["progress"] = job_progress(job)
                if job["progress"].get("episode") is not None: job["episode"] = job["progress"]["episode"]
                if job["progress"].get("updates") is not None: job["updates"] = job["progress"]["updates"]
            # launch allowed only when validation passed and D does not need GPU/priority
            val_ok = validation_ok()
            st["validation_passed"] = val_ok
            if not dstat.get("needs_gpu") and val_ok:
                # promote yielded/retry to pending for launch consideration (respect cooldown)
                for aid in PRIORITY:
                    job = st["jobs"][aid]
                    if job.get("status") in ("yielded", "retry") and time.time() >= float(job.get("not_before_epoch", 0) or 0):
                        job["status"] = "pending"
                while True:
                    running_n = sum(1 for j in st["jobs"].values() if j.get("status") == "running" and pid_alive(j.get("pid")))
                    if running_n >= int(sched.get("max_workers", sched.get("max_own_e_workers", 4))): break
                    sel = choose_launch(st, gpus, dstat, sched)
                    if sel is None: break
                    job, dev = sel
                    p = launch_job(st, job, dev, dstat, gpus, sched)
                    procs[job["algorithm"]] = p
            # completion flag
            all_done = all(st["jobs"][a].get("status") == "completed" for a in PRIORITY)
            if all_done and not st.get("pipeline_done"):
                st["pipeline_done"] = True; st["pipeline_done_time"] = now()
                jc.write_json_atomic(jc.OPS / "PIPELINE_DONE.json", {"time": now(), "experiment": jc.EXP,
                    "jobs": {a: {"status": st["jobs"][a].get("status"), "episode": st["jobs"][a].get("episode"),
                                 "updates": st["jobs"][a].get("updates"), "run_dir": st["jobs"][a]["run_dir"]} for a in PRIORITY}})
                add_event(st, "PIPELINE_DONE all four E training runs completed")
            st["pipeline_done"] = bool(all_done) or bool(st.get("pipeline_done"))
            jc.write_json_atomic(STATE_PATH, st)
            write_heartbeat()
            if args.once: break
            time.sleep(max(1.0, args.interval))
        except Exception as e:
            log(f"OPS_LOOP_ERROR {type(e).__name__}: {e}")
            try:
                jc.write_json_atomic(STATE_PATH, st); write_heartbeat()
            except Exception: pass
            if args.once: raise
            time.sleep(min(max(args.interval, 5.0), 30.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
