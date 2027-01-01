#!/usr/bin/env python3
"""K12-Joint-E-DDPG-A-Eval independent scheduler (own processes/logs/locks only).

Jobs: Dev-300 C1 screening for DDPG-A Ep3500/4000/4500/5000/5500/6000 (6 x 300 tasks,
independent processes, one per checkpoint; up to 3 GPUs one worker per GPU), automatic C1
selection via a_select.py, then a single unsharded Val-Seen process (2498 tasks) on the
selected checkpoint, then automatic a_val_analysis.py and PIPELINE_DONE.
Respects other users/experiments: never kills/restarts/stops any other process.
"""
from __future__ import annotations
import argparse, fcntl, json, os, signal, subprocess, sys, time
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import a_common as dc
ROOT = dc.ROOT
STATE_PATH = dc.OPS / "ops_state.json"; HEARTBEAT = dc.OPS / "heartbeat.json"; LOCK_PATH = dc.OPS / "ops.lock"; LOG_PATH = dc.SERVER_LOG / "ops.log"
SCHED = dc.CONFIG.get("GPU_priority_and_safety", {})
EST = float(SCHED.get("worker_memory_estimate_mib", 8400))
PRELAUNCH = float(SCHED.get("prelaunch_free_mib_required", 14000))
SUST = int(SCHED.get("sustained_checks", 3)); SUST_INT = float(SCHED.get("sustained_check_interval_sec", 10))
INTERVAL = float(SCHED.get("resource_check_interval_sec", 60)); WAIT_LOG_INT = float(SCHED.get("waiting_report_interval_sec", 300))
MAX_WORKERS = int(SCHED.get("max_workers", 3)); MAX_PER_GPU = int(SCHED.get("max_per_gpu", 1))
START_RESERVE = 90.0


def now(): return dc.now_bjt()


def log(msg):
    line = f"{now()} {msg}"
    try:
        Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f: f.write(line + "\n")
    except Exception: pass
    print(line, flush=True)


def append_recovery(text):
    try:
        with open(ROOT / "RECOVERY_LOG.md", "a", encoding="utf-8") as f: f.write("\n" + text.rstrip() + "\n")
    except Exception: pass


def pid_alive(pid):
    try:
        if pid is None or int(pid) <= 0: return False
        sp = Path(f"/proc/{int(pid)}/stat")
        if not sp.exists(): return False
        st = sp.read_text().split(")", 1)[1].strip().split()[0]
        return st not in ("Z", "X")
    except Exception: return False


def tail_log(path, n=30):
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - 16000)); lines = f.read().decode("utf-8", "replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception: return ""


def init_state():
    st = dc.read_json(STATE_PATH, None)
    if isinstance(st, dict) and isinstance(st.get("jobs"), dict):
        if st.get("selected_episode") or (dc.DEV / "c1_selected_checkpoint.json").exists():
            st["alerts"] = [a for a in (st.get("alerts") or []) if "C1 selection failed" not in str(a.get("msg", ""))]
        return st
    st = {"experiment": dc.EXP, "time": now(), "started": now(), "jobs": {}, "events": [],
          "stage": "dev300", "selected_episode": None, "select_attempts": 0,
          "analysis_done": False, "pipeline_done": False, "gpu_free_history": {},
          "gpu_ok_counts": {}, "waiting_logged_epoch": 0.0, "waiting_since": None, "alerts": []}
    for ep in dc.EPS:
        jid = f"dev300_ddpg_a_ep{ep}"
        st["jobs"][jid] = {"job_id": f"K12E_DDPGA_dev300_ep{ep}", "split": "dev300", "algorithm": "ddpg_a", "label": "DDPG-A",
                           "kind": "dev300", "episode": int(ep), "expected_tasks": 300,
                           "run_dir": str(dc.server_job_dir("dev300", "ddpg_a", ep)),
                           "log_path": str(dc.SERVER_LOG / f"dev300_ddpg_a_ep{ep}.log"),
                           "status": "pending", "pid": None, "gpu": None, "device": None,
                           "attempts": 0, "restart_count": 0, "started": None, "started_epoch": None,
                           "completed_at": None, "last_update": now(), "last_progress_epoch": None,
                           "last_error": None, "progress": {}, "not_before_epoch": 0.0}
    return st


def add_event(st, msg, alert=False):
    st.setdefault("events", []).append({"time": now(), "msg": msg})
    st["events"] = st["events"][-2000:]
    log(msg)
    if alert:
        st.setdefault("alerts", []).append({"time": now(), "msg": msg})
        st["alerts"] = st["alerts"][-500:]


def job_progress(job):
    rd = Path(job["run_dir"]); out = {}
    stp = rd / "state.json"; comp = rd / "complete.json"
    try:
        if stp.exists():
            s = dc.read_json(stp, {}) or {}
            out["completed_tasks"] = int(s.get("completed_tasks", 0) or 0)
            out["last_update_time"] = s.get("last_update_time")
            out["last_completed_task_id"] = s.get("last_completed_task_id")
            out["done"] = bool(s.get("done"))
            out["next_task_index"] = s.get("next_task_index")
        if comp.exists():
            c = dc.read_json(comp, {}) or {}
            out["complete"] = c; out["completed_tasks"] = int(c.get("n_rows", out.get("completed_tasks", 0)) or 0)
            out["metrics"] = c.get("metrics") or {}
        if job.get("started_epoch") and out.get("completed_tasks") is not None:
            el = max(time.time() - float(job["started_epoch"]), 1.0)
            out["tasks_per_min"] = float(out["completed_tasks"]) / el * 60.0
        jp = rd / "journal.jsonl"
        if jp.exists(): out["journal_rows"] = dc.count_lines(jp)
        if job.get("started_epoch") and out.get("journal_rows") is not None:
            el = max(time.time() - float(job["started_epoch"]), 1.0)
            out["journal_tasks_per_min"] = float(out["journal_rows"]) / el * 60.0
    except Exception as e:
        out["progress_error"] = str(e)
    return out


def gpu_snapshot():
    g = dc.get_gpu_snapshot()
    m = {int(x["index"]): x for x in g}
    return m


def eligible_gpus(st, gpus):
    nowt = time.time()
    running = [j for j in st["jobs"].values() if j.get("status") == "running" and pid_alive(j.get("pid"))]
    own = Counter(int(j["gpu"]) for j in running if j.get("gpu") is not None)
    # account for freshly launched workers whose memory may not yet be visible
    loading = Counter()
    for j in running:
        if j.get("gpu") is not None and j.get("started_epoch") and (nowt - float(j["started_epoch"])) < START_RESERVE:
            loading[int(j["gpu"])] += 1
    okc = st.setdefault("gpu_ok_counts", {})
    hist = st.setdefault("gpu_free_history", {})
    free = {}
    for gi, x in gpus.items():
        fr = float(x.get("memory_free_mib", 0.0))
        free[str(gi)] = fr
        hist[str(gi)] = {"time": now(), "free_mib": fr, "used_mib": x.get("memory_used_mib"), "util": x.get("utilization_pct")}
        # conservative: require free memory >= PRELAUNCH, and per-GPU active own workers < MAX_PER_GPU
        if fr >= PRELAUNCH and int(own.get(gi, 0)) < MAX_PER_GPU:
            okc[str(gi)] = int(okc.get(str(gi), 0)) + 1
        else:
            okc[str(gi)] = 0
    elig = []
    for gi in sorted(gpus.keys()):
        if int(okc.get(str(gi), 0)) >= SUST and int(own.get(gi, 0)) < MAX_PER_GPU:
            elig.append(gi)
    return elig, free, own


def pending_jobs(st):
    pend = []
    nowt = time.time()
    for j in st["jobs"].values():
        if j.get("status") in ("pending", "retry") and nowt >= float(j.get("not_before_epoch", 0.0) or 0.0) and not (Path(j["run_dir"]) / "DONE").exists():
            pend.append(j)
    def prio(j):
        if j["kind"] == "dev300": return (1, int(j.get("episode") or 0))
        return (2, int(j.get("episode") or 0))
    pend.sort(key=prio)
    return pend


def launch_job(st, j, gi):
    rd = Path(j["run_dir"]); rd.mkdir(parents=True, exist_ok=True)
    logp = Path(j["log_path"]); logp.parent.mkdir(parents=True, exist_ok=True)
    cmd = [dc.REPO_PY, "-I", "-u", str(HERE / "a_eval_worker.py"),
           "--split", j["split"], "--algorithm", "ddpg_a", "--episode", str(int(j["episode"])),
           "--device", f"cuda:{int(gi)}", "--out", str(rd), "--threads", "4"]
    env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"; env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    with open(logp, "a", encoding="utf-8") as lf:
        lf.write(f"\n===== ops launch {now()} job={j['job_id']} device=cuda:{gi} attempt={int(j.get('attempts',0))+1} =====\n"); lf.flush()
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(ROOT), env=env, start_new_session=True)
    j["status"] = "running"; j["pid"] = int(p.pid); j["gpu"] = int(gi); j["device"] = f"cuda:{int(gi)}"
    j["attempts"] = int(j.get("attempts", 0)) + 1; j["started"] = j.get("started") or now(); j["started_epoch"] = time.time()
    j["last_update"] = now(); j["last_progress_epoch"] = time.time(); j["last_error"] = None
    add_event(st, f"launched {j['job_id']} pid={p.pid} on cuda:{gi} attempt={j['attempts']}")
    return p.pid


def handle_running(st):
    expected = {"dev300": 300, "val_seen": 2498}
    for jid, j in list(st["jobs"].items()):
        if j.get("status") != "running": continue
        rd = Path(j["run_dir"]); jp = rd / "journal.jsonl"; statep = rd / "state.json"
        # progress update
        prog = job_progress(j); j["progress"] = prog
        try:
            if statep.exists() and statep.stat().st_mtime > float(j.get("last_progress_epoch") or 0):
                j["last_progress_epoch"] = statep.stat().st_mtime
            elif jp.exists() and jp.stat().st_mtime > float(j.get("last_progress_epoch") or 0):
                j["last_progress_epoch"] = jp.stat().st_mtime
        except Exception: pass
        done = (rd / "DONE").exists()
        comp = dc.read_json(rd / "complete.json", {}) or {}
        n_exp = expected.get(j["split"], 0)
        if done and int(comp.get("n_rows", 0) or 0) == n_exp:
            j["status"] = "completed"; j["completed_at"] = now(); j["pid"] = None; j["gpu"] = None; j["last_update"] = now()
            j["progress"]["complete"] = comp
            add_event(st, f"completed {j['job_id']} n={comp.get('n_rows')} metrics={ {k: comp.get('metrics',{}).get(k) for k in ('avg_reward','sr','success_avg_single_step_latency_ms','sle')} }")
            continue
        alive = pid_alive(j.get("pid"))
        if not alive:
            # check if DONE appeared just now
            if done and int(comp.get("n_rows", 0) or 0) == n_exp:
                j["status"] = "completed"; j["completed_at"] = now(); j["pid"] = None; j["gpu"] = None
                add_event(st, f"completed {j['job_id']} (detected after process exit) n={comp.get('n_rows')}")
                continue
            tail = tail_log(j["log_path"], 12)
            j["last_error"] = tail[-1500:] if tail else "process_exited_without_DONE"
            j["restart_count"] = int(j.get("restart_count", 0)) + 1
            j["status"] = "retry"; j["pid"] = None; j["gpu"] = None; j["not_before_epoch"] = time.time() + 10.0
            j["last_update"] = now()
            msg = f"ALERT {j['job_id']} process not alive without DONE (journal_rows={prog.get('journal_rows')}); will resume from journal (restart #{j['restart_count']}); tail:\n{(tail or '')[-500:]}"
            add_event(st, msg, alert=True)
            append_recovery(f"## {now()} K12-Joint-E-DDPG-A-Eval recovery: {j['job_id']} restart #{j['restart_count']}\n- Process died before DONE; worker resumes from validated journal without repeating completed tasks.\n- journal rows: {prog.get('journal_rows')}; log tail:\n```\n{(tail or '')[-1200:]}\n```")


def ensure_val_job(st):
    selp = dc.DEV / "c1_selected_checkpoint.json"
    sel = dc.read_json(selp, {}) or {}
    ep = sel.get("selected_episode")
    if ep is None:
        sel = sel.get("by_algorithm", {}).get("ddpg_a", {}) or {}
        ep = sel.get("selected_episode")
    if ep is None: return False
    ep = int(ep)
    st["selected_episode"] = ep
    jid = f"val_seen_ddpg_a_{ep}"
    if jid not in st["jobs"]:
        st["jobs"][jid] = {"job_id": f"K12E_DDPGA_val_seen_ep{ep}", "split": "val_seen", "algorithm": "ddpg_a", "label": "DDPG-A",
                           "kind": "val_seen", "episode": ep, "expected_tasks": 2498,
                           "run_dir": str(dc.server_job_dir("val_seen", "ddpg_a", ep)),
                           "log_path": str(dc.SERVER_LOG / f"val_seen_ddpg_a_ep{ep}.log"),
                           "status": "pending", "pid": None, "gpu": None, "device": None,
                           "attempts": 0, "restart_count": 0, "started": None, "started_epoch": None,
                           "completed_at": None, "last_update": now(), "last_progress_epoch": None,
                           "last_error": None, "progress": {}, "not_before_epoch": 0.0}
    return True


def step_once(st):
    gpus = gpu_snapshot()
    handle_running(st)
    dev = [j for j in st["jobs"].values() if j["kind"] == "dev300"]
    dev_done = all(j.get("status") == "completed" for j in dev)
    if not dev_done:
        st["stage"] = "dev300"
    else:
        if not st.get("selected_episode"):
            st["stage"] = "selecting_c1"
            selp = dc.DEV / "c1_selected_checkpoint.json"
            readable = selp.exists() or (dc.DEV / "c1_selected_ddpg_a.json").exists()
            nowt = time.time(); last_try = float(st.get("last_select_attempt_epoch", 0.0) or 0.0)
            if not readable and nowt - last_try >= 30.0:
                st["last_select_attempt_epoch"] = nowt; st["select_attempts"] = int(st.get("select_attempts", 0)) + 1
                log(f"all 6 Dev-300 jobs completed; running a_select.py attempt {st['select_attempts']}")
                r = subprocess.run([dc.REPO_PY, "-I", str(HERE / "a_select.py")], cwd=str(ROOT), capture_output=True, text=True, timeout=300)
                with open(dc.LOGS / "a_select.log", "w", encoding="utf-8") as f:
                    f.write(r.stdout + "\n" + r.stderr)
                if r.returncode == 0:
                    st["alerts"] = []  # resolved transient selection failures
                    add_event(st, f"C1 selection completed: {r.stdout.strip()[-400:]}")
                else:
                    add_event(st, f"ALERT C1 selection failed rc={r.returncode}: {(r.stderr or r.stdout)[-500:]}", alert=True)
            if ensure_val_job(st):
                st["stage"] = "val_seen"
        else:
            val_jobs = [j for j in st["jobs"].values() if j["kind"] == "val_seen"]
            if val_jobs and all(j.get("status") == "completed" for j in val_jobs):
                if not st.get("analysis_done"):
                    st["stage"] = "val_analysis"
                    if not st.get("analysis_running"):
                        st["analysis_running"] = True; st["analysis_started_epoch"] = time.time()
                        log("Val-Seen completed; running a_val_analysis.py --algorithm ddpg_a")
                        r = subprocess.run([dc.REPO_PY, "-I", str(HERE / "a_val_analysis.py"), "--algorithm", "ddpg_a"], cwd=str(ROOT), capture_output=True, text=True, timeout=600)
                        with open(dc.LOGS / "a_val_analysis.log", "w", encoding="utf-8") as f:
                            f.write(r.stdout + "\n" + r.stderr)
                        st["analysis_running"] = False
                        if r.returncode == 0:
                            st["analysis_done"] = True; st["stage"] = "pipeline_done"
                            add_event(st, "Val-Seen analysis completed; pipeline_done=True")
                            done_obj = {"time": now(), "experiment": dc.EXP, "stage": "all_closed_loop_and_analysis_completed",
                                        "selected_episode": st.get("selected_episode"),
                                        "jobs": {k: {"status": v.get("status"), "job_id": v.get("job_id"), "episode": v.get("episode"),
                                                     "run_dir": v.get("run_dir"), "progress": v.get("progress", {})} for k, v in st["jobs"].items()}}
                            dc.write_json_atomic(dc.OPS / "PIPELINE_DONE.json", done_obj)
                            st["pipeline_done"] = True
                        else:
                            add_event(st, f"ALERT Val-Seen analysis failed rc={r.returncode}: {(r.stderr or r.stdout)[-500:]}", alert=True)
                else:
                    st["stage"] = "pipeline_done"
            else:
                st["stage"] = "val_seen"
    # launches
    running = [j for j in st["jobs"].values() if j.get("status") == "running" and pid_alive(j.get("pid"))]
    if len(running) < MAX_WORKERS:
        elig, free, own = eligible_gpus(st, gpus)
        pend = pending_jobs(st)
        if pend and elig:
            # launch up to available eligible gpu slots
            for gi in elig:
                if len(running) >= MAX_WORKERS: break
                pend = pending_jobs(st)
                if not pend: break
                if int(own.get(gi, 0)) >= MAX_PER_GPU: continue
                j = pend[0]
                launch_job(st, j, gi)
                running.append(j); own[gi] = int(own.get(gi, 0)) + 1
        elif pend:
            nowt = time.time()
            if nowt - float(st.get("waiting_logged_epoch", 0.0) or 0.0) >= WAIT_LOG_INT:
                st["waiting_logged_epoch"] = nowt
                if not st.get("waiting_since"): st["waiting_since"] = now()
                msg = f"WAITING_GPU pending={[j['job_id'] for j in pend]} free_mib={free} required_per_gpu={PRELAUNCH} max_per_gpu={MAX_PER_GPU} ok_counts={st.get('gpu_ok_counts')}"
                add_event(st, msg)
            else:
                if not st.get("waiting_since"): st["waiting_since"] = now()
        else:
            st["waiting_since"] = None
    else:
        st["waiting_since"] = None
    st["time"] = now()
    return st


def write_state(st):
    dc.write_json_atomic(STATE_PATH, st)
    dc.write_json_atomic(HEARTBEAT, {"pid": os.getpid(), "timestamp": time.time(), "time": now(), "stage": st.get("stage"), "pipeline_done": bool(st.get("pipeline_done"))})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=float, default=INTERVAL); ap.add_argument("--once", action="store_true"); args = ap.parse_args()
    dc.ensure_dirs(); lockf = open(LOCK_PATH, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another a_ops holds lock", flush=True); return 3
    st = init_state(); log(f"a_ops started pid={os.getpid()} interval={args.interval}s prelaunch_free={PRELAUNCH}MiB max_per_gpu={MAX_PER_GPU}")
    if args.once:
        step_once(st); write_state(st); print(json.dumps({"stage": st.get("stage"), "jobs": {k: v.get("status") for k, v in st["jobs"].items()}}, ensure_ascii=False)); return 0
    while True:
        try:
            if (dc.OPS / "STOP_OPS").exists():
                log("STOP_OPS found; exiting cleanly"); break
            st = step_once(st); write_state(st)
        except Exception as e:
            log(f"ops loop error: {type(e).__name__}: {e}")
            try:
                st.setdefault("alerts", []).append({"time": now(), "msg": f"ops loop error {e}"})
                write_state(st)
            except Exception: pass
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
