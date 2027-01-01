#!/usr/bin/env python3
"""K12-Joint-DDPG-Hyperparam independent scheduler.

Launches H1/H2/H3 fresh 6000-episode DDPG training (frozen K12-Joint-C original DDPG-2x256)
with GPU safety (free>=15GB sustained, max 1 own worker/GPU), automatic journal-checkpoint resume,
never touches/stops other experiments. Own locks/logs/heartbeat only.
"""
from __future__ import annotations
import argparse, fcntl, json, os, subprocess, sys, time, zipfile
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import h_common as hc
ROOT = hc.ROOT
STATE_PATH = hc.OPS / "ops_state.json"; HEARTBEAT = hc.OPS / "heartbeat.json"; LOCK_PATH = hc.OPS / "ops.lock"; LOG_PATH = hc.SERVER_LOG / "ops.log"
SCHED = hc.CONFIG.get("scheduler", {})
PRELAUNCH = float(SCHED.get("prelaunch_free_mib_required", 15000))
SUST = int(SCHED.get("sustained_checks", 3))
INTERVAL = float(SCHED.get("resource_check_interval_sec", 10))
WAIT_LOG_INT = float(SCHED.get("waiting_report_interval_sec", 300))
MAX_WORKERS = int(SCHED.get("max_workers", 3)); MAX_PER_GPU = int(SCHED.get("max_per_gpu", 1))
PREFERRED = {k: int(v) for k, v in (SCHED.get("preferred_gpu") or {}).items()}
PRIORITY = list(SCHED.get("priority") or hc.GROUPS)


def log(msg):
    line = f"{hc.now_bjt()} {msg}"
    try:
        Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f: f.write(line + "\n")
    except Exception: pass
    print(line, flush=True)


def tail_log(path, n=30):
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - 16000)); lines = f.read().decode("utf-8", "replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception: return ""


def valid_ckpt(path):
    try:
        p = Path(path)
        return p.exists() and p.stat().st_size > 1_000_000 and zipfile.is_zipfile(p)
    except Exception: return False


def checkpoint_candidates(rd):
    out = []
    for p in Path(rd).glob("stage_*.pt"):
        try: ep = int(p.stem.split("_")[-1])
        except Exception: ep = -1
        if ep > 0: out.append((ep, p))
    lp = Path(rd) / "last.pt"
    if lp.exists(): out.append((999999, lp))
    out.sort(key=lambda x: (x[0], x[1].stat().st_mtime), reverse=True)
    return [p for _, p in out]


def choose_resume(job):
    bl = set(job.get("blacklist_resume") or [])
    for p in checkpoint_candidates(job["run_dir"]):
        if str(p) in bl: continue
        if valid_ckpt(p): return str(p)
    return None


def init_state():
    st = hc.read_json(STATE_PATH, None)
    if isinstance(st, dict) and isinstance(st.get("jobs"), dict): return st
    st = {"experiment": hc.EXP, "time": hc.now_bjt(), "started": hc.now_bjt(), "jobs": {}, "events": [], "alerts": [],
          "stage": "training", "pipeline_done": False, "gpu_free_history": {}, "gpu_ok_counts": {}, "waiting_logged_epoch": 0.0, "waiting_since": None}
    for g in hc.GROUPS:
        cfg = hc.group_cfg(g); rd = Path(cfg["run_dir"])
        st["jobs"][f"train_{g}"] = {"job_id": f"K12HYP_{g}", "group": g, "label": hc.LABELS[g], "kind": "train",
                                    "run_dir": str(rd), "log_path": str(hc.SERVER_LOG / f"train_{g}.log"),
                                    "expected_episodes": int(cfg["episodes"]),
                                    "status": "pending", "pid": None, "gpu": None, "device": None, "attempts": 0, "restart_count": 0,
                                    "started": None, "started_epoch": None, "completed_at": None, "last_update": hc.now_bjt(),
                                    "last_progress_epoch": None, "last_episode": 0, "last_error": None, "progress": {},
                                    "resume_from": None, "blacklist_resume": [], "exported": False, "not_before_epoch": 0.0}
        if (rd / "DONE").exists() and hc.count_lines(rd / "history.jsonl") >= int(cfg["episodes"]):
            st["jobs"][f"train_{g}"]["status"] = "completed"; st["jobs"][f"train_{g}"]["completed_at"] = hc.now_bjt()
    return st


def add_event(st, msg, alert=False):
    st.setdefault("events", []).append({"time": hc.now_bjt(), "msg": msg}); st["events"] = st["events"][-2000:]
    log(msg)
    if alert:
        st.setdefault("alerts", []).append({"time": hc.now_bjt(), "msg": msg}); st["alerts"] = st["alerts"][-500:]


def job_progress(job):
    rd = Path(job["run_dir"]); hp = rd / "history.jsonl"; out = {}
    try:
        if hp.exists():
            rows = hc.tail_jsonl(hp, n=1, max_bytes=200000)
            if rows:
                r = rows[-1]
                out["episode"] = int(r.get("episode", 0) or 0)
                out["global_step"] = int(r.get("global_step", 0) or 0)
                out["updates"] = int(r.get("updates", 0) or 0)
                out["last_task_id"] = r.get("task_id")
                out["last_reward"] = r.get("actual_episode_reward", r.get("episode_reward"))
                out["last_success"] = r.get("success")
                out["cumulative_elapsed_sec"] = r.get("cumulative_elapsed_sec")
                out["throughput_ep_per_min"] = r.get("throughput_ep_per_min")
                out["last_lr_actor"] = r.get("lr_actor")
                out["last_lr_critic"] = r.get("lr_critic")
                out["last_batch_size_actual"] = r.get("actual_batch_size", r.get("batch_size_actual"))
                out["last_power_w"] = r.get("mean_power_w")
                out["last_bandwidth_hz"] = r.get("mean_bandwidth_hz")
                out["last_td_error"] = r.get("td_error_abs_mean", r.get("td_error"))
            # episode growth
            if job.get("started_epoch") and out.get("episode") is not None:
                el = max(time.time() - float(job["started_epoch"]), 1.0)
                out["avg_ep_per_min"] = float(max(0, int(out["episode"]))) / el * 60.0
        if (rd / "DONE").exists():
            out["DONE"] = hc.read_json(rd / "DONE", {}) or {}
        out["history_bytes"] = hp.stat().st_size if hp.exists() else 0
        out["checkpoints"] = [p.name for p in sorted(rd.glob("stage_*.pt"))]
    except Exception as e:
        out["progress_error"] = str(e)
    return out


def gpu_snapshot(): return {int(x["index"]): x for x in hc.get_gpu_snapshot()}


def eligible_slot(st, gpus, own, running):
    nowt = time.time(); okc = st.setdefault("gpu_ok_counts", {}); hist = st.setdefault("gpu_free_history", {})
    free = {}
    for gi, x in gpus.items():
        fr = float(x.get("memory_free_mib", 0.0)); free[str(gi)] = fr
        hist[str(gi)] = {"time": hc.now_bjt(), "free_mib": fr, "used_mib": x.get("memory_used_mib"), "util": x.get("utilization_pct")}
        if fr >= PRELAUNCH and int(own.get(gi, 0)) < MAX_PER_GPU:
            okc[str(gi)] = int(okc.get(str(gi), 0)) + 1
        else:
            okc[str(gi)] = 0
    elig = [gi for gi in sorted(gpus.keys()) if int(okc.get(str(gi), 0)) >= SUST and int(own.get(gi, 0)) < MAX_PER_GPU]
    return elig, free


def pending_jobs(st):
    nowt = time.time(); out = []
    for g in PRIORITY:
        j = st["jobs"].get(f"train_{g}")
        if j and j.get("status") in ("pending", "retry") and nowt >= float(j.get("not_before_epoch", 0.0) or 0.0) and not (Path(j["run_dir"]) / "DONE").exists():
            out.append(j)
    return out


def launch_job(st, j, gi):
    rd = Path(j["run_dir"]); rd.mkdir(parents=True, exist_ok=True)
    cfg = hc.group_cfg(j["group"])
    resume = choose_resume(j)
    cmd = [hc.REPO_PY, "-I", "-u", str(HERE / "j_train.py"), "--algorithm", "ddpg", "--variant", j["group"],
           "--episodes", str(int(cfg["episodes"])), "--seed", "42", "--device", f"cuda:{int(gi)}", "--out", str(rd), "--save-every", "100"]
    if resume: cmd += ["--resume", resume]
    logp = Path(j["log_path"]); logp.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"; env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    with open(logp, "a", encoding="utf-8") as lf:
        lf.write(f"\n===== h_ops launch {hc.now_bjt()} group={j['group']} device=cuda:{gi} attempt={int(j.get('attempts',0))+1} resume={resume} =====\n"); lf.flush()
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(ROOT), env=env, start_new_session=True)
    j["status"] = "running"; j["pid"] = int(p.pid); j["gpu"] = int(gi); j["device"] = f"cuda:{int(gi)}"
    j["attempts"] = int(j.get("attempts", 0)) + 1; j["started"] = j.get("started") or hc.now_bjt(); j["started_epoch"] = time.time()
    j["last_update"] = hc.now_bjt(); j["last_progress_epoch"] = time.time(); j["last_error"] = None; j["resume_from"] = resume
    add_event(st, f"launched {j['group']} pid={p.pid} on cuda:{gi} attempt={j['attempts']} resume={resume}")
    return p.pid


def handle_running(st):
    for g in hc.GROUPS:
        j = st["jobs"][f"train_{g}"]
        if j.get("status") != "running": continue
        rd = Path(j["run_dir"]); rd.mkdir(parents=True, exist_ok=True)
        prog = job_progress(j); j["progress"] = prog
        hp = rd / "history.jsonl"
        try:
            if hp.exists() and hp.stat().st_mtime > float(j.get("last_progress_epoch") or 0): j["last_progress_epoch"] = hp.stat().st_mtime
        except Exception: pass
        if prog.get("episode") is not None: j["last_episode"] = int(prog["episode"])
        done = (rd / "DONE").exists()
        if done:
            d = hc.read_json(rd / "DONE", {}) or {}
            if int(d.get("episode", 0) or 0) == int(j["expected_episodes"]) and int(d.get("hist_rows", 0) or 0) >= int(j["expected_episodes"]):
                j["status"] = "completed"; j["completed_at"] = hc.now_bjt(); j["pid"] = None; j["gpu"] = None; j["last_update"] = hc.now_bjt()
                add_event(st, f"completed {g} episodes={d.get('episode')} updates={d.get('updates')} global_step={d.get('global_step')}")
                continue
        alive = hc.pid_alive(j.get("pid"))
        if not alive:
            if done:
                d = hc.read_json(rd / "DONE", {}) or {}
                if int(d.get("episode", 0) or 0) == int(j["expected_episodes"]):
                    j["status"] = "completed"; j["completed_at"] = hc.now_bjt(); j["pid"] = None; j["gpu"] = None
                    add_event(st, f"completed {g} (detected after exit) episodes={d.get('episode')}"); continue
            tail = tail_log(j["log_path"], 18)
            # if resume checkpoint failed to load, blacklist it for next attempt
            low = (tail or "").lower()
            if j.get("resume_from") and any(k in low for k in ("pytorchstreamreader", "invalid load key", "central directory", "unpicklingerror", "failed reading zip", "unexpected key")):
                j.setdefault("blacklist_resume", []).append(j["resume_from"])
            j["last_error"] = (tail[-1500:] if tail else "process_exited_without_DONE")
            j["restart_count"] = int(j.get("restart_count", 0)) + 1
            j["status"] = "retry"; j["pid"] = None; j["gpu"] = None; j["not_before_epoch"] = time.time() + 10.0; j["last_update"] = hc.now_bjt()
            add_event(st, f"ALERT {g} process not alive without DONE (last_ep={prog.get('episode')}); restart #{j['restart_count']} will resume latest valid checkpoint; tail:\n{(tail or '')[-500:]}", alert=True)
            hc.append_recovery(f"## {hc.now_bjt()} K12-Joint-DDPG-Hyperparam recovery: {g} restart #{j['restart_count']}\n- Process exited before DONE; last episode={prog.get('episode')}; restart uses latest valid full checkpoint (policy/optimizer/replay/RNG) without repeating completed episodes if checkpoint present.\n- log tail:\n```\n{(tail or '')[-1500:]}\n```")


def step_once(st):
    gpus = gpu_snapshot(); handle_running(st)
    jobs = st["jobs"]; all_done = all(jobs[f"train_{g}"].get("status") == "completed" for g in hc.GROUPS)
    if all_done:
        st["stage"] = "pipeline_done"
        if not st.get("pipeline_done"):
            st["pipeline_done"] = True
            dc = {"time": hc.now_bjt(), "experiment": hc.EXP, "stage": "all_training_completed", "jobs": {g: {"status": jobs[f"train_{g}"].get("status"), "run_dir": jobs[f"train_{g}"].get("run_dir"), "progress": jobs[f"train_{g}"].get("progress")} for g in hc.GROUPS}}
            hc.write_json_atomic(hc.OPS / "PIPELINE_DONE.json", dc)
            add_event(st, "all H1/H2/H3 training completed (18000 episodes); pipeline_done=True")
    else:
        st["stage"] = "training"
    running = [j for j in jobs.values() if j.get("status") == "running" and hc.pid_alive(j.get("pid"))]
    if len(running) < MAX_WORKERS:
        own = Counter(int(j["gpu"]) for j in running if j.get("gpu") is not None)
        elig, free = eligible_slot(st, gpus, own, running)
        pend = pending_jobs(st)
        if pend and elig:
            for j in pend:
                if len(running) >= MAX_WORKERS: break
                if not elig: break
                pref = PREFERRED.get(j["group"])
                gi = pref if (pref in elig and int(own.get(pref, 0)) < MAX_PER_GPU) else next((x for x in elig if int(own.get(x, 0)) < MAX_PER_GPU), None)
                if gi is None: break
                launch_job(st, j, gi)
                running.append(j); own[gi] = int(own.get(gi, 0)) + 1; elig.remove(gi)
        elif pend:
            nowt = time.time()
            if nowt - float(st.get("waiting_logged_epoch", 0.0) or 0.0) >= WAIT_LOG_INT:
                st["waiting_logged_epoch"] = nowt
                if not st.get("waiting_since"): st["waiting_since"] = hc.now_bjt()
                add_event(st, f"WAITING_GPU pending={[j['group'] for j in pend]} free_mib={free} required_per_gpu={PRELAUNCH} ok_counts={st.get('gpu_ok_counts')}")
            elif not st.get("waiting_since"): st["waiting_since"] = hc.now_bjt()
        else:
            st["waiting_since"] = None
    else:
        st["waiting_since"] = None
    st["time"] = hc.now_bjt()
    return st


def write_state(st):
    # retain only recent alerts (30 min) so resolved startup errors do not persist in reports
    try:
        from datetime import datetime as _dt
        now_dt = _dt.strptime(hc.now_bjt(), "%Y-%m-%d %H:%M:%S")
        keep = []
        for a in (st.get("alerts") or []):
            try:
                at = _dt.strptime(str(a.get("time", "")), "%Y-%m-%d %H:%M:%S")
                if (now_dt - at).total_seconds() <= 1800: keep.append(a)
            except Exception: keep.append(a)
        st["alerts"] = keep[-100:]
    except Exception: pass
    hc.write_json_atomic(STATE_PATH, st)
    hc.write_json_atomic(HEARTBEAT, {"pid": os.getpid(), "timestamp": time.time(), "time": hc.now_bjt(), "stage": st.get("stage"), "pipeline_done": bool(st.get("pipeline_done"))})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=float, default=INTERVAL); ap.add_argument("--once", action="store_true"); args = ap.parse_args()
    hc.ensure_dirs(); lockf = open(LOCK_PATH, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another h_ops holds lock", flush=True); return 3
    st = init_state(); log(f"h_ops started pid={os.getpid()} interval={args.interval}s prelaunch_free={PRELAUNCH}MiB max_per_gpu={MAX_PER_GPU} priority={PRIORITY}")
    if args.once:
        step_once(st); write_state(st); print(json.dumps({"stage": st.get("stage"), "jobs": {k: v.get("status") for k, v in st["jobs"].items()}}, ensure_ascii=False)); return 0
    while True:
        try:
            if (hc.OPS / "STOP_OPS").exists(): log("STOP_OPS found; exiting cleanly"); break
            st = step_once(st); write_state(st)
        except Exception as e:
            log(f"ops loop error: {type(e).__name__}: {e}")
            try: st.setdefault("alerts", []).append({"time": hc.now_bjt(), "msg": f"ops loop error {e}"}); write_state(st)
            except Exception: pass
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
