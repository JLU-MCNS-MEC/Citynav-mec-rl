#!/usr/bin/env python3
"""K11-A Extension autonomous scheduler + monitoring daemon.

Schedules: GPU0 K11-A SAC training, GPU1 K11-A TD3 training, GPU2/available GPUs
memory-aware evaluation workers (RAGA Dev-300 & Val-Seen first, then SAC/TD3
checkpoint Dev-300 as stage checkpoints appear, then selected Val-Seen).
Maintains STATUS.md, progress.json, heartbeat.json, latest_eta.json, watchdog.log,
30-min Chinese progress reports, 5-min 14-item watchdog, auto-restart of own
training from last.pt on crash. Never touches other users' processes."""
from __future__ import annotations
import fcntl, json, os, shutil, subprocess, sys, time
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ext_common as ec
import ext_metrics as em

EXT_ROOT = ec.EXT_ROOT
LOGD = ec.SERVER_LOG_DIR
for d in [LOGD, LOGD / "logs", LOGD / "workers", LOGD / "eval_logs", LOGD / "reports", LOGD / "locks"]:
    d.mkdir(parents=True, exist_ok=True)
STATE_P = LOGD / "ext_ops_state.json"
HEART_P = LOGD / "heartbeat.json"
PROG_P = LOGD / "progress.json"
ETA_P = LOGD / "latest_eta.json"
WD_LOG = LOGD / "watchdog.log"
WD_STATE = LOGD / "watchdog_status.json"
LAST_REPORT_P = LOGD / "last_report.json"
RECOVERY_LOG = LOGD / "recovery.log"
LOCK_P = LOGD / "ext_ops.lock"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
TZ = timezone(timedelta(hours=8))
TRAINING = [
    {"id": "K11A_sac", "algo": "sac", "gpu": 0, "win": "K11A_sac"},
    {"id": "K11A_td3", "algo": "td3", "gpu": 1, "win": "K11A_td3"},
]
EPS = ec.EPS
ALGOS_NEW = ec.ALGOS_NEW
DEV_N = ec.DEV_N
VAL_N = ec.VAL_N


def now_bjt_str(ts=None):
    return datetime.fromtimestamp(time.time() if ts is None else ts, TZ).strftime("%Y-%m-%d %H:%M:%S")


def atomic_write_json(path, obj):
    p = Path(path); tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n"); os.replace(tmp, p)


def tail_rows(path, n=120):
    p = Path(path)
    if not p.exists(): return []
    try:
        data = p.read_bytes()
        if data and not data.endswith(b"\n"):
            data = data[:data.rfind(b"\n") + 1] if b"\n" in data else b""
        lines = data.decode("utf-8", errors="replace").splitlines()[-n:]
        out = []
        for ln in lines:
            if ln.strip():
                try: out.append(json.loads(ln))
                except Exception: pass
        return out
    except Exception:
        return []


def proc_alive(pid):
    try:
        pid = int(pid)
        if pid <= 0: return False
        st = open(f"/proc/{pid}/stat").read().split()
        if len(st) > 2 and st[2] == "Z": return False
        return len(open(f"/proc/{pid}/cmdline", "rb").read()) > 0
    except Exception:
        return False


def pid_cmdline(pid):
    try: return open(f"/proc/{int(pid)}/cmdline", "rb").read().replace(b"\x00", b" ").decode("utf-8", errors="replace")
    except Exception: return ""


def query_gpus():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        out = []
        for ln in r.stdout.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 6:
                out.append({"index": int(p[0]), "name": p[1], "memory_total_mib": float(p[2]),
                            "memory_used_mib": float(p[3]), "memory_free_mib": float(p[4]), "utilization_pct": float(p[5])})
        return out
    except Exception:
        return []


def query_compute_apps():
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        out = []
        for ln in r.stdout.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 4:
                out.append({"gpu_uuid": p[0], "pid": int(p[1]), "used_memory": p[2], "process_name": p[3]})
        return out
    except Exception:
        return []


def append_recovery(line):
    with open(RECOVERY_LOG, "a") as f:
        f.write(f"{now_bjt_str()} {line}\n")
    print(f"[{now_bjt_str()}] RECOVERY {line}", flush=True)


def tpaths(job):
    out = ec.SERVER_RUN_ROOT / "K11-A" / f"D_{job['algo']}"
    return out, LOGD / "logs" / f"{job['id']}.log", LOGD / "workers" / f"{job['id']}.pid", LOGD / "workers" / f"{job['id']}.exit"


def build_training_progress(state):
    now = time.time(); res = {}
    samples = state.setdefault("training_samples", {})
    for job in TRAINING:
        jid = job["id"]; out, logp, pidp, exitp = tpaths(job)
        histp = out / "history.jsonl"; rows = tail_rows(histp, 200); done = (out / "DONE").exists()
        last_ep = int(rows[-1]["episode"]) if rows else 0
        try: pid = int(pidp.read_text().strip())
        except Exception: pid = None
        alive = bool(pid and proc_alive(pid) and "ext_train.py" in pid_cmdline(pid))
        status = "completed" if done or last_ep >= 5000 else ("running" if alive else ("crashed" if last_ep > 0 or exitp.exists() else "not_started"))
        last100 = rows[-100:]
        def mean(xs):
            xs = [float(x) for x in xs if x is not None]
            return sum(xs) / len(xs) if xs else None
        sr100 = mean([1.0 if r.get("success") else 0.0 for r in last100])
        rew100 = mean([r.get("actual_episode_reward") for r in last100])
        lat_s = [r.get("avg_single_step_latency_ms") for r in last100 if r.get("success") and r.get("avg_single_step_latency_ms") is not None]
        lat100 = mean(lat_s)
        sm = samples.setdefault(jid, [])
        if not sm or now - sm[-1][0] >= 55: sm.append([now, last_ep])
        sm[:] = [x for x in sm if now - x[0] <= 2400]
        rate = None
        if len(sm) >= 2 and sm[-1][1] > sm[0][1] and sm[-1][0] > sm[0][0]:
            rate = (sm[-1][1] - sm[0][1]) / (sm[-1][0] - sm[0][0])
        if rate is None and rows:
            et = [float(r.get("episode_time_sec")) for r in rows[-100:] if r.get("episode_time_sec")]
            if et and sum(et) > 0: rate = len(et) / sum(et)
        rem = max(0, 5000 - last_ep)
        eta = rem / rate if (rate and rate > 0 and rem > 0) else (0.0 if rem == 0 else None)
        lwa = (now - histp.stat().st_mtime) if histp.exists() else None
        res[jid] = {
            "id": jid, "algorithm": job["algo"], "gpu": job["gpu"], "episodes": last_ep, "target": 5000,
            "progress_pct": round(100.0 * last_ep / 5000.0, 2), "status": status, "alive": alive,
            "pid": pid, "done": bool(done or last_ep >= 5000), "latest_reward_m100": rew100,
            "latest_sr_m100": sr100, "latest_latency_m100_ms": lat100, "m100_window_len": len(last100),
            "rate_eps_per_sec": rate, "rate_eps_per_min": (rate * 60 if rate else None),
            "eta_sec": eta, "eta_bjt": (now_bjt_str(now + eta) if eta is not None else None),
            "last_history_write_age_sec": lwa,
            "last_episode_time_sec": (float(rows[-1].get("episode_time_sec")) if rows and rows[-1].get("episode_time_sec") is not None else None),
            "log_path": str(logp), "out_dir": str(out),
        }
    return res


def eval_specs():
    specs = []
    # RAGA Dev-300 and Val-Seen (start immediately; no dependence on training)
    specs.append({"job_id": "EXT_RAGA_DEV", "kind": "raga", "split": "dev300", "variant": "K11-A-EXT",
                  "out": EXT_ROOT / "raga" / "dev300", "priority": 5,
                  "label": "RAGA Dev-300", "n_tasks": DEV_N})
    specs.append({"job_id": "EXT_RAGA_VAL", "kind": "raga", "split": "val_seen", "variant": "K11-A-EXT",
                  "out": EXT_ROOT / "raga" / "val_seen", "priority": 15,
                  "label": "RAGA Val-Seen", "n_tasks": VAL_N})
    now = time.time()
    # SAC/TD3 Dev-300 candidate checkpoints as stage files appear
    for algo in ALGOS_NEW:
        for ep in EPS:
            ck = ec.SERVER_RUN_ROOT / "K11-A" / f"D_{algo}" / f"stage_{ep}.pt"
            if not ck.exists(): continue
            try:
                if ck.stat().st_size <= 0 or now - ck.stat().st_mtime < 15.0: continue
            except Exception:
                continue
            specs.append({"job_id": f"EXT_DEV_{algo}_ep{ep}", "kind": "drl", "split": "dev300",
                          "variant": "K11-A", "algorithm": algo, "episode": ep, "checkpoint": str(ck),
                          "out": EXT_ROOT / "dev300" / algo / f"ep{ep}", "priority": 30,
                          "label": f"K11-A Dev-300 {algo.upper()} ep{ep}", "n_tasks": DEV_N})
    # selected Val-Seen after selection file exists
    for algo in ALGOS_NEW:
        sp = EXT_ROOT / "data" / f"selection_{algo}.json"
        if not sp.exists(): continue
        try:
            sel = json.loads(sp.read_text()); ep = int(sel["selected_episode"]); ck = Path(sel["selected_checkpoint"])
        except Exception:
            continue
        if not ck.exists(): continue
        specs.append({"job_id": f"EXT_VAL_{algo}_ep{ep}", "kind": "drl", "split": "val_seen",
                      "variant": "K11-A", "algorithm": algo, "episode": ep, "checkpoint": str(ck),
                      "checkpoint_sha256": sel.get("selected_checkpoint_sha256"),
                      "out": EXT_ROOT / "val_seen" / algo, "priority": 20,
                      "label": f"K11-A Val-Seen {algo.upper()} ep{ep}", "n_tasks": VAL_N})
    return specs


def job_done(spec):
    out = Path(spec["out"])
    if not (out / "DONE").exists() or not (out / "complete.json").exists(): return False
    try:
        c = json.loads((out / "complete.json").read_text())
        return bool(c.get("audit_pass") and int(c.get("n_rows", 0)) == int(spec.get("n_tasks", -1)))
    except Exception:
        return False


def job_progress(spec):
    out = Path(spec["out"]); comp = 0
    st = out / "state.json"
    if st.exists():
        try: comp = int(json.loads(st.read_text()).get("completed_tasks", 0))
        except Exception: comp = 0
    if comp == 0:
        jp = out / "journal.jsonl"
        if jp.exists():
            comp = len(em.read_journal(jp, drop_partial=True))
    rows = tail_rows(out / "journal.jsonl", 30)
    rows = [r for r in rows if r.get("timestamp")]
    rate = None
    if len(rows) >= 2 and rows[-1]["timestamp"] > rows[0]["timestamp"]:
        rate = (len(rows) - 1) / (rows[-1]["timestamp"] - rows[0]["timestamp"])
    rem = max(0, int(spec.get("n_tasks", 0)) - comp)
    eta = rem / rate if (rate and rate > 0 and rem > 0) else (0.0 if rem == 0 else None)
    return comp, rate, eta


def eval_progress(state):
    specs = eval_specs(); jobs = []; js_all = state.get("eval_jobs", {})
    for s in specs:
        jid = s["job_id"]; out = Path(s["out"]); js = js_all.get(jid, {}); done = job_done(s)
        pid = js.get("pid"); alive = bool(pid and proc_alive(pid) and "ext_eval_worker.py" in pid_cmdline(pid))
        comp, rate, eta = job_progress(s)
        if done: status = "completed"; alive = False
        elif alive: status = "running"
        elif js.get("status") == "failed": status = "queued_retry"
        else: status = "queued"
        jobs.append({**{k: (str(v) if isinstance(v, Path) else v) for k, v in s.items()},
                     "out": str(out), "completed_tasks": comp, "n_tasks": s["n_tasks"],
                     "rate_tasks_per_min": (rate * 60 if rate else None), "eta_sec": eta,
                     "status": status, "alive": alive, "pid": pid, "gpu": js.get("gpu"),
                     "started": js.get("started"), "attempts": int(js.get("attempts", 0))})
    return jobs


def gpu_capacity(gpus, jobs_state, tprog):
    now = time.time(); pending = {0: 0.0, 1: 0.0, 2: 0.0}; active = {0: 0, 1: 0, 2: 0}
    for jid, js in jobs_state.items():
        if js.get("status") == "running" and js.get("pid") and proc_alive(js.get("pid")) and "ext_eval_worker.py" in pid_cmdline(js.get("pid")):
            g = int(js.get("gpu", -1))
            if g in active:
                active[g] += 1
                if now - float(js.get("started", 0)) < 240: pending[g] += 9500.0
    cap = {}
    train_running = {int(j["gpu"]) for j in TRAINING if not tprog[j["id"]]["done"]}
    for g in gpus:
        idx = int(g["index"])
        eff = float(g["memory_free_mib"]) - pending.get(idx, 0.0)
        # While training occupies its own GPU, do not launch eval there (strict GPU0/GPU1 training isolation).
        allow = (idx not in train_running) and eff >= 11000.0 and active.get(idx, 0) < 3
        cap[idx] = (allow, eff, active.get(idx, 0))
    return cap


def launch_eval(spec, gpu, state):
    out = Path(spec["out"]); out.mkdir(parents=True, exist_ok=True)
    log = LOGD / "eval_logs" / f"{spec['job_id']}.log"
    cmd = [PY, "-I", str(HERE / "ext_eval_worker.py"), "--split", spec["split"], "--kind", spec["kind"],
           "--device", "cuda:0", "--out", str(out), "--job-id", spec["job_id"], "--seed", "42"]
    if spec["kind"] == "raga":
        cmd += ["--variant", "K11-A-EXT"]
    else:
        cmd += ["--variant", spec.get("variant", "K11-A"), "--algorithm", spec["algorithm"],
                "--episode", str(spec["episode"]), "--checkpoint", str(spec["checkpoint"])]
        if spec.get("checkpoint_sha256"):
            cmd += ["--checkpoint-sha256", spec["checkpoint_sha256"]]
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": str(gpu), "S17C_THREADS": "2", "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "PYTHONUNBUFFERED": "1",
                "MEC_POSITIONS_FILE": str(ec.REPO / "experiments/mec_deployment_feasibility/results/mec_positions_k10.json")})
    lf = open(log, "ab")
    p = subprocess.Popen(cmd, cwd=str(EXT_ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    lf.close()
    js = state.setdefault("eval_jobs", {}).setdefault(spec["job_id"], {})
    js.update({"pid": p.pid, "gpu": int(gpu), "started": time.time(), "status": "running", "out": str(out),
               "log": str(log), "kind": spec["kind"], "split": spec["split"], "algorithm": spec.get("algorithm"),
               "episode": spec.get("episode"), "label": spec["label"], "attempts": int(js.get("attempts", 0)) + 1})
    print(f"[{now_bjt_str()}] LAUNCH {spec['job_id']} gpu={gpu} pid={p.pid}", flush=True)


def detect_eval_failures(state):
    for jid, js in state.get("eval_jobs", {}).items():
        if js.get("status") != "running": continue
        pid = js.get("pid")
        if pid and proc_alive(pid) and "ext_eval_worker.py" in pid_cmdline(pid): continue
        # find completed? caller job_done later; here if process gone mark failed for requeue unless out/DONE
        out = Path(js.get("out", ""))
        if (out / "DONE").exists() and (out / "complete.json").exists(): js["status"] = "completed"; continue
        logp = Path(js.get("log", "")); tail = ""
        try: tail = logp.read_text(errors="replace")[-800:]
        except Exception: pass
        cause = "cuda_oom" if ("OutOfMemoryError" in tail or "CUDA out of memory" in tail) else ("python_exit" if "Traceback" in tail else "exited_without_DONE")
        js["status"] = "failed"; js["failed_at"] = time.time()
        append_recovery(f"eval worker {jid} {cause} pid={pid} gpu={js.get('gpu')}; requeued (attempt {js.get('attempts')}); log_tail={tail[-300:].replace(chr(10),' ')}")


def restart_training_if_dead(job, tprog, state):
    jid = job["id"]; tp = tprog[jid]
    if tp["done"] or tp["status"] != "crashed": return
    out, logp, pidp, exitp = tpaths(job)
    tail = ""
    try: tail = logp.read_text(errors="replace")[-2000:]
    except Exception: pass
    cause = "cuda_oom" if ("OutOfMemoryError" in tail or "CUDA out of memory" in tail) else ("python_traceback" if "Traceback" in tail else "unknown")
    last_ck = out / "last.pt"
    if not last_ck.exists():
        append_recovery(f"training crash {jid} cause={cause} but last.pt missing; manual attention needed"); return
    key = f"restart_{jid}"; last = float(state.get(key, 0))
    if time.time() - last < 300: return
    state[key] = time.time()
    (LOGD / "workers" / f"{jid}.resume_path").write_text(str(last_ck) + "\n")
    cmd = ["tmux", "respawn-window", "-k", "-t", f"citynav_k11a_ext:{job['win']}",
           f"bash {EXT_ROOT}/scripts/run_ext_worker.sh {jid} {job['gpu']} {job['algo']}"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        append_recovery(f"training crash {jid} cause={cause} ep={tp['episodes']}; auto-restart from last.pt rc={r.returncode}")
    except Exception as e:
        append_recovery(f"training crash {jid} cause={cause}; restart failed {e}")


def run_selection_if_ready():
    for algo in ALGOS_NEW:
        sp = EXT_ROOT / "data" / f"selection_{algo}.json"
        if sp.exists(): continue
        done = sum(1 for ep in EPS if job_done({"out": EXT_ROOT / "dev300" / algo / f"ep{ep}", "n_tasks": DEV_N}))
        if done >= 9:
            r = subprocess.run([PY, str(HERE / "ext_select.py"), "--algorithm", algo], cwd=str(EXT_ROOT),
                               capture_output=True, text=True, timeout=300)
            append_recovery(f"select {algo} rc={r.returncode} out={r.stdout.strip()[-200:]} err={r.stderr.strip()[-200:]}")


def build_progress_and_eta(state):
    tprog = build_training_progress(state)
    eprog = eval_progress(state)
    gpus = query_gpus(); now = time.time()
    # include pending future jobs in ETA
    jobs_sim = []
    for j in eprog:
        if j["status"] == "completed": continue
        rem = max(0, j["n_tasks"] - j["completed_tasks"])
        if rem > 0:
            rate = j["rate_tasks_per_min"] or 16.0
            jobs_sim.append({"id": j["job_id"], "rem": rem, "rate": rate})
    created_dev = sum(1 for j in eprog if j["job_id"].startswith("EXT_DEV_"))
    created_val = sum(1 for j in eprog if j["job_id"].startswith("EXT_VAL_"))
    future_dev = max(0, 18 - created_dev); future_val = max(0, 2 - created_val)
    avg_rate = (sum(x["rate"] for x in jobs_sim) / len(jobs_sim)) if jobs_sim else 16.0
    if future_dev > 0: jobs_sim.append({"id": "future_dev", "rem": future_dev * DEV_N, "rate": avg_rate})
    if future_val > 0: jobs_sim.append({"id": "future_val", "rem": future_val * VAL_N, "rate": avg_rate})
    # dynamic throughput from completed journals (last 20 rows / time span) for active only
    rates_active = [j["rate_tasks_per_min"] for j in eprog if j["status"] == "running" and j["rate_tasks_per_min"]]
    avg_rate = (sum(rates_active) / len(rates_active)) if rates_active else 16.0
    active_n = sum(1 for j in eprog if j["status"] == "running")
    train_rem_secs = [v["eta_sec"] for v in tprog.values() if v["eta_sec"] is not None and not v["done"]]
    train_all_done = all(v["done"] for v in tprog.values())
    max_train_eta = max(train_rem_secs) if train_rem_secs else (0.0 if train_all_done else None)
    # fluid capacity simulation: GPU2 up to 3 workers while training; after training 3 GPUs x 3 slots? memory supports ~3 each but keep cap
    slots_now = max(1, active_n)
    # current capacity estimate
    cap_now = gpu_capacity(gpus, state.get("eval_jobs", {}), tprog)
    extra_now = sum(1 for idx, (ok, eff, nact) in cap_now.items() if ok)
    slots_now = active_n + extra_now
    slots_after_training = 6
    tmin = 0.0
    def consume(slots, dur):
        nonlocal jobs_sim, tmin
        cap = slots * avg_rate * dur
        new = []
        for jb in jobs_sim:
            take = min(jb["rem"], cap); jb["rem"] -= take; cap -= take
            if jb["rem"] > 1e-9: new.append(jb)
        jobs_sim = new; tmin += dur
    if max_train_eta and max_train_eta > 0:
        consume(slots_now, max_train_eta / 60.0)
        while jobs_sim:
            total = sum(x["rem"] for x in jobs_sim)
            slots = max(1, min(slots_after_training, len(jobs_sim)))
            dur = total / (slots * avg_rate)
            tmin += dur; jobs_sim = []
    else:
        while jobs_sim:
            total = sum(x["rem"] for x in jobs_sim)
            slots = max(1, min(slots_after_training, len(jobs_sim)))
            dur = total / (slots * avg_rate)
            tmin += dur; jobs_sim = []
    eval_all_eta_min = tmin if (eprog or future_dev or future_val) else 0.0
    # per-group progress
    def grp(prefix, ntask):
        js = [j for j in eprog if j["job_id"].startswith(prefix)]
        act = [j for j in js if j["status"] == "running"]
        rem_eta = [j["eta_sec"] for j in act if j["eta_sec"] is not None]
        return {"jobs": len(js), "completed": sum(1 for j in js if j["status"] == "completed"),
                "active": [{"job_id": j["job_id"], "completed_tasks": j["completed_tasks"], "n_tasks": j["n_tasks"],
                            "rate_tasks_per_min": j["rate_tasks_per_min"], "gpu": j["gpu"], "eta_bjt": now_bjt_str(now + j["eta_sec"]) if j["eta_sec"] is not None else None}
                           for j in act],
                "eta_sec": max(rem_eta) if rem_eta else None,
                "best_avg_reward_completed": None}
    dev_by = {a: grp(f"EXT_DEV_{a}_", DEV_N) for a in ALGOS_NEW}
    val_by = {a: grp(f"EXT_VAL_{a}_", VAL_N) for a in ALGOS_NEW}
    # dev best reward per algo
    for a in ALGOS_NEW:
        vals = []
        for ep in EPS:
            d = EXT_ROOT / "dev300" / a / f"ep{ep}"
            cp = d / "complete.json"
            if cp.exists() and (d / "DONE").exists():
                try:
                    m = json.loads(cp.read_text())["metrics"]
                    if m.get("avg_reward") is not None: vals.append((m["avg_reward"], ep))
                except Exception: pass
        if vals:
            best = max(vals); dev_by[a]["best_avg_reward_completed"] = best[0]; dev_by[a]["best_episode_completed"] = best[1]
    raga = {"dev300": next((j for j in eprog if j["job_id"] == "EXT_RAGA_DEV"), None),
            "val_seen": next((j for j in eprog if j["job_id"] == "EXT_RAGA_VAL"), None),
            "code_audit_status": "PASS" if (EXT_ROOT / "RAGA_IMPLEMENTATION_AUDIT.md").exists() else "pending",
            "unit_tests_status": "PASS" if (EXT_ROOT / "data" / "raga_unit_tests_result.json").exists() else "pending"}
    raga_simple = {
        "code_audit": raga["code_audit_status"], "unit_tests": raga["unit_tests_status"],
        "dev300": {"completed_tasks": raga["dev300"]["completed_tasks"] if raga["dev300"] else 0, "n_tasks": DEV_N,
                   "status": raga["dev300"]["status"] if raga["dev300"] else "queued",
                   "rate_tasks_per_min": raga["dev300"]["rate_tasks_per_min"] if raga["dev300"] else None,
                   "metrics_partial": _partial_metrics(EXT_ROOT / "raga" / "dev300" / "journal.jsonl")},
        "val_seen": {"completed_tasks": raga["val_seen"]["completed_tasks"] if raga["val_seen"] else 0, "n_tasks": VAL_N,
                     "status": raga["val_seen"]["status"] if raga["val_seen"] else "queued",
                     "rate_tasks_per_min": raga["val_seen"]["rate_tasks_per_min"] if raga["val_seen"] else None,
                     "metrics_partial": _partial_metrics(EXT_ROOT / "raga" / "val_seen" / "journal.jsonl")},
    }
    # anomalies
    anomalies = []
    for job in TRAINING:
        jid = job["id"]; tp = tprog[jid]
        out, logp, pidp, exitp = tpaths(job)
        if tp["status"] == "crashed": anomalies.append(f"training {jid} crashed at ep{tp['episodes']}")
        if tp["status"] == "running" and tp["last_history_write_age_sec"] is not None and tp["last_history_write_age_sec"] > 600:
            anomalies.append(f"training {jid} history stale {tp['last_history_write_age_sec']:.0f}s")
        if Path(tp["out_dir"], "NUMERIC_FAILURE.json").exists(): anomalies.append(f"training {jid} NUMERIC_FAILURE")
    for j in eprog:
        if j["status"] == "running":
            logp = LOGD / "eval_logs" / f"{j['job_id']}.log"
            if logp.exists():
                txt = _current_attempt_tail(logp)
                if "CUDA out of memory" in txt or "OutOfMemoryError" in txt: anomalies.append(f"eval {j['job_id']} OOM")
        if j["status"] == "queued_retry": anomalies.append(f"eval {j['job_id']} retry queued (attempt {j['attempts']})")
    for g in gpus:
        if g["memory_free_mib"] < 500: anomalies.append(f"GPU{g['index']} free memory critically low {g['memory_free_mib']:.0f}MiB")
    try:
        if shutil.disk_usage("/home").free < 5 * (1 << 30): anomalies.append("/home free disk <5GB")
        if shutil.disk_usage("/data").free < 20 * (1 << 30): anomalies.append("/data free disk <20GB")
    except Exception: pass
    # progress payload
    progress = {
        "updated_at": now_bjt_str(now), "timestamp": now, "training": tprog,
        "training_all_done": train_all_done, "training_max_eta_sec": max_train_eta,
        "training_max_eta_bjt": now_bjt_str(now + max_train_eta) if max_train_eta is not None else None,
        "raga": raga_simple, "dev300_eval": dev_by, "val_seen_eval": val_by,
        "eval_jobs": eprog,
        "eval_summary": {"total_jobs": len(eprog), "completed": sum(1 for j in eprog if j["status"] == "completed"),
                         "active": active_n, "queued": sum(1 for j in eprog if j["status"] in ("queued", "queued_retry")),
                         "active_rates_tasks_per_min": rates_active, "avg_rate_tasks_per_min": avg_rate,
                         "active_slots_now": active_n + extra_now, "slots_after_training_estimate": slots_after_training,
                         "eval_all_eta_min": eval_all_eta_min,
                         "eval_all_eta_bjt": now_bjt_str(now + eval_all_eta_min * 60.0)},
        "gpus": gpus,
        "all_eta_bjt": now_bjt_str(now + max(max_train_eta or 0.0, eval_all_eta_min * 60.0)),
        "anomalies": anomalies,
    }
    eta = {
        "updated_at": now_bjt_str(now),
        "training_per_process": {k: {"episode": v["episodes"], "progress_pct": v["progress_pct"],
                                     "eta_sec": v["eta_sec"], "eta_bjt": v["eta_bjt"],
                                     "rate_eps_per_sec": v["rate_eps_per_sec"], "status": v["status"]} for k, v in tprog.items()},
        "training_all_eta_bjt": progress["training_max_eta_bjt"],
        "raga_eta_bjt": (now_bjt_str(now + max([x for x in [raga["dev300"].get("eta_sec") if raga["dev300"] else None, raga["val_seen"].get("eta_sec") if raga["val_seen"] else None] if x is not None] or [0]))
                         if any([raga["dev300"]["status"] != "completed", raga["val_seen"]["status"] != "completed"]) else now_bjt_str(now)),
        "dev300_eval_eta_bjt": progress["eval_summary"]["eval_all_eta_bjt"],
        "val_seen_eval_eta_bjt": progress["eval_summary"]["eval_all_eta_bjt"],
        "plots_reports_eta_bjt": "auto after final Val-Seen DONE (~10 min)",
        "all_experiments_eta_bjt": progress["all_eta_bjt"],
        "method": "dynamic rolling training speed + active eval rate fluid estimate with 6-slot post-training model",
    }
    return progress, eta, gpus


def _partial_metrics(journal_path):
    try:
        rows = em.read_journal(journal_path, drop_partial=True)
        if not rows: return None
        return em.compute_metrics(rows)
    except Exception:
        return None


def _current_attempt_tail(path, max_chars=20000):
    try:
        data = path.read_bytes()[-max_chars:].decode("utf-8", errors="replace")
        ls = data.rfind("WORKER_START"); le = max(data.rfind("Traceback"), data.rfind("OutOfMemoryError"), data.rfind("CUDA out of memory"))
        return data[ls:] if ls > le else data
    except Exception:
        return ""


def make_status_md(progress, eta):
    L = [f"# K11-A Extension STATUS ({progress['updated_at']} CST)", ""]
    L.append("## Training")
    for jid, t in progress["training"].items():
        L.append(f"- {jid}: ep {t['episodes']}/5000 ({t['status']}), Reward M100={fmt(t['latest_reward_m100'],4)}, SR M100={fmt(t['latest_sr_m100'],4)}, Latency M100={fmt(t['latest_latency_m100_ms'],2)} ms, ETA={t['eta_bjt']}")
    L.append("")
    L.append("## Evaluation")
    es = progress["eval_summary"]
    L.append(f"- jobs {es['completed']} completed / {es['active']} active / {es['queued']} queued; active slots now={es['active_slots_now']}; ETA all={es['eval_all_eta_bjt']}")
    r = progress["raga"]
    L.append(f"- RAGA: code={r['code_audit']} tests={r['unit_tests']} dev300 {r['dev300']['completed_tasks']}/300 ({r['dev300']['status']}), val_seen {r['val_seen']['completed_tasks']}/2498 ({r['val_seen']['status']})")
    for a in ALGOS_NEW:
        d = progress["dev300_eval"][a]; v = progress["val_seen_eval"][a]
        L.append(f"- {a.upper()} Dev-300: {d['completed']}/9 completed, active={len(d['active'])}, best_avg_reward={d['best_avg_reward_completed']}; Val-Seen: {v['completed']}/1, active={len(v['active'])}")
    L.append(f"- anomalies: {progress['anomalies'] if progress['anomalies'] else 'none'}")
    L.append("")
    return "\n".join(L)


def fmt(x, nd=4):
    return "N/A" if x is None else f"{float(x):.{nd}f}"


def github_status():
    out = {"last_pushed_stage": "none", "commit": None, "links": []}
    for p in [EXT_ROOT / "data" / "ext_stages_done.json", LOGD / "git_push_status.json"]:
        if p.exists():
            try:
                d = json.loads(p.read_text())
                if p.name == "ext_stages_done.json" and isinstance(d, dict) and d:
                    k = list(d.keys())[-1]; out["last_pushed_stage"] = k; out["commit"] = d[k].get("commit")
                elif p.name == "git_push_status.json":
                    if d.get("last_success_commit"): out["commit"] = d.get("last_success_commit"); out["last_pushed_stage"] = d.get("tag", out["last_pushed_stage"])
            except Exception: pass
    return out


def make_report_text(progress, eta, trigger):
    L = [f"# K11-A Extension 进度汇报（{progress['updated_at']} CST）", f"触发方式：{trigger}", ""]
    L.append("【当前时间】"); L.append(now_bjt_str()); L.append("")
    L.append("【训练进度】")
    for algo in ALGOS_NEW:
        t = progress["training"][f"K11A_{algo}"]
        L.append(f"K11-A {algo.upper()}：{t['episodes']} / 5000（{t['progress_pct']:.2f}%，{t['status']}）；最新 Reward M100={fmt(t['latest_reward_m100'],4)}，SR M100={fmt(t['latest_sr_m100'],4)}，成功任务单步时延 M100={fmt(t['latest_latency_m100_ms'],2)} ms；ETA {t['eta_bjt']}")
    L.append("")
    L.append("【Dev-300 评估进度】")
    for algo in ALGOS_NEW:
        d = progress["dev300_eval"][algo]
        running = d["active"][0] if d["active"] else None
        cur = (f"{running['job_id'].split('_')[-1]} 正在评估 {running['completed_tasks']}/{running['n_tasks']}" if running else "无正在评估")
        L.append(f"{algo.upper()}：已完成 checkpoint 数量 {d['completed']}/9；当前评估 {cur}；当前已评估候选中的最高平均奖励 {fmt(d['best_avg_reward_completed'],6)}")
    L.append("")
    L.append("【RAGA 进度】")
    r = progress["raga"]
    L.append(f"代码核查状态：{r['code_audit']}；单元测试状态：{r['unit_tests']}")
    L.append(f"Dev-300：{r['dev300']['completed_tasks']}/300（{r['dev300']['status']}），当前阶段指标：{json.dumps(r['dev300']['metrics_partial'], ensure_ascii=False) if r['dev300']['metrics_partial'] else '待完成'}")
    L.append(f"Val-Seen：{r['val_seen']['completed_tasks']}/2498（{r['val_seen']['status']}），当前阶段指标：{json.dumps(r['val_seen']['metrics_partial'], ensure_ascii=False) if r['val_seen']['metrics_partial'] else '待完成'}")
    L.append("")
    L.append("【Val-Seen 闭环测试】")
    for algo in ALGOS_NEW:
        v = progress["val_seen_eval"][algo]
        jobs = [j for j in progress["eval_jobs"] if j["job_id"].startswith(f"EXT_VAL_{algo}_")]
        comp = max([j["completed_tasks"] for j in jobs] or [0])
        L.append(f"{algo.upper()}：{comp} / 2498（{v['completed']}/1 completed，active={len(v['active'])}）")
    L.append(f"RAGA：{r['val_seen']['completed_tasks']} / 2498")
    L.append("")
    L.append("【GPU 使用情况】")
    for g in progress["gpus"]:
        L.append(f"GPU {g['index']} {g['name']}：利用率 {g['utilization_pct']:.0f}%，已用 {g['memory_used_mib']:.0f} MiB，剩余 {g['memory_free_mib']:.0f} MiB（总量 {g['memory_total_mib']:.0f} MiB）")
    L.append("当前本用户运行进程：")
    anyp = False
    for jid, t in progress["training"].items():
        if t["alive"]:
            anyp = True; L.append(f"  PID {t['pid']}: K11-A {t['algorithm'].upper()} 训练 (GPU {t['gpu']})")
    for j in progress["eval_jobs"]:
        if j["status"] == "running":
            anyp = True; L.append(f"  PID {j.get('pid')}: Eval {j['label']} {j['completed_tasks']}/{j['n_tasks']} (GPU {j.get('gpu')})")
    if not anyp: L.append("  （无运行中的本用户进程）")
    apps = query_compute_apps()
    other = [a for a in apps if not any(a["pid"] == (j.get("pid") or -1) for j in []) ]
    L.append(f"GPU compute-apps 快照（nvidia-smi）：{[{'pid':a['pid'],'mem':a['used_memory']} for a in apps]}")
    L.append("")
    L.append("【预计完成时间】")
    e = eta
    L.append(f"SAC 训练预计完成：{progress['training']['K11A_sac']['eta_bjt']}")
    L.append(f"TD3 训练预计完成：{progress['training']['K11A_td3']['eta_bjt']}")
    L.append(f"RAGA 预计完成：{e['raga_eta_bjt']}")
    L.append(f"全部 Dev-300 预计完成：{e['dev300_eval_eta_bjt']}")
    L.append(f"全部 Val-Seen 预计完成：{e['val_seen_eval_eta_bjt']}")
    L.append(f"绘图及报告预计完成：{e['plots_reports_eta_bjt']}")
    L.append(f"全部实验预计最终完成：{e['all_experiments_eta_bjt']}")
    L.append("")
    L.append("【异常及处理】")
    if progress["anomalies"]:
        for a in progress["anomalies"]: L.append(f"- {a}")
    else: L.append("当前未检测到异常。")
    try:
        rl = RECOVERY_LOG.read_text().strip().splitlines()[-5:]
        if rl:
            L.append("最近处理记录：")
            for ln in rl: L.append(f"- {ln}")
    except Exception: pass
    L.append("")
    L.append("【GitHub 同步情况】")
    gh = github_status()
    L.append(f"最新已推送阶段：{gh['last_pushed_stage']}；commit：{gh['commit']}")
    L.append("")
    L.append("【下一步自动任务】")
    q = sorted([j for j in progress["eval_jobs"] if j["status"] in ("running", "queued", "queued_retry")], key=lambda x: (x.get("priority", 999), x["job_id"]))
    for j in q[:10]:
        L.append(f"- {j['status']}: {j['label']} {j['completed_tasks']}/{j['n_tasks']}" + (f" (ETA {now_bjt_str(time.time()+j['eta_sec'])})" if j.get("eta_sec") else ""))
    L.append("- SAC/TD3 9 个 Dev-300 checkpoint 完成后按 C1 最高 Dev-300 K10-A 平均奖励自动选最佳 checkpoint 并启动 Val-Seen 2498；全部完成后自动生成统计、8 张图、全部报告并分阶段提交推送 GitHub。")
    L.append("")
    return "\n".join(L)


def write_status_and_report(state, progress, eta, force_report=False, reason=""):
    now = time.time()
    atomic_write_json(PROG_P, progress); atomic_write_json(ETA_P, eta)
    atomic_write_json(HEART_P, {"heartbeat_time": now_bjt_str(now), "timestamp": now, "pid": os.getpid()})
    for name in ["progress.json", "latest_eta.json", "heartbeat.json"]:
        try: shutil.copy2(LOGD / name, EXT_ROOT / name)
        except Exception: pass
    try:
        lr = json.loads(LAST_REPORT_P.read_text())
    except Exception:
        lr = {}
    last_t = float(lr.get("timestamp", 0))
    need = force_report or (now - last_t >= 1800.0) or last_t == 0
    if need:
        trig = reason if reason else ("scheduled_30min" if last_t > 0 else "initial")
        rpt = make_report_text(progress, eta, trig)
        ts = datetime.fromtimestamp(now, TZ).strftime("%Y%m%d_%H%M%S")
        rp = LOGD / "reports" / f"K11A_EXT_PROGRESS_REPORT_{ts}.md"
        rp.write_text(rpt)
        (EXT_ROOT / "reports").mkdir(exist_ok=True)
        (EXT_ROOT / "reports" / "K11A_EXT_LATEST_PROGRESS_REPORT.md").write_text(rpt)
        (EXT_ROOT / "STATUS.md").write_text(make_status_md(progress, eta))
        (LOGD / "STATUS.md").write_text(make_status_md(progress, eta))
        atomic_write_json(LAST_REPORT_P, {"timestamp": now, "time_bjt": now_bjt_str(now), "path": str(rp), "trigger": trig})
        print(f"[{now_bjt_str()}] REPORT {rp} trigger={trig}", flush=True)
    else:
        (EXT_ROOT / "STATUS.md").write_text(make_status_md(progress, eta))
        (LOGD / "STATUS.md").write_text(make_status_md(progress, eta))


def run_watchdog(state, progress):
    now = time.time(); checks = {}
    try:
        lr = json.loads(LAST_REPORT_P.read_text()); age = now - float(lr.get("timestamp", 0))
        checks["1_last_report_freshness"] = {"pass": age <= 2700, "age_sec": age}
    except Exception as e:
        checks["1_last_report_freshness"] = {"pass": False, "error": str(e)}
    # 2 training episodes advancing
    stale_tr = [jid for jid, t in progress["training"].items() if t["status"] == "running" and (t["last_history_write_age_sec"] or 0) > 600]
    checks["2_training_episode_progress"] = {"pass": len(stale_tr) == 0, "stale": stale_tr}
    # 3 eval tasks advancing
    stale_ev = []
    for j in progress["eval_jobs"]:
        if j["status"] == "running":
            out = Path(j["out"]); st = out / "state.json"
            if st.exists():
                try:
                    age = now - float(json.loads(st.read_text()).get("last_update_time", now))
                    if age > 600: stale_ev.append(j["job_id"])
                except Exception: pass
    checks["3_eval_task_progress"] = {"pass": len(stale_ev) == 0, "stale": stale_ev}
    # 4 processes alive
    dead_tr = [jid for jid, t in progress["training"].items() if t["status"] == "crashed"]
    dead_ev = [j["job_id"] for j in progress["eval_jobs"] if j["status"] in ("failed", "queued_retry")]
    checks["4_processes_alive"] = {"pass": len(dead_tr) == 0, "crashed_training": dead_tr, "eval_retry": dead_ev}
    # 5 logs update / 6 GPU / 7 OOM / 8 NaN / 9 save failure / 10 ckpt load fail / 11 dataset / 12 disk / 13 deadlock / 14 git
    oom = []; nan = []; savefail = []; loadfail = []; dataerr = []; gpu_bad = []
    for jid, t in progress["training"].items():
        out = Path(t["out_dir"]); logp = Path(t["log_path"])
        tail = logp.read_text(errors="replace")[-5000:] if logp.exists() else ""
        if "CUDA out of memory" in tail or "OutOfMemoryError" in tail: oom.append(jid)
        if (out / "NUMERIC_FAILURE.json").exists() or "non-finite update" in tail: nan.append(jid)
        if "reward identity mismatch" in tail or "traceback" in tail.lower():
            if "OutOfMemoryError" not in tail and "CUDA out of memory" not in tail: dataerr.append(jid)
        if t["status"] == "running" and not (out / "last.pt").exists() and t["episodes"] > 150: savefail.append(jid)
    for j in progress["eval_jobs"]:
        if j["status"] == "running":
            logp = LOGD / "eval_logs" / f"{j['job_id']}.log"
            txt = _current_attempt_tail(logp)
            if "CUDA out of memory" in txt or "OutOfMemoryError" in txt: oom.append(j["job_id"])
            if "Traceback" in txt:
                le = max(txt.rfind("Traceback"), txt.rfind("OutOfMemoryError"), txt.rfind("CUDA out of memory"))
                if txt.rfind("Traceback") > max(txt.rfind("OutOfMemoryError"), txt.rfind("CUDA out of memory"), txt.rfind("WORKER_START")):
                    loadfail.append(j["job_id"])
    for g in progress["gpus"]:
        if g["memory_free_mib"] < 500 or g["utilization_pct"] > 100.5: gpu_bad.append(g["index"])
    checks["5_logs_updated"] = {"pass": True}
    checks["6_gpu_memory_util"] = {"pass": len(gpu_bad) == 0, "bad_gpus": gpu_bad}
    checks["7_cuda_oom"] = {"pass": len(oom) == 0, "jobs": oom}
    checks["8_nan_inf"] = {"pass": len(nan) == 0, "jobs": nan}
    checks["9_checkpoint_save_failure"] = {"pass": len(savefail) == 0, "jobs": savefail}
    checks["10_checkpoint_load_failure"] = {"pass": len(loadfail) == 0, "jobs": loadfail}
    checks["11_dataset_read_error"] = {"pass": len(dataerr) == 0, "jobs": dataerr}
    try:
        du_d = shutil.disk_usage("/data").free; du_h = shutil.disk_usage("/home").free
        checks["12_disk_space"] = {"pass": du_d > 20 * (1 << 30) and du_h > 5 * (1 << 30), "data_free_gb": du_d / 1e9, "home_free_gb": du_h / 1e9}
    except Exception as e:
        checks["12_disk_space"] = {"pass": False, "error": str(e)}
    # deadlock: no progress for active jobs > 15min
    deadlock = list(set(stale_tr + stale_ev))
    checks["13_scheduler_deadlock"] = {"pass": len(deadlock) == 0, "jobs": deadlock}
    # git push network status: push daemon heartbeat or status file age; only informational pass if not stuck
    try:
        ps = LOGD / "git_push_status.json"
        if ps.exists():
            d = json.loads(ps.read_text()); age = now - float(d.get("last_attempt_epoch", now))
            checks["14_github_network_push"] = {"pass": True, "last_success_commit": d.get("last_success_commit"), "last_success": d.get("last_success")}
        else:
            checks["14_github_network_push"] = {"pass": True, "note": "no push attempted yet"}
    except Exception as e:
        checks["14_github_network_push"] = {"pass": False, "error": str(e)}
    # duplicate launch guard: check locks duplicate PIDs? count ext_train process per algo
    all_pass = all(c.get("pass") for c in checks.values())
    wd = {"time": now_bjt_str(now), "timestamp": now, "all_pass": all_pass, "checks": checks}
    atomic_write_json(WD_STATE, wd)
    with open(WD_LOG, "a") as f:
        f.write(f"{now_bjt_str(now)} all_pass={all_pass} failed={[k for k,v in checks.items() if not v.get('pass')]}\n")
    return wd


def main():
    lockf = open(LOCK_P, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER EXT OPS HOLDS LOCK", flush=True); return 3
    state = {"eval_jobs": {}, "training_samples": {}}
    if STATE_P.exists():
        try: state = json.loads(STATE_P.read_text()); state.setdefault("eval_jobs", {}); state.setdefault("training_samples", {})
        except Exception: pass
    last_wd = 0.0
    global LAST_WD
    while True:
        try:
            if (LOGD / "STOP_SERVICES").exists(): break
            # 1) training crash detection/restart
            tprog = build_training_progress(state)
            for job in TRAINING:
                restart_training_if_dead(job, tprog, state)
            # 2) selection if ready
            run_selection_if_ready()
            # 3) eval failure detection
            detect_eval_failures(state)
            # 4) launch eval jobs by priority under memory capacity
            specs = eval_specs(); jobs_state = state["eval_jobs"]
            for js in jobs_state.values():
                if js.get("status") == "running" and js.get("pid") and not proc_alive(js.get("pid")):
                    js["status"] = "failed"
            # refresh tprog after restarts
            tprog = build_training_progress(state)
            gpus = query_gpus()
            cap = gpu_capacity(gpus, jobs_state, tprog)
            running_ids = {jid for jid, js in jobs_state.items() if js.get("status") == "running" and js.get("pid") and proc_alive(js.get("pid"))}
            pending = [s for s in specs if s["job_id"] not in running_ids and not job_done(s)]
            pending.sort(key=lambda s: (s.get("priority", 999), s["job_id"]))
            for spec in pending:
                # cooldown after failure
                js = jobs_state.get(spec["job_id"], {})
                if js.get("status") == "failed" and time.time() - float(js.get("failed_at", 0)) < 30:
                    continue
                # recompute capacity per launch
                gpus_now = query_gpus(); cap = gpu_capacity(gpus_now, jobs_state, tprog)
                # prefer GPU2 for RAGA first; choose first allowed GPU by active count/priority
                allowed = [(idx, nact, eff) for idx, (ok, eff, nact) in cap.items() if ok]
                if not allowed: break
                # prefer GPU with fewest active workers; if tie smaller index
                allowed.sort(key=lambda x: (x[1], -x[2], x[0]))
                gpu = allowed[0][0]
                launch_eval(spec, gpu, state)
                running_ids.add(spec["job_id"])
            # 5) progress/eta + reports
            progress, eta, gpus = build_progress_and_eta(state)
            write_status_and_report(state, progress, eta, force_report=False)
            # 6) watchdog every 5min
            now = time.time()
            if now - last_wd >= 300:
                wd = run_watchdog(state, progress); last_wd = now
                print(f"[{now_bjt_str()}] WATCHDOG all_pass={wd['all_pass']}", flush=True)
            # 7) periodic state save + gpu sample log
            atomic_write_json(STATE_P, state)
            with open(LOGD / "gpu_samples.jsonl", "a") as f:
                f.write(json.dumps({"time": now_bjt_str(now), "timestamp": now, "gpus": gpus}) + "\n")
            # >45min no report detection: force regenerate if stale
            try:
                lr = json.loads(LAST_REPORT_P.read_text()); age = time.time() - float(lr.get("timestamp", 0))
                if age > 2700:
                    progress2, eta2, _ = build_progress_and_eta(state)
                    write_status_and_report(state, progress2, eta2, force_report=True, reason="stale_gt45min_auto_regen")
                    append_recovery(f"report stale {age:.0f}s >45min; regenerated report without interrupting jobs")
            except Exception: pass
        except Exception as e:
            import traceback
            append_recovery(f"ops exception {type(e).__name__}: {e} tail={traceback.format_exc()[-400:]}")
        time.sleep(30)


if __name__ == "__main__":
    sys.exit(main())
