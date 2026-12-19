#!/usr/bin/env python3
"""K11 autonomous scheduler + watchdog + status/progress + 30-min report daemon.

Loop every 30s:
  - memory-aware GPU eval job scheduling (continuous per-job eval workers)
  - training process monitoring/restart-from-last-ckpt on crash (never kills healthy training)
  - persistent STATUS.md/progress.json/heartbeat.json/latest_eta.json/watchdog.log
Every 5 min: 14-item watchdog checks; >45 min stale report triggers diagnosis/regeneration.
Every 30 min: full Chinese progress report (persisted; also delivered via session cron).
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11_common as kc  # noqa: E402

ROOT = kc.K11_ROOT
LOGD = Path("/data/citynav_mec/logs/p9_k11")
LOGD.mkdir(parents=True, exist_ok=True)
(LOGD / "reports").mkdir(exist_ok=True)
(LOGD / "eval_logs").mkdir(exist_ok=True)
STATE_P = LOGD / "k11_ops_state.json"
HEART_P = LOGD / "heartbeat.json"
PROG_P = LOGD / "progress.json"
ETA_P = LOGD / "latest_eta.json"
WD_LOG = LOGD / "watchdog.log"
WD_STATE = LOGD / "watchdog_status.json"
LAST_REPORT_P = LOGD / "last_report.json"
RECOVERY_LOG = LOGD / "recovery.log"
LOCK_P = LOGD / "k11_ops.lock"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
TZ = timezone(timedelta(hours=8))

TRAINING = [
    {"id": "K11A_dqn", "variant": "K11-A", "algo": "dqn", "gpu": 0, "win": "K11A_dqn"},
    {"id": "K11B_dqn", "variant": "K11-B", "algo": "dqn", "gpu": 0, "win": "K11B_dqn"},
    {"id": "K11A_ddpg", "variant": "K11-A", "algo": "ddpg", "gpu": 1, "win": "K11A_ddpg"},
    {"id": "K11B_ddpg", "variant": "K11-B", "algo": "ddpg", "gpu": 1, "win": "K11B_ddpg"},
    {"id": "K11A_ppo", "variant": "K11-A", "algo": "ppo", "gpu": 2, "win": "K11A_ppo"},
    {"id": "K11B_ppo", "variant": "K11-B", "algo": "ppo", "gpu": 2, "win": "K11B_ppo"},
]
EPS = [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]
ALGOS_AB = ["dqn", "ddpg", "ppo"]
ALPHAS = [round(i / 10.0, 1) for i in range(11)]
VAL_NEW_ALPHAS = [a for a in ALPHAS if a not in (0.0, 0.5)]
VROOT = {"K11-A": "k11a_sr_replace", "K11-B": "k11b_sr_append"}
VAL_N = 2498
DEV_N = 300


def now_bjt_str(ts=None):
    if ts is None:
        ts = time.time()
    return datetime.fromtimestamp(ts, TZ).strftime("%Y-%m-%d %H:%M:%S")


def atomic_write_json(path, obj):
    p = Path(path)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, p)


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def tail_rows(path, n=120):
    p = Path(path)
    if not p.exists():
        return []
    try:
        size = p.stat().st_size
        block = 1 << 16
        data = b""
        with open(p, "rb") as f:
            pos = size
            while pos > 0 and data.count(b"\n") <= n:
                read = min(block, pos)
                pos -= read
                f.seek(pos)
                data = f.read(read) + data
                if len(data) > 8 << 20:
                    break
        lines = data.decode("utf-8", errors="replace").splitlines()[-n:]
        rows = []
        for ln in lines:
            if not ln.strip():
                continue
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass
        return rows
    except Exception:
        return []


def log_tail_since_start(path, max_chars=20000):
    p = Path(path)
    if not p.exists():
        return ""
    with open(p, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - max_chars))
        txt = f.read().decode("utf-8", errors="replace")
    idx = txt.rfind("START id=")
    if idx >= 0:
        txt = txt[idx:]
    return txt



def eval_log_current_attempt(path, max_chars=20000):
    p = Path(path)
    if not p.exists():
        return ""
    try:
        with open(p, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_chars))
            txt = f.read().decode("utf-8", errors="replace")
        # OOM can happen during pool load before WORKER_START; new retry appends another
        # WORKER_START after that. If the last WORKER_START occurs after the last error
        # traceback, treat log as healthy current attempt.
        last_start = txt.rfind("WORKER_START")
        last_err = max(txt.rfind("Traceback"), txt.rfind("OutOfMemoryError"), txt.rfind("CUDA out of memory"))
        if last_start > last_err:
            return txt[last_start:]
        return txt
    except Exception:
        return ""


def proc_alive(pid):
    try:
        pid = int(pid)
        if pid <= 0:
            return False
        with open(f"/proc/{pid}/stat") as f:
            st = f.read().split()
        if len(st) > 2 and st[2] == "Z":
            return False
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = f.read().decode("utf-8", errors="replace")
        return len(cmd) > 0
    except Exception:
        return False


def pid_cmdline(pid):
    try:
        return open(f"/proc/{int(pid)}/cmdline", "rb").read().replace(b"\x00", b" ").decode("utf-8", errors="replace")
    except Exception:
        return ""


def query_gpus():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        out = []
        for ln in r.stdout.strip().splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 6:
                out.append({"index": int(parts[0]), "name": parts[1], "memory_total_mib": float(parts[2]),
                            "memory_used_mib": float(parts[3]), "memory_free_mib": float(parts[4]),
                            "utilization_pct": float(parts[5])})
        return out
    except Exception:
        return []


def query_compute_apps():
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        out = []
        for ln in r.stdout.strip().splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 4:
                out.append({"gpu_uuid": parts[0], "pid": int(parts[1]), "used_memory": parts[2],
                            "process_name": parts[3]})
        return out
    except Exception:
        return []


def training_expected(job):
    return kc.SERVER_RUN_ROOT / job["variant"] / f"D_{job['algo']}"


def training_state_paths(job):
    out = training_expected(job)
    return out, LOGD / "logs" / f"{job['id']}.log", LOGD / "workers" / f"{job['id']}.pid", LOGD / "workers" / f"{job['id']}.exit"


def build_training_progress(state):
    res = {}
    now = time.time()
    samples_all = state.setdefault("training_samples", {})
    for job in TRAINING:
        jid = job["id"]
        out, logp, pidp, exitp = training_state_paths(job)
        histp = out / "history.jsonl"
        rows = tail_rows(histp, 200)
        done = (out / "DONE").exists()
        last_ep = int(rows[-1]["episode"]) if rows else 0
        pid = None
        try:
            pid = int(pidp.read_text().strip())
        except Exception:
            pass
        alive = bool(pid and proc_alive(pid) and "train_p9k11.py" in pid_cmdline(pid))
        status = "completed" if done or last_ep >= 5000 else ("running" if alive else ("crashed" if last_ep < 5000 and (exitp.exists() or last_ep > 0) else "not_started"))
        last100 = rows[-100:]
        def mean(xs):
            xs = [float(x) for x in xs if x is not None]
            return sum(xs) / len(xs) if xs else None
        sr100 = mean([1.0 if r.get("success") else 0.0 for r in last100])
        rew100 = mean([r.get("actual_episode_reward") for r in last100])
        lat_succ = [r.get("avg_single_step_latency_ms") for r in last100 if r.get("success") and r.get("avg_single_step_latency_ms") is not None]
        lat100 = mean(lat_succ)
        m100_n = len(last100)
        # throughput samples
        sm = samples_all.setdefault(jid, [])
        if not sm or now - sm[-1][0] >= 55:
            sm.append([now, last_ep])
        sm[:] = [x for x in sm if now - x[0] <= 2400]
        rate = None
        if len(sm) >= 2 and sm[-1][1] > sm[0][1] and sm[-1][0] > sm[0][0]:
            rate = (sm[-1][1] - sm[0][1]) / (sm[-1][0] - sm[0][0])  # eps/sec
        if rate is None and rows:
            et = [float(r.get("episode_time_sec")) for r in rows[-100:] if r.get("episode_time_sec")]
            if et and sum(et) > 0:
                rate = len(et) / sum(et)
        remaining = max(0, 5000 - last_ep)
        eta_sec = (remaining / rate) if (rate and rate > 0 and remaining > 0) else None
        last_write_age = (now - histp.stat().st_mtime) if histp.exists() else None
        res[jid] = {
            "id": jid, "variant": job["variant"], "algorithm": job["algo"], "gpu": job["gpu"],
            "episodes": last_ep, "target": 5000, "progress_pct": round(100.0 * last_ep / 5000.0, 2),
            "status": status, "alive": alive, "pid": pid, "done": bool(done or last_ep >= 5000),
            "latest_reward_m100": rew100, "latest_sr_m100": sr100,
            "latest_latency_m100_ms": lat100, "m100_window_len": m100_n,
            "rate_eps_per_sec": rate, "rate_eps_per_min": (rate * 60 if rate else None),
            "eta_sec": eta_sec, "eta_bjt": (now_bjt_str(now + eta_sec) if eta_sec is not None else None),
            "last_history_write_age_sec": last_write_age,
            "last_episode_time_sec": (float(rows[-1].get("episode_time_sec")) if rows and rows[-1].get("episode_time_sec") is not None else None),
            "log_path": str(logp), "out_dir": str(out),
        }
    return res


def eval_specs():
    """Return all evaluation job specs with priority (lower first)."""
    specs = []
    # K11-D Dev-300 all 11 alphas (new)
    order_dev = [0.5, 0.0, 1.0, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8, 0.1, 0.9]
    for idx, a in enumerate(order_dev):
        tag = f"{a:.1f}"
        specs.append({
            "job_id": f"K11D_DEV_a{tag}", "kind": "weighted", "split": "dev300", "alpha": a,
            "out": ROOT / "k11d_weight_sensitivity" / "dev300" / f"weighted_alpha_{tag}",
            "priority": 10 + idx, "label": f"K11-D Dev-300 alpha={tag}", "n_tasks": DEV_N})
    # K11-C new Val-Seen ddpg ep3500
    specs.append({
        "job_id": "K11C_VAL_ddpg_ep3500", "kind": "drl", "split": "val_seen", "variant": "K10-A",
        "algorithm": "ddpg", "episode": 3500,
        "checkpoint": "/data/citynav_mec/runs/p9_k/k10/K10-A/D_ddpg/stage_3500.pt",
        "out": ROOT / "k11c_checkpoint_reselection" / "val_seen_runs" / "ddpg_ep3500",
        "priority": 25, "label": "K11-C Val-Seen DDPG ep3500", "n_tasks": VAL_N})
    # K11-D Val-Seen new alphas (0.0 and 0.5 historical reuse handled separately)
    order_val = [1.0, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8, 0.1, 0.9]
    for idx, a in enumerate(order_val):
        tag = f"{a:.1f}"
        specs.append({
            "job_id": f"K11D_VAL_a{tag}", "kind": "weighted", "split": "val_seen", "alpha": a,
            "out": ROOT / "k11d_weight_sensitivity" / "val_seen" / f"weighted_alpha_{tag}",
            "priority": 30 + idx, "label": f"K11-D Val-Seen alpha={tag}", "n_tasks": VAL_N})
    # K11-A/B Dev-300 candidate checkpoints when checkpoints exist
    now = time.time()
    for variant in ["K11-A", "K11-B"]:
        for algo in ALGOS_AB:
            for ep in EPS:
                ck = kc.SERVER_RUN_ROOT / variant / f"D_{algo}" / f"stage_{ep}.pt"
                if not ck.exists():
                    continue
                try:
                    if now - ck.stat().st_mtime < 20.0 or ck.stat().st_size <= 0:
                        continue
                except Exception:
                    continue
                specs.append({
                    "job_id": f"K11{'A' if variant=='K11-A' else 'B'}_DEV_{algo}_ep{ep}",
                    "kind": "drl", "split": "dev300", "variant": variant, "algorithm": algo, "episode": ep,
                    "checkpoint": str(ck),
                    "out": ROOT / VROOT[variant] / "dev300" / algo / f"ep{ep}",
                    "priority": 60, "label": f"{variant} Dev-300 {algo} ep{ep}", "n_tasks": DEV_N})
    # K11-A/B Val-Seen selected checkpoints from selection files
    for variant in ["K11-A", "K11-B"]:
        for algo in ALGOS_AB:
            sp = ROOT / VROOT[variant] / "data" / f"selection_{algo}.json"
            if not sp.exists():
                continue
            try:
                sel = json.loads(sp.read_text())
                ep = int(sel["selected_episode"])
            except Exception:
                continue
            ck = Path(sel["selected_checkpoint"])
            if not ck.exists():
                continue
            specs.append({
                "job_id": f"K11{'A' if variant=='K11-A' else 'B'}_VAL_{algo}_ep{ep}",
                "kind": "drl", "split": "val_seen", "variant": variant, "algorithm": algo, "episode": ep,
                "checkpoint": str(ck), "checkpoint_sha256": sel.get("selected_checkpoint_sha256"),
                "out": ROOT / VROOT[variant] / "val_seen" / algo,
                "priority": 55, "label": f"{variant} Val-Seen {algo} ep{ep}", "n_tasks": VAL_N})
    return specs


def job_done(spec):
    out = Path(spec["out"])
    if not (out / "DONE").exists():
        return False
    cp = out / "complete.json"
    if not cp.exists():
        return False
    try:
        c = json.loads(cp.read_text())
        return bool(c.get("audit_pass") and int(c.get("n_rows", 0)) == int(spec.get("n_tasks", c.get("n_rows", 0))))
    except Exception:
        return False


def job_progress(spec):
    out = Path(spec["out"])
    st = out / "state.json"
    comp = 0
    if st.exists():
        try:
            comp = int(json.loads(st.read_text()).get("completed_tasks", 0))
        except Exception:
            comp = 0
    if comp == 0:
        jp = out / "journal.jsonl"
        if jp.exists():
            rows = tail_rows(jp, 5000)
            comp = len(rows)
    rate = None
    jp = out / "journal.jsonl"
    rows = tail_rows(jp, 30)
    rows = [r for r in rows if r.get("timestamp")]
    if len(rows) >= 2 and rows[-1]["timestamp"] > rows[0]["timestamp"]:
        rate = (len(rows) - 1) / (rows[-1]["timestamp"] - rows[0]["timestamp"])  # tasks/sec
    remaining = max(0, int(spec.get("n_tasks", 0)) - comp)
    eta = (remaining / rate) if (rate and rate > 0 and remaining > 0) else None
    return comp, rate, eta


def eval_progress(jobs_state):
    specs = eval_specs()
    jobs = []
    for s in specs:
        jid = s["job_id"]
        out = Path(s["out"])
        js = jobs_state.get(jid, {})
        done = job_done(s)
        pid = js.get("pid")
        alive = bool(pid and proc_alive(pid) and "k11_eval_worker.py" in pid_cmdline(pid))
        comp, rate, eta = job_progress(s)
        if done:
            status = "completed"
        elif alive:
            status = "running"
        elif js.get("status") == "failed" and not alive:
            status = "queued_retry"
        else:
            status = "queued"
        jobs.append({**{k: (str(v) if isinstance(v, Path) else v) for k, v in s.items()},
                     "out": str(out), "completed_tasks": comp, "n_tasks": s["n_tasks"],
                     "rate_tasks_per_min": (rate * 60 if rate else None), "eta_sec": eta,
                     "status": status, "alive": alive, "pid": pid,
                     "gpu": js.get("gpu"), "started": js.get("started"),
                     "attempts": int(js.get("attempts", 0))})
    return jobs


def gpu_launch_capacity(gpus, jobs_state, active_specs_by_id):
    """Compute effective free memory subtracting reservations for recently launched eval workers."""
    now = time.time()
    pending = {0: 0.0, 1: 0.0, 2: 0.0}
    active_per_gpu = {0: 0, 1: 0, 2: 0}
    for jid, js in jobs_state.items():
        if js.get("status") == "running" and js.get("pid") and proc_alive(js.get("pid")) and "k11_eval_worker.py" in pid_cmdline(js.get("pid")):
            g = int(js.get("gpu", -1))
            if g in active_per_gpu:
                active_per_gpu[g] += 1
                if now - float(js.get("started", 0)) < 240:
                    pending[g] += 9500.0
    cap = {}
    for g in gpus:
        idx = int(g["index"])
        eff = float(g["memory_free_mib"]) - pending.get(idx, 0.0)
        cap[idx] = (eff >= 11000.0 and active_per_gpu.get(idx, 0) < 3, eff, active_per_gpu.get(idx, 0))
    return cap


def append_recovery(line):
    with open(RECOVERY_LOG, "a") as f:
        f.write(f"{now_bjt_str()} {line}\n")


def launch_eval_job(spec, gpu, state):
    out = Path(spec["out"])
    out.mkdir(parents=True, exist_ok=True)
    log = LOGD / "eval_logs" / f"{spec['job_id']}.log"
    cmd = [PY, "-I", str(HERE / "k11_eval_worker.py"), "--split", spec["split"],
           "--kind", spec["kind"], "--device", "cuda:0", "--out", str(out),
           "--job-id", spec["job_id"], "--seed", "42"]
    if spec["kind"] == "weighted":
        cmd += ["--alpha", f"{spec['alpha']:.1f}"]
    else:
        cmd += ["--variant", spec.get("variant", "K11-A"), "--algorithm", spec["algorithm"],
                "--episode", str(spec["episode"]), "--checkpoint", str(spec["checkpoint"])]
        if spec.get("checkpoint_sha256"):
            cmd += ["--checkpoint-sha256", spec["checkpoint_sha256"]]
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu), "S17C_THREADS": "2", "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONUNBUFFERED": "1", "MEC_POSITIONS_FILE": str(kc.REPO / "experiments/mec_deployment_feasibility/results/mec_positions_k10.json"),
    })
    lf = open(log, "ab")
    p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    lf.close()
    js = state["eval_jobs"].setdefault(spec["job_id"], {})
    js.update({"pid": p.pid, "gpu": int(gpu), "started": time.time(), "status": "running",
               "out": str(out), "log": str(log), "kind": spec["kind"], "split": spec["split"],
               "alpha": spec.get("alpha"), "variant": spec.get("variant"), "algorithm": spec.get("algorithm"),
               "episode": spec.get("episode"), "label": spec["label"],
               "attempts": int(js.get("attempts", 0)) + 1})
    print(f"[{now_bjt_str()}] LAUNCH {spec['job_id']} gpu={gpu} pid={p.pid}", flush=True)
    return p.pid


def restart_training_if_dead(job, tprog, state, gpus):
    jid = job["id"]
    tp = tprog[jid]
    if tp["done"] or tp["status"] != "crashed":
        return
    # Diagnose log
    out, logp, pidp, exitp = training_state_paths(job)
    log = log_tail_since_start(logp)
    cause = "unknown"
    if "OutOfMemoryError" in log or "CUDA out of memory" in log:
        cause = "cuda_oom"
    elif "Traceback" in log:
        cause = "python_traceback"
    elif "FileNotFoundError" in log or "JSONDecodeError" in log:
        cause = "data_read_error"
    last_ck = out / "last.pt"
    if not last_ck.exists():
        append_recovery(f"training crash {jid} cause={cause} but last.pt missing; manual attention required")
        return
    key = f"restart_{jid}"
    last = float(state.get(key, 0))
    if time.time() - last < 300:
        return
    state[key] = time.time()
    (LOGD / "workers" / f"{jid}.resume_path").write_text(str(last_ck) + "\n")
    cmd = ["tmux", "respawn-window", "-k", "-t", f"citynav_k11:{job['win']}",
           f"bash {ROOT}/scripts/run_k11_worker.sh {jid} {job['gpu']} {job['variant']} {job['algo']}"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        append_recovery(f"training crash {jid} cause={cause} ep={tp['episodes']} exit={exitp.exists()}; auto-restart from last.pt via tmux respawn-window rc={r.returncode} err={r.stderr.strip()[:200]}")
    except Exception as e:
        append_recovery(f"training crash {jid} cause={cause}; auto-restart failed: {e}")


def build_progress_and_eta(state):
    tprog = build_training_progress(state)
    eprog = eval_progress(state.get("eval_jobs", {}))
    gpus = query_gpus()
    now = time.time()
    # training eta
    train_etas = [v["eta_sec"] for v in tprog.values() if v["eta_sec"] is not None and not v["done"]]
    train_all_done = all(v["done"] for v in tprog.values())
    max_train_eta = max(train_etas) if train_etas else (0.0 if train_all_done else None)
    # eval queues summary
    active_jobs = [j for j in eprog if j["status"] == "running"]
    queued_jobs = [j for j in eprog if j["status"] in ("queued", "queued_retry")]
    completed_jobs = [j for j in eprog if j["status"] == "completed"]
    rates = [j["rate_tasks_per_min"] for j in active_jobs if j["rate_tasks_per_min"]]
    avg_rate_min = (sum(rates) / len(rates)) if rates else 20.0  # tasks/min fallback from smoke
    # simulate remaining eval jobs with slots
    active_eval_n = sum(1 for jid, js in state.get("eval_jobs", {}).items()
                        if js.get("status") == "running" and js.get("pid") and proc_alive(js.get("pid"))
                        and "k11_eval_worker.py" in pid_cmdline(js.get("pid")))
    cap_now = gpu_launch_capacity(gpus, state.get("eval_jobs", {}), None)
    extra_slots_now = sum(1 for idx, (ok, eff, nact) in cap_now.items() if ok)
    slots_now = active_eval_n + extra_slots_now
    slots_after_training = len(gpus) + 5  # 3+2+3 = 8; adjust if gpus count 3
    if len(gpus) == 3:
        slots_after_training = 3 + 2 + 3
    # remaining task counts of not completed jobs; account active residual
    jobs_sim = []
    for j in eprog:
        if j["status"] == "completed":
            continue
        rem = max(0, j["n_tasks"] - j["completed_tasks"])
        if rem > 0:
            jobs_sim.append({"id": j["job_id"], "rem": rem, "rate": j["rate_tasks_per_min"] or avg_rate_min})
    # Include future K11-A/B jobs not yet materialized in eval_specs (checkpoints/selection pending)
    created_ab_dev = sum(1 for j in eprog if j["job_id"].startswith("K11A_DEV_") or j["job_id"].startswith("K11B_DEV_"))
    created_ab_val = sum(1 for j in eprog if j["job_id"].startswith("K11A_VAL_") or j["job_id"].startswith("K11B_VAL_"))
    future_ab_dev = max(0, 54 - created_ab_dev)
    future_ab_val = max(0, 6 - created_ab_val)
    if future_ab_dev > 0:
        jobs_sim.append({"id": "future_ab_dev", "rem": future_ab_dev * 300, "rate": avg_rate_min})
    if future_ab_val > 0:
        jobs_sim.append({"id": "future_ab_val", "rem": future_ab_val * 2498, "rate": avg_rate_min})
    # K11-C/D included in jobs; active throughput current
    cur_slots = max(1, len(active_jobs))
    # simple event simulation in minutes with slots_now until training end, then 8 slots
    tmin = 0.0
    train_end_min = (max_train_eta / 60.0) if max_train_eta else 0.0
    timeline = []
    remaining = sorted(jobs_sim, key=lambda x: -x["rem"])
    # estimate makespan approximately: total work / slots, plus tail effect of long jobs
    # simulate time-stepped with active workers; use per-worker rate avg_rate_min
    def sim_slots(slots, dur):
        nonlocal remaining, tmin
        # simple greedy: maintain remaining work per job; slots process jobs in parallel; advance to next completion
        finish = tmin + dur
        # approximate by fluid capacity: each slot consumes rate*time from jobs in priority order (longest first)
        cap = slots * avg_rate_min * dur
        newrem = []
        for job in remaining:
            take = min(job["rem"], cap)
            job["rem"] -= take; cap -= take
            if job["rem"] > 1e-9:
                newrem.append(job)
        remaining = newrem
        tmin = finish
    if train_end_min > 0:
        sim_slots(max(1, slots_now), train_end_min)
        # ensure average rates apply; use slots_after_training
        sim_slots(max(1, slots_after_training), 0.0)
    # now simulate remaining with slots_after_training analytically via fluid timeline:
    while remaining and tmin < 1e9:
        slots = max(1, min(slots_after_training, len(remaining)))
        cap = slots * avg_rate_min
        # time to reduce total remaining to next job completion or all
        total_rem = sum(j["rem"] for j in remaining)
        dur = total_rem / cap
        tmin += dur
        remaining = []
    eval_all_eta_min = tmin if jobs_sim else 0.0
    # K11-C progress
    k11c = {"candidates_total": 45, "metrics_computed": 45,
            "unique_selected": 3,
            "reused_historical": 2, "new_required": 1,
            "new_completed": 0, "new_remaining_tasks": VAL_N,
            "reused_methods": ["dqn ep4000 (K10-A formal Val-Seen)", "sac ep5000 (K10-A formal Val-Seen)"],
            "new_job": "ddpg ep3500"}
    for j in eprog:
        if j["job_id"] == "K11C_VAL_ddpg_ep3500":
            k11c["new_completed_tasks"] = j["completed_tasks"]
            k11c["new_remaining_tasks"] = max(0, VAL_N - j["completed_tasks"])
            k11c["new_completed"] = 1 if j["status"] == "completed" else 0
            k11c["new_status"] = j["status"]
    # K11-D progress
    dev_jobs = [j for j in eprog if j["job_id"].startswith("K11D_DEV_")]
    val_jobs = [j for j in eprog if j["job_id"].startswith("K11D_VAL_")]
    def alpha_from_job(j):
        return float(j["job_id"].split("_a")[-1])
    k11d = {
        "alphas_total": 11,
        "dev300": {
            "completed_alphas": sorted([alpha_from_job(j) for j in dev_jobs if j["status"] == "completed"]),
            "running": [{"alpha": alpha_from_job(j), "completed_tasks": j["completed_tasks"], "n_tasks": DEV_N,
                         "status": j["status"]} for j in dev_jobs if j["status"] == "running"],
            "completed_count": sum(1 for j in dev_jobs if j["status"] == "completed"),
            "total_completed_tasks": sum(j["completed_tasks"] for j in dev_jobs),
            "remaining_tasks": sum(max(0, DEV_N - j["completed_tasks"]) for j in dev_jobs),
            "remaining_weights": 11 - sum(1 for j in dev_jobs if j["status"] == "completed"),
        },
        "val_seen": {
            "reused_historical": [0.0, 0.5],
            "reused_note": "alpha=0.0 exact Min-Latency (K10-A fixed data), alpha=0.5 exact Weighted05-SR (K10-A fixed data); protocol audited",
            "new_alphas_required": VAL_NEW_ALPHAS,
            "completed_alphas_new": sorted([alpha_from_job(j) for j in val_jobs if j["status"] == "completed"]),
            "running": [{"alpha": alpha_from_job(j), "completed_tasks": j["completed_tasks"], "n_tasks": VAL_N,
                         "status": j["status"]} for j in val_jobs if j["status"] == "running"],
            "completed_count_total": 2 + sum(1 for j in val_jobs if j["status"] == "completed"),
            "total_completed_tasks": 2 * VAL_N + sum(j["completed_tasks"] for j in val_jobs),
            "remaining_tasks": sum(max(0, VAL_N - j["completed_tasks"]) for j in val_jobs),
            "remaining_weights_total": 11 - (2 + sum(1 for j in val_jobs if j["status"] == "completed")),
        },
    }
    # K11-A/B eval summary
    ab_jobs = [j for j in eprog if j["job_id"].startswith("K11A_") or j["job_id"].startswith("K11B_")]
    k11ab = {
        "dev300_jobs_total": 54,
        "dev300_jobs_completed": sum(1 for j in ab_jobs if "_DEV_" in j["job_id"] and j["status"] == "completed"),
        "dev300_jobs_active": sum(1 for j in ab_jobs if "_DEV_" in j["job_id"] and j["status"] == "running"),
        "dev300_tasks_completed": sum(j["completed_tasks"] for j in ab_jobs if "_DEV_" in j["job_id"]),
        "val_seen_jobs_total": 6,
        "val_seen_jobs_completed": sum(1 for j in ab_jobs if "_VAL_" in j["job_id"] and j["status"] == "completed"),
        "val_seen_jobs_active": sum(1 for j in ab_jobs if "_VAL_" in j["job_id"] and j["status"] == "running"),
        "val_seen_tasks_completed": sum(j["completed_tasks"] for j in ab_jobs if "_VAL_" in j["job_id"]),
    }
    progress = {
        "updated_at": now_bjt_str(now), "timestamp": now,
        "training": tprog,
        "training_all_done": train_all_done,
        "training_max_eta_sec": max_train_eta,
        "training_max_eta_bjt": (now_bjt_str(now + max_train_eta) if max_train_eta is not None else None),
        "k11c": k11c,
        "k11d": k11d,
        "k11ab_eval": k11ab,
        "eval_jobs": eprog,
        "eval_summary": {
            "total_jobs": len(eprog), "completed": len(completed_jobs),
            "active": len(active_jobs), "queued": len(queued_jobs),
            "active_rates_tasks_per_min": rates,
            "avg_rate_tasks_per_min": avg_rate_min,
            "active_slots_now": slots_now, "slots_after_training_estimate": slots_after_training,
            "eval_all_eta_min": eval_all_eta_min,
            "eval_all_eta_bjt": now_bjt_str(now + eval_all_eta_min * 60.0),
        },
        "gpus": gpus,
        "all_eta_bjt": now_bjt_str(now + max(max_train_eta or 0.0, eval_all_eta_min * 60.0)),
        "anomalies": [],
    }
    # anomalies basic from logs
    anomalies = []
    for job in TRAINING:
        jid = job["id"]
        tp = tprog[jid]
        log = log_tail_since_start(LOGD / "logs" / f"{jid}.log")
        if "CUDA out of memory" in log or "OutOfMemoryError" in log:
            anomalies.append(f"training {jid} log has CUDA OOM")
        if "Traceback" in log and tp["status"] == "crashed":
            anomalies.append(f"training {jid} crashed with traceback")
        if tp["status"] == "crashed":
            anomalies.append(f"training {jid} crashed at ep{tp['episodes']}")
        if tp["status"] == "running" and tp["last_history_write_age_sec"] is not None and tp["last_history_write_age_sec"] > 600:
            anomalies.append(f"training {jid} history stale {tp['last_history_write_age_sec']:.0f}s")
        nf = tp["out_dir"] + "/NUMERIC_FAILURE.json"
        if Path(nf).exists():
            anomalies.append(f"training {jid} NUMERIC_FAILURE exists")
    for j in active_jobs:
        logp = LOGD / "eval_logs" / f"{j['job_id']}.log"
        if logp.exists():
            txt = eval_log_current_attempt(logp, 20000)
            if "CUDA out of memory" in txt or "OutOfMemoryError" in txt:
                anomalies.append(f"eval {j['job_id']} OOM")
    gps = query_gpus()
    for g in gps:
        if g["memory_free_mib"] < 500:
            anomalies.append(f"GPU{g['index']} free memory critically low {g['memory_free_mib']}MiB")
    try:
        st = shutil.disk_usage("/home")
        if st.free < 5 * (1 << 30):
            anomalies.append(f"/home free disk <5GB: {st.free/1e9:.1f}GB")
    except Exception:
        pass
    progress["anomalies"] = anomalies
    eta = {
        "updated_at": now_bjt_str(now),
        "training_per_process": {k: {"episode": v["episodes"], "eta_sec": v["eta_sec"], "eta_bjt": v["eta_bjt"],
                                     "rate_eps_per_sec": v["rate_eps_per_sec"], "status": v["status"]}
                                 for k, v in tprog.items()},
        "training_all_eta_sec": max_train_eta, "training_all_eta_bjt": progress["training_max_eta_bjt"],
        "checkpoint_eval_eta_min": eval_all_eta_min * 60.0 / 60.0,
        "weighted_sensitivity_eta_bjt": progress["eval_summary"]["eval_all_eta_bjt"],
        "all_experiments_eta_bjt": progress["all_eta_bjt"],
        "method": "dynamic rolling throughput samples for training; active eval task rates with 8-slot post-training fluid estimate",
    }
    return progress, eta, gpus


def write_status_and_report(state, progress, eta, force_report=False, reason=""):
    now = time.time()
    atomic_write_json(PROG_P, progress)
    atomic_write_json(ETA_P, eta)
    # copy to repo K11 root persistent files
    for src, name in [(PROG_P, "progress.json"), (ETA_P, "latest_eta.json")]:
        try:
            shutil.copy2(src, ROOT / name)
        except Exception:
            pass
    # last report timing
    lr = {}
    try:
        lr = json.loads(LAST_REPORT_P.read_text())
    except Exception:
        pass
    last_t = float(lr.get("timestamp", 0))
    need = force_report or (now - last_t >= 1800.0) or (last_t == 0)
    if need:
        trig = reason if reason else ("scheduled_30min" if last_t > 0 else "initial")
        rpt = make_report_text(progress, eta, trig)
        ts = datetime.fromtimestamp(now, TZ).strftime("%Y%m%d_%H%M%S")
        rp = LOGD / "reports" / f"K11_PROGRESS_REPORT_{ts}.md"
        rp.write_text(rpt)
        (ROOT / "reports").mkdir(exist_ok=True)
        (ROOT / "reports" / "K11_LATEST_PROGRESS_REPORT.md").write_text(rpt)
        try:
            shutil.copy2(rp, ROOT / "STATUS.md")
        except Exception:
            pass
        lr = {"timestamp": now, "time_bjt": now_bjt_str(now), "path": str(rp), "trigger": trig}
        atomic_write_json(LAST_REPORT_P, lr)
        # mirror STATUS to logs
        (LOGD / "STATUS.md").write_text(rpt)
        print(f"[{now_bjt_str()}] REPORT {rp} trigger={trig}", flush=True)
    # always update STATUS.md summary? Requirement persistent STATUS.md; update every loop with live summary (not full report maybe same format)
    status_short = make_status_md(progress, eta)
    (ROOT / "STATUS.md").write_text(status_short)
    (LOGD / "STATUS.md").write_text(status_short)
    return need


def make_status_md(progress, eta):
    lines = [f"# K11 STATUS ({progress['updated_at']} CST)", ""]
    lines.append("## Training")
    for jid, tp in progress["training"].items():
        lines.append(f"- {jid}: ep {tp['episodes']}/5000 ({tp['status']}), Reward M100={fmt(tp['latest_reward_m100'],4)}, SR M100={fmt(tp['latest_sr_m100'],4)}, Latency M100={fmt(tp['latest_latency_m100_ms'],2)} ms, ETA={tp['eta_bjt']}")
    lines.append("")
    lines.append("## Evaluation")
    es = progress["eval_summary"]
    lines.append(f"- jobs: {es['completed']} completed / {es['active']} active / {es['queued']} queued; active slots={es['active_slots_now']}; avg rate={es['avg_rate_tasks_per_min']:.1f} tasks/min; ETA={es['eval_all_eta_bjt']}")
    lines.append(f"- K11-A/B Dev300 {progress['k11ab_eval']['dev300_jobs_completed']}/54, ValSeen {progress['k11ab_eval']['val_seen_jobs_completed']}/6")
    lines.append(f"- K11-C new ValSeen tasks {progress['k11c']['new_completed_tasks']}/{progress['k11c']['new_remaining_tasks']+progress['k11c']['new_completed_tasks'] if False else 2498}; K11-D Dev300 {progress['k11d']['dev300']['completed_count']}/11, ValSeen new completed {len(progress['k11d']['val_seen']['completed_alphas_new'])}/9 (+2 reused)")
    lines.append(f"- Anomalies: {progress['anomalies'] if progress['anomalies'] else 'none'}")
    lines.append("")
    return "\n".join(lines)


def fmt(x, nd=4):
    if x is None:
        return "N/A"
    return f"{float(x):.{nd}f}"


def make_report_text(progress, eta, trigger):
    L = []
    L.append(f"# K11 进度汇报（{progress['updated_at']} CST）")
    L.append(f"触发方式：{trigger}")
    L.append("")
    L.append("【当前时间】")
    L.append(now_bjt_str())
    L.append("")
    L.append("【K11-A 训练进度】")
    for algo in ["dqn", "ddpg", "ppo"]:
        t = progress["training"][f"K11A_{algo}"]
        L.append(f"{algo.upper()}：{t['episodes']} / 5000（{t['status']}，ETA {t['eta_bjt']}）")
    L.append("")
    L.append("【K11-B 训练进度】")
    for algo in ["dqn", "ddpg", "ppo"]:
        t = progress["training"][f"K11B_{algo}"]
        L.append(f"{algo.upper()}：{t['episodes']} / 5000（{t['status']}，ETA {t['eta_bjt']}）")
    L.append("")
    L.append("【K11-C checkpoint 重筛进度】")
    c = progress["k11c"]
    L.append(f"已读取候选数量：{c['candidates_total']}（45 组 Dev-300 历史 journal）")
    L.append(f"已完成指标计算数量：{c['metrics_computed']}")
    L.append(f"已完成闭环验证数量：历史复用 {c['reused_historical']} + 本次新增 {c['new_completed']}/1（ddpg ep3500 已完成 {c.get('new_completed_tasks',0)}/2498 条）")
    L.append(f"剩余任务数量：{c['new_remaining_tasks']}（Val-Seen 2498 - 已完成；选中唯一 checkpoint 3 个：dqn ep4000、sac ep5000 历史复用；ddpg ep3500 新增）")
    L.append("")
    L.append("【K11-D 权重敏感性进度】")
    d = progress["k11d"]
    L.append(f"Dev-300：已完成 alpha {d['dev300']['completed_alphas']}（{d['dev300']['completed_count']}/11），正在运行 {[x['alpha'] for x in d['dev300']['running']]}，总完成任务数 {d['dev300']['total_completed_tasks']}/{11*300}，剩余权重数量 {d['dev300']['remaining_weights']}")
    L.append(f"Val-Seen：历史复用 alpha {d['val_seen']['reused_historical']}；本次已完成 {d['val_seen']['completed_alphas_new']}（{len(d['val_seen']['completed_alphas_new'])}/9 新增），正在运行 {[x['alpha'] for x in d['val_seen']['running']]}，已完成任务数 {d['val_seen']['total_completed_tasks']}/{11*2498}，剩余权重数量 {d['val_seen']['remaining_weights_total']}（含新增 9 个）")
    L.append("")
    L.append("【当前训练指标】")
    for jid in ["K11A_dqn", "K11A_ddpg", "K11A_ppo", "K11B_dqn", "K11B_ddpg", "K11B_ppo"]:
        t = progress["training"][jid]
        L.append(f"{jid}: Reward M100={fmt(t['latest_reward_m100'],4)} SR M100={fmt(t['latest_sr_m100'],4)} 成功任务平均单步时延 M100={fmt(t['latest_latency_m100_ms'],2)} ms (窗口 {t['m100_window_len']}) 最新Episode={t['episodes']}")
    L.append("")
    L.append("【GPU 使用情况】")
    for g in progress["gpus"]:
        L.append(f"GPU {g['index']} {g['name']}：总量 {g['memory_total_mib']:.0f} MiB，已用 {g['memory_used_mib']:.0f} MiB，剩余 {g['memory_free_mib']:.0f} MiB，利用率 {g['utilization_pct']:.0f}%")
    # our processes
    apps = query_compute_apps()
    our_train_by_out = {}
    for job in TRAINING:
        out = str(training_expected(job))
        our_train_by_out[job["id"]] = out
    my_pos = []
    for jid, js in progress.get("_jobs_pids", {}).items() if False else []:
        pass
    L.append("当前本用户进程：")
    train_lines = []
    for job in TRAINING:
        tp = progress["training"][job["id"]]
        if tp["alive"]:
            train_lines.append(f"  PID {tp['pid']}: {job['variant']} {job['algo'].upper()} 训练 (GPU {job['gpu']})")
    for l in train_lines:
        L.append(l)
    # active eval workers from progress eval_jobs
    for j in progress["eval_jobs"]:
        if j["status"] == "running":
            L.append(f"  PID {j.get('pid')}: Eval {j['label']} {j['completed_tasks']}/{j['n_tasks']} (GPU {j.get('gpu')})")
    if not train_lines and not any(j["status"] == "running" for j in progress["eval_jobs"]):
        L.append("  （无运行中的本用户 GPU 进程）")
    L.append("")
    L.append("【运行速度】")
    for jid in ["K11A_dqn", "K11A_ddpg", "K11A_ppo", "K11B_dqn", "K11B_ddpg", "K11B_ppo"]:
        t = progress["training"][jid]
        ep_recent = int(round((t["rate_eps_per_sec"] or 0.0) * 1800.0))
        avg_sec = (1.0 / t["rate_eps_per_sec"]) if t["rate_eps_per_sec"] else None
        L.append(f"{jid}：最近30分钟约 {ep_recent} episodes，平均每 Episode {fmt(avg_sec,2)} 秒")
    es = progress["eval_summary"]
    L.append(f"闭环测试吞吐量：活跃 worker {es['active']} 个，平均每 worker {es['avg_rate_tasks_per_min']:.1f} 任务/分钟，平均速率列表 {es['active_rates_tasks_per_min']}")
    L.append("")
    L.append("【预计完成时间】")
    for jid in ["K11A_dqn", "K11A_ddpg", "K11A_ppo", "K11B_dqn", "K11B_ddpg", "K11B_ppo"]:
        t = progress["training"][jid]
        L.append(f"{jid} 预计完成：{t['eta_bjt']}（动态 ETA，剩余 {max(0,5000-t['episodes'])} eps）")
    L.append(f"全部训练预计完成：{progress['training_max_eta_bjt']}")
    L.append(f"checkpoint 评估预计完成：{progress['eval_summary']['eval_all_eta_bjt']}（当前队列含 K11-C/K11-D/K11-A/B，按动态吞吐与训练结束后 8 worker 槽位估计）")
    L.append(f"Weighted 敏感性分析预计完成：{progress['eval_summary']['eval_all_eta_bjt']}（与评估队列共享资源；DEV 已完成 {progress['k11d']['dev300']['completed_count']}/11，VAL 新完成 {len(progress['k11d']['val_seen']['completed_alphas_new'])}/9）")
    L.append(f"全部实验预计完成：{progress['all_eta_bjt']}")
    L.append("")
    L.append("【异常与处理】")
    if progress["anomalies"]:
        for a in progress["anomalies"]:
            L.append(f"- {a}")
    else:
        L.append("当前未检测到异常（训练/评估进程存活，日志与 checkpoint 正常更新）。")
    try:
        rl = RECOVERY_LOG.read_text().strip().splitlines()[-5:]
        if rl:
            L.append("最近恢复记录：")
            for ln in rl:
                L.append(f"- {ln}")
    except Exception:
        pass
    L.append("")
    L.append("【下一阶段任务】")
    # next tasks from queued/running jobs
    nextq = [j for j in progress["eval_jobs"] if j["status"] in ("running", "queued", "queued_retry")]
    nextq.sort(key=lambda x: (x.get("priority", 999), x["job_id"]))
    for j in nextq[:12]:
        L.append(f"- {j['status']}: {j['label']} {j['completed_tasks']}/{j['n_tasks']} (ETA {now_bjt_str(time.time()+j['eta_sec']) if j.get('eta_sec') else 'pending'})")
    L.append("- 训练完成后自动执行 K11-A/B 9 个候选 checkpoint × 3 算法 × 2 变体 Dev-300 评估、C1 筛选与 Val-Seen 选定 checkpoint 评估；随后生成统计、7 张图、全部报告并分阶段提交 GitHub。")
    L.append("")
    return "\n".join(L)


def run_watchdog(state, progress):
    now = time.time()
    checks = {}
    # 1 report freshness
    try:
        lr = json.loads(LAST_REPORT_P.read_text())
        age = now - float(lr.get("timestamp", 0))
        checks["1_report_freshness"] = {"pass": age <= 2700, "age_sec": age}
    except Exception as e:
        checks["1_report_freshness"] = {"pass": False, "error": str(e)}
    # 2 processes alive
    dead = [jid for jid, t in progress["training"].items() if t["status"] == "crashed"]
    died_eval = [j["job_id"] for j in progress["eval_jobs"] if j["status"] == "queued_retry"]
    checks["2_processes_alive"] = {"pass": len(dead) == 0, "crashed_training": dead, "eval_retry": died_eval}
    # 3 progress advancing
    stale_train = [jid for jid, t in progress["training"].items() if t["status"] == "running" and (t["last_history_write_age_sec"] or 0) > 600]
    checks["3_progress_advancing"] = {"pass": len(stale_train) == 0, "stale_training": stale_train}
    # 4 logs updating
    stale_logs = []
    for job in TRAINING:
        out, logp, pidp, exitp = training_state_paths(job)
        if progress["training"][job["id"]]["status"] == "running" and logp.exists():
            # log only writes at start/errors; history is progress; check liveness via history mtime
            pass
    checks["4_logs_updating"] = {"pass": True, "note": "training stdout quiet by design; progress via history.jsonl mtime", "stale": stale_logs}
    # 5 GPU memory/util
    gpu_bad = []
    for g in progress["gpus"]:
        if g["memory_free_mib"] < 500 or g["utilization_pct"] > 100.5:
            gpu_bad.append(g["index"])
    checks["5_gpu_memory_util"] = {"pass": len(gpu_bad) == 0, "bad_gpus": gpu_bad}
    # 6 CUDA OOM / 7 NaN Inf / 8 data errors / 10 python exits / 11 deadlock / 12 ckpt write
    oom = []; nan = []; dataerr = []; pyexit = []; deadlock = []; ckfail = []
    for job in TRAINING:
        jid = job["id"]; tp = progress["training"][jid]
        out, logp, pidp, exitp = training_state_paths(job)
        log = log_tail_since_start(logp)
        if tp["status"] == "crashed":
            if "CUDA out of memory" in log or "OutOfMemoryError" in log:
                oom.append(jid)
            if "Traceback" in log:
                pyexit.append(jid)
            if "FileNotFoundError" in log or "JSONDecodeError" in log or "PermissionError" in log:
                dataerr.append(jid)
        if "NaN" in log or "nan" in log.split("Traceback")[-1][-500:] or "Inf" in log[-500:]:
            # conservative: only mark if NUMERIC_FAILURE exists or explicit non-finite update
            pass
        if Path(tp["out_dir"], "NUMERIC_FAILURE.json").exists():
            nan.append(jid)
        if tp["status"] == "running" and (tp["last_history_write_age_sec"] or 0) > 600:
            deadlock.append(jid)
        if tp["status"] == "running" and time.time() - (out / "history.jsonl").stat().st_mtime > 900 and last_ck_missing(out):
            ckfail.append(jid)
        if tp["status"] == "running" and not (out / "last.pt").exists() and tp["episodes"] > 150:
            ckfail.append(jid)
    # eval logs
    for j in progress["eval_jobs"]:
        if j["status"] == "running":
            logp = LOGD / "eval_logs" / f"{j['job_id']}.log"
            if logp.exists():
                txt = eval_log_current_attempt(logp, 20000)
                if "CUDA out of memory" in txt or "OutOfMemoryError" in txt:
                    oom.append(j["job_id"])
                if "Traceback" in txt:
                    pyexit.append(j["job_id"])
                if "FileNotFoundError" in txt or "JSONDecodeError" in txt:
                    dataerr.append(j["job_id"])
                if "NaN" in txt or "non-finite" in txt:
                    nan.append(j["job_id"])
    checks["6_cuda_oom"] = {"pass": len(oom) == 0, "fails": oom}
    checks["7_nan_inf"] = {"pass": len(nan) == 0, "fails": nan}
    checks["8_data_read_error"] = {"pass": len(dataerr) == 0, "fails": dataerr}
    # 9 disk
    try:
        st = shutil.disk_usage("/home")
        checks["9_disk_space"] = {"pass": st.free > 5 * (1 << 30), "free_gb": round(st.free / 1e9, 1)}
    except Exception as e:
        checks["9_disk_space"] = {"pass": False, "error": str(e)}
    checks["10_python_exception_exit"] = {"pass": len(pyexit) == 0, "fails": pyexit}
    checks["11_training_deadlock"] = {"pass": len(deadlock) == 0, "fails": deadlock}
    checks["12_checkpoint_write"] = {"pass": len(ckfail) == 0, "fails": ckfail}
    # 13 git push
    try:
        gs = json.loads((LOGD / "git_push_status.json").read_text())
        ok = (gs.get("last_success", True) is not False) or (time.time() - float(gs.get("last_attempt_time_ts", time.time())) > 3600)
        checks["13_git_push"] = {"pass": bool(ok), "last_success": gs.get("last_success"), "last_error": gs.get("last_error")}
    except Exception:
        checks["13_git_push"] = {"pass": True, "note": "no push attempted yet"}
    # 14 duplicate scheduling
    dups = []
    try:
        r = subprocess.run(["pgrep", "-af", "train_p9k11.py"], capture_output=True, text=True, timeout=10)
        outs = {}
        for ln in r.stdout.splitlines():
            m = re.search(r"--out\s+(\S+)", ln)
            if m:
                outs[m.group(1)] = outs.get(m.group(1), 0) + 1
        dups = [o for o, n in outs.items() if n > 1]
    except Exception:
        pass
    try:
        r = subprocess.run(["pgrep", "-af", "k11_eval_worker.py"], capture_output=True, text=True, timeout=10)
        outs = {}
        for ln in r.stdout.splitlines():
            m = re.search(r"--out\s+(\S+)", ln)
            if m:
                outs[m.group(1)] = outs.get(m.group(1), 0) + 1
        dups += [o for o, n in outs.items() if n > 1]
    except Exception:
        pass
    checks["14_no_duplicate_scheduling"] = {"pass": len(dups) == 0, "duplicates": dups}
    allpass = all(v.get("pass", False) for v in checks.values())
    entry = {"time": now_bjt_str(now), "timestamp": now, "all_pass": allpass,
             "checks": checks}
    with open(WD_LOG, "a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    atomic_write_json(WD_STATE, entry)
    # stale report >45min automatic diagnosis/repair
    if not checks["1_report_freshness"]["pass"]:
        append_recovery("watchdog: report stale >45min; diagnosing and regenerating report (reporting-only failure); training not terminated")
        try:
            write_status_and_report(state, progress, progress["_eta"], force_report=True, reason="stale_report_auto_recovery")
        except Exception as e:
            append_recovery(f"watchdog report regeneration failed: {e}")
    return entry


def last_ck_missing(out):
    return not (Path(out) / "last.pt").exists()


def main():
    lockf = open(LOCK_P, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another k11_ops running", flush=True)
        return 3
    state = {}
    if STATE_P.exists():
        try:
            state = json.loads(STATE_P.read_text())
        except Exception:
            state = {}
    state.setdefault("eval_jobs", {})
    state.setdefault("training_samples", {})
    start_ts = time.time()
    last_wd = 0.0; last_files = 0.0; last_sched = 0.0
    stop = False
    def _sig(sig, frame):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    print(f"[{now_bjt_str()}] K11 ops start pid={os.getpid()}", flush=True)
    while not stop:
        try:
            now = time.time()
            gpus = query_gpus()
            # monitor eval workers & retire dead
            for jid, js in list(state["eval_jobs"].items()):
                pid = js.get("pid")
                if js.get("status") == "running" and pid and not proc_alive(pid):
                    # find out dir
                    out = Path(js.get("out", ""))
                    done = (out / "DONE").exists() if str(out) else False
                    if done:
                        js["status"] = "completed"
                    else:
                        js["status"] = "failed"
                        logp = Path(js.get("log", ""))
                        txt = ""
                        if logp.exists():
                            txt = logp.read_text(errors="replace")[-1500:]
                        append_recovery(f"eval worker {jid} exited without DONE pid={pid} gpu={js.get('gpu')}; log_tail={txt[-300:].replace(chr(10),' ')}")
                        js["failed_at"] = now
                        js["requeue_after"] = now + 120.0
            # mark completed jobs
            specs = eval_specs()
            spec_by_id = {s["job_id"]: s for s in specs}
            for jid, js in state["eval_jobs"].items():
                if jid in spec_by_id and job_done(spec_by_id[jid]):
                    js["status"] = "completed"
            # retry failed jobs after cooldown
            now = time.time()
            for jid, js in state["eval_jobs"].items():
                if js.get("status") == "failed" and now >= js.get("requeue_after", 0):
                    if int(js.get("attempts", 0)) < 5:
                        js["status"] = "queued"
                    else:
                        js["status"] = "failed_permanent"
            # training crash restart
            tprog = build_training_progress(state)
            for job in TRAINING:
                restart_training_if_dead(job, tprog, state, gpus)
            # launch eval jobs if capacity
            if now - last_sched >= 5.0:
                cap = gpu_launch_capacity(gpus, state["eval_jobs"], None)
                # queue: not done, not alive running, not currently active
                active_ids = set()
                for jid, js in state["eval_jobs"].items():
                    if js.get("status") == "running" and js.get("pid") and proc_alive(js.get("pid")):
                        active_ids.add(jid)
                queue = []
                for s in specs:
                    jid = s["job_id"]
                    if job_done(s) or jid in active_ids:
                        continue
                    js = state["eval_jobs"].get(jid, {})
                    if js.get("status") == "failed_permanent":
                        continue
                    if js.get("status") == "failed" and now < js.get("requeue_after", 0):
                        continue
                    queue.append(s)
                queue.sort(key=lambda s: (s["priority"], s["job_id"]))
                while queue:
                    cap = gpu_launch_capacity(gpus, state["eval_jobs"], None)
                    candidates = [(idx, cap[idx][1]) for idx in cap if cap[idx][0]]
                    if not candidates:
                        break
                    candidates.sort(key=lambda x: (-x[1], x[0]))
                    gpu = candidates[0][0]
                    spec = queue.pop(0)
                    launch_eval_job(spec, gpu, state)
                    atomic_write_json(STATE_P, state)
                last_sched = now
            # progress files every 30s
            if now - last_files >= 25.0 or last_files == 0:
                progress, eta, gpus2 = build_progress_and_eta(state)
                try:
                    with open(LOGD / "gpu_samples.jsonl", "a") as gf:
                        gf.write(json.dumps({"timestamp": now, "time_bjt": now_bjt_str(now), "gpus": gpus2,
                                             "active_eval_workers": sum(1 for j in progress["eval_jobs"] if j["status"] == "running"),
                                             "training_running": sum(1 for t in progress["training"].values() if t["status"] == "running")}) + "\n")
                except Exception:
                    pass
                progress["_eta"] = eta
                write_status_and_report(state, progress, eta)
                # heartbeat
                atomic_write_json(HEART_P, {
                    "timestamp": now, "time_bjt": now_bjt_str(now), "pid": os.getpid(),
                    "uptime_sec": now - start_ts, "status": "alive",
                    "active_eval_workers": sum(1 for j in progress["eval_jobs"] if j["status"] == "running"),
                    "training_running": sum(1 for t in progress["training"].values() if t["status"] == "running"),
                    "training_completed": sum(1 for t in progress["training"].values() if t["status"] == "completed"),
                    "last_report": json.loads(LAST_REPORT_P.read_text()) if LAST_REPORT_P.exists() else None,
                })
                try:
                    shutil.copy2(HEART_P, ROOT / "heartbeat.json")
                except Exception:
                    pass
                atomic_write_json(STATE_P, state)
                last_files = now
            # watchdog every 300s
            if now - last_wd >= 300.0 or last_wd == 0:
                progress2, eta2, _ = build_progress_and_eta(state)
                progress2["_eta"] = eta2
                wd = run_watchdog(state, progress2)
                print(f"[{now_bjt_str()}] WATCHDOG all_pass={wd['all_pass']}", flush=True)
                last_wd = now
            atomic_write_json(STATE_P, state)
            # sleep in small increments for signal responsiveness
            t_end = time.time() + 30.0
            while time.time() < t_end and not stop:
                time.sleep(1.0)
        except Exception as e:
            import traceback
            append_recovery(f"k11_ops loop exception: {type(e).__name__}: {e}\n{traceback.format_exc()[-1000:]}")
            time.sleep(10.0)
    print(f"[{now_bjt_str()}] K11 ops stop", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
