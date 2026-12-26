#!/usr/bin/env python3
"""Independent watchdog for K11-A-NetDepth-FixedLR only.

Checks every ~60s (full checks every 3 min): own ops/autopilot/report health,
task PIDs, episode/log progress, OOM/NaN/Traceback, stall/deadlock, disk/RAM,
LR/epsilon schedule consistency, network structure config, duplicates, idle GPU
resources, 45-min report staleness and PPO priority/impact. Never touches PPO
closed-loop processes, other experiments or other users.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nd_common as nd
import nd_state as st

PY = nd.PY
ROOT = nd.ROOT
LOGS = nd.SERVER_LOG
OPS = nd.OPS
STATE_P = OPS / "state.json"
WSTATE = OPS / "watchdog_state.json"
ANOM = LOGS / "watchdog_anomalies.jsonl"
REC_LOG = OPS / "RECOVERY_LOG.md"
TASKS = nd.TASKS
TASK_BY_ID = nd.TASK_BY_ID
TARGET_EPISODES = int(nd.CONFIG.get("episodes", 5000))
CFG = nd.CONFIG
GS = CFG["gpu_scheduler"]


def log(msg):
    line = f"[{nd.now_bjt()}] {msg}"
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / "watchdog.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def anomaly(kind, detail, action=""):
    rec = {"time": nd.now_bjt(), "epoch": time.time(), "kind": kind, "detail": detail, "action": action}
    ANOM.parent.mkdir(parents=True, exist_ok=True)
    with open(ANOM, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(REC_LOG, "a", encoding="utf-8") as f:
        f.write(f"{nd.now_bjt()} WATCHDOG {kind}: {detail} | action={action}\n")
    log(f"ANOMALY {kind}: {detail} | {action}")


def read_json(p, default=None):
    return nd.read_json(p, default)


def _own_alive(pid, marker):
    return nd.pid_alive(pid, marker)


def _tail(p, n=120):
    try:
        return "\n".join(nd.tail_lines(p, n))
    except Exception:
        return ""


def restart_ops(reason):
    if (OPS / "STOP_OPS").exists() or (OPS / "STOP_WATCHDOG").exists():
        return None
    try:
        old = int((OPS / "ops.pid").read_text().strip())
        if _own_alive(old, "nd_ops.py"):
            os.kill(old, signal.SIGTERM); time.sleep(2)
    except Exception:
        pass
    lf = open(LOGS / "ops.log", "ab")
    env = os.environ.copy(); env["PYTHONUNBUFFERED"] = "1"; env.pop("CUDA_VISIBLE_DEVICES", None)
    p = subprocess.Popen([PY, "-I", str(HERE / "nd_ops.py")], cwd=str(ROOT), env=env,
                         stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    lf.close()
    anomaly("ops_restart", reason, f"new_ops_pid={p.pid}")
    return p.pid


def restart_autopilot(reason):
    if (OPS / "STOP_AUTOPILOT").exists() or (OPS / "STOP_WATCHDOG").exists() or \
            (nd.FINAL / "finalized.json").exists():
        return None
    if not (HERE / "nd_autopilot.py").exists():
        return None
    try:
        old = int((OPS / "autopilot.pid").read_text().strip())
        if _own_alive(old, "nd_autopilot.py"):
            os.kill(old, signal.SIGTERM); time.sleep(2)
    except Exception:
        pass
    lf = open(LOGS / "autopilot_console.log", "ab")
    env = os.environ.copy(); env["PYTHONUNBUFFERED"] = "1"; env.pop("CUDA_VISIBLE_DEVICES", None)
    p = subprocess.Popen([PY, "-I", str(HERE / "nd_autopilot.py")], cwd=str(ROOT), env=env,
                         stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    lf.close()
    anomaly("autopilot_restart", reason, f"new_autopilot_pid={p.pid}")
    return p.pid


def check_services():
    hb = read_json(OPS / "ops_heartbeat.json", {}) or {}
    pid = hb.get("pid"); age = time.time() - float(hb.get("epoch", 0))
    if not (pid and _own_alive(pid, "nd_ops.py")):
        restart_ops(f"ops process dead pid={pid}")
    elif age > 300:
        restart_ops(f"ops heartbeat stale {age:.0f}s")
    if (HERE / "nd_autopilot.py").exists():
        ahb = read_json(OPS / "autopilot_heartbeat.json", {}) or {}
        apid = ahb.get("pid"); aage = time.time() - float(ahb.get("epoch", 0))
        all_done = (OPS / "ALL_TRAIN_DONE.json").exists()
        if not (nd.FINAL / "finalized.json").exists() and not (OPS / "STOP_AUTOPILOT").exists():
            # autopilot should be active during training/export/finalization
            if not all_done or (OPS / "ALL_TRAIN_DONE.json").exists():
                if not (apid and _own_alive(apid, "nd_autopilot.py")):
                    restart_autopilot(f"autopilot process dead pid={apid}")
                elif aage > 300:
                    restart_autopilot(f"autopilot heartbeat stale {aage:.0f}s")
    rep = read_json(nd.MONITOR / "report_state.json", None)
    start = read_json(OPS / "start.json", {}) or {}
    if rep is None:
        if time.time() - float(start.get("started_epoch", time.time())) > 2700:
            anomaly("report_missing_45min", "no 30-min report within 45min", "generate fresh report; keep training")
            subprocess.run([PY, "-I", str(HERE / "nd_state.py"), "--report", "--trigger", "watchdog_recovery"], timeout=300)
    else:
        rage = time.time() - float(rep.get("epoch", 0))
        if rage > 2700:
            anomaly("report_stale_45min", f"report age {rage:.0f}s", "generate fresh report; keep training")
            subprocess.run([PY, "-I", str(HERE / "nd_state.py"), "--report", "--trigger", "watchdog_recovery"], timeout=300)


def expected_lr_eps(algo, ep, schedule=4000):
    """FixedLR 1e-4 for all optimizers; epsilon keeps original 1.0->0.05/4000 schedule."""
    lr = 1e-4
    eps = max(0.05, 1.0 - 0.95 * (ep - 1) / max(schedule - 1, 1)) if algo in ("ddqn", "ddpg", "td3") else None
    return lr, eps


def check_tasks(full=True):
    state = read_json(STATE_P, {}) or {}
    tasks_state = state.get("tasks") or {}
    own = nd.own_running_training()
    by_task = {}
    for p in own:
        for t in TASKS:
            if t["task_name"] in p["cmd"]:
                by_task.setdefault(t["id"], []).append(p)
    problems = []
    for t in TASKS:
        tid = t["id"]; z = tasks_state.get(tid, {}); procs = sorted(by_task.get(tid, []), key=lambda x: x["pid"])
        # duplicates
        if len(procs) > 1:
            keep = procs[0]
            for p in procs[1:]:
                try:
                    os.kill(p["pid"], signal.SIGTERM)
                except Exception:
                    pass
            anomaly("duplicate_training_process", f"{tid} pids={[x['pid'] for x in procs]}",
                    f"terminated newer own duplicates {[x['pid'] for x in procs[1:]]}; kept {keep['pid']}")
        rd = Path(t["run_dir"]); hist = rd / "history.jsonl"
        n = st.hist_count(t) if hist.exists() else 0
        if (rd / "DONE").exists() and n == TARGET_EPISODES:
            if procs:
                anomaly("completed_task_has_process", f"{tid} DONE but pid alive {[x['pid'] for x in procs]}",
                        "terminate own duplicate")
                for p in procs:
                    try:
                        os.kill(p["pid"], signal.SIGTERM)
                    except Exception:
                        pass
            continue
        # network structure consistency once effective_config exists
        effp = rd / "effective_config.json"
        if effp.exists():
            try:
                eff = read_json(effp, {}) or {}
                hd = eff.get("hidden_dims") or (eff.get("config") or {}).get("hidden_dims")
                ccfg = eff.get("config") or {}
                lr_bad = False
                for k in ("lr_actor", "lr_critic", "lr_dqn", "lr_alpha"):
                    v = ccfg.get(k)
                    if v is not None and abs(float(v) - 1e-4) > 1e-12:
                        lr_bad = True
                if (hd != t["hidden_dims"] or int(eff.get("episodes", TARGET_EPISODES)) != TARGET_EPISODES or
                        eff.get("algorithm") != t["algorithm"] or eff.get("fixed_lr_experiment") is not True or lr_bad):
                    anomaly("network_config_mismatch",
                            f"{tid} eff hidden={hd} algo={eff.get('algorithm')} eps={eff.get('episodes')} fixed_lr={eff.get('fixed_lr_experiment')} lr_bad={lr_bad} expected={t['hidden_dims']}/{t['algorithm']}/{TARGET_EPISODES}/fixed1e-4",
                            "do not continue wrong config; investigate")
            except Exception as e:
                anomaly("effective_config_read_error", f"{tid}: {e}", "monitor")
        if z.get("status") == "running" and full:
            pid = z.get("pid")
            if not (pid and _own_alive(pid, "nd_train.py")):
                # ops should handle quickly; record if state stale > 120s
                le = z.get("last_launch_epoch", 0)
                if time.time() - float(le or 0) > 120:
                    anomaly("running_state_dead_pid", f"{tid} state running but pid={pid} not alive", "ops will resume from last.pt")
                continue
            if not procs:
                continue
            # progress age from history or log
            logp = LOGS / f"train_{tid}_{t['task_name']}.log"
            times = [p.stat().st_mtime for p in (hist, logp) if p.exists()]
            age = time.time() - (max(times) if times else 0)
            if age > 900:
                tail = _tail(logp)
                has_err = any(s in tail for s in ("Traceback (most recent call last)", "CUDA out of memory", "OutOfMemoryError", "non-finite", "nonfinite", "NaN"))
                if has_err:
                    anomaly("training_error_log", f"{tid} pid={pid} error/stall age={age:.0f}s", "SIGTERM own training; ops resumes from last checkpoint")
                    try:
                        os.kill(int(pid), signal.SIGTERM)
                    except Exception:
                        pass
                elif age > 1200:
                    anomaly("training_stalled", f"{tid} pid={pid} no progress for {age:.0f}s", "archive diagnostics; SIGTERM own training; ops resumes from last checkpoint")
                    diag = {"time": nd.now_bjt(), "task": tid, "pid": pid, "history_rows": n,
                            "log_tail": tail[-4000:], "gpu": z.get("gpu")}
                    (OPS / "diagnostics").mkdir(parents=True, exist_ok=True)
                    nd.write_json_atomic(OPS / "diagnostics" / f"{tid}_stall_{time.strftime('%Y%m%d_%H%M%S')}.json", diag)
                    try:
                        os.kill(int(pid), signal.SIGTERM)
                    except Exception:
                        pass
            # LR/epsilon consistency from last history row
            if hist.exists():
                try:
                    lines = nd.tail_lines(hist, 1)
                    if lines:
                        r = json.loads(lines[-1]); ep = int(r.get("episode", 0))
                        lr_exp, eps_exp = expected_lr_eps(t["algorithm"], ep, 4000)
                        lr_bad_fields = []
                        for fld in ("learning_rate", "actor_lr", "critic_lr", "alpha_lr"):
                            v = r.get(fld)
                            if v is not None and abs(float(v) - lr_exp) > 1e-12:
                                lr_bad_fields.append((fld, v))
                        if lr_bad_fields:
                            anomaly("lr_schedule_mismatch", f"{tid} ep{ep} lr fields={lr_bad_fields} expected={lr_exp}", "investigate; no config change")
                        if eps_exp is not None and r.get("epsilon") is not None and abs(float(r.get("epsilon")) - eps_exp) > 1e-6:
                            anomaly("epsilon_schedule_mismatch", f"{tid} ep{ep} eps={r.get('epsilon')} expected={eps_exp}", "investigate; no config change")
                        if r.get("lr_check_ok") is False:
                            anomaly("lr_check_false", f"{tid} ep{ep} lr_check_ok=False", "investigate")
                        if r.get("hidden_dims") != [256, 256, 256]:
                            anomaly("history_hidden_dims_mismatch", f"{tid} ep{ep} hidden_dims={r.get('hidden_dims')}", "investigate")
                except Exception as e:
                    anomaly("history_tail_read_error", f"{tid}: {e}", "monitor")
        if z.get("status") in ("waiting_gpu", "waiting_retry") and full:
            try:
                ppo_act = st.ppo_status().get("active", False)
            except Exception:
                ppo_act = True
            if not ppo_act:
                snap = nd.gpu_snapshot()
                if not snap.get("error"):
                    maxfree = max((g["mem_free_mib"] for g in snap.get("gpus", [])), default=0.0)
                    if maxfree >= float(GS.get("required_free_mib", 10000)):
                        anomaly("idle_gpu_with_waiting_task", f"{tid} waiting, max_free={maxfree:.0f}MiB", "ops will launch next cycle")
    return state, by_task


def check_system():
    try:
        free_gb = shutil.disk_usage("/data").free / 1e9
        if free_gb < 100:
            anomaly("disk_low", f"/data free {free_gb:.1f} GB", "monitor")
    except Exception:
        pass
    try:
        mem = {}
        for ln in Path("/proc/meminfo").read_text().splitlines():
            k, v = ln.split(":", 1)
            mem[k.strip()] = float(v.strip().split()[0]) / 1024.0
        if mem.get("MemAvailable", 1e9) < 3000:
            anomaly("host_mem_low", f"MemAvailable={mem.get('MemAvailable'):.0f} MiB", "monitor; do not launch new tasks")
    except Exception:
        pass
    snap = nd.gpu_snapshot()
    if snap.get("error"):
        anomaly("gpu_query_error", snap["error"], "retry")
    for g in snap.get("gpus", []):
        if g["mem_free_mib"] < 500 and g["mem_used_mib"] / max(1.0, g["mem_total_mib"]) > 0.98:
            anomaly("gpu_memory_pressure", f"GPU{g['index']} free={g['mem_free_mib']:.0f}MiB used={g['mem_used_mib']:.0f}MiB", "no new launch on this GPU; monitor")
    # PPO status check
    try:
        ppo = st.ppo_status()
        if ppo.get("waiting_gpu"):
            anomaly("ppo_waiting_gpu", f"PPO pipeline waiting_gpu: {ppo.get('pipeline_status')}",
                    "PPO priority: NetDepth scheduler already enforces reserve; reduce NetDepth concurrency if needed")
    except Exception:
        pass
    return snap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--full-every", type=float, default=180.0)
    args = ap.parse_args()
    nd.ensure_dirs(); OPS.mkdir(parents=True, exist_ok=True)
    lockf = open(OPS / "watchdog.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER NETDEPTH WATCHDOG HOLDS LOCK", flush=True)
        return 3
    (OPS / "watchdog.pid").write_text(str(os.getpid()) + "\n")
    log(f"NETDEPTH WATCHDOG started pid={os.getpid()}")
    last_full = 0.0
    while True:
        if (OPS / "STOP_WATCHDOG").exists():
            log("STOP_WATCHDOG flag detected; exiting")
            break
        try:
            now = time.time()
            nd.write_json_atomic(OPS / "watchdog_heartbeat.json", {"time": nd.now_bjt(), "epoch": now, "pid": os.getpid()})
            check_services()
            if now - last_full >= args.full_every or last_full == 0.0:
                state, by_task = check_tasks(full=True)
                snap = check_system()
                last_full = now
                prev = read_json(WSTATE, {}) or {}
                nd.write_json_atomic(WSTATE, {
                    "time": nd.now_bjt(), "epoch": now, "pid": os.getpid(),
                    "full_checks": int(prev.get("full_checks", 0)) + 1,
                    "tasks": {t["id"]: {"state": (state.get("tasks") or {}).get(t["id"], {}).get("status"),
                                        "pids": [p["pid"] for p in by_task.get(t["id"], [])],
                                        "history_rows": st.hist_count(t)} for t in TASKS},
                    "gpu_free_mib": {str(g["index"]): g["mem_free_mib"] for g in snap.get("gpus", [])},
                    "last_full_check_epoch": last_full})
                nd.write_json_atomic(OPS / "watchdog_heartbeat.json", {"time": nd.now_bjt(), "epoch": now, "pid": os.getpid(),
                                                                       "last_full_check_epoch": last_full})
        except Exception as e:
            anomaly("watchdog_loop_exception", f"{type(e).__name__}: {e}", "continue")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
