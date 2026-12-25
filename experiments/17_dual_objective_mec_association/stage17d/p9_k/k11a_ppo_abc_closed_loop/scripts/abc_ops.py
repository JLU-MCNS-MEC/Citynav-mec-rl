#!/usr/bin/env python3
"""Independent three-GPU pipeline scheduler for K11-A-PPO-ABC-ClosedLoop.

For each of A/B/C: Dev-300 11-candidate screen -> C1 selection -> immediate
Val-Seen 2498 sequential full closed-loop on the same GPU. One algorithm
pipeline per GPU, no task sharding, independent locks/state/reports/watchdog.
Never touches other experiments or other users' processes.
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
import abc_common as ic
import abc_state as st

PY = "/home/zhangty/envs/citynav-mec/bin/python"
ROOT = ic.ROOT
RUN_ROOT = Path(ic.CONFIG["server_root"])
LOG_ROOT = Path(ic.CONFIG["server_log_root"])
OPS = RUN_ROOT / "ops"
DEV_DIRS = {v: RUN_ROOT / "dev300" / v for v in ("A", "B", "C")}
VAL_DIRS = {v: RUN_ROOT / "val_seen" / v for v in ("A", "B", "C")}
TRAIN_DIRS = {v: Path(ic.CONFIG["training_runs"][v]["run_dir"]) for v in ("A", "B", "C")}
REPO_ROOT = ROOT
ASSIGNED = {v: int(ic.CONFIG["gpu_assignment"][v]) for v in ("A", "B", "C")}
REQUIRED_FREE_MIB = float(ic.CONFIG["gpu_eval"].get("required_free_mib", 10000))
CHECK_INTERVAL = float(ic.CONFIG["gpu_eval"].get("check_interval_sec", 180))
REPORT_EVERY = float(ic.CONFIG["gpu_eval"].get("report_every_sec", 1800))
THREADS = 4
MAX_ATTEMPTS = 5
STATE_P = OPS / "state.json"
RECOVERY_LOG = OPS / "RECOVERY_LOG.md"


def log(msg):
    line = f"[{ic.now_bjt()}] {msg}"
    print(line, flush=True)
    with open(LOG_ROOT / "ops.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def recovery(msg):
    with open(RECOVERY_LOG, "a", encoding="utf-8") as f:
        f.write(f"{ic.now_bjt()} {msg}\n")


def read_state():
    try:
        return json.loads(STATE_P.read_text())
    except Exception:
        return {"pipeline": {}, "started": ic.now_bjt()}


def save_state(s):
    ic.write_json_atomic(STATE_P, s)


def base_env(gpu):
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu), "S17C_THREADS": str(THREADS),
        "OMP_NUM_THREADS": str(THREADS), "MKL_NUM_THREADS": str(THREADS),
        "OPENBLAS_NUM_THREADS": str(THREADS), "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "MEC_POSITIONS_FILE": str(ic.CONFIG["training_data"]["deployment_file"]),
        "CITYNAV_DATA": "/data/citynav_mec/datasets/citynav_data",
    })
    return env


def find_proc(script_marker, variant, out_dir=None):
    for o in st.own_proc_scan():
        cmd = o["cmd"]
        if script_marker not in cmd:
            continue
        if f"--variant {variant} " not in cmd and f"--variant={variant}" not in cmd and f"--variant {ic.VARIANT_MAP[variant]}" not in cmd:
            continue
        if out_dir is not None and str(out_dir) not in cmd:
            continue
        return o
    return None


def spawn(cmd, logp, gpu):
    logp.parent.mkdir(parents=True, exist_ok=True)
    lf = open(logp, "ab")
    with open(logp, "a", encoding="utf-8") as f:
        f.write(f"\n===== [{ic.now_bjt()}] OPS LAUNCH gpu={gpu} cmd={' '.join(cmd)} =====\n")
    p = subprocess.Popen(cmd, cwd=str(ROOT), env=base_env(gpu), stdout=lf, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    lf.close()
    return p.pid


def tail_log(path, n=120):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2); sz = f.tell(); f.seek(max(0, sz - 30000))
            lines = f.read().decode("utf-8", "replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception:
        return ""


def gpu_free_map():
    snap = st.gpu_snapshot()
    return {int(g["index"]): float(g["mem_free_mib"]) for g in snap.get("gpus", [])}


def choose_gpu(v, state, free_map):
    used_by_others = set()
    for w in ("A", "B", "C"):
        if w == v:
            continue
        tw = (state.get("pipeline") or {}).get(w, {})
        if tw.get("status") in ("dev300_running", "val_seen_running") and tw.get("gpu") is not None:
            used_by_others.add(int(tw["gpu"]))
    primary = ASSIGNED[v]
    if free_map.get(primary, 0.0) >= REQUIRED_FREE_MIB:
        return primary
    cands = [g for g in sorted(free_map, key=lambda x: free_map[x], reverse=True)
             if free_map.get(g, 0.0) >= REQUIRED_FREE_MIB and g not in used_by_others]
    if cands:
        return int(cands[0])
    return None


def selected_path(v):
    return ROOT / "dev300" / f"ppo_{v.lower()}" / f"{ic.VARIANT_MAP[v]}_selected_checkpoint.json"


def load_selected(v):
    p = selected_path(v)
    sel = st.read_json(p, None)
    if sel is None:
        p2 = ROOT / "dev300" / f"{ic.VARIANT_MAP[v]}_selected_checkpoint.json"
        sel = st.read_json(p2, None)
    return sel


def run_c1(v, state):
    t = state["pipeline"].setdefault(v, {})
    out_dir = ROOT / "dev300" / f"ppo_{v.lower()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-I", str(HERE / "abc_c1.py"), "--variant", v,
           "--dev-root", str(DEV_DIRS[v]), "--ckpt-root", str(TRAIN_DIRS[v]), "--out-dir", str(out_dir)]
    log(f"C1 start {v}")
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=900)
    with open(LOG_ROOT / f"c1_{v}.log", "w", encoding="utf-8") as f:
        f.write((r.stdout or "") + "\n" + (r.stderr or ""))
    sel = load_selected(v)
    if r.returncode != 0 or sel is None:
        err = (r.stderr or r.stdout or "")[-500:]
        recovery(f"{v} C1 failed rc={r.returncode}: {err}")
        t.update({"status": "c1_error", "last_error": err, "c1_error_at": ic.now_bjt()})
        log(f"C1 FAILED {v}: {err}")
        return False
    t["c1_done"] = True
    t["selected_episode"] = int(sel["selected_episode"])
    t["selected_checkpoint_path"] = sel["checkpoint_path"]
    t["selected_checkpoint_sha256"] = sel["checkpoint_sha256"]
    t["c1_done_at"] = ic.now_bjt()
    recovery(f"{v} C1 selected ep={sel['selected_episode']} dev_reward={sel.get('dev300_avg_reward')} sha={sel['checkpoint_sha256'][:16]}")
    log(f"C1 DONE {v} selected ep={sel['selected_episode']} dev_reward={sel.get('dev300_avg_reward')}")
    return True


def launch_screen(v, state, free_map):
    t = state["pipeline"].setdefault(v, {})
    if (VAL_DIRS[v] / "DONE").exists():
        t["status"] = "done"; return
    if (DEV_DIRS[v] / "SCREEN_DONE").exists():
        return
    if t.get("status") in ("c1_error", "error", "blocked_error"):
        return
    pid = t.get("screen_pid")
    if pid and st.pid_alive(pid, "abc_dev300_screen.py"):
        t["status"] = "dev300_running"; return
    proc = find_proc("abc_dev300_screen.py", v, DEV_DIRS[v])
    if proc:
        t["screen_pid"] = proc["pid"]; t["status"] = "dev300_running"; return
    if pid and not st.pid_alive(pid):
        tail = tail_log(LOG_ROOT / f"dev300_{v}.log")
        err = "exited_without_SCREEN_DONE"
        if "CUDA out of memory" in tail or "OutOfMemoryError" in tail:
            err = "cuda_oom"
        elif "Traceback (most recent call last)" in tail:
            lines = [ln for ln in tail.splitlines() if ln.strip()]
            err = "traceback:" + (lines[-1][:300] if lines else "")
        t["last_error"] = err; t["last_error_time"] = ic.now_bjt(); t["screen_pid"] = None
        attempts = int(t.get("screen_attempts", 0))
        if attempts >= MAX_ATTEMPTS:
            t["status"] = "blocked_error"
            recovery(f"{v} screen exited ({err}); max attempts {attempts} -> blocked")
            log(f"{v} screen blocked after {attempts} attempts: {err}")
            return
        recovery(f"{v} screen exited ({err}); will auto-resume from per-checkpoint journals (attempt {attempts+1})")
        log(f"{v} screen exited ({err}); retry queued")
        t["status"] = "waiting_retry"; t["screen_retry_after"] = time.time() + 30
    if t.get("status") == "waiting_retry" and time.time() < float(t.get("screen_retry_after", 0)):
        return
    gpu = choose_gpu(v, state, free_map)
    if gpu is None:
        t["status"] = "waiting_gpu"
        t["waiting_free_mib"] = max(free_map.values(), default=0.0)
        return
    DEV_DIRS[v].mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-I", str(HERE / "abc_dev300_screen.py"), "--variant", v, "--device", "cuda:0",
           "--out-root", str(DEV_DIRS[v]), "--ckpt-root", str(TRAIN_DIRS[v]), "--seed", str(ic.SEED)]
    logp = LOG_ROOT / f"dev300_{v}.log"
    pid = spawn(cmd, logp, gpu)
    t.update({"status": "dev300_running", "screen_pid": pid, "gpu": int(gpu),
              "screen_started_at": ic.now_bjt(), "screen_started_epoch": time.time(),
              "screen_attempts": int(t.get("screen_attempts", 0)) + 1})
    recovery(f"{v} Dev-300 screen launched pid={pid} gpu={gpu} attempts={t['screen_attempts']}")
    log(f"LAUNCH screen {v} pid={pid} gpu={gpu}")


def launch_val(v, state, free_map):
    t = state["pipeline"].setdefault(v, {})
    if (VAL_DIRS[v] / "DONE").exists():
        comp = st.read_json(VAL_DIRS[v] / "complete.json", None) or {}
        if comp.get("audit_pass"):
            t["status"] = "done"; t["val_pid"] = None
            return
    if t.get("status") in ("error", "blocked_error", "val_error"):
        return
    if not (DEV_DIRS[v] / "SCREEN_DONE").exists():
        return
    if not t.get("c1_done"):
        if not launch_screen_or_ready(v, state, free_map):
            return
    sel = load_selected(v)
    if sel is None:
        return
    # verify selected checkpoint SHA
    ckp = Path(sel["checkpoint_path"])
    if not ckp.exists() or ic.sha256_file(ckp) != sel["checkpoint_sha256"]:
        t.update({"status": "error", "last_error": "selected checkpoint missing/SHA mismatch", "last_error_time": ic.now_bjt()})
        recovery(f"{v} selected checkpoint missing/SHA mismatch: {ckp}")
        log(f"{v} selected checkpoint verification failed")
        return
    pid = t.get("val_pid")
    if pid and st.pid_alive(pid, "abc_eval_worker.py"):
        t["status"] = "val_seen_running"; return
    proc = find_proc("abc_eval_worker.py", v, VAL_DIRS[v])
    if proc:
        t["val_pid"] = proc["pid"]; t["status"] = "val_seen_running"; return
    if pid and not st.pid_alive(pid):
        tail = tail_log(LOG_ROOT / f"val_seen_{v}.log")
        err = "exited_without_DONE"
        if "CUDA out of memory" in tail or "OutOfMemoryError" in tail:
            err = "cuda_oom"
        elif "Traceback (most recent call last)" in tail:
            lines = [ln for ln in tail.splitlines() if ln.strip()]
            err = "traceback:" + (lines[-1][:300] if lines else "")
        t["last_error"] = err; t["last_error_time"] = ic.now_bjt(); t["val_pid"] = None
        attempts = int(t.get("val_attempts", 0))
        if attempts >= MAX_ATTEMPTS:
            t["status"] = "val_error"
            recovery(f"{v} Val-Seen exited ({err}); max attempts {attempts} -> blocked")
            log(f"{v} val_seen blocked after {attempts} attempts: {err}")
            return
        recovery(f"{v} Val-Seen exited ({err}); will auto-resume from journal/clean recovery (attempt {attempts+1})")
        log(f"{v} val_seen exited ({err}); retry queued")
        t["status"] = "waiting_retry"; t["val_retry_after"] = time.time() + 30
    if t.get("status") == "waiting_retry" and time.time() < float(t.get("val_retry_after", 0)):
        return
    gpu = t.get("gpu")
    if gpu is None or free_map.get(int(gpu), 0.0) < REQUIRED_FREE_MIB:
        gpu = choose_gpu(v, state, free_map)
    if gpu is None:
        t["status"] = "waiting_gpu"; t["waiting_free_mib"] = max(free_map.values(), default=0.0)
        return
    VAL_DIRS[v].mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-I", str(HERE / "abc_eval_worker.py"), "--split", "val_seen", "--variant", v,
           "--episode", str(int(sel["selected_episode"])), "--checkpoint", str(sel["checkpoint_path"]),
           "--out", str(VAL_DIRS[v]), "--device", "cuda:0", "--seed", str(ic.SEED),
           "--checkpoint-sha256", sel["checkpoint_sha256"]]
    logp = LOG_ROOT / f"val_seen_{v}.log"
    pid = spawn(cmd, logp, int(gpu))
    t.update({"status": "val_seen_running", "val_pid": pid, "gpu": int(gpu),
              "val_started_at": ic.now_bjt(), "val_started_epoch": time.time(),
              "val_attempts": int(t.get("val_attempts", 0)) + 1,
              "selected_episode": int(sel["selected_episode"]),
              "selected_checkpoint_path": sel["checkpoint_path"],
              "selected_checkpoint_sha256": sel["checkpoint_sha256"]})
    recovery(f"{v} Val-Seen launched pid={pid} gpu={gpu} ep={sel['selected_episode']} attempts={t['val_attempts']}")
    log(f"LAUNCH val_seen {v} pid={pid} gpu={gpu} ep={sel['selected_episode']}")


def launch_screen_or_ready(v, state, free_map):
    if (DEV_DIRS[v] / "SCREEN_DONE").exists():
        return True
    launch_screen(v, state, free_map)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=30.0)
    args = ap.parse_args()
    for d in (RUN_ROOT, LOG_ROOT, OPS, MON := ROOT / "monitor", ROOT / "reports", ROOT / "logs",
              ROOT / "dev300", ROOT / "data"):
        d.mkdir(parents=True, exist_ok=True)
    lockf = open(OPS / "ops.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER ABC OPS HOLDS LOCK", flush=True); return 3
    (OPS / "ops.pid").write_text(str(os.getpid()) + "\n")
    if not (OPS / "start.json").exists():
        ic.write_json_atomic(OPS / "start.json", {"started_at": ic.now_bjt(), "started_epoch": time.time()})
    state = read_state()
    state.setdefault("pipeline", {})
    for v in ("A", "B", "C"):
        state["pipeline"].setdefault(v, {"status": "queued", "screen_attempts": 0, "val_attempts": 0})
    last_resource_check = 0.0
    last_report = 0.0
    rs = st.read_json(MON / "report_state.json", {}) or {}
    last_report = float(rs.get("epoch", 0.0))
    last_minute = 0.0
    log(f"ABC OPS started pid={os.getpid()}")
    while True:
        if (OPS / "STOP_OPS").exists():
            log("STOP_OPS flag detected; exiting cleanly")
            break
        try:
            now = time.time()
            # update completion flags / process liveness for each variant
            for v in ("A", "B", "C"):
                t = state["pipeline"].setdefault(v, {"status": "queued", "screen_attempts": 0, "val_attempts": 0})
                if (VAL_DIRS[v] / "DONE").exists():
                    comp = st.read_json(VAL_DIRS[v] / "complete.json", None) or {}
                    if comp.get("audit_pass"):
                        if t.get("status") != "done":
                            t["status"] = "done"; t["val_pid"] = None; t["done_at"] = ic.now_bjt()
                            recovery(f"{v} Val-Seen DONE audit_pass=True")
                            log(f"{v} VAL_SEEN DONE")
                        continue
                if (DEV_DIRS[v] / "SCREEN_DONE").exists() and not t.get("c1_done") and t.get("status") not in ("c1_error",):
                    # ensure any old screen pid cleared
                    proc = find_proc("abc_dev300_screen.py", v, DEV_DIRS[v])
                    if proc is None:
                        t["screen_pid"] = None
                        if t.get("status") not in ("c1_running",):
                            t["status"] = "c1_running"
                            if not run_c1(v, state):
                                save_state(state)
                        save_state(state)
            if now - last_resource_check >= CHECK_INTERVAL or last_resource_check == 0.0:
                free_map = gpu_free_map()
                # launch screens / vals independently
                for v in ("A", "B", "C"):
                    t = state["pipeline"].setdefault(v, {"status": "queued"})
                    if (VAL_DIRS[v] / "DONE").exists() and (st.read_json(VAL_DIRS[v] / "complete.json", None) or {}).get("audit_pass"):
                        continue
                    if (DEV_DIRS[v] / "SCREEN_DONE").exists():
                        if t.get("c1_done") or load_selected(v) is not None:
                            launch_val(v, state, free_map)
                        elif find_proc("abc_dev300_screen.py", v, DEV_DIRS[v]) is None and t.get("status") != "c1_running":
                            if not run_c1(v, state):
                                pass
                            else:
                                launch_val(v, state, gpu_free_map())
                        continue
                    launch_screen(v, state, free_map)
                last_resource_check = now
            if now - last_minute >= 60.0:
                st.build_status(report_text=False, trigger="minute")
                last_minute = now
            if all((VAL_DIRS[v] / "DONE").exists() and (st.read_json(VAL_DIRS[v] / "complete.json", None) or {}).get("audit_pass") for v in ("A", "B", "C")):
                if not (OPS / "ALL_EVAL_DONE.json").exists():
                    ic.write_json_atomic(OPS / "ALL_EVAL_DONE.json", {"time": ic.now_bjt(), "all_done": True,
                                                                      "dev300_tasks": 9900, "val_seen_tasks": 7494})
                    recovery("ALL 3 Val-Seen evaluations DONE")
                    log("ALL EVAL DONE")
            ic.write_json_atomic(OPS / "ops_heartbeat.json", {"time": ic.now_bjt(), "epoch": time.time(),
                                                              "pid": os.getpid(), "stage_status": "alive"})
            save_state(state)
            if last_report == 0.0 or now - last_report >= REPORT_EVERY:
                trig = "ops_start" if last_report == 0.0 else "ops30min"
                st.build_status(report_text=True, trigger=trig)
                last_report = time.time()
                log(f"REPORT written trigger={trig}")
        except Exception as e:
            recovery(f"ABC OPS loop exception {type(e).__name__}: {e}")
            log(f"ABC OPS exception {type(e).__name__}: {e}")
        time.sleep(args.interval)
    save_state(state)


if __name__ == "__main__":
    main()
