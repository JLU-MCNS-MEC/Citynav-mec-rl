#!/usr/bin/env python3
"""Persistent scheduler/ops for K11-A PPO improvement A/B/C.

Manages, per group independently:
  training (fresh Episode 0, resume from valid last.pt on failure) ->
  Dev-300 11-candidate C1 screening -> C1 selection ->
  Val-Seen 2498 deterministic closed-loop evaluation.
Writes 30-minute reports, heartbeat, state, recovery log. Never touches other
users' processes; waits for safe free GPU memory before launching.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import imp_common as ic
import imp_state as st

PY = "/home/zhangty/envs/citynav-mec/bin/python"
RUN_ROOT = ic.SERVER_ROOT
OPS = RUN_ROOT / "ops"
LOGS = ic.SERVER_LOG
STATE_P = OPS / "state.json"
RECOVERY_LOG = OPS / "RECOVERY_LOG.md"
TRAIN_DIRS = st.TRAIN_DIRS
DEV_DIRS = st.DEV_DIRS
VAL_DIRS = st.VAL_DIRS
GROUP_GPU = {"A": 0, "B": 1, "C": 2}
# Require enough free memory before starting a ~3.9GB frozen-pool process.
# A on GPU0 uses a higher margin because another user's job on GPU0 spawns
# ~5.5GB UE5 processes; we wait until a safe gap instead of affecting it.
MIN_FREE_MIB = {"A": 10000, "B": 4200, "C": 4200}
# User explicitly authorized parallelizing PPO-A on a genuinely idle GPU when
# GPU0 remains occupied by other users; require wide headroom (>=15 GiB free)
# before sharing a GPU that also runs one of our own training groups.
FALLBACK_SHARE_MIN_FREE_MIB = {"A": 11000}
REPORT_EVERY = 1800.0
# User instruction (2026-12-25): only training is required; no closed-loop
# validation (Dev-300 C1 screening / Val-Seen 2498) should be launched.
TRAINING_ONLY = True
OWN_MARKERS = ("imp_train.py", "imp_dev300_screen.py", "imp_eval_worker.py", "imp_ops.py", "imp_watchdog.py")


def log(msg):
    line = f"[{ic.now_bjt()}] {msg}"
    print(line, flush=True)
    with open(LOGS / "ops.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def append_recovery(msg):
    with open(RECOVERY_LOG, "a", encoding="utf-8") as f:
        f.write(f"{ic.now_bjt()} {msg}\n")


def read_state():
    try:
        return json.loads(STATE_P.read_text())
    except Exception:
        return {"train": {}, "screen": {}, "val": {}, "c1": {}, "attempts": {}}


def save_state(s):
    ic.write_json_atomic(STATE_P, s)


def base_env(gpu, threads=4):
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu), "S17C_THREADS": str(threads),
        "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads),
        "OPENBLAS_NUM_THREADS": str(threads), "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "MEC_POSITIONS_FILE": str(ic.CONFIG["training_data"]["deployment_file"]),
        "CITYNAV_DATA": "/data/citynav_mec/datasets/citynav_data",
    })
    return env


def free_mib_map(snap):
    m = {}
    for g in snap.get("gpus", []):
        m[int(g["index"])] = float(g.get("free_mib", g.get("mem_free_mib")))
    return m


def find_own_process(script_marker, variant, out_dir=None):
    for o in st.own_proc_scan():
        cmd = o["cmd"]
        if script_marker not in cmd:
            continue
        if not (f" --variant {variant} " in cmd or f"--variant {ic.VARIANT_MAP[variant]}" in cmd
                or f" --variant={variant}" in cmd):
            continue
        if out_dir is not None and str(out_dir) not in cmd:
            continue
        return o
    # fallback: cmdline relative path, match variant marker and check cwd
    return None


def spawn(cmd, log_path, gpu, threads=4):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lf = open(log_path, "ab")
    p = subprocess.Popen(cmd, cwd=str(ic.ROOT), env=base_env(gpu, threads),
                         stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    lf.close()
    return p.pid


def tail_log(path, n=200):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2); size = f.tell(); f.seek(max(0, size - 20000))
            lines = f.read().decode("utf-8", "replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception:
        return ""


def numeric_failure(hdir):
    return (Path(hdir) / "NUMERIC_FAILURE.json").exists()


def fresh_dir_empty_or_cleanable(hdir):
    p = Path(hdir)
    if not p.exists():
        p.mkdir(parents=True, exist_ok=True); return True
    if not any(p.iterdir()):
        return True
    # if a startup failure happened before any episode/checkpoint, clean our own dir
    if not (p / "last.pt").exists() and not (p / "history.jsonl").exists():
        for x in p.iterdir():
            try:
                if x.is_file():
                    x.unlink()
            except Exception:
                pass
        return not any(p.iterdir())
    return False


def launch_train_if_needed(v, state, snap, free_map):
    hdir = TRAIN_DIRS[v]
    if (hdir / "DONE").exists():
        state.setdefault("train", {}).setdefault(v, {})["status"] = "done"
        return
    if numeric_failure(hdir):
        tr = state.setdefault("train", {}).setdefault(v, {})
        if tr.get("status") != "numeric_failure":
            tr["status"] = "numeric_failure"; tr["error_time"] = ic.now_bjt()
            append_recovery(f"{v} NUMERIC_FAILURE.json detected; NOT auto-restarting; needs diagnosis")
            log(f"{v} numeric failure detected; stop auto restart")
        return
    tr = state.setdefault("train", {}).setdefault(v, {})
    if tr.get("status") in ("code_error", "blocked_error"):
        return
    pid = tr.get("pid")
    if pid and st.pid_alive(pid, "imp_train.py"):
        tr["status"] = "running"
        return
    proc = find_own_process("imp_train.py", v, str(hdir))
    if proc:
        tr["pid"] = proc["pid"]; tr["status"] = "running"
        return
    # handle previous exit
    if pid and not st.pid_alive(pid):
        logp = LOGS / f"train_{v}.log"
        tail = tail_log(logp)
        if "CUDA out of memory" in tail or "OutOfMemoryError" in tail:
            tr["last_error"] = "cuda_oom"; tr["last_error_time"] = ic.now_bjt()
            append_recovery(f"{v} training process died with CUDA OOM; will resume from last.pt when GPU memory safe")
        elif "Traceback (most recent call last)" in tail:
            last_err = [ln for ln in tail.splitlines() if ln.strip()][-1:] or [""]
            tr["last_error"] = "traceback:" + last_err[0][:300]
            tr["last_error_time"] = ic.now_bjt()
            tr["status"] = "code_error"
            append_recovery(f"{v} training crashed with code traceback: {last_err[0][:250]}; auto-restart paused for diagnosis")
            log(f"{v} code_error: {last_err[0][:250]}")
            return
        else:
            tr["last_error"] = "exited_without_DONE"
            tr["last_error_time"] = ic.now_bjt()
            append_recovery(f"{v} training exited without DONE; attempting resume from valid checkpoint")
        tr["pid"] = None
    # memory check
    gpu = int(tr.get("gpu", GROUP_GPU[v]))
    if free_map.get(gpu, 0.0) < MIN_FREE_MIB[v]:
        fallback = None
        if v == "A":
            # Safe fallback 1: reuse a GPU whose own group has completed ALL stages.
            for w in ("B", "C"):
                wg = GROUP_GPU[w]
                w_busy = any((f" --variant {w} " in o["cmd"] or f"--variant={w}" in o["cmd"])
                             for o in st.own_proc_scan())
                if (VAL_DIRS[w] / "DONE").exists() and not w_busy and free_map.get(wg, 0.0) >= MIN_FREE_MIB[v]:
                    fallback = wg
                    break
            # Safe fallback 2 (user-authorized parallel mode): share a GPU where
            # free memory has enough headroom for our worker; prefer GPU2 (C) first
            # per user request, then GPU1 (B), provided free >= share_min.
            if fallback is None:
                share_min = FALLBACK_SHARE_MIN_FREE_MIB.get(v, 10**9)
                for w in ("C", "B"):
                    wg = GROUP_GPU[w]
                    if free_map.get(wg, 0.0) >= share_min:
                        fallback = wg
                        break
        if fallback is not None:
            gpu = fallback
            tr["gpu_fallback_from"] = GROUP_GPU[v]
            if (VAL_DIRS["B" if gpu == 1 else "C"] / "DONE").exists():
                why = f"reusing released GPU{gpu} after its group completed all stages"
            else:
                why = f"sharing GPU{gpu} in parallel mode (free={free_map.get(gpu, 0.0):.0f}MiB >= {FALLBACK_SHARE_MIN_FREE_MIB.get(v, 10**9)}MiB headroom)"
            tr["gpu_fallback_reason"] = f"GPU0 free={free_map.get(GROUP_GPU[v], 0.0):.0f}MiB < {MIN_FREE_MIB[v]}; {why}"
            append_recovery(f"A fallback GPU{gpu} selected: {tr['gpu_fallback_reason']}")
            log(f"A fallback GPU{gpu}: {tr['gpu_fallback_reason']}")
        else:
            tr["status"] = "waiting_gpu_memory"
            tr["waiting_free_mib"] = free_map.get(gpu, 0.0)
            return
    # resume or fresh
    resume = hdir / "last.pt"
    if resume.exists():
        if not (hdir / "training_state.json").exists():
            append_recovery(f"{v} last.pt exists without training_state; will try resume anyway")
        cmd = [PY, "-I", str(HERE / "imp_train.py"), "--variant", v, "--episodes", str(ic.EPISODES),
               "--seed", str(ic.SEED), "--device", "cuda:0", "--out", str(hdir),
               "--resume", str(resume), "--save-every", "100"]
        mode = "resume"
    else:
        if not fresh_dir_empty_or_cleanable(hdir):
            tr["status"] = "blocked_error"
            tr["last_error"] = "non-empty dir without last.pt/history"
            append_recovery(f"{v} non-empty training dir without last.pt; blocked")
            return
        cmd = [PY, "-I", str(HERE / "imp_train.py"), "--variant", v, "--episodes", str(ic.EPISODES),
               "--seed", str(ic.SEED), "--device", "cuda:0", "--out", str(hdir),
               "--save-every", "100"]
        mode = "fresh"
    logp = LOGS / f"train_{v}.log"
    logp.parent.mkdir(parents=True, exist_ok=True)
    with open(logp, "a", encoding="utf-8") as f:
        f.write(f"\n===== [{ic.now_bjt()}] OPS LAUNCH {mode} {v} gpu={gpu} free={free_map.get(gpu)} =====\n")
    pid = spawn(cmd, logp, gpu, threads=4)
    tr.update({"pid": pid, "gpu": gpu, "mode": mode, "status": "running",
               "started_at": ic.now_bjt(), "started_epoch": time.time()})
    tr["attempts"] = int(tr.get("attempts", 0)) + 1
    append_recovery(f"{v} training {mode} launched pid={pid} gpu={gpu} free_mib={free_map.get(gpu, 0):.0f} attempts={tr['attempts']}")
    log(f"LAUNCH train {v} {mode} pid={pid} gpu={gpu} free={free_map.get(gpu)}")


def launch_screen_if_needed(v, state, snap, free_map):
    hdir = TRAIN_DIRS[v]
    droot = DEV_DIRS[v]
    if not (hdir / "DONE").exists():
        return
    if (droot / "SCREEN_DONE").exists():
        state.setdefault("screen", {}).setdefault(v, {})["status"] = "done"
        return
    sc = state.setdefault("screen", {}).setdefault(v, {})
    if sc.get("status") in ("code_error", "blocked_error"):
        return
    pid = sc.get("pid")
    if pid and st.pid_alive(pid, "imp_dev300_screen.py"):
        sc["status"] = "running"; return
    proc = find_own_process("imp_dev300_screen.py", v)
    if proc:
        sc["pid"] = proc["pid"]; sc["status"] = "running"; return
    if pid and not st.pid_alive(pid):
        tail = tail_log(LOGS / f"dev300_{v}.log")
        if "Traceback (most recent call last)" in tail:
            last_err = [ln for ln in tail.splitlines() if ln.strip()][-1:] or [""]
            sc["status"] = "code_error"; sc["last_error"] = last_err[0][:300]
            append_recovery(f"{v} dev300 screen crashed code traceback: {last_err[0][:250]}; paused")
            log(f"{v} dev300 code_error: {last_err[0][:250]}")
            return
        sc["pid"] = None
        append_recovery(f"{v} dev300 screen exited without SCREEN_DONE; will resume journals")
    gpu = int(sc.get("gpu", state.get("train", {}).get(v, {}).get("gpu", GROUP_GPU[v])))
    if free_map.get(gpu, 0.0) < MIN_FREE_MIB[v]:
        sc["status"] = "waiting_gpu_memory"; sc["waiting_free_mib"] = free_map.get(gpu, 0.0)
        return
    droot.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-I", str(HERE / "imp_dev300_screen.py"), "--variant", v, "--device", "cuda:0",
           "--out-root", str(droot), "--ckpt-root", str(hdir), "--seed", str(ic.SEED)]
    logp = LOGS / f"dev300_{v}.log"
    with open(logp, "a", encoding="utf-8") as f:
        f.write(f"\n===== [{ic.now_bjt()}] OPS LAUNCH dev300 {v} gpu={gpu} free={free_map.get(gpu)} =====\n")
    pid = spawn(cmd, logp, gpu, threads=2)
    sc.update({"pid": pid, "gpu": gpu, "status": "running", "started_at": ic.now_bjt(),
               "started_epoch": time.time()})
    sc["attempts"] = int(sc.get("attempts", 0)) + 1
    append_recovery(f"{v} dev300 screen launched pid={pid} gpu={gpu} attempts={sc['attempts']}")
    log(f"LAUNCH screen {v} pid={pid} gpu={gpu}")


def run_c1_if_needed(v, state):
    droot = DEV_DIRS[v]
    if not (droot / "SCREEN_DONE").exists():
        return False
    sel_p = ic.ROOT / "dev300" / f"{ic.VARIANT_MAP[v]}_selected_checkpoint.json"
    if sel_p.exists():
        return True
    c1s = state.setdefault("c1", {}).setdefault(v, {})
    if c1s.get("status") == "code_error":
        return False
    cmd = [PY, "-I", str(HERE / "imp_c1.py"), "--variant", v, "--dev-root", str(droot),
           "--ckpt-root", str(TRAIN_DIRS[v]), "--out-dir", str(ic.ROOT / "dev300")]
    r = subprocess.run(cmd, cwd=str(ic.ROOT), capture_output=True, text=True, timeout=600)
    (LOGS / f"c1_{v}.log").write_text((r.stdout or "") + "\n" + (r.stderr or ""), encoding="utf-8")
    if r.returncode != 0 or not sel_p.exists():
        c1s["status"] = "code_error"; c1s["last_error"] = (r.stderr or r.stdout)[-500:]
        append_recovery(f"{v} C1 selection failed rc={r.returncode}: {(r.stderr or r.stdout)[-300:]}")
        log(f"C1 failed {v}: {(r.stderr or r.stdout)[-300:]}")
        return False
    c1s["status"] = "done"; c1s["done_at"] = ic.now_bjt()
    append_recovery(f"{v} C1 selection done: {sel_p}")
    log(f"C1 done {v}")
    return True


def launch_val_if_needed(v, state, snap, free_map):
    droot = DEV_DIRS[v]
    if not (droot / "SCREEN_DONE").exists():
        return
    sel_p = ic.ROOT / "dev300" / f"{ic.VARIANT_MAP[v]}_selected_checkpoint.json"
    if not sel_p.exists():
        return
    vdir = VAL_DIRS[v]
    if (vdir / "DONE").exists():
        state.setdefault("val", {}).setdefault(v, {})["status"] = "done"
        return
    vp = state.setdefault("val", {}).setdefault(v, {})
    if vp.get("status") in ("code_error", "blocked_error"):
        return
    pid = vp.get("pid")
    if pid and st.pid_alive(pid, "imp_eval_worker.py"):
        vp["status"] = "running"; return
    proc = find_own_process("imp_eval_worker.py", v, str(vdir))
    if proc:
        vp["pid"] = proc["pid"]; vp["status"] = "running"; return
    if pid and not st.pid_alive(pid):
        tail = tail_log(LOGS / f"val_seen_{v}.log")
        if "Traceback (most recent call last)" in tail:
            last_err = [ln for ln in tail.splitlines() if ln.strip()][-1:] or [""]
            vp["status"] = "code_error"; vp["last_error"] = last_err[0][:300]
            append_recovery(f"{v} val_seen crashed code traceback: {last_err[0][:250]}; paused")
            log(f"{v} val_seen code_error: {last_err[0][:250]}")
            return
        vp["pid"] = None
        append_recovery(f"{v} val_seen worker exited without DONE; will resume journal")
    sel = json.loads(sel_p.read_text())
    gpu = int(vp.get("gpu", state.get("train", {}).get(v, {}).get("gpu", GROUP_GPU[v])))
    if free_map.get(gpu, 0.0) < MIN_FREE_MIB[v]:
        vp["status"] = "waiting_gpu_memory"; vp["waiting_free_mib"] = free_map.get(gpu, 0.0)
        return
    vdir.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-I", str(HERE / "imp_eval_worker.py"), "--split", "val_seen", "--variant", v,
           "--episode", str(int(sel["selected_episode"])), "--checkpoint", sel["checkpoint_path"],
           "--out", str(vdir), "--device", "cuda:0", "--seed", str(ic.SEED),
           "--checkpoint-sha256", sel["checkpoint_sha256"]]
    logp = LOGS / f"val_seen_{v}.log"
    with open(logp, "a", encoding="utf-8") as f:
        f.write(f"\n===== [{ic.now_bjt()}] OPS LAUNCH val_seen {v} ep={sel['selected_episode']} gpu={gpu} free={free_map.get(gpu)} =====\n")
    pid = spawn(cmd, logp, gpu, threads=2)
    vp.update({"pid": pid, "gpu": gpu, "status": "running", "episode": sel["selected_episode"],
               "started_at": ic.now_bjt(), "started_epoch": time.time()})
    vp["attempts"] = int(vp.get("attempts", 0)) + 1
    append_recovery(f"{v} val_seen launched pid={pid} gpu={gpu} ep={sel['selected_episode']} attempts={vp['attempts']}")
    log(f"LAUNCH val_seen {v} ep={sel['selected_episode']} pid={pid} gpu={gpu}")


def check_val_completion(state):
    all_done = True
    for v in ("A", "B", "C"):
        if not (VAL_DIRS[v] / "DONE").exists():
            all_done = False
        else:
            vp = state.setdefault("val", {}).setdefault(v, {})
            if vp.get("status") != "done":
                vp["status"] = "done"; vp["done_at"] = ic.now_bjt()
                append_recovery(f"{v} val_seen DONE detected")
    if all_done and not (OPS / "ALL_EVAL_DONE.json").exists():
        ic.write_json_atomic(OPS / "ALL_EVAL_DONE.json", {"time": ic.now_bjt(), "all_val_seen_done": True})
        append_recovery("all three Val-Seen evaluations completed; analysis/report stage ready")
        log("ALL VAL-SEEN DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=20.0)
    args = ap.parse_args()
    OPS.mkdir(parents=True, exist_ok=True)
    lockf = open(OPS / "ops.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER OPS HOLDS LOCK", flush=True); return 3
    (OPS / "ops.pid").write_text(str(os.getpid()) + "\n")
    if not (OPS / "start.json").exists():
        ic.write_json_atomic(OPS / "start.json", {"started_at": ic.now_bjt(), "started_epoch": time.time()})
    state = read_state()
    last_report_epoch = 0.0
    try:
        lr = json.loads((LOGS / "reports" / "last_report.json").read_text())
        last_report_epoch = float(lr.get("epoch", 0.0))
    except Exception:
        last_report_epoch = 0.0
    log(f"OPS started pid={os.getpid()}")
    while True:
        if (OPS / "STOP_OPS").exists():
            log("STOP_OPS flag detected; exiting cleanly")
            break
        try:
            snap = st.gpu_snapshot()
            free_map = free_mib_map(snap)
            for v in ("A", "B", "C"):
                launch_train_if_needed(v, state, snap, free_map)
            if TRAINING_ONLY:
                if all((TRAIN_DIRS[v] / "DONE").exists() for v in ("A", "B", "C")):
                    if not (OPS / "ALL_TRAINING_DONE.json").exists():
                        ic.write_json_atomic(OPS / "ALL_TRAINING_DONE.json", {
                            "time": ic.now_bjt(), "all_training_done": True,
                            "note": "User instruction 2026-12-25: training complete only; Dev-300 C1 and Val-Seen closed-loop validation skipped."})
                        append_recovery("all three training groups DONE; closed-loop validation skipped per user instruction")
                        log("ALL TRAINING DONE (training-only mode; no Dev-300/Val-Seen)")
                # explicitly do not launch screen/C1/val in training-only mode
                for v in ("A", "B", "C"):
                    if (TRAIN_DIRS[v] / "DONE").exists():
                        state.setdefault("train", {}).setdefault(v, {})["status"] = "done"
            else:
                for v in ("A", "B", "C"):
                    launch_screen_if_needed(v, state, snap, free_map)
                    if run_c1_if_needed(v, state):
                        launch_val_if_needed(v, state, snap, free_map)
                    elif (DEV_DIRS[v] / "SCREEN_DONE").exists():
                        # C1 failed or not ready
                        pass
                    launch_val_if_needed(v, state, snap, free_map)
                check_val_completion(state)
            ic.write_json_atomic(OPS / "ops_heartbeat.json", {"time": ic.now_bjt(), "epoch": time.time(),
                                                               "pid": os.getpid(), "stage_status": "alive"})
            save_state(state)
            now = time.time()
            first_report = last_report_epoch == 0.0
            if first_report or (now - last_report_epoch >= REPORT_EVERY):
                status = st.build_status(trigger="ops30min" if not first_report else "ops_start", report_text=True)
                last_report_epoch = time.time()
                log(f"REPORT written trigger={'start' if first_report else '30min'} stage={status['stage']} pct={status['progress_pct']}")
            else:
                st.build_status(trigger="ops_tick", report_text=False)
        except Exception as e:
            append_recovery(f"OPS loop exception {type(e).__name__}: {e}")
            log(f"OPS exception {type(e).__name__}: {e}")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
