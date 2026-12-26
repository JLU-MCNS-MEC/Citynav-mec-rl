#!/usr/bin/env python3
"""Stage-3 autopilot for K11-A-PPO-Gradient-Diagnostic only.

Every 1000 episodes (1000/2000/3000), builds lightweight summary and pushes
selectively to GitHub via gd_git_push.py. Never touches training/model/other
experiments. Writes heartbeats for periodic reporting.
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
import gd_common as gd

STATE = gd.DATA / "stage3_push_state.json"
LOGF = gd.LOGS / "autopilot.log"


def log(msg):
    line = f"[{gd.now_bjt()}] {msg}"
    print(line, flush=True)
    gd.LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def push_milestone(N):
    py = gd.PY
    r = subprocess.run([py, "-I", str(HERE / "gd_stage3.py"), "--episode", str(N)],
                       cwd=str(gd.ROOT), capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"gd_stage3 failed rc={r.returncode}: {(r.stderr or r.stdout)[-1000:]}")
    keys = [f"data/stage_ep{N}_training_summary.csv", f"data/stage_ep{N}_gradient_summary.json"]
    msg = (f"stage3: K11-A-PPO-Gradient-Diagnostic interim summary at {N} episodes "
           f"(reproduction extended to 5000 episodes per 2026-12-26 user instruction; all other settings unchanged; synchronous gradient diagnostics, partial)")
    cmd = [py, "-I", str(HERE / "gd_git_push.py"), "--stage", f"3_ep{N}", "--message", msg]
    for k in keys:
        cmd += ["--key", k]
    r2 = subprocess.run(cmd, cwd=str(gd.ROOT), capture_output=True, text=True, timeout=1200)
    if r2.returncode != 0:
        raise RuntimeError(f"git push stage3 ep{N} failed: {(r2.stderr or r2.stdout)[-1200:]}")
    res = json.loads(r2.stdout)
    if not res.get("remote_verified"):
        raise RuntimeError(f"stage3 ep{N} remote verification failed: {res}")
    log(f"stage3 ep{N} pushed commit={res.get('commit')} verified={res.get('remote_verified')}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--stop-on-done", action="store_true", default=False)
    args = ap.parse_args()
    gd.ensure_dirs()
    lockf = open(gd.MONITOR / "autopilot.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER GD AUTOPILOT HOLDS LOCK", flush=True)
        return 3
    (gd.OPS / "autopilot.pid").write_text(str(os.getpid()) + "\n")
    log(f"GD AUTOPILOT started pid={os.getpid()}")
    while True:
        if (gd.MONITOR / "STOP_AUTOPILOT").exists() or (gd.OPS / "STOP_AUTOPILOT").exists():
            log("STOP_AUTOPILOT detected; exiting")
            break
        try:
            state = gd.read_json(STATE, {}) or {"pushed": {}}
            pushed = dict(state.get("pushed") or {})
            n_hist = gd.count_lines(gd.RUN_DIR / "history.jsonl")
            done = (gd.RUN_DIR / "DONE").exists()
            # push milestones reached (1000/2000/3000/4000); 5000 final is covered by final Stage 4
            for N in (1000, 2000, 3000, 4000):
                key = str(N)
                if n_hist >= N and key not in pushed:
                    # Wait briefly for the update records covering episodes <=N to be flushed.
                    log(f"milestone {N} reached (history={n_hist}); building stage3 summary")
                    res = push_milestone(N)
                    pushed[key] = {"commit": res.get("commit"),
                                   "remote_verified": res.get("remote_verified"),
                                   "time": gd.now_bjt(), "history_rows": n_hist}
                    gd.write_json_atomic(STATE, {"pushed": pushed, "time": gd.now_bjt()})
            hb = {"time": gd.now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                  "history_rows": n_hist, "done": done,
                  "pushed_milestones": sorted(pushed.keys()),
                  "training_pids": [p["pid"] for p in gd.own_processes("gd_train.py")]}
            gd.write_json_atomic(gd.OPS / "autopilot_heartbeat.json", hb)
            gd.write_json_atomic(gd.MONITOR / "autopilot_state.json", hb)
            if done and args.stop_on_done:
                log("DONE detected and --stop-on-done; exiting autopilot")
                break
        except Exception as e:
            log(f"autopilot error: {type(e).__name__}: {e}")
            try:
                gd.write_json_atomic(gd.OPS / "autopilot_heartbeat.json",
                                     {"time": gd.now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                                      "error": f"{type(e).__name__}: {e}"})
            except Exception:
                pass
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
