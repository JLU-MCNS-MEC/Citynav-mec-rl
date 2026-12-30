#!/usr/bin/env python3
"""K12-Joint-A autopilot: refresh monitor report, trigger exports/pipeline; no scheduling duplication."""
from __future__ import annotations
import argparse, fcntl, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc

def now(): return jc.now_bjt()
def log(m):
    with open(jc.SERVER_LOG / "autopilot.log", "a", encoding="utf-8") as f: f.write(f"{now()} {m}\n")

def run(cmd, timeout=1800):
    try:
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")[-1200:], (r.stderr or "")[-1200:]
    except Exception as e:
        return 99, "", f"{type(e).__name__}: {e}"

def main(interval=120):
    jc.ensure_dirs()
    lockf = open(jc.OPS / "autopilot.lock", "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: print("ANOTHER AUTOPILOT"); return 3
    log(f"AUTOPILOT_START pid={os.getpid()} interval={interval}")
    while True:
        if (jc.OPS / "STOP_OPS").exists() or (jc.OPS / "PIPELINE_DONE.json").exists(): log("STOP/DONE detected"); break
        actions = []
        rc, out, err = run([jc.PY, "-I", str(ROOT / "scripts" / "j_state.py"), "--report", "--trigger", "autopilot_loop"], 240)
        actions.append(f"report:{rc}")
        if rc != 0: log(f"STATE_FAIL rc={rc} err={err[-300:]}")
        # export/pipeline if available
        pipe = ROOT / "scripts" / "j_pipeline.py"
        if pipe.exists():
            rc, out, err = run([jc.PY, "-I", str(pipe), "--once"], 3600)
            actions.append(f"pipeline:{rc}")
            if rc != 0: log(f"PIPELINE rc={rc} out={out[-200:]} err={err[-300:]}")
        state = {"time": now(), "epoch": time.time(), "pid": os.getpid(), "actions": actions}
        jc.write_json_atomic(jc.OPS / "autopilot_state.json", state)
        jc.write_json_atomic(jc.OPS / "autopilot_heartbeat.json", state)
        log(f"AUTOPILOT_LOOP actions={actions}")
        time.sleep(interval)
    return 0

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=int, default=120)
    args = ap.parse_args(); sys.exit(main(args.interval))
