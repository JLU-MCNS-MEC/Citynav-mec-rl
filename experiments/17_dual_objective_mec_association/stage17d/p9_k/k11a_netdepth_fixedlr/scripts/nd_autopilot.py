#!/usr/bin/env python3
"""Autopilot for K11-A-NetDepth-FixedLR staged export/analysis/finalization.

Stage1: implementation/config/audits/smoke.
Stage2: each completed algorithm (DDQN, DDPG, TD3, SAC) full history/config/manifest/audit.
Stage3: all four complete -> analysis, plots, report, finalize, selective push.
Only manages this experiment's files; never touches PPO/other experiments.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nd_common as nd
import nd_export as ex

PY = nd.PY
ROOT = nd.ROOT
OPS = nd.OPS
LOGS = nd.SERVER_LOG
STATE_P = OPS / "autopilot_state.json"
HB_P = OPS / "autopilot_heartbeat.json"
LOG_P = LOGS / "autopilot.log"
TASKS = nd.TASKS


def log(msg):
    line = f"[{nd.now_bjt()}] {msg}"
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOG_P, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_json(p, default=None):
    return nd.read_json(p, default)


def save_state(state):
    nd.write_json_atomic(STATE_P, state)


def call_push(stage, message, keys, verify_keys=None):
    cmd = [PY, "-I", str(HERE / "nd_git_push.py"), "--stage", stage, "--message", message]
    for k in keys:
        cmd += ["--key", k]
    for k in (verify_keys or []):
        cmd += ["--verify-key", k]
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=3600)
    ok = r.returncode == 0
    res = None
    if ok:
        try:
            res = json.loads(r.stdout[r.stdout.find("{"):])
        except Exception:
            res = None
    return ok, res, (r.stdout or "")[-1500:], (r.stderr or "")[-1500:]


def run_script(script, extra_args=None, timeout=3600):
    cmd = [PY, "-I", str(HERE / script)] + list(extra_args or [])
    log(f"RUN {script} {' '.join(extra_args or [])}")
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    with open(LOGS / f"autopilot_{script}.log", "a", encoding="utf-8") as f:
        f.write(f"\n===== {nd.now_bjt()} rc={r.returncode} {' '.join(extra_args or [])} =====\n")
        f.write(r.stdout or ""); f.write("\n--- stderr ---\n"); f.write(r.stderr or "")
    log(f"RUN {script} rc={r.returncode}")
    return r.returncode, (r.stdout or "")[-1500:], (r.stderr or "")[-1500:]


def try_stage1(state):
    if state.get("stage1", {}).get("done"):
        return True
    need = [ROOT / "reports" / "SMOKE_TEST_REPORT.md", ROOT / "audit" / "NETWORK_ARCHITECTURE_AUDIT.md",
            ROOT / "audit" / "CONFIG_CONSISTENCY_AUDIT.md", ROOT / "audit" / "LR_CONSISTENCY_AUDIT.md",
            ROOT / "audit" / "network_parameter_comparison.csv", ROOT / "scripts" / "nd_train.py",
            ROOT / "scripts" / "nd_nets.py", ROOT / "README.md"]
    if not all(p.exists() for p in need):
        return False
    smoke = read_json(ROOT / "reports" / "SMOKE_TEST_REPORT.json", {}) or {}
    if smoke.get("all_passed") is not True:
        log("stage1 waiting: smoke report not all_passed")
        return False
    log("stage1 ready; pushing implementation/config/audits/smoke")
    ok, res, out, err = call_push(
        "1", "stage1: K11-A-NetDepth-FixedLR independent 3-hidden-layer networks/trainer/configs/param audit/LR audit/smoke/scheduler",
        ["configs", "scripts", "audit", "reports", "tests", "data/lr_consistency_summary.csv",
         "README.md", "LR_CONSISTENCY_AUDIT.md"],
        verify_keys=["scripts/nd_train.py", "scripts/nd_nets.py", "audit/network_parameter_comparison.csv",
                     "audit/CONFIG_CONSISTENCY_AUDIT.md", "reports/SMOKE_TEST_REPORT.md"])
    if ok:
        state["stage1"] = {"done": True, "time": nd.now_bjt(), "result": res}
        log(f"stage1 pushed commit={res.get('commit') if res else None}")
        return True
    state["stage1"] = {"done": False, "last_try": nd.now_bjt(), "error": err or out}
    log(f"stage1 push FAILED: {(err or out)[-500:]}")
    return False


def try_stage2_task(t, state):
    key = f"stage2_{t['id']}"
    if state.get(key, {}).get("done"):
        return True
    rd = Path(t["run_dir"])
    from nd_state import hist_count
    if not ((rd / "DONE").exists() and hist_count(t) == int(nd.CONFIG.get("episodes", 5000))):
        return False
    log(f"{t['id']} {t['task_name']} complete; exporting and validating")
    try:
        audit = ex.export_task(t)
    except Exception as e:
        state[key] = {"done": False, "last_try": nd.now_bjt(), "error": f"{type(e).__name__}: {e}"}
        log(f"{t['id']} export/validation FAILED: {type(e).__name__}: {e}")
        return False
    adir = t["algorithm"]
    ok, res, out, err = call_push(
        f"2_{t['id']}", f"stage2 {t['id']}: K11-A-NetDepth-FixedLR {t['task_name']} complete 5000-episode history/config/manifest/audit",
        [adir], verify_keys=[f"{adir}/history.jsonl.gz", f"{adir}/effective_config.json", f"{adir}/training_audit.json"])
    if ok:
        state[key] = {"done": True, "time": nd.now_bjt(), "result": res,
                      "history_rows": audit.get("n_history_rows")}
        log(f"{t['id']} stage2 pushed commit={res.get('commit') if res else None}")
        return True
    state[key] = {"done": False, "last_try": nd.now_bjt(), "error": err or out}
    log(f"{t['id']} stage2 push FAILED: {(err or out)[-500:]}")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=30.0)
    args = ap.parse_args()
    nd.ensure_dirs(); OPS.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    lockf = open(OPS / "autopilot.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER NETDEPTH AUTOPILOT HOLDS LOCK", flush=True)
        return 3
    (OPS / "autopilot.pid").write_text(str(os.getpid()) + "\n")
    state = read_json(STATE_P, {}) or {}

    def _hb_loop():
        while True:
            try:
                nd.write_json_atomic(HB_P, {"time": nd.now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                                            "stage_status": "alive"})
            except Exception:
                pass
            time.sleep(20.0)
    threading.Thread(target=_hb_loop, daemon=True).start()
    log(f"NETDEPTH AUTOPILOT started pid={os.getpid()}")
    final_failures = 0
    while True:
        if (OPS / "STOP_AUTOPILOT").exists() or (nd.FINAL / "finalized.json").exists():
            log("stop flag or finalized flag detected; exiting")
            break
        try:
            nd.write_json_atomic(HB_P, {"time": nd.now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                                        "stage_status": "alive"})
            try_stage1(state)
            for t in TASKS:
                try_stage2_task(t, state)
                save_state(state)
            all_done = all(state.get(f"stage2_{t['id']}", {}).get("done") for t in TASKS) and \
                       (OPS / "ALL_TRAIN_DONE.json").exists()
            if all_done and not state.get("final", {}).get("done") and final_failures < 12:
                state["final"] = {"status": "running", "started": nd.now_bjt()}
                save_state(state)
                steps = [("nd_analysis.py", [], 7200), ("nd_plot.py", [], 3600),
                         ("nd_report.py", [], 1800), ("nd_finalize.py", [], 3600)]
                failed = None
                for scr, exargs, tout in steps:
                    if not (HERE / scr).exists():
                        failed = (scr, f"missing {scr}"); break
                    rc, out, err = run_script(scr, exargs, timeout=tout)
                    if rc != 0:
                        failed = (scr, err or out); break
                fin = read_json(nd.FINAL / "finalized.json", None)
                if not failed and fin and fin.get("ok"):
                    state["final"] = {"status": "done", "time": nd.now_bjt(), "finalized": fin}
                    save_state(state)
                    log("FINALIZE OK; exiting autopilot")
                    break
                state["final"] = {"status": "failed", "time": nd.now_bjt(),
                                  "step": failed[0] if failed else "finalize",
                                  "error": failed[1] if failed else "finalize not ok"}
                final_failures += 1
                save_state(state)
                time.sleep(60)
                continue
            save_state(state)
        except Exception as e:
            log(f"AUTOPILOT exception {type(e).__name__}: {e}")
            try:
                state["last_exception"] = {"time": nd.now_bjt(), "error": f"{type(e).__name__}: {e}"}
                save_state(state)
            except Exception:
                pass
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
