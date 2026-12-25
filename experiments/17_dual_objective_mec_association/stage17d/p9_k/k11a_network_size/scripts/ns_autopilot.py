#!/usr/bin/env python3
"""Autopilot for K11-A-NetSize staged exports/analysis/finalization.

Stage1: implementation/config/audits/smoke.
Stage2: each completed algorithm training task (history gz, config, manifest, audit).
Stage3: each completed network structure group (all 4 algos) summary + curves.
Stage4: all 8 tasks -> 12-group analysis/plots/report/finalize/push.
Only manages NetSize files; never touches PPO or other experiments.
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
import ns_common as ns
import ns_export as ex
import ns_state as st

PY = ns.PY
ROOT = ns.ROOT
OPS = ns.OPS
LOGS = ns.SERVER_LOG
STATE_P = OPS / "autopilot_state.json"
HB_P = OPS / "autopilot_heartbeat.json"
LOG_P = LOGS / "autopilot.log"
TASKS = ns.TASKS
TASK_BY_ID = ns.TASK_BY_ID


def log(msg):
    line = f"[{ns.now_bjt()}] {msg}"
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOG_P, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_json(p, default=None):
    return ns.read_json(p, default)


def save_state(state):
    ns.write_json_atomic(STATE_P, state)


def call_push(stage, message, keys, verify_keys=None):
    cmd = [PY, "-I", str(HERE / "ns_git_push.py"), "--stage", stage, "--message", message]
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
        f.write(f"\n===== {ns.now_bjt()} rc={r.returncode} {' '.join(extra_args or [])} =====\n")
        f.write(r.stdout or ""); f.write("\n--- stderr ---\n"); f.write(r.stderr or "")
    log(f"RUN {script} rc={r.returncode}")
    return r.returncode, (r.stdout or "")[-1200:], (r.stderr or "")[-1200:]


def try_stage1(state):
    if state.get("stage1", {}).get("done"):
        return True
    need = [ROOT / "reports" / "SMOKE_TEST_REPORT.md", ROOT / "audit" / "NETWORK_ARCHITECTURE_AUDIT.md",
            ROOT / "audit" / "CONFIG_CONSISTENCY_AUDIT.md", ROOT / "audit" / "ORIGINAL_BASELINE_REUSE_AUDIT.md",
            ROOT / "audit" / "network_parameter_comparison.csv", ROOT / "scripts" / "netsize_train.py"]
    if not all(p.exists() for p in need):
        return False
    log("stage1 ready; pushing implementation/config/audits/smoke")
    ok, res, out, err = call_push(
        "1", "stage1: K11-A-NetSize independent architectures/trainer/configs/audits/smoke report",
        ["configs", "scripts", "audit", "reports", "tests", "data/baseline_speed_estimates.json",
         "hidden_128_128", "hidden_256_128", "baseline_256_256", "README.md"],
        verify_keys=["scripts/netsize_train.py", "scripts/netsize_nets.py", "audit/network_parameter_comparison.csv",
                     "audit/CONFIG_CONSISTENCY_AUDIT.md", "reports/SMOKE_TEST_REPORT.md"])
    if ok:
        state["stage1"] = {"done": True, "time": ns.now_bjt(), "result": res}
        log(f"stage1 pushed commit={res.get('commit') if res else None}")
        return True
    state["stage1"] = {"done": False, "last_try": ns.now_bjt(), "error": err or out}
    log(f"stage1 push FAILED: {(err or out)[-500:]}")
    return False


def try_stage2_task(t, state):
    tid = t["id"]; key = f"stage2_{tid}"
    if state.get(key, {}).get("done"):
        return True
    rd = Path(t["run_dir"])
    if not ((rd / "DONE").exists() and st.hist_count(t) == 4000):
        return False
    log(f"{tid} {t['task_name']} complete; exporting and validating")
    try:
        audit = ex.export_task(t)
    except Exception as e:
        state[key] = {"done": False, "last_try": ns.now_bjt(), "error": f"{type(e).__name__}: {e}"}
        log(f"{tid} export/validation FAILED: {type(e).__name__}: {e}")
        return False
    adir = f"{t['structure']}/{t['algorithm']}"
    ok, res, out, err = call_push(
        f"2_{tid}", f"stage2 {tid}: K11-A-NetSize {t['task_name']} complete 4000-episode history/config/manifest/audit",
        [adir], verify_keys=[f"{adir}/history.jsonl.gz", f"{adir}/effective_config.json", f"{adir}/training_audit.json"])
    if ok:
        state[key] = {"done": True, "time": ns.now_bjt(), "result": res,
                      "history_rows": audit.get("n_history_rows")}
        log(f"{tid} stage2 pushed commit={res.get('commit') if res else None}")
        return True
    state[key] = {"done": False, "last_try": ns.now_bjt(), "error": err or out}
    log(f"{tid} stage2 push FAILED: {(err or out)[-500:]}")
    return False


def try_stage3_structure(sname, state):
    key = f"stage3_{sname}"
    if state.get(key, {}).get("done"):
        return True
    group = [t for t in TASKS if t["structure"] == sname]
    if not all(state.get(f"stage2_{t['id']}", {}).get("done") for t in group):
        return False
    log(f"stage3 group {sname} ready; generating group summary/curves")
    rc, out, err = run_script("ns_analysis.py", ["--stage3", "--structure", sname], timeout=3600)
    if rc != 0:
        state[key] = {"done": False, "last_try": ns.now_bjt(), "error": err or out}
        log(f"stage3 {sname} summary FAILED: {(err or out)[-500:]}")
        return False
    keys = [f"data/stage3_{sname}_summary.csv", f"plots/group_{sname}_m100.csv",
            f"plots/group_{sname}_m100_curves.png", f"plots/group_{sname}_m100_curves.pdf"]
    keys = [k for k in keys if (ROOT / k).exists()]
    if not keys:
        state[key] = {"done": False, "last_try": ns.now_bjt(), "error": "no stage3 outputs"}
        return False
    ok, res, o2, e2 = call_push(
        f"3_{sname}", f"stage3 {sname}: K11-A-NetSize group summary and training curves (4 algorithms complete)",
        keys, verify_keys=keys)
    if ok:
        state[key] = {"done": True, "time": ns.now_bjt(), "result": res}
        log(f"stage3 {sname} pushed commit={res.get('commit') if res else None}")
        return True
    state[key] = {"done": False, "last_try": ns.now_bjt(), "error": e2 or o2}
    log(f"stage3 {sname} push FAILED: {(e2 or o2)[-500:]}")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=30.0)
    args = ap.parse_args()
    ns.ensure_dirs(); OPS.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    lockf = open(OPS / "autopilot.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER NETSIZE AUTOPILOT HOLDS LOCK", flush=True)
        return 3
    (OPS / "autopilot.pid").write_text(str(os.getpid()) + "\n")
    state = read_json(STATE_P, {}) or {}
    # independent heartbeat thread so slow git pushes never look like a dead autopilot
    import threading
    def _hb_loop():
        while True:
            try:
                ns.write_json_atomic(HB_P, {"time": ns.now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                                            "stage_status": "alive"})
            except Exception:
                pass
            time.sleep(20.0)
    _hb_thread = threading.Thread(target=_hb_loop, daemon=True)
    _hb_thread.start()
    log(f"NETSIZE AUTOPILOT started pid={os.getpid()}")
    final_failures = 0
    while True:
        if (OPS / "STOP_AUTOPILOT").exists() or (ns.FINAL / "finalized.json").exists():
            log("stop flag or finalized flag detected; exiting")
            break
        try:
            ns.write_json_atomic(HB_P, {"time": ns.now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                                        "stage_status": "alive"})
            try_stage1(state)
            for t in TASKS:
                try_stage2_task(t, state)
                save_state(state)
            for sname in ("hidden_128_128", "hidden_256_128"):
                try_stage3_structure(sname, state)
                save_state(state)
            all_done = all(state.get(f"stage2_{t['id']}", {}).get("done") for t in TASKS) and \
                       all(state.get(f"stage3_{s}", {}).get("done") for s in ("hidden_128_128", "hidden_256_128")) and \
                       (OPS / "ALL_TRAIN_DONE.json").exists()
            if all_done and not state.get("final", {}).get("done") and final_failures < 12:
                state["final"] = {"status": "running", "started": ns.now_bjt()}
                save_state(state)
                steps = [("ns_analysis.py", [], 7200), ("ns_plot.py", [], 3600),
                         ("ns_report.py", [], 1800), ("ns_finalize.py", [], 3600)]
                failed = None
                for scr, exargs, tout in steps:
                    rc, out, err = run_script(scr, exargs, timeout=tout)
                    if rc != 0:
                        failed = (scr, err or out)
                        break
                fin = read_json(ns.FINAL / "finalized.json", None)
                if not failed and fin and fin.get("ok"):
                    state["final"] = {"status": "done", "time": ns.now_bjt(), "finalized": fin}
                    save_state(state)
                    log("FINALIZE OK; exiting autopilot")
                    break
                state["final"] = {"status": "failed", "time": ns.now_bjt(),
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
                state["last_exception"] = {"time": ns.now_bjt(), "error": f"{type(e).__name__}: {e}"}
                save_state(state)
            except Exception:
                pass
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
