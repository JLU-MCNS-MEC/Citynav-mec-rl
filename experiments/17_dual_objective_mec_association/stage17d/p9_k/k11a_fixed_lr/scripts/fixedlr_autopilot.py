#!/usr/bin/env python3
"""Post-training autopilot for K11-A-FixedLR: per-algo stage2 push, then final stage3."""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixedlr_common as fc

PY = fc.PY
OPS = fc.OPS
LOGS = fc.LOGS
STATE = OPS / "autopilot_state.json"
LOG = LOGS / "autopilot.log"
LOCK = OPS / "autopilot.lock"


def log(msg):
    line = f"[{fc.now_bjt()}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def read_state():
    s = read_json(STATE, {}) or {}
    s.setdefault("stage2_pushed", {})
    return s


def save_state(s):
    s["updated_at"] = fc.now_bjt()
    fc.write_json_atomic(STATE, s)


def run(cmd, timeout=1800, label=""):
    log(f"RUN {label}: {' '.join(cmd)}")
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(fc.ROOT), capture_output=True, text=True, timeout=timeout)
    tail = ((r.stdout or "") + "\n" + (r.stderr or ""))[-3000:]
    log(f"END {label} rc={r.returncode} elapsed={time.time()-t0:.1f}s\n{tail}")
    return r.returncode == 0, tail


def main():
    fc.ensure_dirs()
    lockf = open(OPS / "autopilot.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER FIXEDLR AUTOPILOT HOLDS LOCK", flush=True); return 3
    (OPS / "autopilot.pid").write_text(str(os.getpid()) + "\n")
    log(f"FIXEDLR AUTOPILOT started pid={os.getpid()}")
    state = read_state()
    while True:
        try:
            if (fc.ROOT / "final_status" / "FINAL_ALL_DONE.json").exists():
                fad = read_json(fc.ROOT / "final_status" / "FINAL_ALL_DONE.json", {}) or {}
                if fad.get("all_training_done"):
                    log("FINAL_ALL_DONE present; autopilot exiting")
                    state["status"] = "done"; save_state(state); break
            # per-algo stage2
            for algo in fc.ALGOS:
                if state["stage2_pushed"].get(algo):
                    continue
                if not (fc.RUNS[algo] / "DONE").exists():
                    continue
                log(f"Stage2 trigger {algo}")
                ok1, _ = run([PY, "-I", str(HERE / "fixedlr_export.py"), "--algo", algo], timeout=600, label=f"export_{algo}")
                ok2 = False; ok3 = False
                if ok1:
                    ok2, _ = run([PY, "-I", str(HERE / "fixedlr_analyze.py"), "--algo", algo], timeout=900, label=f"analyze_{algo}")
                if ok1 and ok2:
                    ok3, _ = run([PY, "-I", str(HERE / "fixedlr_report.py"), "--mode", "stage2", "--algo", algo],
                                 timeout=600, label=f"report_stage2_{algo}")
                if ok1 and ok2 and ok3:
                    AL = algo.upper()
                    okp, _ = run([PY, "-I", str(HERE / "fixedlr_git_push.py"), "--stage", f"2_{algo}",
                                  "--message", f"stage2: K11A-FixedLR-{AL} 5000-episode training history, config, metrics and checkpoint manifest",
                                  "--key", f"{algo}/history.jsonl.gz",
                                  "--key", f"{algo}/effective_config.json",
                                  "--key", f"{algo}/window_metrics.csv",
                                  "--key", f"{algo}/window_improvements.csv",
                                  "--key", f"{algo}/training_comparison.json",
                                  "--key", f"{algo}/checkpoints_manifest.csv",
                                  "--key", f"reports/{AL}_STAGE2_REPORT.md"],
                                 timeout=1800, label=f"git_push_stage2_{algo}")
                    if okp:
                        state["stage2_pushed"][algo] = True
                        save_state(state)
                        log(f"Stage2 {algo} pushed and verified")
                    else:
                        log(f"Stage2 {algo} push failed; retry later")
                else:
                    log(f"Stage2 {algo} failed export={ok1} analyze={ok2} report={ok3}")
                save_state(state)
                time.sleep(30)
            # final stage3
            if all(state["stage2_pushed"].get(a) for a in fc.ALGOS):
                log("All stage2 done; starting final analysis/plots/report/finalize")
                ok1, _ = run([PY, "-I", str(HERE / "fixedlr_export.py"), "--algo", "all"], timeout=600, label="export_all")
                ok2 = False; ok3 = False; ok4 = False
                if ok1:
                    ok2, _ = run([PY, "-I", str(HERE / "fixedlr_analyze.py"), "--algo", "all"], timeout=1200, label="analyze_all")
                if ok1 and ok2:
                    ok3, _ = run([PY, "-I", str(HERE / "fixedlr_plot.py")], timeout=1200, label="plots")
                if ok1 and ok2 and ok3:
                    ok4, _ = run([PY, "-I", str(HERE / "fixedlr_report.py"), "--mode", "final"], timeout=900, label="report_final")
                if ok1 and ok2 and ok3 and ok4:
                    okf, tail = run([PY, "-I", str(HERE / "fixedlr_finalize.py"), "--stop"], timeout=3600, label="finalize")
                    if okf and (fc.ROOT / "final_status" / "FINAL_ALL_DONE.json").exists():
                        log("Final fixedlr finalize completed; autopilot exiting")
                        state["status"] = "done"; save_state(state); break
                    else:
                        log("Finalize failed; retry later")
                        state["finalize_tail"] = tail[-1000:]
                else:
                    log(f"Final postprocessing failed export={ok1} analyze={ok2} plots={ok3} report={ok4}")
                save_state(state)
                time.sleep(60)
                continue
            state["status"] = "waiting"
            state["tasks_done"] = {a: (fc.RUNS[a] / "DONE").exists() for a in fc.ALGOS}
            save_state(state)
        except Exception as e:
            log(f"AUTOPILOT exception {type(e).__name__}: {e}")
        time.sleep(30)


if __name__ == "__main__":
    main()
