#!/usr/bin/env python3
"""Watchdog for K7-D-Failure-Analysis: heartbeat/staleness and pipeline restart."""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
FA = HERE.parent
LOGD = Path("/data/citynav_mec/logs/p9_k7d_fa")
LOGD.mkdir(parents=True, exist_ok=True)
MON = LOGD / "monitor_state.json"
FINAL = LOGD / "FINAL_FA_PUBLISHED"
PIDF = LOGD / "pipeline.pid"
PIPE = HERE / "fa_pipeline.py"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
LOG = LOGD / "watchdog.log"
WSTATE = LOGD / "watchdog_state.json"


def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = f"[{nowstr()}] {msg}"
    with open(LOG, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def _pipeline_pids():
    out = []
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=15).stdout
        for ln in ps.splitlines():
            if "fa_pipeline.py" in ln and "python" in ln:
                try:
                    out.append(int(ln.strip().split()[0]))
                except Exception:
                    pass
    except Exception:
        pass
    return out


def main():
    st = {"restarts": 0, "last_restart": time.time(), "events": []}
    if WSTATE.exists():
        try:
            old = json.loads(WSTATE.read_text())
            st.update({k: old[k] for k in ("restarts", "events") if k in old})
        except Exception:
            pass
    while True:
        if FINAL.exists():
            log("FINAL_FA_PUBLISHED exists; watchdog done")
            return 0
        issues = []
        try:
            ms = json.loads(MON.read_text())
            age = time.time() - float(ms.get("heartbeat", 0))
            if age > 2700:
                issues.append(f"monitor heartbeat age {age/60:.1f} min > 45 min")
        except Exception as e:
            issues.append(f"monitor state unavailable: {e}")
        pids = _pipeline_pids()
        if pids:
            try:
                PIDF.write_text(str(pids[0]) + "\n")
            except Exception:
                pass
        else:
            issues.append("pipeline process not running before final")
            if time.time() - float(st.get("last_restart", 0)) > 120 and st.get("restarts", 0) < 3:
                logp = open(LOGD / "pipeline.log", "a")
                p = subprocess.Popen([PY, "-I", str(PIPE)], stdout=logp, stderr=logp,
                                     start_new_session=True,
                                     env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
                st["restarts"] = st.get("restarts", 0) + 1
                st["last_restart"] = time.time()
                PIDF.write_text(str(p.pid) + "\n")
                log(f"restart pipeline pid={p.pid} attempt={st['restarts']}")
        if issues:
            log("ISSUES: " + "; ".join(issues))
            diag = LOGD / f"anomaly_diagnosis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
            diag.write_text("# Anomaly diagnosis\n\n" + "\n".join(f"- {x}" for x in issues) + "\n")
            st["events"].append({"time": nowstr(), "issues": issues})
        WSTATE.write_text(json.dumps(st, indent=1))
        time.sleep(120)


if __name__ == "__main__":
    raise SystemExit(main())
