#!/usr/bin/env python3
"""K8-A watchdog: reliable ps-based process detection, stale/NaN/eta/disk checks,
single-instance safe restart of queue only if absent (no startup race)."""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
K8A = HERE.parent
LOGD = Path("/data/citynav_mec/logs/p9_k8a")
MON = LOGD / "monitor_state.json"
FINAL = LOGD / "FINAL_K8A_PUBLISHED"
WLOG = LOGD / "watchdog.log"
WSTATE = LOGD / "watchdog_state.json"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
QUEUE = HERE / "k8a_queue.py"
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8a")
ALGOS = ["dqn", "sac", "td3"]
LOGD.mkdir(parents=True, exist_ok=True)


def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = f"[{nowstr()}] {msg}"
    try:
        with open(WLOG, "a") as f:
            f.write(line + "\n")
    except Exception:
        pass
    print(line, flush=True)


def ps_lines():
    try:
        return subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True,
                              timeout=15).stdout.splitlines()
    except Exception:
        return []


def find_proc(pattern):
    out = []
    for ln in ps_lines():
        if pattern in ln and "python" in ln:
            try:
                out.append(int(ln.strip().split()[0]))
            except Exception:
                pass
    return out


def main():
    st = {"last_restart": time.time(), "restarts": 0, "events": []}
    if WSTATE.exists():
        try:
            old = json.loads(WSTATE.read_text())
            st["restarts"] = int(old.get("restarts", 0))
            st["events"] = list(old.get("events", []))[-200:]
        except Exception:
            pass
    while True:
        if FINAL.exists():
            log("FINAL_K8A_PUBLISHED exists; watchdog done")
            return 0
        issues = []
        # monitor heartbeat
        try:
            ms = json.loads(MON.read_text())
            age = time.time() - float(ms.get("heartbeat", 0))
            if age > 2700:
                issues.append(f"monitor heartbeat age {age/60:.1f} min > 45 min")
        except Exception as e:
            issues.append(f"monitor state unavailable: {e}")
        # queue process
        qpids = find_proc("k8a_queue.py")
        if not qpids:
            issues.append("k8a_queue.py not running")
            if time.time() - float(st.get("last_restart", 0)) > 120 and st.get("restarts", 0) < 5:
                lf = open(LOGD / "queue_stdout.log", "a")
                env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"
                p = subprocess.Popen([PY, "-I", str(QUEUE)], stdout=lf, stderr=lf,
                                     start_new_session=True, env=env, cwd=str(K8A))
                st["restarts"] = st.get("restarts", 0) + 1
                st["last_restart"] = time.time()
                log(f"restart queue pid={p.pid} attempt={st['restarts']}")
        # training process & stale progress checks
        tpids = find_proc("train_p9k8a.py")
        epids = find_proc("k8a_eval.py")
        # Note: ps lines include args; count per-algo live training
        ps = ps_lines()
        for a in ALGOS:
            live = [ln for ln in ps if "train_p9k8a.py" in ln and f"--algorithm {a}" in ln]
            hp = RUNROOT / f"D_{a}" / "history.jsonl"
            if live and hp.exists():
                age = time.time() - hp.stat().st_mtime
                if age > 1200:
                    issues.append(f"{a} history stale {age/60:.1f} min despite live process")
            out = RUNROOT / f"D_{a}"
            if (out / "NUMERIC_FAILURE.json").exists():
                issues.append(f"{a} NUMERIC_FAILURE present")
            if (out / "eta_anomalies.jsonl").exists():
                try:
                    n = len([x for x in (out / "eta_anomalies.jsonl").read_text().splitlines() if x.strip()])
                    if n > 0:
                        issues.append(f"{a} eta anomalies count={n} (see report)")
                except Exception:
                    pass
        # disk check
        try:
            u = subprocess.run(["df", "-P", "/data"], capture_output=True, text=True, timeout=10).stdout.splitlines()
            if len(u) >= 2:
                parts = u[1].split()
                use_pct = int(parts[4].rstrip("%"))
                if use_pct >= 95:
                    issues.append(f"/data disk usage {use_pct}% >=95%")
        except Exception:
            pass
        if issues:
            # Don't spam identical static issues; log each loop with timestamp but diagnosis file only if new-ish
            log("ISSUES: " + "; ".join(issues))
            diag = LOGD / f"anomaly_diagnosis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
            diag.write_text("# K8-A watchdog anomaly diagnosis\n\n" + "\n".join(f"- {x}" for x in issues) + "\n")
            st["events"].append({"time": nowstr(), "issues": issues})
        st["last_check"] = nowstr()
        st["queue_pids"] = qpids
        st["train_pids"] = tpids
        st["eval_pids"] = epids
        WSTATE.write_text(json.dumps(st, indent=1))
        time.sleep(120)


if __name__ == "__main__":
    raise SystemExit(main())
