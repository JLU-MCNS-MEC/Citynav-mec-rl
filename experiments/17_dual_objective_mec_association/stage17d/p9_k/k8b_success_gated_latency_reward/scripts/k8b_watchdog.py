#!/usr/bin/env python3
"""K8-B watchdog: single instance; monitor heartbeat, queue process, training
staleness/NUMERIC_FAILURE/disk checks; restarts queue only if absent (no startup race)."""
from __future__ import annotations
import fcntl, json, os, subprocess, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
K8B = HERE.parent
LOGD = Path("/data/citynav_mec/logs/p9_k8b"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8b")
MON = LOGD / "monitor_state.json"; FINAL = LOGD / "FINAL_K8B_PUBLISHED"
WLOG = LOGD / "watchdog.log"; WSTATE = LOGD / "watchdog_state.json"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
QUEUE = HERE / "k8b_queue.py"
ALGOS = ["dqn", "sac", "td3"]
def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def log(m):
    line = f"[{nowstr()}] {m}"
    try:
        with open(WLOG, "a") as f: f.write(line + "\n")
    except Exception: pass
    print(line, flush=True)
def ps_lines():
    try: return subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=15).stdout.splitlines()
    except Exception: return []
def find_proc(pat, ps):
    out = []
    for ln in ps:
        if pat in ln and "python" in ln:
            try: out.append(int(ln.strip().split()[0]))
            except Exception: pass
    return out
def main():
    lockf = open(LOGD / "watchdog.lock", "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("k8b watchdog already running"); return 3
    st = {"last_restart": time.time(), "restarts": 0, "events": []}
    if WSTATE.exists():
        try:
            old = json.loads(WSTATE.read_text())
            st["restarts"] = int(old.get("restarts", 0)); st["events"] = list(old.get("events", []))[-200:]
        except Exception: pass
    log("k8b watchdog started")
    while True:
        if FINAL.exists():
            log("FINAL_K8B_PUBLISHED exists; watchdog exiting"); return 0
        issues = []
        try:
            ms = json.loads(MON.read_text()); age = time.time() - float(ms.get("heartbeat", 0))
            if age > 2700: issues.append(f"monitor heartbeat age {age/60:.1f} min >45min")
        except Exception as e:
            issues.append(f"monitor state unavailable: {e}")
        ps = ps_lines()
        qpids = find_proc("k8b_queue.py", ps)
        if not qpids:
            issues.append("k8b_queue.py not running")
            if time.time() - float(st.get("last_restart", 0)) > 120 and st.get("restarts", 0) < 5:
                lf = open(LOGD / "queue_stdout.log", "a")
                env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"
                p = subprocess.Popen([PY, "-I", str(QUEUE)], stdout=lf, stderr=lf, start_new_session=True, env=env, cwd=str(K8B))
                st["restarts"] = st.get("restarts", 0) + 1; st["last_restart"] = time.time()
                log(f"restart queue pid={p.pid} attempt={st['restarts']}")
        for a in ALGOS:
            out = RUNROOT / f"D_{a}"; hp = out / "history.jsonl"
            live = [ln for ln in ps if "train_p9k8b.py" in ln and f"--algorithm {a}" in ln]
            if live and hp.exists():
                age = time.time() - hp.stat().st_mtime
                if age > 1200: issues.append(f"{a} history stale {age/60:.1f} min despite live process")
            if (out / "NUMERIC_FAILURE.json").exists(): issues.append(f"{a} NUMERIC_FAILURE present")
        try:
            u = subprocess.run(["df", "-P", "/data"], capture_output=True, text=True, timeout=10).stdout.splitlines()
            if len(u) >= 2:
                pct = int(u[1].split()[4].rstrip("%"))
                if pct >= 95: issues.append(f"/data disk {pct}% >=95%")
        except Exception: pass
        if issues:
            log("ISSUES: " + "; ".join(issues))
            st["events"].append({"time": nowstr(), "issues": issues})
            (LOGD / f"anomaly_diagnosis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md").write_text(
                "# K8-B watchdog anomaly diagnosis\n\n" + "\n".join(f"- {x}" for x in issues) + "\n")
        st["last_check"] = nowstr(); st["queue_pids"] = qpids
        WSTATE.write_text(json.dumps(st, indent=1))
        time.sleep(120)

if __name__ == "__main__":
    raise SystemExit(main())
