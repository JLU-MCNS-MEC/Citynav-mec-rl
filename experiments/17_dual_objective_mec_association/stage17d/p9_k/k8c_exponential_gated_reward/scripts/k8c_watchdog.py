#!/usr/bin/env python3
"""K8-C independent watchdog (single instance): watches monitor heartbeat,
queue process/heartbeat, 10 training histories, NUMERIC_FAILURE, blocked tasks,
disk space; restarts queue only when absent/dead (startup-race guarded), never
kills training or foreign processes."""
from __future__ import annotations
import fcntl, json, os, subprocess, time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
K8C = HERE.parent
LOGD = Path("/data/citynav_mec/logs/p9_k8c"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8c")
MON = LOGD / "monitor_state.json"; QSTATE = LOGD / "queue_state.json"
FINAL = LOGD / "FINAL_K8C_PUBLISHED"
WLOG = LOGD / "watchdog.log"; WSTATE = LOGD / "watchdog_state.json"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
QUEUE = HERE / "k8c_queue.py"
CONFIGS = ["K8-C1", "K8-C2"]; ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]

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
        print("k8c watchdog already running"); return 3
    st = {"last_restart": time.time(), "restarts": 0, "events": []}
    if WSTATE.exists():
        try:
            old = json.loads(WSTATE.read_text())
            st["restarts"] = int(old.get("restarts", 0)); st["events"] = list(old.get("events", []))[-200:]
            st["last_restart"] = float(old.get("last_restart", time.time()))
        except Exception: pass
    log(f"k8c watchdog started pid={os.getpid()}")
    while True:
        if FINAL.exists():
            log("FINAL_K8C_PUBLISHED exists; watchdog exiting"); return 0
        issues = []
        try:
            ms = json.loads(MON.read_text()); age = time.time() - float(ms.get("heartbeat", 0))
            if age > 2700: issues.append(f"monitor heartbeat age {age/60:.1f} min >45min")
        except Exception as e:
            issues.append(f"monitor state unavailable: {e}")
        ps = ps_lines()
        qpids = find_proc("k8c_queue.py", ps)
        if not qpids:
            issues.append("k8c_queue.py not running")
            if time.time() - float(st.get("last_restart", 0)) > 120 and st.get("restarts", 0) < 10:
                lf = open(LOGD / "queue_stdout.log", "a")
                env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"
                p = subprocess.Popen([PY, "-I", str(QUEUE)], stdout=lf, stderr=lf, start_new_session=True, env=env, cwd=str(K8C))
                st["restarts"] = st.get("restarts", 0) + 1; st["last_restart"] = time.time()
                log(f"restart queue pid={p.pid} attempt={st['restarts']}")
        # queue heartbeat freshness
        try:
            qs = json.loads(QSTATE.read_text())
            if qs.get("heartbeat") and time.time() - float(qs["heartbeat"]) > 900:
                issues.append(f"queue_state heartbeat age {((time.time()-float(qs['heartbeat']))/60):.1f} min >15min")
            for rid, t in qs.get("train", {}).items():
                if t.get("status") == "blocked": issues.append(f"{rid}: queue status BLOCKED ({t.get('last_error')})")
        except Exception as e:
            issues.append(f"queue_state unavailable: {e}")
        # training process/history checks
        for cfg in CONFIGS:
            for a in ALGOS:
                out = RUNROOT / cfg / f"D_{a}"; hp = out / "history.jsonl"
                live = [ln for ln in ps if "train_p9k8c.py" in ln and f"--config-name {cfg}" in ln and f"--algorithm {a}" in ln]
                if live and hp.exists():
                    age = time.time() - hp.stat().st_mtime
                    if age > 1200: issues.append(f"{cfg}-{a} history stale {age/60:.1f} min despite live process")
                if (out / "NUMERIC_FAILURE.json").exists(): issues.append(f"{cfg}-{a} NUMERIC_FAILURE present")
                if (out / "DONE").exists() and not hp.exists(): issues.append(f"{cfg}-{a} DONE without history")
        # GPU free check
        try:
            o = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=15).stdout.strip()
            for ln in o.splitlines():
                p = [x.strip() for x in ln.split(",")]
                if len(p) >= 3 and int(float(p[1])) < 1000:
                    issues.append(f"GPU{p[0]} free memory very low {p[1]}MiB")
        except Exception: pass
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
                "# K8-C watchdog anomaly diagnosis\n\n" + "\n".join(f"- {x}" for x in issues) + "\n")
        st["last_check"] = nowstr(); st["queue_pids"] = qpids
        tmp = WSTATE.with_suffix(".tmp"); tmp.write_text(json.dumps(st, indent=1)); tmp.replace(WSTATE)
        time.sleep(120)

if __name__ == "__main__":
    raise SystemExit(main())
