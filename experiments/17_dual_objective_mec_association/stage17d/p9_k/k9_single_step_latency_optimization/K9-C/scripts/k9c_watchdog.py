#!/usr/bin/env python3
"""K9-C independent watchdog: monitor heartbeat/45min, queue/monitor liveness,
history staleness, NUMERIC_FAILURE, reward/Replay/checkpoint anomalies, GPU/disk.
Never kills training or foreign processes; restarts only own queue/monitor if dead."""
from __future__ import annotations
import fcntl, json, math, os, subprocess, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent; K9C = HERE.parent
LOGD = Path("/data/citynav_mec/logs/p9_k9c"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k9c")
MON = LOGD / "monitor_state.json"; QSTATE = LOGD / "queue_state.json"; FINAL = LOGD / "FINAL_K9C_PUBLISHED"
WLOG = LOGD / "watchdog.log"; WSTATE = LOGD / "watchdog_state.json"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
QUEUE = HERE / "k9c_queue.py"; MONITOR = HERE / "k9c_monitor.py"
ALGOS = ["dqn", "ddpg", "sac"]

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def log(m):
    line = f"[{nowstr()}] {m}"
    try:
        with open(WLOG, "a") as fh: fh.write(line + "\n")
    except Exception: pass
    print(line, flush=True)
def ps_lines():
    try: return subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=15).stdout.splitlines()
    except Exception: return []
def find_proc(pat, ps):
    out = []
    for ln in ps:
        if pat in ln and "python" in ln and "grep" not in ln:
            try: out.append(int(ln.strip().split()[0]))
            except Exception: pass
    return out
def tail_rows(path, n=5):
    try:
        size = path.stat().st_size
        with open(path, "rb") as fh:
            fh.seek(max(0, size - 131072)); data = fh.read()
        lines = [ln for ln in data.decode("utf-8", "replace").splitlines() if ln.strip()]
        return [json.loads(ln) for ln in lines[-n:]]
    except Exception:
        return []

def main():
    lockf = open(LOGD / "watchdog.lock", "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("k9c watchdog already running"); return 3
    st = {"last_restart": time.time(), "restarts": 0, "last_mon_restart": time.time(), "mon_restarts": 0, "events": []}
    if WSTATE.exists():
        try:
            old = json.loads(WSTATE.read_text())
            for k in ("restarts", "last_restart", "mon_restarts", "last_mon_restart"): st[k] = old.get(k, st[k])
            st["events"] = list(old.get("events", []))[-200:]
        except Exception: pass
    log(f"k9c watchdog started pid={os.getpid()}")
    while True:
        if FINAL.exists(): log("FINAL_K9C_PUBLISHED exists; watchdog exiting"); return 0
        issues = []
        try:
            ms = json.loads(MON.read_text()); age = time.time() - float(ms.get("heartbeat", 0))
            if age > 2700: issues.append(f"monitor heartbeat age {age/60:.1f} min >45min (auto-report watchdog trigger)")
        except Exception as e: issues.append(f"monitor state unavailable: {e}")
        ps = ps_lines(); qpids = find_proc("k9c_queue.py", ps); mpids = find_proc("k9c_monitor.py", ps)
        if not qpids:
            issues.append("k9c_queue.py not running")
            if time.time() - float(st.get("last_restart", 0)) > 120 and st.get("restarts", 0) < 12:
                lf = open(LOGD / "queue_stdout.log", "a"); env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"
                p = subprocess.Popen([PY, "-I", str(QUEUE)], stdout=lf, stderr=lf, start_new_session=True, env=env, cwd=str(HERE))
                st["restarts"] = st.get("restarts", 0) + 1; st["last_restart"] = time.time()
                log(f"restart queue pid={p.pid} attempt={st['restarts']}")
        if not mpids:
            issues.append("k9c_monitor.py not running")
            if time.time() - float(st.get("last_mon_restart", 0)) > 120 and st.get("mon_restarts", 0) < 12:
                lf = open(LOGD / "monitor_stdout.log", "a"); env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"
                p = subprocess.Popen([PY, "-I", str(MONITOR)], stdout=lf, stderr=lf, start_new_session=True, env=env, cwd=str(HERE))
                st["mon_restarts"] = st.get("mon_restarts", 0) + 1; st["last_mon_restart"] = time.time()
                log(f"restart monitor pid={p.pid} attempt={st['mon_restarts']}")
        try:
            qs = json.loads(QSTATE.read_text())
            if qs.get("heartbeat") and time.time() - float(qs["heartbeat"]) > 900:
                issues.append(f"queue_state heartbeat age {(time.time()-float(qs['heartbeat']))/60:.1f} min >15min")
            for rid, t in qs.get("train", {}).items():
                if t.get("status") == "blocked": issues.append(f"{rid}: queue status BLOCKED ({t.get('last_error')})")
                if t.get("status") == "done" and not (Path(t.get("out", "")) / "DONE").exists(): issues.append(f"{rid}: state done without DONE file")
        except Exception as e: issues.append(f"queue_state unavailable: {e}")
        for a in ALGOS:
            out = RUNROOT / f"D_{a}"; hp = out / "history.jsonl"
            live = [ln for ln in ps if "train_p9k9c.py" in ln and f"--algorithm {a}" in ln and "--config-name K9-C" in ln]
            if live and hp.exists():
                age = time.time() - hp.stat().st_mtime
                if age > 1200: issues.append(f"K9-C-{a} history stale {age/60:.1f} min despite live process")
            if hp.exists() and not (out / "DONE").exists() and (time.time() - hp.stat().st_mtime) > 1200:
                if not live: issues.append(f"K9-C-{a} no live process and history stale")
            if (out / "NUMERIC_FAILURE.json").exists(): issues.append(f"K9-C-{a} NUMERIC_FAILURE present")
            if hp.exists():
                for r in tail_rows(hp, 5):
                    try:
                        if abs(float(r.get("reward_identity_abs_err", 0))) > 1e-5:
                            issues.append(f"K9-C-{a} reward identity error ep {r.get('episode')}"); break
                        vals = [float(r.get(k)) for k in ("training_reward", "c_i", "D_i_ms", "L_i_ms") if r.get(k) is not None]
                        if any(not math.isfinite(v) for v in vals):
                            issues.append(f"K9-C-{a} non-finite values ep {r.get('episode')}"); break
                        if abs(float(r.get("k9c_reference_reward", -99)) - float(r.get("training_reward", -98))) > 1e-9:
                            issues.append(f"K9-C-{a} R_ref_C != training reward ep {r.get('episode')}"); break
                        if r.get("beta") is not None and abs(float(r.get("beta")) - 1.0) > 1e-12:
                            issues.append(f"K9-C-{a} beta != 1.0 ep {r.get('episode')}"); break
                        if not r.get("success") and abs(float(r.get("training_reward", 0))) > 1e-10:
                            issues.append(f"K9-C-{a} failure reward nonzero ep {r.get('episode')}"); break
                        if not bool(r.get("buffer_reward_matches_log", True)):
                            issues.append(f"K9-C-{a} buffer reward mismatch ep {r.get('episode')}"); break
                    except Exception:
                        issues.append(f"K9-C-{a} history parse issue"); break
            ep = None
            if hp.exists():
                rows = tail_rows(hp, 1)
                if rows: ep = int(rows[-1].get("episode", 0))
            if ep is not None and ep >= 100 and not (out / "last.pt").exists():
                issues.append(f"K9-C-{a} missing last.pt at ep {ep}")
            if ep is not None:
                for k in range(1000, ep + 1, 1000):
                    if not (out / f"stage_stats_ep{k}.json").exists():
                        issues.append(f"K9-C-{a} missing stage_stats_ep{k}.json at ep {ep}")
            logp = LOGD / f"train_K9-C-{a.upper()}.log"
            if logp.exists():
                try:
                    tail = logp.read_text(errors="ignore")[-4000:]
                    if "CUDA out of memory" in tail: issues.append(f"K9-C-{a} CUDA OOM in train log tail")
                    if "Traceback (most recent call last)" in tail and (out / "DONE").exists() is False and not live:
                        issues.append(f"K9-C-{a} traceback in train log tail after exit")
                except Exception: pass
        try:
            o = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=15).stdout.strip()
            for ln in o.splitlines():
                p = [x.strip() for x in ln.split(",")]
                if len(p) >= 3 and int(float(p[1])) < 500: issues.append(f"GPU{p[0]} free memory very low {p[1]}MiB")
        except Exception: pass
        try:
            u = subprocess.run(["df", "-P", "/data"], capture_output=True, text=True, timeout=10).stdout.splitlines()
            if len(u) >= 2:
                pct = int(u[1].split()[4].rstrip("%"))
                if pct >= 95: issues.append(f"/data disk {pct}% >=95%")
        except Exception: pass
        try:
            pst = json.loads((LOGD / "git_push_status.json").read_text())
            if pst.get("last_success") is False and pst.get("last_error"):
                # non-fatal push failure tracked in report, record as issue for diagnosis
                if time.time() - os.path.getmtime(LOGD / "git_push_status.json") < 1800:
                    issues.append(f"GitHub push failed recently: {str(pst.get('last_error'))[:160]}")
        except Exception: pass
        if issues:
            log("ISSUES: " + "; ".join(issues))
            ev = {"time": nowstr(), "issues": issues}; st["events"].append(ev)
            (LOGD / f"anomaly_diagnosis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md").write_text(
                "# K9-C watchdog anomaly diagnosis\n\n" + "\n".join(f"- {x}" for x in issues) + "\n")
        st["last_check"] = nowstr(); st["queue_pids"] = qpids; st["monitor_pids"] = mpids
        tmp = WSTATE.with_suffix(".tmp"); tmp.write_text(json.dumps(st, indent=1) + "\n"); tmp.replace(WSTATE)
        time.sleep(120)

if __name__ == "__main__":
    raise SystemExit(main())
