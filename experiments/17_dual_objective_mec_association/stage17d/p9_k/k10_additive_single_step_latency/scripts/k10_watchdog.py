#!/usr/bin/env python3
"""K10 independent watchdog (checks every 5 min): monitor heartbeat/45min rule,
queue/monitor liveness, history/episode/checkpoint staleness, NUMERIC_FAILURE,
reward/history-SR/zero-service anomalies, GPU/disk, GitHub status. Restarts only
own queue/monitor; never kills training or foreign processes. Writes recovery log."""
from __future__ import annotations
import fcntl, json, math, os, subprocess, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent; K10 = HERE.parent
LOGD = Path("/data/citynav_mec/logs/p9_k10"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k10")
REP = K10 / "reports"; REP.mkdir(exist_ok=True)
MON = LOGD / "monitor_state.json"; QSTATE = LOGD / "queue_state.json"; FINAL = LOGD / "FINAL_K10_PUBLISHED"
WLOG = LOGD / "watchdog.log"; WSTATE = LOGD / "watchdog_state.json"; RECOVERY_LOG = REP / "K10_RECOVERY_LOG.md"
PY = "/home/zhangty/envs/citynav-mec/bin/python"; QUEUE = HERE / "k10_queue.py"; MONITOR = HERE / "k10_monitor.py"
CONFIGS = ["K10-A", "K10-B"]; ALGOS = ["dqn", "ddpg", "sac"]
CONF = {"K10-A": {"lambda_hist": 0.0}, "K10-B": {"lambda_hist": 0.5}}

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def log(m):
    line = f"[{nowstr()}] {m}"
    try:
        with open(WLOG, "a") as fh: fh.write(line + "\n")
    except Exception: pass
    print(line, flush=True)
def append_recovery(line):
    try:
        if not RECOVERY_LOG.exists():
            RECOVERY_LOG.write_text("# K10 异常与恢复日志\n\n")
        with open(RECOVERY_LOG, "a") as fh: fh.write(f"- {nowstr()}：{line}\n")
    except Exception: pass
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
    except Exception: return []

def main():
    lockf = open(LOGD / "watchdog.lock", "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("k10 watchdog already running"); return 3
    st = {"last_check": None, "last_restart": time.time(), "restarts": 0, "last_mon_restart": time.time(),
          "mon_restarts": 0, "events": [], "last_report_time": None, "last_episode_growth": {}, "last_checkpoint_time": {}}
    if WSTATE.exists():
        try:
            old = json.loads(WSTATE.read_text())
            for k in ("restarts", "last_restart", "mon_restarts", "last_mon_restart", "last_report_time", "last_episode_growth", "last_checkpoint_time"):
                if k in old: st[k] = old[k]
            st["events"] = list(old.get("events", []))[-300:]
        except Exception: pass
    log(f"k10 watchdog started pid={os.getpid()}")
    while True:
        if FINAL.exists(): log("FINAL_K10_PUBLISHED exists; watchdog exiting"); return 0
        issues = []
        try:
            ms = json.loads(MON.read_text()); age = time.time() - float(ms.get("heartbeat", 0))
            if age > 2700: issues.append(f"monitor heartbeat age {age/60:.1f} min >45min (auto-report check triggered)")
        except Exception as e: issues.append(f"monitor state unavailable: {e}")
        ps = ps_lines(); qpids = find_proc("k10_queue.py", ps); mpids = find_proc("k10_monitor.py", ps)
        if not qpids:
            issues.append("k10_queue.py not running")
            if time.time() - float(st.get("last_restart", 0)) > 120 and st.get("restarts", 0) < 12:
                lf = open(LOGD / "queue_stdout.log", "a"); env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"
                p = subprocess.Popen([PY, "-I", str(QUEUE)], stdout=lf, stderr=lf, start_new_session=True, env=env, cwd=str(HERE))
                st["restarts"] = st.get("restarts", 0) + 1; st["last_restart"] = time.time()
                msg = f"queue 退出 -> 自动重启 queue pid={p.pid}（attempt={st['restarts']}）"; log(msg); append_recovery(msg)
        if not mpids:
            issues.append("k10_monitor.py not running")
            if time.time() - float(st.get("last_mon_restart", 0)) > 120 and st.get("mon_restarts", 0) < 12:
                lf = open(LOGD / "monitor_stdout.log", "a"); env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"
                p = subprocess.Popen([PY, "-I", str(MONITOR)], stdout=lf, stderr=lf, start_new_session=True, env=env, cwd=str(HERE))
                st["mon_restarts"] = st.get("mon_restarts", 0) + 1; st["last_mon_restart"] = time.time()
                msg = f"monitor 退出 -> 自动重启 monitor pid={p.pid}（attempt={st['mon_restarts']}）"; log(msg); append_recovery(msg)
        try:
            qs = json.loads(QSTATE.read_text())
            if qs.get("heartbeat") and time.time() - float(qs["heartbeat"]) > 900:
                issues.append(f"queue_state heartbeat age {(time.time()-float(qs['heartbeat']))/60:.1f} min >15min")
            for rid, t in qs.get("train", {}).items():
                if t.get("status") == "blocked": issues.append(f"{rid}: queue status BLOCKED ({t.get('last_error')})")
                if t.get("status") == "done" and not (Path(t.get("out", "")) / "DONE").exists(): issues.append(f"{rid}: done without DONE")
        except Exception as e: issues.append(f"queue_state unavailable: {e}")
        slot = 0
        for cfg in CONFIGS:
            for a in ALGOS:
                slot += 1; au = a.upper(); rid = f"{cfg}-{au}"
                out = RUNROOT / cfg / f"D_{a}"; hp = out / "history.jsonl"
                live = [ln for ln in ps if "train_p9k10.py" in ln and f"--config-name {cfg}" in ln and f"--algorithm {a}" in ln]
                if len(live) > 1: issues.append(f"{rid}: duplicate training processes {len(live)}")
                if live and hp.exists():
                    age = time.time() - hp.stat().st_mtime
                    if age > 1200: issues.append(f"{rid} history stale {age/60:.1f} min despite live process")
                if hp.exists():
                    rows = tail_rows(hp, 3)
                    if rows:
                        ep_now = int(rows[-1].get("episode", 0))
                        prev = st["last_episode_growth"].get(rid)
                        if prev and ep_now > prev.get("episode", 0): st["last_episode_growth"][rid] = {"episode": ep_now, "time": time.time()}
                        elif not prev: st["last_episode_growth"][rid] = {"episode": ep_now, "time": time.time()}
                        elif time.time() - prev.get("time", time.time()) > 1200 and not (out / "DONE").exists():
                            issues.append(f"{rid} episode growth stalled {prev.get('episode')} -> {ep_now} for >20min")
                        for r in rows[-2:]:
                            try:
                                if abs(float(r.get("reward_consistency_error", 0))) > 1e-5:
                                    issues.append(f"{rid} reward consistency error ep={r.get('episode')}"); break
                                vals = [float(r.get(k)) for k in ("actual_episode_reward", "history_sr_raw", "history_sr_clipped", "latency_denominator_ms") if r.get(k) is not None]
                                if any(not math.isfinite(v) for v in vals): issues.append(f"{rid} non-finite values ep={r.get('episode')}"); break
                                if abs(float(r.get("alpha", 0)) - 0.1) > 1e-12 or abs(float(r.get("beta", 0)) - 0.9) > 1e-12:
                                    issues.append(f"{rid} alpha/beta mismatch ep={r.get('episode')}"); break
                                if abs(float(r.get("lambda_hist", -1)) - CONF[cfg]["lambda_hist"]) > 1e-12:
                                    issues.append(f"{rid} lambda_hist mismatch ep={r.get('episode')}"); break
                                if int(r.get("valid_service_count", 0)) == 0 and abs(float(r.get("actual_episode_reward", 0))) > 1e-12:
                                    issues.append(f"{rid} zero-service reward nonzero ep={r.get('episode')}"); break
                                if int(r.get("valid_service_count", 0)) == 0 and r.get("avg_single_step_latency_ms") is not None:
                                    issues.append(f"{rid} zero-service L non-null ep={r.get('episode')}"); break
                                if not bool(r.get("buffer_reward_matches_log", True)):
                                    issues.append(f"{rid} buffer reward mismatch ep={r.get('episode')}"); break
                            except Exception:
                                issues.append(f"{rid} history parse issue"); break
                if (out / "NUMERIC_FAILURE.json").exists(): issues.append(f"{rid} NUMERIC_FAILURE present")
                logp = LOGD / f"train_{rid}.log"
                if logp.exists():
                    try:
                        tail = logp.read_text(errors="ignore")[-5000:]
                        if "CUDA out of memory" in tail: issues.append(f"{rid} CUDA OOM in train log tail")
                        if "Traceback (most recent call last)" in tail and not (out / "DONE").exists() and not live:
                            issues.append(f"{rid} traceback in train log tail after exit")
                    except Exception: pass
                if hp.exists():
                    rows1 = tail_rows(hp, 1)
                    ep = int(rows1[-1].get("episode", 0)) if rows1 else None
                    if ep is not None and ep >= 100 and not (out / "last.pt").exists():
                        issues.append(f"{rid} missing last.pt at ep {ep}")
                    if (out / "last.pt").exists():
                        mt = (out / "last.pt").stat().st_mtime
                        prevc = st["last_checkpoint_time"].get(rid)
                        if prevc is None: st["last_checkpoint_time"][rid] = mt
                        elif mt > prevc: st["last_checkpoint_time"][rid] = mt
                        elif not (out / "DONE").exists() and time.time() - max(prevc, 0) > 1800 and live:
                            issues.append(f"{rid} checkpoint not updated >30min despite live process")
                    if ep is not None:
                        for k in range(1000, ep + 1, 1000):
                            if not (out / f"stage_stats_ep{k}.json").exists():
                                issues.append(f"{rid} missing stage_stats_ep{k}.json at ep {ep}")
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
            if pst.get("last_success") is False and pst.get("last_error") and time.time() - os.path.getmtime(LOGD / "git_push_status.json") < 1800:
                issues.append(f"GitHub push failed recently: {str(pst.get('last_error'))[:160]}")
        except Exception: pass
        if issues:
            log("ISSUES: " + "; ".join(issues))
            st["events"].append({"time": nowstr(), "issues": issues})
            append_recovery("ISSUES: " + "; ".join(issues))
            (LOGD / f"anomaly_diagnosis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md").write_text(
                "# K10 watchdog anomaly diagnosis\n\n" + "\n".join(f"- {x}" for x in issues) + "\n")
        try:
            mc = json.loads(MON.read_text()); st["last_report_time"] = mc.get("last_report_iso")
        except Exception: pass
        st["last_check"] = nowstr(); st["queue_pids"] = qpids; st["monitor_pids"] = mpids
        tmp = WSTATE.with_suffix(".tmp"); tmp.write_text(json.dumps(st, indent=1) + "\n"); tmp.replace(WSTATE)
        time.sleep(300)  # every 5 minutes

if __name__ == "__main__":
    raise SystemExit(main())
