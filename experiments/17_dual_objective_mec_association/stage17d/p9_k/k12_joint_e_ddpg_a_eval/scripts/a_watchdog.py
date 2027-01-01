#!/usr/bin/env python3
"""Independent 5-minute watchdog for K12-Joint-E-DDPG-A-Eval.

Monitors own scheduler a_ops, own reporter a_reporter, own eval jobs (progress growth),
logs for crashes/OOM/CUDA/NaN, GPU memory, disk, and restart own ops/reporter if dead.
Never kills/restarts/stops other users' or other experiments' processes. Does not treat
normal GPU waiting or healthy long tasks as stuck.
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import a_common as dc
ROOT = dc.ROOT
OPS_STATE = dc.OPS / "ops_state.json"; OPS_HB = dc.OPS / "heartbeat.json"
REP_HB = dc.REPORTS / "reporter_heartbeat.json"
Wd_STATE = dc.OPS / "watchdog_state.json"; Wd_ALERTS = dc.OPS / "watchdog_alerts.json"
LOG_PATH = dc.SERVER_LOG / "watchdog.log"
INTERVAL = float(dc.CONFIG.get("reporting", {}).get("watchdog_interval_sec", 300))
STUCK_SEC = float(dc.CONFIG.get("reporting", {}).get("stuck_minutes", 45)) * 60.0
STARTED = time.time()


def now(): return dc.now_bjt()


def log(msg):
    line = f"{now()} {msg}"
    try:
        Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f: f.write(line + "\n")
    except Exception: pass
    print(line, flush=True)


def pid_alive(pid):
    try:
        if pid is None or int(pid) <= 0: return False
        sp = Path(f"/proc/{int(pid)}/stat")
        if not sp.exists(): return False
        st = sp.read_text().split(")", 1)[1].strip().split()[0]
        return st not in ("Z", "X")
    except Exception: return False


def own_script_pid(marker):
    out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
    for ln in out.splitlines()[1:]:
        if marker in ln and "python" in ln:
            try: return int(ln.strip().split(None, 1)[0])
            except Exception: pass
    return None


def start_own(script, logfile, args=()):
    lf = open(logfile, "a", encoding="utf-8")
    env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"
    p = subprocess.Popen([dc.REPO_PY, "-I", "-u", str(HERE / script), *args], stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(ROOT), env=env, start_new_session=True)
    log(f"restarted own {script} pid={p.pid}")
    return p.pid


def append_recovery(text):
    try:
        with open(ROOT / "RECOVERY_LOG.md", "a", encoding="utf-8") as f: f.write("\n" + text.rstrip() + "\n")
    except Exception: pass


def diagnose_job(j, gpus):
    rd = Path(j["run_dir"]); rid = j["job_id"]
    res = {"job_id": rid, "status": j.get("status"), "pid": j.get("pid"), "alive": pid_alive(j.get("pid")), "gpu": j.get("gpu"),
           "last_progress_epoch": j.get("last_progress_epoch"), "journal_rows": dc.count_lines(rd / "journal.jsonl"),
           "state_json_exists": (rd / "state.json").exists(), "DONE": (rd / "DONE").exists()}
    try:
        lg = [x.strip() for x in Path(j["log_path"]).read_text(encoding="utf-8", errors="replace").splitlines()[-40:]]
        res["log_tail"] = lg[-12:]
        res["errors_in_log_tail"] = [x for x in lg if any(k in x for k in ("OOM", "CUDA", "RuntimeError", "Traceback", "NaN", "Inf", "KeyError", "ValueError"))]
    except Exception as e: res["log_tail_error"] = str(e)
    if j.get("gpu") is not None and int(j["gpu"]) in gpus:
        g = gpus[int(j["gpu"])]; res["gpu_util_pct"] = g.get("utilization_pct"); res["gpu_free_mib"] = g.get("memory_free_mib")
    try:
        du = shutil.disk_usage(str(dc.SERVER_ROOT)); res["disk_free_gb_server"] = du.free / 1e9
    except Exception: pass
    return res


def check_logs_new(st, seen):
    issues = []
    for j in st.get("jobs", {}).values():
        if j.get("status") != "running": continue
        lp = Path(j["log_path"])
        if not lp.exists(): continue
        sz = lp.stat().st_size; prev = int(seen.get(j["job_id"], 0) or 0)
        if sz <= prev: seen[j["job_id"]] = sz; continue
        with open(lp, "rb") as f:
            f.seek(max(prev, sz - 20000)); txt = f.read().decode("utf-8", "replace")
        seen[j["job_id"]] = sz
        bad = [ln.strip() for ln in txt.splitlines() if any(k in ln for k in ("OOM", "out of memory", "CUDA error", "RuntimeError", "FloatingPointError", "NaN", "Infinity", "Traceback"))]
        if bad: issues.append({"job_id": j["job_id"], "lines": bad[-5:]})
    return issues


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=float, default=INTERVAL); ap.add_argument("--once", action="store_true"); args = ap.parse_args()
    dc.ensure_dirs()
    prev = dc.read_json(Wd_STATE, {}) or {}
    seen_logs = prev.get("seen_log_sizes", {}) or {}
    alerts_state = dc.read_json(Wd_ALERTS, {}) or {}
    alerts = list(alerts_state.get("alerts") or [])
    log(f"a_watchdog started pid={os.getpid()} interval={args.interval}s stuck_threshold={STUCK_SEC/60:.0f}min")
    while True:
        if (dc.OPS / "STOP_OPS").exists():
            log("STOP_OPS found; exiting watchdog"); break
        try:
            nowt = time.time(); st = dc.read_json(OPS_STATE, {}) or {}; gpus = {int(x["index"]): x for x in dc.get_gpu_snapshot()}
            cur_alerts = []
            # ops alive via heartbeat
            ohb = dc.read_json(OPS_HB, {}) or {}
            ops_pid = ohb.get("pid"); ops_age = nowt - float(ohb.get("timestamp", 0) or 0)
            if not pid_alive(ops_pid) or ops_age > 180:
                cur_alerts.append(f"ops heartbeat stale/missing (pid={ops_pid}, age={ops_age:.0f}s); restarting own a_ops")
                old_txt = None
                np_ = start_own("a_ops.py", dc.SERVER_LOG / "ops.log", ("--interval", str(dc.CONFIG.get("GPU_priority_and_safety", {}).get("resource_check_interval_sec", 10))))
                append_recovery(f"## {now()} K12-Joint-E-DDPG-A-Eval recovery: own scheduler restarted by watchdog\n- old ops pid={ops_pid} not alive/heartbeat age={ops_age:.0f}s; new pid={np_}.\n- Only own scheduler restarted; running eval workers and other experiments untouched.")
            # reporter alive
            rhb = dc.read_json(REP_HB, {}) or {}
            r_age = nowt - float(rhb.get("timestamp", 0) or 0)
            rep_pid = own_script_pid("a_reporter.py")
            if (not rep_pid) or r_age > float(dc.CONFIG.get("reporting", {}).get("interval_sec", 1800)) + 600:
                cur_alerts.append(f"reporter missing/stale (pid={rep_pid}, age={r_age:.0f}s); restarting own a_reporter")
                np_ = start_own("a_reporter.py", dc.SERVER_LOG / "reporter.log", ("--interval", str(dc.CONFIG.get("reporting", {}).get("interval_sec", 1800))))
                append_recovery(f"## {now()} K12-Joint-E-DDPG-A-Eval recovery: own reporter restarted by watchdog\n- old pid={rep_pid}, heartbeat age={r_age:.0f}s; new pid={np_}.\n- Only own reporter restarted.")
            # job progress / stuck >45min
            diag = []
            for j in (st.get("jobs") or {}).values():
                if j.get("status") != "running": continue
                lp = float(j.get("last_progress_epoch") or j.get("started_epoch") or nowt)
                no_prog = nowt - lp
                alive = pid_alive(j.get("pid"))
                if not alive:
                    # ops will restart; record
                    cur_alerts.append(f"{j['job_id']} process not alive (ops responsible for journal-resume restart)")
                if no_prog > STUCK_SEC:
                    d = diagnose_job(j, gpus); d["no_progress_seconds"] = no_prog; diag.append(d)
                    cur_alerts.append(f"STUCK>{STUCK_SEC/60:.0f}min {j['job_id']} no progress {no_prog/60:.1f}min: alive={d['alive']} journal_rows={d['journal_rows']} gpu_free={d.get('gpu_free_mib')} errors={d.get('errors_in_log_tail')}")
                    append_recovery(f"## {now()} K12-Joint-E-DDPG-A-Eval 45-minute no-progress diagnosis: {j['job_id']}\n```json\n{json.dumps(d, ensure_ascii=False, indent=1)[:2400]}\n```")
            log_issues = check_logs_new(st, seen_logs)
            for x in log_issues:
                cur_alerts.append(f"log error pattern {x['job_id']}: {x['lines']}")
            # disk
            try:
                du = shutil.disk_usage(str(dc.SERVER_ROOT))
                if du.free / 1e9 < 20: cur_alerts.append(f"disk free low: {du.free/1e9:.1f} GB")
            except Exception: pass
            # push status sanity
            ps = dc.read_json(ROOT / "logs" / "git_push_status.json", {}) or {}
            # write state/alerts (keep recent 200)
            wd = {"time": now(), "timestamp": nowt, "pid": os.getpid(), "started": STARTED, "interval_sec": args.interval,
                  "stuck_minutes": STUCK_SEC / 60.0, "last_heartbeat_time": now(), "ops_pid": ops_pid, "ops_age_sec": ops_age,
                  "reporter_pid": rep_pid, "reporter_age_sec": r_age,
                  "n_running_jobs": sum(1 for j in (st.get("jobs") or {}).values() if j.get("status") == "running"),
                  "stage": st.get("stage"), "gpus": gpus, "diag": diag,
                  "seen_log_sizes": seen_logs, "push_last_stage": ps.get("last_stage"), "push_last_commit": ps.get("last_commit")}
            dc.write_json_atomic(Wd_STATE, wd)
            if cur_alerts:
                for a in cur_alerts: alerts.append({"time": now(), "msg": a})
                alerts = alerts[-200:]
                dc.write_json_atomic(Wd_ALERTS, {"time": now(), "alerts": [a["msg"] if isinstance(a, dict) else str(a) for a in alerts[-10:]]})
            else:
                dc.write_json_atomic(Wd_ALERTS, {"time": now(), "alerts": []})
            log(f"watchdog ok stage={st.get('stage')} running={wd['n_running_jobs']} ops_pid={ops_pid} rep_pid={rep_pid} alerts={len(cur_alerts)}")
        except Exception as e:
            log(f"watchdog loop error: {type(e).__name__}: {e}")
        if args.once: break
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
