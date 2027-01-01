#!/usr/bin/env python3
"""Independent 5-minute watchdog for K12-Joint-DDPG-Hyperparam (H1/H2/H3 checked independently)."""
from __future__ import annotations
import argparse, json, math, os, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import h_common as hc
ROOT = hc.ROOT
OPS_STATE = hc.OPS / "ops_state.json"; OPS_HB = hc.OPS / "heartbeat.json"; REP_HB = hc.REPORTS / "reporter_heartbeat.json"
WD_STATE = hc.OPS / "watchdog_state.json"; WD_ALERTS = hc.OPS / "watchdog_alerts.json"; LOG_PATH = hc.SERVER_LOG / "watchdog.log"
INTERVAL = float(hc.CONFIG.get("reporting", {}).get("watchdog_interval_sec", 300))
STUCK_SEC = float(hc.CONFIG.get("reporting", {}).get("stuck_minutes", 45)) * 60.0
STARTED = time.time()


def log(msg):
    line = f"{hc.now_bjt()} {msg}"
    try:
        Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f: f.write(line + "\n")
    except Exception: pass
    print(line, flush=True)


def own_script_pid(marker):
    out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
    for ln in out.splitlines()[1:]:
        if marker in ln and "python" in ln:
            try:
                pid = int(ln.strip().split(None, 1)[0])
                cwd = os.readlink(f"/proc/{pid}/cwd")
                args = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
                if cwd == str(ROOT) or str(ROOT) in args: return pid
            except Exception: pass
    return None


def start_own(script, logfile, args=()):
    lf = open(logfile, "a", encoding="utf-8")
    env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"
    p = subprocess.Popen([hc.REPO_PY, "-I", "-u", str(HERE / script), *args], stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(ROOT), env=env, start_new_session=True)
    log(f"restarted own {script} pid={p.pid}")
    return p.pid


def check_logs_new(st, seen):
    issues = []
    for g in hc.GROUPS:
        j = st.get("jobs", {}).get(f"train_{g}", {})
        if j.get("status") != "running": continue
        lp = Path(j["log_path"])
        if not lp.exists(): continue
        sz = lp.stat().st_size; prev = int(seen.get(g, 0) or 0)
        if sz <= prev: seen[g] = sz; continue
        with open(lp, "rb") as f:
            f.seek(max(prev, sz - 20000)); txt = f.read().decode("utf-8", "replace")
        seen[g] = sz
        bad = [ln.strip() for ln in txt.splitlines() if any(k in ln for k in ("CUDA out of memory", "FloatingPointError", "nonfinite", "NaN", "nan", "RuntimeError", "Traceback", "Q divergence", "diverge"))]
        if bad: issues.append({"group": g, "lines": bad[-5:]})
    return issues


def diagnose_group(g, j, gpus, prog):
    rd = Path(j["run_dir"]); lp = Path(j["log_path"])
    d = {"group": g, "status": j.get("status"), "pid": j.get("pid"), "alive": hc.pid_alive(j.get("pid")), "gpu": j.get("gpu"),
         "last_progress_epoch": j.get("last_progress_epoch"), "last_episode": j.get("last_episode"),
         "progress": prog, "history_exists": (rd / "history.jsonl").exists(),
         "history_bytes": (rd / "history.jsonl").stat().st_size if (rd / "history.jsonl").exists() else None,
         "DONE": (rd / "DONE").exists(), "checkpoints": sorted([p.name for p in rd.glob("stage_*.pt")]), "last_pt": (rd / "last.pt").exists()}
    try:
        tail = [x.strip() for x in lp.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]]
        d["log_tail"] = tail[-15:]
        d["errors_in_log_tail"] = [x for x in tail if any(k in x for k in ("CUDA out of memory", "FloatingPointError", "nonfinite", "NaN", "RuntimeError", "Traceback", "unexpected key", "invalid load"))]
    except Exception as e: d["log_tail_error"] = str(e)
    # recent history numeric sanity
    try:
        rows = hc.tail_jsonl(rd / "history.jsonl", n=5, max_bytes=200000)
        d["recent_rows"] = [{"episode": r.get("episode"), "reward": r.get("actual_episode_reward", r.get("episode_reward")), "success": r.get("success"),
                             "loss_q": r.get("loss_q"), "loss_pi": r.get("loss_pi"), "mean_q": r.get("mean_q"), "mean_target_q": r.get("mean_target_q"),
                             "td_error": r.get("td_error_abs_mean", r.get("td_error")), "grad_pi": r.get("grad_pi"), "grad_q": r.get("grad_q"),
                             "global_step": r.get("global_step"), "updates": r.get("updates"), "lr_actor": r.get("lr_actor"), "lr_critic": r.get("lr_critic")} for r in rows]
        badnum = []
        for r in rows:
            for k in ("loss_q", "loss_pi", "mean_q", "mean_target_q", "td_error_abs_mean", "td_error", "grad_pi", "grad_q"):
                v = r.get(k)
                if isinstance(v, (int, float)) and (not math.isfinite(float(v)) or abs(float(v)) > 1e6): badnum.append(f"{k}={v}@ep{r.get('episode')}")
        d["numeric_suspicious"] = badnum[:10]
    except Exception as e: d["recent_rows_error"] = str(e)
    if j.get("gpu") is not None and int(j["gpu"]) in gpus:
        gpu = gpus[int(j["gpu"])]; d["gpu_util_pct"] = gpu.get("utilization_pct"); d["gpu_used_mib"] = gpu.get("memory_used_mib"); d["gpu_free_mib"] = gpu.get("memory_free_mib")
    try: d["disk_free_gb"] = shutil.disk_usage(str(hc.SERVER_ROOT)).free / 1e9
    except Exception: pass
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=float, default=INTERVAL); ap.add_argument("--once", action="store_true"); args = ap.parse_args()
    hc.ensure_dirs()
    prev = hc.read_json(WD_STATE, {}) or {}; seen = prev.get("seen_log_sizes", {}) or {}
    log(f"h_watchdog started pid={os.getpid()} interval={args.interval}s stuck_threshold={STUCK_SEC/60:.0f}min")
    while True:
        if (hc.OPS / "STOP_OPS").exists(): log("STOP_OPS found; exiting watchdog"); break
        try:
            nowt = time.time(); st = hc.read_json(OPS_STATE, {}) or {}; gpus = {int(x["index"]): x for x in hc.get_gpu_snapshot()}
            cur = []; diag = []
            ohb = hc.read_json(OPS_HB, {}) or {}; ops_pid = ohb.get("pid"); ops_age = nowt - float(ohb.get("timestamp", 0) or 0)
            if not hc.pid_alive(ops_pid) or ops_age > 180:
                cur.append(f"ops heartbeat stale/missing (pid={ops_pid}, age={ops_age:.0f}s); restarting own h_ops")
                np_ = start_own("h_ops.py", hc.SERVER_LOG / "ops.log", ("--interval", str(hc.CONFIG.get("scheduler", {}).get("resource_check_interval_sec", 10))))
                hc.append_recovery(f"## {hc.now_bjt()} K12-Joint-DDPG-Hyperparam recovery: own scheduler restarted by watchdog\n- old pid={ops_pid}, heartbeat age={ops_age:.0f}s; new pid={np_}. Running training processes and other experiments untouched; hyperparameters unchanged.")
            rhb = hc.read_json(REP_HB, {}) or {}; r_age = nowt - float(rhb.get("timestamp", 0) or 0); rep_pid = own_script_pid("h_reporter.py")
            if (not rep_pid) or (rhb.get("timestamp") and r_age > float(hc.CONFIG.get("reporting", {}).get("interval_sec", 1800)) + 600):
                cur.append(f"reporter missing/stale (pid={rep_pid}, age={r_age:.0f}s); restarting own h_reporter")
                np_ = start_own("h_reporter.py", hc.SERVER_LOG / "reporter.log", ("--interval", str(hc.CONFIG.get("reporting", {}).get("interval_sec", 1800))))
                hc.append_recovery(f"## {hc.now_bjt()} K12-Joint-DDPG-Hyperparam recovery: own reporter restarted by watchdog\n- old pid={rep_pid}, heartbeat age={r_age:.0f}s; new pid={np_}.")
            for g in hc.GROUPS:
                j = (st.get("jobs") or {}).get(f"train_{g}", {})
                if j.get("status") != "running": continue
                lp = float(j.get("last_progress_epoch") or j.get("started_epoch") or nowt); no_prog = nowt - lp
                prog = j.get("progress") or {}
                if not hc.pid_alive(j.get("pid")):
                    cur.append(f"{g} process not alive (ops responsible for latest-valid-checkpoint resume)")
                if no_prog > STUCK_SEC:
                    d = diagnose_group(g, j, gpus, prog); d["no_progress_seconds"] = no_prog; diag.append(d)
                    cur.append(f"STUCK>{STUCK_SEC/60:.0f}min {g} no progress {no_prog/60:.1f}min: alive={d['alive']} ep={prog.get('episode')} gs={prog.get('global_step')} upd={prog.get('updates')} gpu_free={d.get('gpu_free_mib')} errors={d.get('errors_in_log_tail')} numeric={d.get('numeric_suspicious')}")
                    hc.append_recovery(f"## {hc.now_bjt()} K12-Joint-DDPG-Hyperparam 45-minute no-progress diagnosis: {g}\n```json\n{json.dumps(d, ensure_ascii=False, indent=1)[:2800]}\n```")
                # numeric anomaly alert even if progressing (do not alter hyperparams; report)
                rows = hc.tail_jsonl(Path(j["run_dir"]) / "history.jsonl", n=3, max_bytes=120000)
                badnum = []
                for r in rows:
                    for k in ("loss_q", "loss_pi", "mean_q", "mean_target_q", "td_error_abs_mean", "td_error", "grad_pi", "grad_q"):
                        v = r.get(k)
                        if isinstance(v, (int, float)) and (not math.isfinite(float(v)) or abs(float(v)) > 1e6): badnum.append(f"{k}={v}@ep{r.get('episode')}")
                if badnum: cur.append(f"{g} numeric anomaly in recent history: {badnum[:4]}")
            li = check_logs_new(st, seen)
            for x in li: cur.append(f"log error pattern {x['group']}: {x['lines']}")
            try:
                du = shutil.disk_usage(str(hc.SERVER_ROOT))
                if du.free / 1e9 < 50: cur.append(f"disk free low: {du.free/1e9:.1f} GB")
            except Exception: pass
            wd = {"time": hc.now_bjt(), "timestamp": nowt, "pid": os.getpid(), "started": STARTED, "interval_sec": args.interval, "stuck_minutes": STUCK_SEC / 60.0,
                  "last_heartbeat_time": hc.now_bjt(), "ops_pid": ops_pid, "ops_age_sec": ops_age, "reporter_pid": rep_pid, "reporter_age_sec": r_age,
                  "n_running_jobs": sum(1 for j in (st.get("jobs") or {}).values() if j.get("status") == "running"), "stage": st.get("stage"),
                  "groups": {g: {"status": ((st.get("jobs") or {}).get(f"train_{g}", {}) or {}).get("status"),
                                 "episode": ((st.get("jobs") or {}).get(f"train_{g}", {}) or {}).get("last_episode"),
                                 "pid": ((st.get("jobs") or {}).get(f"train_{g}", {}) or {}).get("pid"),
                                 "gpu": ((st.get("jobs") or {}).get(f"train_{g}", {}) or {}).get("gpu")} for g in hc.GROUPS},
                  "gpus": gpus, "diag": diag, "seen_log_sizes": seen}
            hc.write_json_atomic(WD_STATE, wd)
            hc.write_json_atomic(WD_ALERTS, {"time": hc.now_bjt(), "alerts": cur[-10:]})
            log(f"watchdog ok stage={st.get('stage')} running={wd['n_running_jobs']} ops_pid={ops_pid} rep_pid={rep_pid} alerts={len(cur)}")
        except Exception as e:
            log(f"watchdog loop error: {type(e).__name__}: {e}")
        if args.once: break
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
