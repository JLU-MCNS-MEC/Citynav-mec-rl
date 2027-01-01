#!/usr/bin/env python3
"""Independent 5-minute watchdog for K12-Joint-DDPG-Improve (DDPG-C / DDPG-D checked independently)."""
from __future__ import annotations
import argparse, json, math, os, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import j_common as jc
ROOT = jc.ROOT; OPS_STATE = jc.OPS / "ops_state.json"; OPS_HB = jc.OPS / "heartbeat.json"; REP_HB = jc.REPORTS / "reporter_heartbeat.json"
WD_STATE = jc.OPS / "watchdog_state.json"; WD_ALERTS = jc.OPS / "watchdog_alerts.json"; LOG_PATH = jc.SERVER_LOG / "watchdog.log"
INTERVAL = float(jc.CONFIG.get("reporting", {}).get("watchdog_interval_sec", 300))
STUCK_SEC = float(jc.CONFIG.get("reporting", {}).get("stuck_minutes", 45)) * 60.0
STARTED = time.time()


def log(msg): jc.log_line(LOG_PATH, msg)


def own_script_pid(marker):
    out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
    for ln in out.splitlines()[1:]:
        if marker in ln and "python" in ln:
            try:
                pid = int(ln.strip().split(None, 1)[0]); cwd = os.readlink(f"/proc/{pid}/cwd")
                args = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
                if cwd == str(ROOT) or str(ROOT) in args: return pid
            except Exception: pass
    return None


def start_own(script, logfile, args=()):
    lf = open(logfile, "a", encoding="utf-8"); env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"
    p = subprocess.Popen([jc.PY, "-I", "-u", str(HERE / script), *args], stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(ROOT), env=env, start_new_session=True)
    log(f"restarted own {script} pid={p.pid}")
    return p.pid


def check_logs_new(st, seen):
    issues = []
    for algo in jc.GROUPS:
        j = (st.get("jobs") or {}).get(algo, {})
        if j.get("status") != "running": continue
        lp = Path(j["log_path"])
        if not lp.exists(): continue
        sz = lp.stat().st_size; prev = int(seen.get(algo, 0) or 0)
        if sz <= prev: seen[algo] = sz; continue
        with open(lp, "rb") as f:
            f.seek(max(prev, sz - 20000)); txt = f.read().decode("utf-8", "replace")
        seen[algo] = sz
        bad = [ln.strip() for ln in txt.splitlines() if any(k in ln for k in ("CUDA out of memory", "FloatingPointError", "nonfinite", "NaN", "RuntimeError", "Traceback", "diverge"))]
        if bad: issues.append({"group": algo, "lines": bad[-5:]})
    return issues


def diagnose(algo, j, gpus, prog):
    rd = Path(j["run_dir"]); lp = Path(j["log_path"])
    d = {"group": algo, "status": j.get("status"), "pid": j.get("pid"), "alive": jc.pid_alive(j.get("pid")), "gpu": j.get("gpu"),
         "last_progress_epoch": j.get("last_progress_epoch"), "last_episode": j.get("last_episode"), "progress": prog,
         "history_exists": (rd / "history.jsonl").exists(), "history_bytes": (rd / "history.jsonl").stat().st_size if (rd / "history.jsonl").exists() else None,
         "DONE": (rd / "DONE").exists(), "checkpoints": sorted([p.name for p in rd.glob("stage_*.pt")]), "last_pt": (rd / "last.pt").exists()}
    try:
        tail = [x.strip() for x in lp.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]]
        d["log_tail"] = tail[-15:]
        d["errors_in_log_tail"] = [x for x in tail if any(k in x for k in ("CUDA out of memory", "FloatingPointError", "nonfinite", "NaN", "RuntimeError", "Traceback", "unexpected key", "invalid load"))]
    except Exception as e: d["log_tail_error"] = str(e)
    try:
        rows = jc.tail_jsonl(rd / "history.jsonl", n=5, max_bytes=200000)
        d["recent_rows"] = [{k: r.get(k) for k in ("episode", "actual_episode_reward", "success", "loss_q", "loss_pi", "mean_q", "mean_target_q", "actor_grad_norm", "critic_grad_norm", "global_step", "updates")} for r in rows]
        bad = []
        for r in rows:
            for k in ("loss_q", "loss_pi", "loss_nav", "loss_lat", "mean_q", "mean_mean_q", "mean_q_nav", "mean_q_lat", "td_error", "td_error_nav", "td_error_lat", "actor_grad_norm", "critic_grad_norm"):
                v = r.get(k)
                if isinstance(v, (int, float)) and (not math.isfinite(float(v)) or abs(float(v)) > 1e6): bad.append(f"{k}={v}@ep{r.get('episode')}")
        d["numeric_suspicious"] = bad[:10]
    except Exception as e: d["recent_rows_error"] = str(e)
    if j.get("gpu") is not None and int(j["gpu"]) in gpus:
        g = gpus[int(j["gpu"])]; d.update({"gpu_util_pct": g.get("utilization_pct"), "gpu_used_mib": g.get("memory_used_mib"), "gpu_free_mib": g.get("memory_free_mib")})
    try: d["disk_free_gb"] = shutil.disk_usage(str(jc.SERVER_ROOT)).free / 1e9
    except Exception: pass
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=float, default=INTERVAL); ap.add_argument("--once", action="store_true"); args = ap.parse_args()
    jc.ensure_dirs(); prev = jc.read_json(WD_STATE, {}) or {}; seen = prev.get("seen_log_sizes", {}) or {}
    log(f"i_watchdog started pid={os.getpid()} interval={args.interval}s stuck_threshold={STUCK_SEC/60:.0f}min")
    while True:
        if (jc.OPS / "STOP_OPS").exists(): log("STOP_OPS found; exiting watchdog"); break
        try:
            nowt = time.time(); st = jc.read_json(OPS_STATE, {}) or {}; gpus = {int(x["index"]): x for x in jc.get_gpu_snapshot()}
            cur = []; diag = []
            ohb = jc.read_json(OPS_HB, {}) or {}; ops_pid = ohb.get("pid"); ops_age = nowt - float(ohb.get("timestamp", 0) or 0)
            if not jc.pid_alive(ops_pid) or ops_age > 180:
                cur.append(f"ops heartbeat stale/missing (pid={ops_pid}, age={ops_age:.0f}s); restarting own i_ops")
                np_ = start_own("i_ops.py", jc.SERVER_LOG / "ops.log", ("--interval", str(jc.CONFIG.get("scheduler", {}).get("resource_check_interval_sec", 10))))
                jc.append_recovery(f"## {jc.now_bjt()} K12-Joint-DDPG-Improve recovery: own scheduler restarted by watchdog\n- old pid={ops_pid}, heartbeat age={ops_age:.0f}s; new pid={np_}. Training processes/other experiments untouched; hyperparameters unchanged.")
            rhb = jc.read_json(REP_HB, {}) or {}; r_age = nowt - float(rhb.get("timestamp", 0) or 0); rep_pid = own_script_pid("i_reporter.py")
            if (not rep_pid) or (rhb.get("timestamp") and r_age > float(jc.CONFIG.get("reporting", {}).get("interval_sec", 1800)) + 600):
                cur.append(f"reporter missing/stale (pid={rep_pid}, age={r_age:.0f}s); restarting own i_reporter")
                np_ = start_own("i_reporter.py", jc.SERVER_LOG / "reporter.log", ("--interval", str(jc.CONFIG.get("reporting", {}).get("interval_sec", 1800))))
                jc.append_recovery(f"## {jc.now_bjt()} K12-Joint-DDPG-Improve recovery: own reporter restarted by watchdog\n- old pid={rep_pid}, heartbeat age={r_age:.0f}s; new pid={np_}.")
            for algo in jc.GROUPS:
                j = (st.get("jobs") or {}).get(algo, {})
                if j.get("status") != "running": continue
                lp = float(j.get("last_progress_epoch") or j.get("started_epoch") or nowt); no_prog = nowt - lp; prog = j.get("progress") or {}
                if not jc.pid_alive(j.get("pid")):
                    cur.append(f"{algo} process not alive (ops responsible for latest-valid-checkpoint resume)")
                if no_prog > STUCK_SEC:
                    d = diagnose(algo, j, gpus, prog); d["no_progress_seconds"] = no_prog; diag.append(d)
                    cur.append(f"STUCK>{STUCK_SEC/60:.0f}min {algo} no progress {no_prog/60:.1f}min: alive={d['alive']} ep={prog.get('episode')} gs={prog.get('global_step')} upd={prog.get('updates')} gpu_free={d.get('gpu_free_mib')} errors={d.get('errors_in_log_tail')} numeric={d.get('numeric_suspicious')}")
                    jc.append_recovery(f"## {jc.now_bjt()} K12-Joint-DDPG-Improve 45-minute no-progress diagnosis: {algo}\n```json\n{json.dumps(d, ensure_ascii=False, indent=1)[:3000]}\n```")
                rows = jc.tail_jsonl(Path(j["run_dir"]) / "history.jsonl", n=3, max_bytes=300000)
                bad = []
                for r in rows:
                    for k in ("actual_episode_reward", "loss_q", "loss_pi", "loss_nav", "loss_lat", "mean_q", "mean_q_nav", "mean_q_lat", "td_error", "td_error_nav", "td_error_lat", "actor_grad_norm", "critic_grad_norm"):
                        v = r.get(k)
                        if isinstance(v, (int, float)) and (not math.isfinite(float(v)) or abs(float(v)) > 1e6): bad.append(f"{k}={v}@ep{r.get('episode')}")
                    if r.get("reward_decomposition_expected_identity_error") not in (None, "") and float(r.get("reward_decomposition_expected_identity_error")) > 1e-6:
                        bad.append(f"decomp_err={r.get('reward_decomposition_expected_identity_error')}@ep{r.get('episode')}")
                if bad: cur.append(f"{algo} numeric/decomposition anomaly in recent history: {bad[:4]}")
            for x in check_logs_new(st, seen): cur.append(f"log error pattern {x['group']}: {x['lines']}")
            try:
                du = shutil.disk_usage(str(jc.SERVER_ROOT))
                if du.free / 1e9 < 50: cur.append(f"disk free low: {du.free/1e9:.1f} GB")
            except Exception: pass
            wd = {"time": jc.now_bjt(), "timestamp": nowt, "pid": os.getpid(), "started": STARTED, "interval_sec": args.interval, "stuck_minutes": STUCK_SEC / 60.0,
                  "ops_pid": ops_pid, "ops_age_sec": ops_age, "reporter_pid": rep_pid, "reporter_age_sec": r_age,
                  "groups": {a: {"status": ((st.get("jobs") or {}).get(a, {}) or {}).get("status"), "episode": ((st.get("jobs") or {}).get(a, {}) or {}).get("last_episode"),
                                 "pid": ((st.get("jobs") or {}).get(a, {}) or {}).get("pid"), "gpu": ((st.get("jobs") or {}).get(a, {}) or {}).get("gpu")} for a in jc.GROUPS},
                  "gpus": gpus, "diag": diag, "seen_log_sizes": seen}
            jc.write_json_atomic(WD_STATE, wd)
            jc.write_json_atomic(WD_ALERTS, {"time": jc.now_bjt(), "alert_count": len(cur), "alerts": cur[-10:]})
            log(f"watchdog ok stage={st.get('stage')} ops_pid={ops_pid} rep_pid={rep_pid} alerts={len(cur)}")
        except Exception as e:
            log(f"watchdog loop error: {type(e).__name__}: {e}")
        if args.once: break
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
