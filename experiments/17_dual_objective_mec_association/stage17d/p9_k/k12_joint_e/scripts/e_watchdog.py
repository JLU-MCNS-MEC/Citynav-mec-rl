#!/usr/bin/env python3
"""K12-Joint-E watchdog: 5-min checks, 45-min stuck/report-stale auto recovery.

Only restarts/observes E's own ops/reporter/workers; never touches K12-Joint-D or other users.
Numerical/hyperparameter/reward/network/objective are never auto-modified. All actions logged in
RECOVERY_LOG.md and SERVER_LOG/watchdog.log.
"""
from __future__ import annotations
import argparse, json, math, os, shutil, signal, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc

PRIORITY = ["sac_hybrid", "ddqn_branch", "ddpg_a", "ddpg_b"]
LABEL = {"sac_hybrid": "SAC-Hybrid", "ddqn_branch": "DDQN-Branch", "ddpg_a": "DDPG-A", "ddpg_b": "DDPG-B"}
STATE_PATH = jc.OPS / "ops_state.json"
WATCH_STATE = jc.OPS / "watchdog_state.json"
HB = jc.OPS / "heartbeat.json"
REPORTER_LAST = jc.OPS / "reporter_last.json"
D_OPS_STATE = Path("/data/citynav_mec/runs/p9_k/k12_joint_d/ops/ops_state.json")
D_HB = Path("/data/citynav_mec/runs/p9_k/k12_joint_d/ops/heartbeat.json")
LOG_PATH = jc.SERVER_LOG / "watchdog.log"


def now(): return jc.now_bjt()
def log(msg):
    line = f"{now()} {msg}"
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f: f.write(line + "\n")
    except Exception: pass
    print(line, flush=True)


def pid_alive(pid):
    try: return pid is not None and int(pid) > 0 and Path(f"/proc/{int(pid)}").exists()
    except Exception: return False


def append_recovery(title, body):
    try:
        p = ROOT / "RECOVERY_LOG.md"
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"\n## {now()} — {title}\n\n{body.rstrip()}\n")
    except Exception: pass


def tail_jsonl(path, n=5):
    try:
        p = Path(path)
        if not p.exists(): return []
        sz = p.stat().st_size
        with open(p, "rb") as f:
            f.seek(max(0, sz - 100000))
            lines = f.read().decode("utf-8", "replace").splitlines()
        out = []
        for ln in reversed(lines):
            ln = ln.strip()
            if not ln: continue
            try: out.append(json.loads(ln))
            except Exception: continue
            if len(out) >= n: break
        out.reverse(); return out
    except Exception: return []


def finite_nested(x):
    if isinstance(x, dict): return all(finite_nested(v) for v in x.values())
    if isinstance(x, (list, tuple)): return all(finite_nested(v) for v in x)
    if isinstance(x, (bool, str)) or x is None: return True
    if isinstance(x, int): return True
    if isinstance(x, float): return math.isfinite(x)
    return True


def tail_text(path, max_bytes=30000):
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - max_bytes))
            return f.read().decode("utf-8", "replace")
    except Exception: return ""


def start_bg(cmd, logp):
    f = open(logp, "ab")
    p = subprocess.Popen(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    f.close(); return p.pid


def check_once(st_watch):
    actions = []; issues = []
    st = jc.read_json(STATE_PATH, {}) or {}
    jobs = st.get("jobs", {}) or {}
    pipeline_done = bool(st.get("pipeline_done")) and all((jobs.get(a, {}).get("status") == "completed") for a in PRIORITY)
    nowt = time.time()
    # ops health
    hb = jc.read_json(HB, {}) or {}
    ops_age = None
    try: ops_age = nowt - float(hb.get("timestamp", 0))
    except Exception: pass
    ops_alive = pid_alive(hb.get("pid"))
    if (not pipeline_done) and (not ops_alive or (ops_age is not None and ops_age > 120)):
        issues.append(f"ops heartbeat stale/dead pid={hb.get('pid')} age={ops_age}")
        npid = start_bg([jc.PY, "-I", str(HERE / "e_ops.py"), "--interval", "10"], jc.SERVER_LOG / "ops.log")
        actions.append(f"restarted e_ops pid={npid}")
        append_recovery("Watchdog recovery: restarted E scheduler", f"- Old ops pid: `{hb.get('pid')}`, heartbeat age: `{ops_age}`\n- New ops pid: `{npid}`\n- Reason: scheduler not alive or heartbeat >120s while pipeline not complete.\n- No hyperparameter/reward/network changes; only E scheduler process restarted.")
    # reporter health
    rlast = jc.read_json(REPORTER_LAST, {}) or {}
    r_age = None
    try: r_age = nowt - float(rlast.get("time_epoch", 0))
    except Exception: pass
    rpid_info = jc.read_json(jc.OPS / "reporter_pid.json", {}) or {}
    rep_alive = pid_alive(rpid_info.get("pid"))
    if r_age is None and rep_alive:
        try: r_age = nowt - (jc.OPS / "reporter_pid.json").stat().st_mtime
        except Exception: r_age = 0.0
    if (not pipeline_done) and (not rep_alive or (r_age is not None and r_age > 45 * 60)):
        issues.append(f"reporter stale/dead pid={rpid_info.get('pid')} report_age={r_age}")
        if rep_alive and r_age is not None and r_age > 45 * 60:
            try: os.kill(int(rpid_info["pid"]), signal.SIGTERM)
            except Exception: pass
        npid = start_bg([jc.PY, "-I", str(HERE / "e_reporter.py"), "--interval", "1800"], jc.SERVER_LOG / "reporter.log")
        actions.append(f"restarted e_reporter pid={npid}")
        append_recovery("Watchdog recovery: restarted 30-min reporter", f"- Old reporter pid: `{rpid_info.get('pid')}`, last report age sec: `{r_age}`\n- New reporter pid: `{npid}`\n- Reason: reporter process dead or report older than 45 min while training active.")
    # worker checks
    worker_checks = {}
    for a in PRIORITY:
        j = jobs.get(a, {})
        status = j.get("status")
        if status == "running":
            pid = j.get("pid"); rd = Path(j.get("run_dir", jc.CONFIG["algorithms"][a]["run_dir"]))
            hist = rd / "history.jsonl"
            age = None
            if hist.exists(): age = nowt - hist.stat().st_mtime
            rows = tail_jsonl(hist, 5)
            last_ep = rows[-1].get("episode") if rows else None
            logp = Path(j.get("log_path", ""))
            txt = tail_text(logp)
            oom = ("OutOfMemoryError" in txt or "CUDA out of memory" in txt)
            nan_hist = any(not finite_nested(r) for r in rows)
            wc = {"pid": pid, "alive": pid_alive(pid), "history_age_sec": age, "last_episode": last_ep,
                  "log_tail_has_oom": oom, "recent_history_nonfinite": nan_hist}
            worker_checks[a] = wc
            if nan_hist:
                issues.append(f"{a} nonfinite history tail"); append_recovery(f"Watchdog evidence: nonfinite history values {LABEL[a]}", f"- Run dir: `{rd}`\n- Latest rows checked: 5, episode={last_ep}\n- Evidence saved; not auto-modifying hyperparameters/reward/network. Investigate as possible numerical divergence vs bug; process continues unless it crashes.")
            if oom:
                issues.append(f"{a} OOM text in log tail")
            if pid_alive(pid) and age is not None and age > 45 * 60:
                issues.append(f"{a} no episode progress >45min (age={age:.0f}s) -> kill own worker for resume")
                try: os.kill(int(pid), signal.SIGTERM)
                except Exception: pass
                time.sleep(2)
                if pid_alive(pid):
                    try: os.kill(int(pid), signal.SIGKILL)
                    except Exception: pass
                actions.append(f"terminated stuck {a} pid={pid}")
                append_recovery(f"Watchdog recovery: stuck {LABEL[a]} >45min no episode progress", f"- Job: `{a}`, pid: `{pid}`, run_dir: `{rd}`\n- Last history age: `{age:.0f}` sec, last episode: `{last_ep}`\n- Log tail: `{tail_text(logp, 1500)[-800:]}`\n- Action: terminated own stuck worker; scheduler resumes from `last.pt` (or archives partial if before first checkpoint); no hyperparameter/reward/network/objective change.")
            elif not pid_alive(pid):
                issues.append(f"{a} running status but pid not alive")
    # D read-only health (never restart/touch)
    d_hb = jc.read_json(D_HB, {}) or {}
    d_st = jc.read_json(D_OPS_STATE, {}) or {}
    d_done = bool(d_st.get("pipeline_done"))
    d_age = None
    try: d_age = nowt - float(d_hb.get("timestamp", 0))
    except Exception: pass
    d_info = {"ops_pid": d_hb.get("pid"), "ops_alive": pid_alive(d_hb.get("pid")), "heartbeat_age_sec": d_age,
              "pipeline_done": d_done, "progress": (d_st.get("progress") or {})}
    if not d_done and (not pid_alive(d_hb.get("pid")) or d_age is None or d_age > 120):
        issues.append(f"D heartbeat stale/dead read-only observation pid={d_hb.get('pid')} age={d_age} (E does not touch D)")
        log(f"WARN_D_HEARTBEAT_STALE pid={d_hb.get('pid')} age={d_age} (read-only; not touching D)")
    # disk
    try:
        du = shutil.disk_usage("/data")
        disk = {"total_gb": du.total / 1e9, "free_gb": du.free / 1e9, "used_gb": du.used / 1e9}
        if du.free / 1e9 < 100: issues.append(f"low /data free {du.free/1e9:.1f}GB")
    except Exception:
        disk = {}
    st_watch["last_check"] = now(); st_watch["last_check_epoch"] = nowt
    st_watch["checks"] += 1; st_watch["actions"].extend(actions); st_watch["issues"] = issues
    st_watch["actions"] = st_watch["actions"][-200:]
    st_watch["pipeline_done"] = pipeline_done; st_watch["worker_checks"] = worker_checks
    st_watch["d_readonly"] = d_info; st_watch["disk"] = disk; st_watch["reporter_age_sec"] = r_age; st_watch["ops_age_sec"] = ops_age
    jc.write_json_atomic(WATCH_STATE, st_watch)
    log(f"CHECK ops_age={ops_age} r_age={r_age} actions={len(actions)} issues={len(issues)} actions_detail={actions} issues_detail={issues}")
    return st_watch


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=float, default=300.0); ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    for d in (jc.OPS, jc.SERVER_LOG, jc.REPORTS, jc.DATA): d.mkdir(parents=True, exist_ok=True)
    jc.write_json_atomic(jc.OPS / "watchdog_pid.json", {"pid": os.getpid(), "time": now(), "interval": args.interval})
    sw = jc.read_json(WATCH_STATE, {}) or {"checks": 0, "actions": []}
    sw.setdefault("checks", 0); sw.setdefault("actions", [])
    log(f"WATCHDOG_START pid={os.getpid()} interval={args.interval}")
    if not args.once:
        time.sleep(15.0)  # allow ops heartbeat to appear before first check (avoid startup race)
    while True:
        try:
            sw = check_once(sw)
            if args.once: break
            if sw.get("pipeline_done"):
                log("WATCHDOG_PIPELINE_DONE_EXIT"); break
            time.sleep(max(10.0, args.interval))
        except Exception as e:
            log(f"WATCHDOG_ERROR {type(e).__name__}: {e}")
            if args.once: raise
            time.sleep(10.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
