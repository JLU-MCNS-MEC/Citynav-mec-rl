#!/usr/bin/env python3
"""Independent watchdog for dqn_comparison: checks reporting age (>45min -> FORCE_REPORT),
ops heartbeat, training PIDs/episode progress, GPU/VRAM/OOM/NaN, disk, checkpoints,
GitHub push status. Never kills healthy training; mutex lock prevents duplicates."""
from __future__ import annotations
import fcntl, json, os, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dqn_common as dc

LOGD = dc.LOGD; ROOT = dc.ROOT; LOCK_P = LOGD / "watchdog.lock"; STATUS_P = LOGD / "watchdog_status.json"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
REPORT_MAX_AGE = 45 * 60
HEART_MAX_AGE = 300


def log(msg, recovery=False):
    line = f"[{dc.now_bjt()}] {msg}"
    try:
        with open(LOGD / "watchdog.log", "a", encoding="utf-8") as f: f.write(line + "\n")
    except Exception: pass
    if recovery:
        try:
            with open(LOGD / "recovery.log", "a", encoding="utf-8") as f: f.write(line + "\n")
            rp = ROOT / "DQN_RECOVERY_LOG.md"
            if not rp.exists(): rp.write_text("# DQN_COMPARISON 自动恢复日志\n\n", encoding="utf-8")
            with open(rp, "a", encoding="utf-8") as f: f.write(f"- {line}\n")
        except Exception: pass
    print(line, flush=True)


def load_json(p, default=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return default if default is not None else {}


def pid_alive(pid):
    if not pid: return False
    try:
        os.kill(int(pid), 0)
        st = Path(f"/proc/{int(pid)}/stat")
        if st.exists():
            parts = st.read_text().split()
            if len(parts) > 2 and parts[2] == "Z": return False
        return True
    except Exception: return False


def cmdline(pid):
    try: return Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\x00", b" ").decode(errors="ignore")
    except Exception: return ""


def checks():
    out = []; st = load_json(LOGD / "ops_state.json", {"tasks": {}, "samples": {}})
    now = time.time()
    # 1 ops heartbeat
    hb = load_json(LOGD / "ops_heartbeat.json", {})
    hb_age = now - float(hb.get("epoch", 0) or 0)
    ops_ok = hb_age <= HEART_MAX_AGE
    out.append({"check": "1_ops_heartbeat", "pass": ops_ok, "detail": f"heartbeat_age_sec={hb_age:.0f}"})
    if not ops_ok:
        # check ops process exists; if not/stale, start a new ops (lock prevents duplicates)
        r = subprocess.run(["pgrep", "-f", "scripts/dqn_ops.py"], capture_output=True, text=True)
        if not r.stdout.strip():
            log("WATCHDOG ops heartbeat stale and no ops process; starting ops", recovery=True)
            subprocess.Popen([PY, "-u", "-I", str(HERE / "dqn_ops.py")], cwd=str(ROOT),
                             stdout=open(LOGD / "ops_watchdog_restart.log", "ab"), stderr=subprocess.STDOUT,
                             start_new_session=True, close_fds=True)
        else:
            if hb_age > 900:
                log(f"WATCHDOG ops heartbeat stale {hb_age:.0f}s but process {r.stdout.strip()} exists; not killing blindly", recovery=True)
    # 2 report age <=45min
    reps = sorted((LOGD / "reports").glob("DQN_PROGRESS_REPORT_*.md"))
    age = now - reps[-1].stat().st_mtime if reps else 1e9
    rep_ok = age <= REPORT_MAX_AGE
    out.append({"check": "2_report_age_le_45min", "pass": rep_ok, "detail": f"latest={reps[-1].name if reps else None} age_sec={age:.0f}"})
    if not rep_ok:
        (LOGD / "FORCE_REPORT").touch()
        log(f"WATCHDOG report stale {age:.0f}s (>45min); touched FORCE_REPORT", recovery=True)
    # 3 training process alive / progress
    bad_proc = []; stall = []; dup = []
    for tid in dc.TASK_ORDER:
        t = st.get("tasks", {}).get(tid, {})
        if t.get("status") == "running":
            pid = t.get("pid")
            if not pid_alive(pid): bad_proc.append(tid)
            elif "dqn_compare_train.py" not in cmdline(pid): bad_proc.append(f"{tid}:cmdline")
            lp = float(t.get("last_progress_epoch") or now)
            if now - lp > 900: stall.append(f"{tid}:{int(now-lp)}s")
        # duplicate own processes per task
        try:
            r = subprocess.run(["pgrep", "-af", "dqn_compare_train.py"], capture_output=True, text=True, timeout=10)
            cnt = sum(1 for ln in r.stdout.splitlines() if str(dc.replay_task_dir(tid)) in ln)
            if cnt > 1: dup.append(f"{tid}:{cnt}")
        except Exception: pass
    out.append({"check": "3_training_processes_alive", "pass": not bad_proc, "detail": f"bad={bad_proc}"})
    out.append({"check": "4_episode_progress", "pass": not stall, "detail": f"stalled>900s={stall}"})
    if bad_proc or stall:
        log(f"WATCHDOG training issue bad_proc={bad_proc} stall={stall}", recovery=True)
    out.append({"check": "5_no_duplicate_task_processes", "pass": not dup, "detail": f"duplicates={dup}"})
    # 6 logs OOM/NaN scan
    oom = []; nan = []
    for tid in dc.TASK_ORDER:
        lp = LOGD / "logs" / f"DQN_{tid}.log"
        if lp.exists():
            try: tail = lp.read_text(errors="ignore")[-8000:].lower()
            except Exception: tail = ""
            if "out of memory" in tail: oom.append(tid)
            if "non-finite" in tail or "nan" in tail.split("nan")[-1][:20] and "non-finite" in tail: nan.append(tid)
        if (dc.replay_task_dir(tid) / "NUMERIC_FAILURE.json").exists(): nan.append(tid)
    out.append({"check": "6_no_oom_or_nan", "pass": not oom and not nan, "detail": f"oom={oom} nan={nan}"})
    if oom or nan: log(f"WATCHDOG oom={oom} nan={nan}", recovery=True)
    # 7 checkpoints/progress for completed milestones
    ckbad = []
    for tid in dc.TASK_ORDER:
        out_d = dc.replay_task_dir(tid)
        t = st.get("tasks", {}).get(tid, {})
        ep = int(t.get("last_episode", 0) or 0)
        for ms in dc.MILESTONES:
            if ep >= ms and not (out_d / f"stage_{ms}.pt").exists():
                ckbad.append(f"{tid}:missing_stage_{ms}")
        if t.get("status") == "running" and ep >= 100 and not (out_d / "last.pt").exists():
            ckbad.append(f"{tid}:missing_last_pt")
    out.append({"check": "7_checkpoints_written", "pass": not ckbad, "detail": f"{ckbad[:8]}"})
    # 8 disk free
    try:
        du = shutil.disk_usage("/data")
        free_gb = du.free / 1e9
        d_ok = free_gb > 50.0
        out.append({"check": "8_disk_free", "pass": d_ok, "detail": f"free_gb={free_gb:.1f}"})
    except Exception as e:
        out.append({"check": "8_disk_free", "pass": False, "detail": str(e)})
    # 9 GPU state readable
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
        gpu_ok = r.returncode == 0 and r.stdout.strip() != ""
        out.append({"check": "9_gpu_accessible", "pass": gpu_ok, "detail": r.stdout.strip().replace("\n", "; ")})
    except Exception as e:
        out.append({"check": "9_gpu_accessible", "pass": False, "detail": str(e)})
    # 10 git push status readable / HEAD
    git_stat = load_json(LOGD / "git_push_status.json", {})
    out.append({"check": "10_git_push_status", "pass": True,
                "detail": f"local_head={dc.git_head()[:12]} last_push={git_stat.get('last_success_commit')} success={git_stat.get('last_success')}"})
    return out, st


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    lockf = open(LOCK_P, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another dqn_watchdog holds lock", flush=True); return 3
    log(f"WATCHDOG_START pid={os.getpid()}")
    while True:
        if (LOGD / "STOP_WATCHDOG").exists():
            log("STOP_WATCHDOG flag present; watchdog exiting"); break
        try:
            cks, st = checks()
            ok = all(c["pass"] for c in cks)
            dc.atomic_json(STATUS_P, {"time": dc.now_bjt(), "epoch": time.time(), "all_pass": ok,
                                      "checks": cks, "ops_state_time": dc.now_bjt()})
            log(f"WATCHDOG all_pass={ok} failed={[c['check'] for c in cks if not c['pass']]}")
        except Exception as e:
            log(f"WATCHDOG_ERROR {type(e).__name__}: {e}", recovery=True)
        time.sleep(60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
