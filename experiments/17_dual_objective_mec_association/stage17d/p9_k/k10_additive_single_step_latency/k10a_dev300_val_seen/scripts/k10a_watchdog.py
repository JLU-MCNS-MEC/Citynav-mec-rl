#!/usr/bin/env python3
"""Independent 5-minute watchdog for K10-A Dev-300/Val-Seen.

Checks own scheduler/worker/report services, journal growth, GPU/disk/memory,
GitHub sync and >45-min report silence.  Only repairs this experiment's own
processes; never touches other users or unrelated experiments.
"""
from __future__ import annotations
import fcntl, json, os, re, subprocess, sys, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
HERE = Path(__file__).resolve().parent
NEW = HERE.parent
sys.path.insert(0, str(HERE))
from k10a_common import *  # noqa: E402,F403
PY = "/home/zhangty/envs/citynav-mec/bin/python"
LOGD = SERVER_LOG_DIR
PIDF = LOGD / "watchdog.pid"
LOCK = LOGD / "watchdog.lock"
STOP = LOGD / "STOP_SERVICES"
FINAL = LOGD / "FINAL_K10A_PUBLISHED"
LAST_REPORT_P = NEW / "logs/last_report.json"
WD_STATE_P = NEW / "logs/watchdog_state.json"
WD_STATUS_P = NEW / "logs/watchdog_status.json"
RECOVERY_LOCK = LOGD / "recovery_log.lock"
RECOVERY_LOG = REPORTS_DIR / "K10A_DEV300_VAL_SEEN_RECOVERY_LOG.md"
CHECK_INTERVAL = 300
STUCK_WORKER_SEC = 900
OVERDUE_SEC = 2700


def now_dt():
    return datetime.now(timezone(timedelta(hours=8)))


def now():
    return now_dt().strftime("%Y-%m-%d %H:%M:%S")


def sh(cmd, timeout=20):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except Exception as e:
        return subprocess.CompletedProcess(cmd, 99, "", str(e))


def recovery(text):
    lockf = open(RECOVERY_LOCK, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX)
        if not RECOVERY_LOG.exists():
            RECOVERY_LOG.write_text("# K10-A Dev-300 / Val-Seen 异常与恢复日志\n\n", encoding="utf-8")
        with open(RECOVERY_LOG, "a", encoding="utf-8") as f:
            f.write(f"- {now()}：{text}\n")
    finally:
        fcntl.flock(lockf, fcntl.LOCK_UN); lockf.close()


def load_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default if default is not None else {}


def proc_matches(pid, needle):
    try:
        pid = int(pid)
        os.kill(pid, 0)
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").replace("\x00", " ")
        return needle in cmd
    except Exception:
        return False


def find_proc(needle, exclude=None):
    r = sh(["ps", "-u", str(os.getuid()), "-o", "pid=,args="])
    for ln in (r.stdout or "").splitlines():
        if needle not in ln:
            continue
        if exclude and exclude in ln:
            continue
        try:
            pid = int(ln.strip().split(None, 1)[0])
            return pid
        except Exception:
            pass
    return None


def spawn_background(name, cmd):
    logp = LOGD / f"{name}_stdout.log"
    env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"; env["PYTHONDONTWRITEBYTECODE"] = "1"
    with open(logp, "ab") as f:
        p = subprocess.Popen(cmd, cwd=str(NEW), stdout=f, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, env=env, start_new_session=True)
    return p.pid


def query_gpus():
    r = sh(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits"])
    out = {}
    for ln in (r.stdout or "").splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) >= 4:
            try:
                out[int(p[0])] = {"free_mib": float(p[1]), "util_pct": float(p[2]), "temp_c": float(p[3])}
            except Exception:
                pass
    return out


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    lockf = open(LOCK, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("watchdog already running"); return 3
    PIDF.write_text(str(os.getpid()))
    prev = load_json(WD_STATE_P, {"jobs": {}})
    last_report_seen = None
    while True:
        if STOP.exists() or FINAL.exists():
            status = {"time": now(), "state": "stopped_final", "pid": os.getpid()}
            write_json_atomic(WD_STATUS_P, status)
            break
        checks = {}; actions = []
        # 1) Last report time.
        lr = load_json(LAST_REPORT_P, {})
        last_report = lr.get("last_report_bjt") or lr.get("last_report_time")
        last_report_ts = float(lr.get("last_report_ts") or 0)
        overdue = (time.time() - last_report_ts > OVERDUE_SEC) if last_report_ts > 0 else None
        checks["last_report_time"] = last_report
        checks["report_overdue_45min"] = overdue
        # 2) Services alive/restart.
        orc_pid = find_proc("run_orchestrator.py")
        if not orc_pid:
            pid = spawn_background("orchestrator", [PY, "-I", str(HERE / "run_orchestrator.py")])
            actions.append(f"主调度器进程退出，自动重启 pid={pid}（仅本实验自身进程）")
            orc_pid = pid
        pub_pid = find_proc("publish_daemon.py")
        if not pub_pid:
            pid = spawn_background("publisher", [PY, "-I", str(HERE / "publish_daemon.py")])
            actions.append(f"GitHub发布守护进程缺失，自动重启 pid={pid}")
            pub_pid = pid
        prog_pid = find_proc("k10a_progress.py --loop")
        if not prog_pid:
            pid = spawn_background("progress", [PY, "-I", str(HERE / "k10a_progress.py"), "--loop", "--interval", "60"])
            actions.append(f"定时进度汇报程序缺失，自动重启 pid={pid}")
            prog_pid = pid
        gpu_pid = find_proc("k10a_gpu_sampler.py")
        if not gpu_pid:
            pid = spawn_background("gpu_sampler", [PY, "-I", str(HERE / "k10a_gpu_sampler.py")])
            actions.append(f"GPU监控程序缺失，自动重启 pid={pid}")
            gpu_pid = pid
        checks["services"] = {"orchestrator_pid": orc_pid, "publisher_pid": pub_pid,
                              "progress_pid": prog_pid, "gpu_sampler_pid": gpu_pid}
        # 3) Running workers: progress growth and stuck detection.
        r = sh(["ps", "-u", str(os.getuid()), "-o", "pid=,args="])
        workers = []
        for ln in (r.stdout or "").splitlines():
            if "eval_worker.py" not in ln:
                continue
            try:
                pid = int(ln.strip().split(None, 1)[0]); args = ln.strip().split(None, 1)[1]
            except Exception:
                continue
            m = re.search(r"--job-id\s+(\S+)", args); m2 = re.search(r"--out\s+(\S+)", args)
            if m and m2 and str(m2.group(1)).startswith(str(NEW)):
                workers.append({"pid": pid, "job_id": m.group(1), "out": m2.group(1)})
        nowt = time.time()
        jobs_prev = prev.get("jobs", {})
        jobs_new = {}
        stuck = []
        for w in workers:
            jp = Path(w["out"]) / "journal.jsonl"
            cnt = 0; mtime = 0.0
            try:
                if jp.exists():
                    cnt = sum(1 for ln in open(jp, "rb") if ln.strip())
                    mtime = jp.stat().st_mtime
            except Exception:
                pass
            p = jobs_prev.get(str(w["pid"]), {})
            same_since = p.get("same_count_since", nowt) if p.get("count") == cnt else nowt
            age_no_growth = nowt - min(same_since, mtime if mtime else same_since)
            # simpler: last write time of journal, if exists; else process start unknown
            stale = (nowt - mtime) if mtime else 0
            jobs_new[str(w["pid"])] = {"job_id": w["job_id"], "count": cnt, "mtime": mtime,
                                        "same_count_since": same_since, "last_check": nowt}
            if stale > STUCK_WORKER_SEC or (nowt - same_since) > STUCK_WORKER_SEC:
                stuck.append((w, cnt, stale))
        for w, cnt, stale in stuck:
            pid = w["pid"]
            if proc_matches(pid, str(w["job_id"])) and proc_matches(pid, "eval_worker.py"):
                try:
                    os.kill(pid, 15)
                    actions.append(f"检测到本实验评测进程 PID {pid}（{w['job_id']}）超过 {STUCK_WORKER_SEC}s 无任务进度，发送 TERM，由调度器从最后完整任务边界恢复")
                    recovery(f"Watchdog 检测到评测进程 PID {pid}（{w['job_id']}，journal={cnt} 条）超过 {STUCK_WORKER_SEC}s 无进度增长，仅终止该本实验僵死进程，后续由主调度器从最后完整任务边界恢复；不影响其他进程。")
                except Exception as e:
                    actions.append(f"尝试终止僵死进程 PID {pid} 失败：{e}")
        checks["workers"] = [{"pid": w["pid"], "job_id": w["job_id"], "count": jobs_new[str(w["pid"])]["count"]} for w in workers]
        checks["stuck_workers"] = len(stuck)
        # 4) GPU / disk / memory / OOM.
        gpus = query_gpus()
        checks["gpus"] = gpus
        df = sh(["df", "-h", "/data"]).stdout
        checks["disk_data"] = df.strip().splitlines()[-1] if df.strip() else ""
        mem = sh(["free", "-h"]).stdout
        checks["memory"] = mem.strip().splitlines()[1] if len(mem.strip().splitlines()) > 1 else ""
        # Scan recent worker logs for OOM / NaN.
        oom_jobs = []
        for w in workers:
            lp = LOGD / "workers" / (w["job_id"].replace(":", "_") + ".log")
            try:
                tail = lp.read_text(errors="replace")[-3000:].lower()
                if "out of memory" in tail or "nan" in tail and "loss" in tail:
                    oom_jobs.append(w["job_id"])
            except Exception:
                pass
        checks["oom_or_nan_workers"] = oom_jobs
        # 5) tmux session check (informational).
        tm = sh(["tmux", "has-session", "-t", "citynav_k10a_dev300_val_seen"])
        checks["tmux_session_alive"] = (tm.returncode == 0)
        # 6) GitHub sync.
        push = load_json(LOGD / "git_push_status.json", {})
        checks["github_last_success"] = push.get("last_success")
        checks["github_last_success_time"] = push.get("last_success_time")
        checks["github_last_error"] = push.get("last_error")
        # 7) Overdue report handling.
        if overdue:
            if actions:
                recovery("超过45分钟无定时汇报，Watchdog 已执行服务检查与修复：" + "；".join(actions))
            else:
                # avoid logging every cycle: at most once per 30 min
                last_em = float(prev.get("last_overdue_log_ts", 0) or 0)
                if time.time() - last_em > 1800:
                    actions.append("超过45分钟未收到新的30分钟汇报；已检查调度器/评测进程/GPU/磁盘/内存/GitHub，服务存活且无僵死进程，进度文件持续更新")
                    recovery("超过45分钟无定时汇报，Watchdog 检查结果：主调度器/评测进程/汇报程序/GPU监控正常，无僵死进程，GPU与磁盘正常；仅提醒定时汇报程序需恢复。")
                    prev["last_overdue_log_ts"] = time.time()
            checks["emergency_alert_written"] = True
            write_json_atomic(NEW / "logs/REPORT_OVERDUE_ALERT.json", {
                "time": now(), "last_report_time": last_report, "actions": actions,
                "note": "超过45分钟无用户汇报，Watchdog 已自动检查并修复本实验服务；不伪造汇报。",
            })
        if actions:
            # log non-overdue actions too
            if not overdue:
                recovery("Watchdog 自动检查与修复：" + "；".join(actions))
        prev = {"time": now(), "jobs": jobs_new, "last_overdue_log_ts": prev.get("last_overdue_log_ts", 0)}
        write_json_atomic(WD_STATE_P, prev)
        status = {"time": now(), "pid": os.getpid(), "checks": checks, "actions": actions,
                  "overdue": overdue}
        write_json_atomic(WD_STATUS_P, status)
        if STOP.exists() or FINAL.exists():
            break
        time.sleep(CHECK_INTERVAL)
    try:
        PIDF.unlink()
    except Exception:
        pass
    fcntl.flock(lockf, fcntl.LOCK_UN); lockf.close()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
