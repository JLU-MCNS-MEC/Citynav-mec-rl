#!/usr/bin/env python3
"""Independent watchdog: 45-min no-report anomaly diagnosis and safe recovery.

Never kills or restarts training processes directly; may restart report monitor
or scheduler processes/launch scripts if they died while work remains.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
K6ROOT = HERE.parents[1]
LOGD = Path("/data/citynav_mec/logs/p9_k6d")
EVAL_LOGD = Path("/data/citynav_mec/logs/p9_k6dyn")
MON_STATE = LOGD / "monitor_state.json"
W_STATE = LOGD / "watchdog_state.json"
CONFIG = {
    "monitor_cmd": (f"bash -c 'while true; do /home/zhangty/envs/citynav-mec/bin/python -I "
                    f"{HERE / 'k6d_monitor.py'} >> {LOGD / 'monitor_stdout.log'} 2>&1; sleep 5; done'"),
    "monitor_session": "k6d_monitor",
    "queue_cmd": (f"bash -c 'flock -n {LOGD / 'queue_k6d.lock'} /home/zhangty/envs/citynav-mec/bin/python -I "
                  f"{K6ROOT / 'k6d_five_algorithm_training/scripts/queue_k6d.py'} "
                  f">> /data/citynav_mec/logs/p9_k6d/queue_stdout.log 2>&1; sleep 3600'"),
    "queue_session": "k6d_queue",
    "orch_cmd": (f"bash -c 'flock -n {EVAL_LOGD / 'orch.lock'} /home/zhangty/envs/citynav-mec/bin/python -I "
                 f"{HERE / 'k6dyn_orchestrator.py'} >> {EVAL_LOGD / 'orchestrator_stdout.log'} 2>&1; sleep 3600'"),
    "orch_session": "k6dyn_orch",
}


def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def tmux_has(session):
    r = subprocess.run(["tmux", "has-session", "-t", session],
                       capture_output=True, text=True)
    return r.returncode == 0


def ps_cmdlines():
    try:
        return subprocess.run(["ps", "-eo", "pid,args"], capture_output=True,
                              text=True, timeout=20).stdout
    except Exception:
        return ""


def log_anomaly(state, severity, kind, detail, actions):
    rec = {"time": nowstr(), "severity": severity, "kind": kind,
           "detail": detail, "actions": actions}
    state.setdefault("events", []).append(rec)
    state["events"] = state["events"][-100:]
    with open(LOGD / "watchdog.log", "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def diagnose(state):
    now = time.time()
    ps = ps_cmdlines()
    issues = []
    actions = []
    # 1. report freshness / monitor
    mst = read_json(MON_STATE, {}) or {}
    last_rep = mst.get("last_report_time", 0)
    hb = mst.get("heartbeat", 0)
    rep_age = (now - last_rep) if last_rep else 999999
    hb_age = (now - hb) if hb else 999999
    monitor_running = "k6d_monitor.py" in ps
    report_file_ok = (LOGD / "latest_report.md").exists() and (LOGD / "latest_report.md").stat().st_size > 100
    if not monitor_running:
        issues.append("monitor_process_missing")
        if not tmux_has(CONFIG["monitor_session"]):
            subprocess.run(["tmux", "new-session", "-d", "-s",
                            CONFIG["monitor_session"], CONFIG["monitor_cmd"]])
            actions.append("restarted_monitor_tmux")
        else:
            actions.append("monitor_tmux_exists_wait_restart")
    elif hb_age > 300:
        issues.append(f"monitor_heartbeat_stale_{hb_age:.0f}s")
        # kill only our hung monitor process then tmux respawns loop
        for line in ps.splitlines():
            if "k6d_monitor.py" in line:
                try:
                    pid = int(line.split()[0]); os.kill(pid, 15)
                    actions.append(f"terminated_hung_monitor_pid_{pid}")
                except Exception:
                    pass
                break
    if rep_age > 2700:
        issues.append(f"report_age_{rep_age/60:.1f}min_gt45")
    if monitor_running and rep_age > 2700:
        # report script stuck/failed: regenerate via fresh monitor process (safe)
        for line in ps.splitlines():
            if "k6d_monitor.py" in line:
                try:
                    pid = int(line.split()[0]); os.kill(pid, 15)
                    actions.append(f"restarted_monitor_for_stale_report_pid_{pid}")
                except Exception:
                    pass
                break
    # 2. training queue
    train_done = (LOGD / "ALL_DONE_TRAIN").exists()
    queue_running = "queue_k6d.py" in ps
    if not train_done:
        if not queue_running:
            issues.append("train_queue_missing")
            if not tmux_has(CONFIG["queue_session"]):
                subprocess.run(["tmux", "new-session", "-d", "-s",
                                CONFIG["queue_session"], CONFIG["queue_cmd"]])
                actions.append("restarted_train_queue_tmux")
            else:
                actions.append("train_queue_tmux_exists_but_no_process")
        # training progress freshness
        for label, rdir in (("SAC", "k6d_ext/D_sac"), ("TD3", "k6d_ext/D_td3"),
                            ("DDPG", "k6d_ext/D_ddpg"), ("PPO", "k6d_ext/D_ppo")):
            hp = Path("/data/citynav_mec/runs/p9_k") / rdir / "history.jsonl"
            if not hp.exists():
                issues.append(f"train_{label}_no_history")
                continue
            age = now - hp.stat().st_mtime
            if age > 900:
                issues.append(f"train_{label}_history_stale_{age/60:.0f}min")
            # check OOM/CUDA in recent log? queue handles retries
        # scan queue log tail for repeated OOM/blocked
        try:
            tail = (LOGD / "queue.log").read_text().splitlines()[-20:]
            for ln in tail:
                if "exited" in ln or "oom=True" in ln:
                    issues.append("train_queue_recent_exit:" + ln[-120:])
        except Exception:
            pass
    # 3. eval orchestrator
    eval_done = (EVAL_LOGD / "ALL_DYN_EVAL_DONE").exists()
    orch_running = "k6dyn_orchestrator.py" in ps
    if not eval_done:
        if not orch_running:
            issues.append("eval_orchestrator_missing")
            if not tmux_has(CONFIG["orch_session"]):
                subprocess.run(["tmux", "new-session", "-d", "-s",
                                CONFIG["orch_session"], CONFIG["orch_cmd"]])
                actions.append("restarted_eval_orchestrator_tmux")
            else:
                actions.append("eval_orch_tmux_exists_but_no_process")
        # eval progress freshness of active jobs
        q = read_json(EVAL_LOGD / "queue_state.json", {}) or {}
        for jid, j in q.get("jobs", {}).items():
            if j.get("done") or not j.get("pid"):
                continue
            jp = Path("/data/citynav_mec/runs/p9_k/k6dyn_eval") / j["family"] / j["split"] / j["method"] / "journal.jsonl"
            age = now - jp.stat().st_mtime if jp.exists() else 999999
            if age > 1200:
                issues.append(f"eval_stale:{jid}:{age/60:.0f}min")
        # scan logs for OOM/CUDA/nan
        for lp in EVAL_LOGD.glob("eval_*.log"):
            try:
                tail = "\n".join(lp.read_text(errors="ignore").splitlines()[-30:])
            except Exception:
                continue
            if "out of memory" in tail.lower() or "cuda error" in tail.lower():
                issues.append(f"eval_oom_tail:{lp.name}")
            if "Traceback" in tail:
                issues.append(f"eval_traceback_tail:{lp.name}")
    # 4. disk
    try:
        st = os.statvfs("/data")
        free_gb = st.f_bavail * st.f_frsize / 1e9
        if free_gb < 20:
            issues.append(f"disk_low_{free_gb:.1f}GB")
    except Exception:
        pass
    # 5. git push status
    gs = read_json(LOGD / "git_push_status.json", {}) or {}
    if gs.get("last_error") and gs.get("last_success") is False:
        issues.append("git_push_last_failed")
    return issues, actions


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    state = read_json(W_STATE, {}) or {}
    state.setdefault("events", [])
    state["started"] = state.get("started") or nowstr()
    while True:
        try:
            t = time.time()
            mst = read_json(MON_STATE, {}) or {}
            last = mst.get("last_report_time", 0)
            need = (not last) or (t - last > 2700)
            state["last_check"] = nowstr()
            state["last_report_time"] = last
            if need:
                issues, actions = diagnose(state)
                diag = {
                    "time": nowstr(), "issues": issues, "actions": actions,
                    "monitor_heartbeat_age_s": (t - mst.get("heartbeat", 0)) if mst.get("heartbeat") else None,
                    "last_report_age_s": (t - last) if last else None,
                }
                state["last_diagnosis"] = diag
                if issues or actions:
                    # write diagnosis file
                    p = LOGD / f"anomaly_diagnosis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
                    p.write_text("# 超过45分钟无汇报/异常诊断\n\n" +
                                 json.dumps(diag, indent=1, ensure_ascii=False) + "\n")
                    log_anomaly(state, "warning" if issues else "info",
                                "watchdog_diagnosis", diag, actions)
            # periodic light watchdog every loop: monitor alive check
            ps = ps_cmdlines()
            if "k6d_monitor.py" not in ps and not tmux_has(CONFIG["monitor_session"]):
                subprocess.run(["tmux", "new-session", "-d", "-s",
                                CONFIG["monitor_session"], CONFIG["monitor_cmd"]])
                log_anomaly(state, "warning", "monitor_not_running",
                            "monitor process/tmux missing", ["restarted_monitor_tmux"])
            state["heartbeat"] = t
            tmp = W_STATE.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False))
            tmp.replace(W_STATE)
        except Exception as e:
            with open(LOGD / "watchdog_errors.log", "a") as f:
                f.write(f"[{nowstr()}] error {e}\n")
        time.sleep(120)


if __name__ == "__main__":
    main()
