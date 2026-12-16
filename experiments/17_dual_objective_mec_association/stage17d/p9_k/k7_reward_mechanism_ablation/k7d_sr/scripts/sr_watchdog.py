#!/usr/bin/env python3
"""Independent K7-D-SR watchdog: >45min report diagnosis and safe recovery."""
from __future__ import annotations
import json, os, subprocess, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
SR = HERE.parent
LOGD = Path("/data/citynav_mec/logs/p9_k7d_sr"); LOGD.mkdir(parents=True, exist_ok=True)
EVALD = Path("/data/citynav_mec/logs/p9_k7d_sr")
MON_STATE = LOGD / "monitor_state.json"
W_STATE = LOGD / "watchdog_state.json"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
EXP_ROOT = Path("/data/citynav_mec/runs/p9_k/k7d_sr/expert_eval/dev300")
NEW_ROOT = Path("/data/citynav_mec/runs/p9_k/k7d_sr/eval")
CMDS = {
    "sr_monitor": (f"bash -c 'while true; do {PY} -I {HERE/'sr_monitor.py'} >> {LOGD/'monitor_stdout.log'} 2>&1; sleep 5; done'", "sr_monitor.py"),
    "sr_expert_queue": (f"bash -c 'while true; do {PY} -I {HERE/'sr_expert_queue.py'} >> {LOGD/'expert_queue_stdout.log'} 2>&1; sleep 5; done'", "sr_expert_queue.py"),
    "sr_orch": (f"bash -c 'while true; do {PY} -I {HERE/'sr_orchestrator.py'} >> {LOGD/'orchestrator_stdout.log'} 2>&1; sleep 5; done'", "sr_orchestrator.py"),
    "sr_push_loop": (f"bash -c 'while true; do {PY} -I {HERE/'sr_push_loop.py'} >> {LOGD/'push_loop_stdout.log'} 2>&1; sleep 5; done'", "sr_push_loop.py"),
    "sr_stage": (f"bash -c 'while true; do {PY} -I {HERE/'sr_stage_daemon.py'} >> {LOGD/'stage_daemon_stdout.log'} 2>&1; sleep 5; done'", "sr_stage_daemon.py"),
}


def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def rj(p, d=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return d


def ps_lines():
    try: return subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=20).stdout
    except Exception: return ""


def ensure_session(name, cmd, marker, ps, done_check=None):
    if marker in ps:
        return []
    if done_check and done_check():
        return []
    r = subprocess.run(["tmux", "has-session", "-t", name], capture_output=True)
    if r.returncode != 0:
        subprocess.run(["tmux", "new-session", "-d", "-s", name, cmd])
        return [f"restarted_{name}"]
    return [f"{name}_tmux_exists_no_proc"]


def main():
    state = rj(W_STATE, {}) or {}; state.setdefault("events", [])
    while True:
        try:
            t = time.time(); issues = []; actions = []
            ps = ps_lines()
            final_done = (LOGD / "FINAL_SR_PUBLISHED").exists()
            mst = rj(MON_STATE, {}) or {}; last = mst.get("last_report_time", 0)
            if not last or t - last > 2700: issues.append(f"report_age>{(t-last)/60 if last else 999:.1f}min")
            actions += ensure_session("sr_monitor", CMDS["sr_monitor"][0], "sr_monitor.py", ps)
            actions += ensure_session("sr_expert_queue", CMDS["sr_expert_queue"][0], "sr_expert_queue.py", ps,
                                      done_check=lambda: (LOGD / "ALL_EXPERT_DONE").exists())
            actions += ensure_session("sr_orch", CMDS["sr_orch"][0], "sr_orchestrator.py", ps,
                                      done_check=lambda: (LOGD / "ALL_SR_EVAL_DONE").exists())
            actions += ensure_session("sr_push_loop", CMDS["sr_push_loop"][0], "sr_push_loop.py", ps)
            actions += ensure_session("sr_stage", CMDS["sr_stage"][0], "sr_stage_daemon.py", ps,
                                      done_check=lambda: (LOGD / "FINAL_SR_PUBLISHED").exists())
            # expert stale / nan
            for e in ("small", "medium", "ts", "tm", "large"):
                jp = EXP_ROOT / e / "journal.jsonl"
                if (EXP_ROOT / e / "complete.json").exists(): continue
                if jp.exists() and any(s in ps for s in ("expert_only_eval.py", "--expert " + e)):
                    if t - jp.stat().st_mtime > 1200: issues.append(f"expert_{e}_stale_{(t-jp.stat().st_mtime)/60:.0f}min")
                    try:
                        tail = jp.read_bytes()[-4096:].decode("utf-8", "ignore").splitlines()
                        if tail:
                            r = json.loads(tail[-1])
                            if r.get("steps", 0) > 210 or not isinstance(r.get("success"), bool):
                                issues.append(f"expert_{e}_journal_anomaly")
                    except Exception: issues.append(f"expert_{e}_journal_corrupt_tail")
            for sp, method in (("val_seen", "fixed_max_quality_sr"), ("val_seen", "fixed_weighted05_sr"),
                               ("val_unseen", "fixed_max_quality_sr"), ("val_unseen", "fixed_weighted05_sr")):
                od = NEW_ROOT / sp / method; jp = od / "journal.jsonl"
                if (od / "complete.json").exists(): continue
                if jp.exists() and ("k7d_sr_eval.py" in ps and method in ps):
                    if t - jp.stat().st_mtime > 1200: issues.append(f"eval_{sp}_{method}_stale_{(t-jp.stat().st_mtime)/60:.0f}min")
                    try:
                        tail = jp.read_bytes()[-4096:].decode("utf-8", "ignore").splitlines()
                        if tail:
                            r = json.loads(tail[-1]); import math
                            if not math.isfinite(float(r.get("reward_online", 0.0))):
                                issues.append(f"eval_{sp}_{method}_nan_reward")
                    except Exception: issues.append(f"eval_{sp}_{method}_journal_corrupt_tail")
            for lp in list(LOGD.glob("*.log")):
                try: tail = "\n".join(lp.read_text(errors="ignore").splitlines()[-40:])
                except Exception: continue
                if "out of memory" in tail.lower() or "CUDA error" in tail: issues.append(f"oom_tail_{lp.name}")
                if "Traceback" in tail: issues.append(f"traceback_{lp.name}")
            try:
                free_gb = os.statvfs("/data").f_bavail * os.statvfs("/data").f_frsize / 1e9
                if free_gb < 20: issues.append(f"disk_low_{free_gb:.1f}GB")
            except Exception: pass
            gs = rj(LOGD / "git_push_status.json", {}) or {}
            if gs.get("last_success") is False: issues.append("git_push_failed_retrying")
            rec = {"time": nowstr(), "issues": issues, "actions": actions}
            if issues or actions:
                state["events"].append(rec); state["events"] = state["events"][-100:]
                with open(LOGD / "watchdog.log", "a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if any("report_age" in x or "stale" in x or "missing" in x or "no_proc" in x or "corrupt" in x for x in issues + actions):
                    (LOGD / f"anomaly_diagnosis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md").write_text(
                        "# K7-D-SR 异常诊断\n\n" + json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
            state["heartbeat"] = t; state["last_check"] = nowstr()
            tmp = W_STATE.with_suffix(".tmp"); tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False)); tmp.replace(W_STATE)
        except Exception as e:
            with open(LOGD / "watchdog_errors.log", "a") as f:
                f.write(f"[{nowstr()}] error {e}\n")
        time.sleep(120)


if __name__ == "__main__":
    main()
