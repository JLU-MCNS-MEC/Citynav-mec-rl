#!/usr/bin/env python3
"""Independent K7-D watchdog: 45-min no-report diagnosis and safe recovery."""
from __future__ import annotations
import json, math, os, subprocess, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
K7D = HERE.parent
LOGD = Path("/data/citynav_mec/logs/p9_k7d")
EVAL_LOGD = Path("/data/citynav_mec/logs/p9_k7d_eval")
MON_STATE = LOGD / "monitor_state.json"
W_STATE = LOGD / "watchdog_state.json"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
CMDS = {
    "k7d_monitor": (f"bash -c 'while true; do {PY} -I {HERE/'k7d_monitor.py'} >> {LOGD/'monitor_stdout.log'} 2>&1; sleep 5; done'", "k7d_monitor.py"),
    "k7d_queue": (f"bash -c 'while true; do flock -n {LOGD/'queue.lock'} {PY} -I {HERE/'queue_k7d.py'} >> {LOGD/'queue_stdout.log'} 2>&1; sleep 5; done'", "queue_k7d.py"),
    "k7d_orch": (f"bash -c 'while true; do flock -n {EVAL_LOGD/'orch.lock'} {PY} -I {HERE/'k7d_orchestrator.py'} >> {EVAL_LOGD/'orchestrator_stdout.log'} 2>&1; sleep 5; done'", "k7d_orchestrator.py"),
    "k7d_maxq": (f"bash -c 'while true; do {PY} -I {HERE/'run_fixed_maxq_pure.py'} >> {LOGD/'fixed_maxq_stdout.log'} 2>&1; sleep 5; done'", "run_fixed_maxq_pure.py"),
    "k7_push_loop": (f"bash -c 'while true; do {PY} -I {HERE/'k7_push_loop.py'} >> {LOGD/'push_loop_stdout.log'} 2>&1; sleep 5; done'", "k7_push_loop.py"),
    "k7d_stage": (f"bash -c 'while true; do {PY} -I {HERE/'k7d_stage_daemon.py'} >> {LOGD/'stage_daemon_stdout.log'} 2>&1; sleep 5; done'", "k7d_stage_daemon.py"),
}


def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def read_json(p, d=None):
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
    LOGD.mkdir(parents=True, exist_ok=True)
    state = read_json(W_STATE, {}) or {}
    state.setdefault("events", [])
    while True:
        t = time.time()
        try:
            ps = ps_lines(); issues = []; actions = []
            mst = read_json(MON_STATE, {}) or {}
            last = mst.get("last_report_time", 0)
            if not last or t - last > 2700:
                issues.append(f"report_age>{(t-last)/60 if last else 999:.1f}min")
            # monitor
            actions += ensure_session("k7d_monitor", CMDS["k7d_monitor"][0], "k7d_monitor.py", ps)
            # queue until ALL_DONE_TRAIN
            actions += ensure_session("k7d_queue", CMDS["k7d_queue"][0], "queue_k7d.py", ps,
                                      done_check=lambda: (LOGD / "ALL_DONE_TRAIN").exists())
            # maxq until both val complete
            def maxq_done():
                return all((Path("/data/citynav_mec/runs/p9_k/k7d_eval") / sp / "fixed_max_quality_pure/complete.json").exists()
                           for sp in ("val_seen", "val_unseen"))
            actions += ensure_session("k7d_maxq", CMDS["k7d_maxq"][0], "run_fixed_maxq_pure.py", ps, done_check=maxq_done)
            # orchestrator until ALL_EVAL_DONE
            actions += ensure_session("k7d_orch", CMDS["k7d_orch"][0], "k7d_orchestrator.py", ps,
                                      done_check=lambda: (EVAL_LOGD / "ALL_EVAL_DONE").exists())
            actions += ensure_session("k7_push_loop", CMDS["k7_push_loop"][0], "k7_push_loop.py", ps)
            actions += ensure_session("k7d_stage", CMDS["k7d_stage"][0], "k7d_stage_daemon.py", ps,
                                      done_check=lambda: (LOGD / "FINAL_PUBLISHED").exists())
            # freshness checks
            for a in ("dqn", "sac", "td3", "ddpg", "ppo"):
                hp = Path("/data/citynav_mec/runs/p9_k/k7d") / f"D_{a}/history.jsonl"
                done = (hp.parent / "DONE").exists()
                if not done:
                    if not hp.exists(): issues.append(f"train_{a}_no_history")
                    elif t - hp.stat().st_mtime > 900: issues.append(f"train_{a}_stale_{(t-hp.stat().st_mtime)/60:.0f}min")
                    try:
                        tailb = hp.read_bytes()[-8192:].decode("utf-8", errors="ignore").splitlines()
                        if tailb:
                            rec = json.loads(tailb[-1])
                            import math
                            bad = [k for k in ("reward", "actual_reward", "d_sum_ms", "buffer_reward_matches_log", "reward_identity_diff")
                                   if isinstance(rec.get(k), (int, float)) and not math.isfinite(float(rec[k]))]
                            if bad: issues.append(f"train_{a}_nan_{bad}")
                    except Exception:
                        pass
            # maxq eval freshness / nan
            for sp in ("val_seen", "val_unseen"):
                jp = Path("/data/citynav_mec/runs/p9_k/k7d_eval") / sp / "fixed_max_quality_pure/journal.jsonl"
                cj = Path("/data/citynav_mec/runs/p9_k/k7d_eval") / sp / "fixed_max_quality_pure/complete.json"
                if not cj.exists() and jp.exists() and t - jp.stat().st_mtime > 1200:
                    issues.append(f"maxq_{sp}_stale_{(t-jp.stat().st_mtime)/60:.0f}min")
                if jp.exists():
                    try:
                        with jp.open("rb") as f:
                            f.seek(max(0, jp.stat().st_size - 4096)); lastb = f.read().splitlines()
                        if lastb:
                            rec = json.loads(lastb[-1])
                            if not math.isfinite(float(rec.get("reward_online", 0.0))):
                                issues.append(f"maxq_{sp}_nan_reward")
                    except Exception:
                        pass
            st = read_json(EVAL_LOGD / "eval_state.json", {}) or {}
            for jid, j in st.get("jobs", {}).items():
                if j.get("done") or not j.get("pid"): continue
                jp = Path("/data/citynav_mec/runs/p9_k/k7d_eval") / j["split"] / j["method"] / "journal.jsonl"
                age = t - jp.stat().st_mtime if jp.exists() else 9999
                if age > 1200: issues.append(f"eval_stale_{jid}_{age/60:.0f}min")
            for lp in list(LOGD.glob("k7d_*.log")) + list(EVAL_LOGD.glob("eval_*.log")):
                try: tail = "\n".join(lp.read_text(errors="ignore").splitlines()[-30:])
                except Exception: continue
                if "out of memory" in tail.lower() or "CUDA error" in tail: issues.append(f"oom_tail_{lp.name}")
                if "Traceback" in tail: issues.append(f"traceback_{lp.name}")
            try:
                free_gb = os.statvfs("/data").f_bavail * os.statvfs("/data").f_frsize / 1e9
                if free_gb < 20: issues.append(f"disk_low_{free_gb:.1f}GB")
            except Exception: pass
            gs = read_json(LOGD / "git_push_status.json", {}) or {}
            if gs.get("last_success") is False: issues.append("git_push_failed_retrying")
            rec = {"time": nowstr(), "issues": issues, "actions": actions}
            if issues or actions:
                state["events"].append(rec); state["events"] = state["events"][-100:]
                with open(LOGD / "watchdog.log", "a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if any("report_age" in x or "stale" in x or "missing" in x or "no_proc" in x for x in issues + actions):
                    p = LOGD / f"anomaly_diagnosis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
                    p.write_text("# K7-D 异常诊断\n\n" + json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
            state["heartbeat"] = t; state["last_check"] = nowstr()
            tmp = W_STATE.with_suffix(".tmp"); tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False)); tmp.replace(W_STATE)
        except Exception as e:
            with open(LOGD / "watchdog_errors.log", "a") as f:
                f.write(f"[{nowstr()}] error {e}\n")
        time.sleep(120)


if __name__ == "__main__":
    main()
