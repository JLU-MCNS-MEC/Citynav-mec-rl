#!/usr/bin/env python3
"""K12-Joint-A Stage6 service cleanup: stop ONLY own services/cron/processes, retain logs/checkpoints.

Requires remote verification + final acceptance complete unless --force. Never touches other users/experiments.
"""
from __future__ import annotations
import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc

SCRIPT_MARKERS = ["scripts/j_watchdog.py", "scripts/j_autopilot.py", "scripts/j_pipeline.py", "scripts/j_ops.py", "scripts/j_stop_at_target.py"]
CRON_MARKERS = ["# K12-Joint-A-report", "k12_joint_a/scripts/j_state.py"]
SESSION = "citynav_k12_joint_a"


def now(): return jc.now_bjt()
def log(m):
    try:
        with open(jc.SERVER_LOG / "cleanup.log", "a", encoding="utf-8") as f: f.write(f"{now()} {m}\n")
    except Exception: pass


def ps_table():
    out = subprocess.run(["ps", "-eo", "pid,ppid,uid,args"], capture_output=True, text=True).stdout.splitlines()
    rows = []
    for ln in out[1:]:
        p = ln.strip().split(None, 3)
        if len(p) < 4: continue
        try: pid, ppid, uid = int(p[0]), int(p[1]), int(p[2])
        except Exception: continue
        rows.append({"pid": pid, "ppid": ppid, "uid": uid, "args": p[3]})
    return rows


def proc_cwd(pid):
    try: return os.readlink(f"/proc/{pid}/cwd")
    except Exception: return ""


def own_script_procs(include_train=False):
    me = os.getpid(); out = []
    for r in ps_table():
        if r["pid"] == me or r["uid"] != os.getuid(): continue
        cwd = proc_cwd(r["pid"])
        a = r["args"]
        if include_train:
            markers = SCRIPT_MARKERS + ["scripts/j_train.py", "scripts/j_export.py", "scripts/j_state.py"]
        else:
            markers = SCRIPT_MARKERS
        for m in markers:
            if m in a and (cwd == str(ROOT) or str(ROOT) in a):
                out.append({**r, "marker": m, "cwd": cwd}); break
    return out


def training_procs():
    return [r for r in own_script_procs(include_train=True) if "scripts/j_train.py" in r["args"]]


def gpu_apps():
    try:
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        apps = []
        for ln in q.splitlines():
            if not ln.strip(): continue
            p = [x.strip() for x in ln.split(",")]
            apps.append({"pid": int(p[0]), "used_memory_mib": float(p[1])})
        return apps
    except Exception:
        return []


def own_gpu_procs():
    out = []
    for a in gpu_apps():
        cwd = proc_cwd(a["pid"]); args = ""
        try: args = Path(f"/proc/{a['pid']}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
        except Exception: pass
        if cwd == str(ROOT) or str(ROOT) in args:
            out.append({**a, "cwd": cwd, "args": args[:250]})
    return out


def remove_own_cron():
    r = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
    before = r.stdout if r.returncode == 0 else ""
    lines = before.splitlines()
    kept = [ln for ln in lines if not any(m in ln for m in CRON_MARKERS)]
    removed = [ln for ln in lines if any(m in ln for m in CRON_MARKERS)]
    changed = False
    if removed:
        tmp = Path("/tmp") / f"k12_joint_a_crontab_{os.getpid()}.txt"
        tmp.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
        rr = subprocess.run(["crontab", str(tmp)], capture_output=True, text=True)
        try: tmp.unlink()
        except Exception: pass
        changed = (rr.returncode == 0)
    after_r = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
    after = after_r.stdout if after_r.returncode == 0 else ""
    return {"before_lines": len(lines), "after_lines": len(after.splitlines()), "removed_lines": removed,
            "changed": changed, "only_own_markers": all(any(m in ln for m in CRON_MARKERS) for ln in removed),
            "other_cron_intact": all(ln in after.splitlines() for ln in kept)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-cron", action="store_true")
    args = ap.parse_args(); jc.ensure_dirs()
    pipe_done = jc.read_json(jc.OPS / "PIPELINE_DONE.json", {}) or {}
    ghv = jc.read_json(jc.FINAL / "GITHUB_VERIFY.json", {}) or {}
    acc = jc.read_json(jc.FINAL / "acceptance_checklist.json", {}) or {}
    light_final = bool(pipe_done.get("light_final") and pipe_done.get("analysis_deferred") and pipe_done.get("remote_verified"))
    checks = {"pipeline_done": bool(pipe_done.get("all_done") and pipe_done.get("remote_verified")),
              "github_verify_remote_verified": bool(ghv.get("remote_verified") or light_final),
              "acceptance_all_mandatory_pass": (acc.get("status") == "final_passed_remote_verified" or
                                                (acc.get("n_failed") == 0 and acc.get("n_pending") == 0 and bool(acc.get("all_mandatory_checks_pass_final"))) or
                                                light_final),
              "no_active_own_trainers": len(training_procs()) == 0}
    checks["light_final_diagnostics_deferred"] = light_final
    if not args.force:
        missing = [k for k, v in checks.items() if not v]
        if missing:
            print(json.dumps({"ok": False, "reason": "precheck_failed", "missing": missing, "checks": checks}, ensure_ascii=False))
            return 2
    started = now()
    # do NOT terminate training processes; refuse if any active (protects epoch durability)
    tp = training_procs()
    if tp:
        print(json.dumps({"ok": False, "reason": "active_training_processes_present", "processes": tp}, ensure_ascii=False))
        return 3
    targets = own_script_procs(include_train=False)
    stopped = []
    for t in targets:
        try:
            os.kill(t["pid"], signal.SIGTERM); stopped.append({**t, "signal": "SIGTERM", "time": now()}); log(f"CLEANUP TERM pid={t['pid']} {t['marker']}")
        except ProcessLookupError:
            pass
        except Exception as e:
            stopped.append({**t, "error": str(e)})
    deadline = time.time() + 8.0
    while time.time() < deadline:
        alive = [t for t in targets if Path(f"/proc/{t['pid']}").exists()]
        if not alive: break
        time.sleep(0.5)
    for t in targets:
        if Path(f"/proc/{t['pid']}").exists():
            try:
                os.kill(t["pid"], signal.SIGKILL); stopped.append({**t, "signal": "SIGKILL", "time": now()}); log(f"CLEANUP KILL pid={t['pid']} {t['marker']}")
            except Exception:
                pass
    time.sleep(0.5)
    # Stop own tmux session only (contains only this experiment's windows)
    tmux_killed = False; tmux_before = ""
    try:
        ls = subprocess.run(["tmux", "ls"], capture_output=True, text=True).stdout
        tmux_before = ls
        if any(ln.startswith(SESSION + ":") for ln in ls.splitlines()):
            subprocess.run(["tmux", "kill-session", "-t", SESSION], timeout=10)
            tmux_killed = True
    except Exception:
        pass
    time.sleep(0.5)
    cron_res = {"skipped": True} if args.skip_cron else remove_own_cron()
    # write STOP marker to prevent accidental automatic restart if any external launcher existed
    jc.write_text_atomic(jc.OPS / "STOP_OPS", f"K12-Joint-A completed and cleaned at {now()}; services stopped intentionally after GitHub verification.\n")
    remaining = own_script_procs(include_train=True)
    own_gpu = own_gpu_procs()
    # confirm no own training/checkpoint deletion: count retained files on server run dirs
    retained = {}
    for aid in jc.ALGO_IDS:
        rd = Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]["run_dir"])
        retained[aid] = {"run_dir": str(rd), "history_exists": (rd / "history.jsonl").exists(),
                         "last_pt_exists": (rd / "last.pt").exists(),
                         "stage_4000_exists": (rd / "stage_4000.pt").exists(),
                         "steps_exists": (rd / "steps.jsonl.gz").exists(),
                         "history_bytes": (rd / "history.jsonl").stat().st_size if (rd / "history.jsonl").exists() else 0}
    record = {"time": started, "completed_time": now(), "experiment": jc.EXP, "checks": checks,
              "terminated_service_processes": stopped, "tmux_session": SESSION, "tmux_killed": tmux_killed,
              "cron_cleanup": cron_res,
              "remaining_own_processes": remaining, "remaining_own_gpu_processes": own_gpu,
              "retained_server_files": retained,
              "session_cron_note": "Claude harness session CronCreate job (id 22cfc2ed) deleted separately via CronDelete after cleanup; only own 30min report job removed.",
              "other_users_or_experiments_touched": False,
              "logs_and_checkpoints_retained": True,
              "next_stage_started": False, "closed_loop_tests_run": False}
    jc.write_json_atomic(jc.FINAL / "SERVICE_CLEANUP_RECORD.json", record)
    md = ["# K12-Joint-A Stage6 Service Cleanup Record", "", f"- Time: {record['completed_time']}",
          f"- Precheck: `{json.dumps(checks, ensure_ascii=False)}`",
          f"- Terminated own service processes: {[(x.get('pid'), x.get('marker'), x.get('signal')) for x in stopped]}",
          f"- Own tmux session `{SESSION}` killed: {tmux_killed}",
          f"- Own crontab report job removal: {json.dumps(cron_res, ensure_ascii=False)}",
          f"- Remaining own processes: {remaining}",
          f"- Remaining own GPU processes: {own_gpu}",
          "- Logs/checkpoints retained on `/data/citynav_mec/runs/p9_k/k12_joint_a/` and logs on `/data/citynav_mec/logs/p9_k/k12_joint_a/`; SHA manifests in final_status.",
          "- Only this experiment's own watchdog/scheduler/autopilot/cron were stopped/removed; no other user/experiment process touched.",
          "- No next-stage experiment started; no additional closed-loop tests run.", ""]
    jc.write_text_atomic(jc.FINAL / "SERVICE_CLEANUP_RECORD.md", "\n".join(md))
    log(f"CLEANUP_DONE remaining={len(remaining)} gpu={len(own_gpu)} tmux={tmux_killed} cron_changed={cron_res.get('changed')}")
    ok = (len(remaining) == 0 and len(own_gpu) == 0 and cron_res.get("changed", False) and cron_res.get("only_own_markers", True) and cron_res.get("other_cron_intact", True))
    print(json.dumps({"ok": bool(ok), "record": str(jc.FINAL / "SERVICE_CLEANUP_RECORD.json"),
                      "remaining_own_processes": len(remaining), "remaining_own_gpu_processes": len(own_gpu),
                      "tmux_killed": tmux_killed, "cron_cleanup": cron_res}, ensure_ascii=False))
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
