#!/usr/bin/env python3
"""K12-Joint-E Stage6 cleanup: stop ONLY own E scheduler/reporter/watchdog/tmux after GitHub verification.

Never touches K12-Joint-D or any other user/experiment process. Retains all logs/checkpoints/raw server data.
Requires pipeline_done + GitHub remote verification + final acceptance unless --force.
"""
from __future__ import annotations
import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc

MARKERS = ["scripts/e_ops.py", "scripts/e_reporter.py", "scripts/e_watchdog.py", "scripts/e_train.py", "scripts/e_validate.py"]
SESSION = "citynav_k12_joint_e"
LOG_PATH = jc.SERVER_LOG / "cleanup.log"


def now(): return jc.now_bjt()
def log(m):
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f: f.write(f"{now()} {m}\n")
    except Exception: pass


def ps_rows():
    out = subprocess.run(["ps", "-eo", "pid,ppid,uid,args"], capture_output=True, text=True).stdout.splitlines()
    rows = []
    for ln in out[1:]:
        p = ln.strip().split(None, 3)
        if len(p) < 4: continue
        try: rows.append({"pid": int(p[0]), "ppid": int(p[1]), "uid": int(p[2]), "args": p[3]})
        except Exception: continue
    return rows


def proc_cwd(pid):
    try: return os.readlink(f"/proc/{pid}/cwd")
    except Exception: return ""


def own_procs(include_train=True):
    me = os.getpid(); out = []
    markers = MARKERS if include_train else [m for m in MARKERS if "e_train.py" not in m and "e_validate.py" not in m]
    for r in ps_rows():
        if r["pid"] == me or r["uid"] != os.getuid(): continue
        cwd = proc_cwd(r["pid"]); a = r["args"]
        # strict: own experiment ROOT in cwd or args; never match D paths
        if ("k12_joint_d" in a or "k12_joint_d" in cwd): continue
        if not (cwd == str(ROOT) or str(ROOT) in a or str(ROOT) in cwd): continue
        for m in markers:
            if m in a:
                out.append({**r, "marker": m, "cwd": cwd}); break
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true"); args = ap.parse_args()
    for d in (jc.OPS, jc.SERVER_LOG, jc.FINAL): d.mkdir(parents=True, exist_ok=True)
    pipe = jc.read_json(jc.OPS / "PIPELINE_DONE.json", {}) or {}
    st = jc.read_json(jc.OPS / "ops_state.json", {}) or {}
    ghv = jc.read_json(jc.FINAL / "GITHUB_VERIFY.json", {}) or {}
    acc = jc.read_json(jc.FINAL / "acceptance_checklist.json", {}) or {}
    train_active = [r for r in own_procs(True) if "scripts/e_train.py" in r["args"]]
    checks = {"pipeline_done": bool(pipe.get("time") or st.get("pipeline_done")),
              "github_remote_verified": bool(ghv.get("remote_verified")),
              "acceptance_passed": bool(acc.get("status") in ("final_passed_remote_verified", "passed", "final_passed") or (acc.get("n_failed") == 0 and acc.get("n_pending") == 0 and acc.get("all_passed") is True)),
              "no_active_e_trainers": len(train_active) == 0}
    if not args.force:
        missing = [k for k, v in checks.items() if not v]
        if missing:
            print(json.dumps({"ok": False, "reason": "precheck_failed", "missing": missing, "checks": checks}, ensure_ascii=False)); return 2
    if train_active:
        print(json.dumps({"ok": False, "reason": "active_E_training_processes_present", "processes": train_active}, ensure_ascii=False)); return 3
    started = now()
    targets = own_procs(False)
    stopped = []
    for t in targets:
        try:
            os.kill(t["pid"], signal.SIGTERM); stopped.append({**t, "signal": "SIGTERM", "time": now()}); log(f"TERM pid={t['pid']} {t['marker']}")
        except ProcessLookupError: pass
        except Exception as e: stopped.append({**t, "error": str(e)})
    deadline = time.time() + 8
    while time.time() < deadline:
        if not any(Path(f"/proc/{t['pid']}").exists() for t in targets): break
        time.sleep(0.5)
    for t in targets:
        if Path(f"/proc/{t['pid']}").exists():
            try: os.kill(t["pid"], signal.SIGKILL); stopped.append({**t, "signal": "SIGKILL", "time": now()}); log(f"KILL pid={t['pid']}")
            except Exception: pass
    tmux_killed = False; tmux_before = ""
    try:
        ls = subprocess.run(["tmux", "ls"], capture_output=True, text=True).stdout; tmux_before = ls
        if any(ln.startswith(SESSION + ":") for ln in ls.splitlines()):
            subprocess.run(["tmux", "kill-session", "-t", SESSION], timeout=10); tmux_killed = True
    except Exception: pass
    time.sleep(0.5)
    jc.write_text_atomic(jc.OPS / "STOP_OPS", f"K12-Joint-E completed and own services cleaned at {now()} after remote verification; D untouched.\n")
    remaining = own_procs(True)
    retained = {}
    for a in jc.ALGO_IDS:
        rd = Path(jc.CONFIG["algorithms"][a]["run_dir"])
        retained[a] = {"run_dir": str(rd), "done_exists": (rd / "DONE").exists(),
                       "history_exists": (rd / "history.jsonl").exists(), "last_pt_exists": (rd / "last.pt").exists(),
                       "steps_exists": (rd / "steps.jsonl.gz").exists(), "updates_exists": (rd / "updates.jsonl.gz").exists(),
                       "history_bytes": (rd / "history.jsonl").stat().st_size if (rd / "history.jsonl").exists() else 0}
    record = {"time": started, "completed_time": now(), "experiment": jc.EXP, "checks": checks,
              "terminated_service_processes": stopped, "tmux_session": SESSION, "tmux_killed": tmux_killed,
              "remaining_own_processes": remaining, "retained_server_files": retained,
              "k12_joint_d_touched": False, "other_users_or_experiments_touched": False,
              "logs_and_checkpoints_retained": True, "closed_loop_tests_run": False, "next_stage_started": False}
    jc.write_json_atomic(jc.FINAL / "SERVICE_CLEANUP_RECORD.json", record)
    md = ["# K12-Joint-E Stage6 Service Cleanup Record", "", f"- Time: {record['completed_time']}",
          f"- Precheck: `{json.dumps(checks, ensure_ascii=False)}`",
          f"- Stopped own E service processes: {[(x.get('pid'), x.get('marker'), x.get('signal')) for x in stopped]}",
          f"- Own tmux session `{SESSION}` killed: {tmux_killed}",
          f"- Remaining own E processes: {remaining}",
          "- Retained logs/checkpoints on `/data/citynav_mec/runs/p9_k/k12_joint_e/` and logs `/data/citynav_mec/logs/p9_k/k12_joint_e/`.",
          "- K12-Joint-D was NOT stopped/touched; no other user/experiment process touched.", ""]
    jc.write_text_atomic(jc.FINAL / "SERVICE_CLEANUP_RECORD.md", "\n".join(md))
    log(f"CLEANUP_DONE remaining={len(remaining)} tmux={tmux_killed}")
    ok = bool(len(remaining) == 0)
    print(json.dumps({"ok": ok, "record": str(jc.FINAL / "SERVICE_CLEANUP_RECORD.json"), "remaining_own_processes": len(remaining), "tmux_killed": tmux_killed}, ensure_ascii=False))
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
