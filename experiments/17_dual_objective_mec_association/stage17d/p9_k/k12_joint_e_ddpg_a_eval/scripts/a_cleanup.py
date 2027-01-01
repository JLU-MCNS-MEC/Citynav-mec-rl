#!/usr/bin/env python3
"""K12-Joint-E-DDPG-A-Eval cleanup: stop ONLY own ops/reporter/watchdog/tmux/temp after final acceptance + GitHub remote verification. Never touch other users/experiments; retain all results/logs/checkpoints."""
from __future__ import annotations
import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import a_common as dc
ROOT = dc.ROOT
MARKERS = ["scripts/a_ops.py", "scripts/a_reporter.py", "scripts/a_watchdog.py"]
WORKER_MARKERS = ["scripts/a_eval_worker.py"]
SESSION = "citynav_k12_joint_e_ddpg_a_eval"


def now(): return dc.now_bjt()


def ps():
    out = subprocess.run(["ps", "-eo", "pid,ppid,uid,args"], capture_output=True, text=True).stdout.splitlines(); rows = []
    for ln in out[1:]:
        p = ln.strip().split(None, 3)
        if len(p) < 4: continue
        try: pid, ppid, uid = int(p[0]), int(p[1]), int(p[2])
        except Exception: continue
        rows.append({"pid": pid, "ppid": ppid, "uid": uid, "args": p[3]})
    return rows


def cwd(pid):
    try: return os.readlink(f"/proc/{pid}/cwd")
    except Exception: return ""


def own_procs(include_worker=True):
    me = os.getpid(); out = []
    for r in ps():
        if r["pid"] == me or r["uid"] != os.getuid(): continue
        a = r["args"]; c = cwd(r["pid"])
        if c != str(dc.ROOT) and str(dc.ROOT) not in a: continue
        mats = MARKERS + WORKER_MARKERS if include_worker else MARKERS
        for m in mats:
            if m in a: out.append({**r, "marker": m, "cwd": c}); break
    return out


def gpu_apps():
    try:
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout; apps = []
        for ln in q.splitlines():
            if not ln.strip(): continue
            p = [x.strip() for x in ln.split(",")]; apps.append({"pid": int(p[0]), "used_memory_mib": float(p[1])})
        return apps
    except Exception: return []


def own_gpu():
    out = []
    for a in gpu_apps():
        c = cwd(a["pid"]); args = ""
        try: args = Path(f"/proc/{a['pid']}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
        except Exception: pass
        if c == str(dc.ROOT) or str(dc.ROOT) in args: out.append({**a, "cwd": c, "args": args[:200]})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true"); args = ap.parse_args(); dc.ensure_dirs()
    acc = dc.read_json(dc.FINAL / "acceptance_checklist.json", {}) or {}; ghv = dc.read_json(dc.FINAL / "GITHUB_VERIFY.json", {}) or {}
    workers = [r for r in own_procs(True) if r["marker"] in WORKER_MARKERS]
    checks = {"acceptance_final_passed_remote_verified": str(acc.get("status", "")).startswith("final_passed") and int(acc.get("n_failed", 99)) == 0 and int(acc.get("n_pass", 0)) >= 19,
              "github_verify_remote_verified": bool(ghv.get("remote_verified") and ghv.get("all_content_stages_remote_verified")),
              "no_active_own_eval_workers": len(workers) == 0}
    if not args.force and not all(checks.values()):
        print(json.dumps({"ok": False, "reason": "precheck_failed", "missing": [k for k, v in checks.items() if not v], "checks": checks, "active_workers": workers}, ensure_ascii=False)); return 2
    if workers and not args.force:
        print(json.dumps({"ok": False, "reason": "active_eval_workers_present", "workers": workers}, ensure_ascii=False)); return 3
    started = now(); targets = [r for r in own_procs(False)]; stopped = []
    # write STOP_OPS first so daemons exit gracefully
    dc.write_text_atomic(dc.OPS / "STOP_OPS", f"K12-Joint-E-DDPG-A-Eval completed and cleaned at {now()}; own services stopped after GitHub remote verification.\n")
    time.sleep(1.0)
    for t in targets:
        if not Path(f"/proc/{t['pid']}").exists(): continue
        try: os.kill(t["pid"], signal.SIGTERM); stopped.append({**t, "signal": "SIGTERM", "time": now()})
        except ProcessLookupError: pass
        except Exception as e: stopped.append({**t, "error": str(e)})
    deadline = time.time() + 8.0
    while time.time() < deadline:
        if not any(Path(f"/proc/{t['pid']}").exists() for t in targets): break
        time.sleep(0.5)
    for t in targets:
        if Path(f"/proc/{t['pid']}").exists():
            try: os.kill(t["pid"], signal.SIGKILL); stopped.append({**t, "signal": "SIGKILL", "time": now()})
            except Exception: pass
    time.sleep(0.5)
    tmux_killed = False; tmux_before = ""
    try:
        ls = subprocess.run(["tmux", "ls"], capture_output=True, text=True).stdout; tmux_before = ls
        if any(ln.startswith(SESSION + ":") for ln in ls.splitlines()):
            subprocess.run(["tmux", "kill-session", "-t", SESSION], timeout=10); tmux_killed = True
    except Exception: pass
    time.sleep(0.5)
    remaining = own_procs(True); og = own_gpu()
    sel = dc.read_json(dc.DEV / "c1_selected_checkpoint.json", {}) or {}
    if not sel.get("selected_episode"): sel = sel.get("by_algorithm", {}).get("ddpg_a", {}) or {}
    retained = {"algorithm": "ddpg_a", "run_dir": dc.CONFIG["algorithms"]["ddpg_a"]["run_dir"],
                "dev300_root": str(dc.SERVER_ROOT / "dev300"), "dev300_jobs_completed": {str(ep): (dc.server_job_dir("dev300", "ddpg_a", ep) / "DONE").exists() for ep in dc.EPS},
                "val_seen_root": str(dc.SERVER_ROOT / "val_seen"),
                "selected_episode": sel.get("selected_episode"),
                "val_seen_done": bool(sel.get("selected_episode") and (dc.server_job_dir("val_seen", "ddpg_a", int(sel["selected_episode"])) / "DONE").exists()),
                "checkpoint_run_dirs": {ep: str(dc.ckpt_path("ddpg_a", ep)) for ep in dc.EPS}}
    rec = {"time": started, "completed_time": now(), "experiment": dc.EXP, "checks": checks,
           "terminated_service_processes": stopped, "tmux_session": SESSION, "tmux_killed": tmux_killed,
           "remaining_own_processes": remaining, "remaining_own_gpu_processes": og, "retained_server_files": retained,
           "other_users_or_experiments_touched": False, "logs_and_checkpoints_retained": True, "source_k12_joint_e_untouched": True}
    dc.write_json_atomic(dc.FINAL / "SERVICE_CLEANUP_RECORD.json", rec)
    md = ["# K12-Joint-E-DDPG-A-Eval Service Cleanup Record", "", f"- Time: {rec['completed_time']}", f"- Precheck: `{json.dumps(checks, ensure_ascii=False)}`",
          f"- Terminated own service processes: {[(x.get('pid'), x.get('marker'), x.get('signal')) for x in stopped]}",
          f"- Own tmux session `{SESSION}` killed: {tmux_killed}", f"- Remaining own processes: {remaining}",
          f"- Remaining own GPU processes: {og}",
          "- All results/step logs/journals/server logs/checkpoints retained; original K12-Joint-E results untouched; only own ops/reporter/watchdog/tmux stopped; no other user/experiment touched.", ""]
    dc.write_text_atomic(dc.FINAL / "SERVICE_CLEANUP_RECORD.md", "\n".join(md))
    ok = (len(remaining) == 0 and len(og) == 0)
    print(json.dumps({"ok": bool(ok), "record": str(dc.FINAL / "SERVICE_CLEANUP_RECORD.json"), "remaining_own_processes": len(remaining),
                      "remaining_own_gpu_processes": len(og), "tmux_killed": tmux_killed}, ensure_ascii=False)); return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
