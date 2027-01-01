#!/usr/bin/env python3
"""K12-Joint-DDPG-Improve cleanup: stop ONLY own ops/reporter/watchdog/stage-runner/tmux after final acceptance + GitHub remote verification. Never touch other users/experiments; retain all results/logs/checkpoints."""
from __future__ import annotations
import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import j_common as jc
ROOT = jc.ROOT
SERVICE_MARKERS = ["scripts/i_ops.py", "scripts/i_reporter.py", "scripts/i_watchdog.py", "scripts/i_stage.py"]
TRAINER_MARKERS = ["scripts/j_train.py"]
SESSION = "citynav_k12_joint_ddpg_improve"


def now(): return jc.now_bjt()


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


def own_procs(include_trainer=True):
    me = os.getpid(); out = []
    for r in ps():
        if r["pid"] == me or r["uid"] != os.getuid(): continue
        a = r["args"]; c = cwd(r["pid"])
        if c != str(ROOT) and str(ROOT) not in a: continue
        mats = SERVICE_MARKERS + TRAINER_MARKERS if include_trainer else SERVICE_MARKERS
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
        if c == str(ROOT) or str(ROOT) in args: out.append({**a, "cwd": c, "args": args[:200]})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true"); args = ap.parse_args(); jc.ensure_dirs()
    acc = jc.read_json(jc.FINAL / "acceptance_checklist.json", {}) or {}; ghv = jc.read_json(jc.FINAL / "GITHUB_VERIFY.json", {}) or {}
    trainers = [r for r in own_procs(True) if r["marker"] in TRAINER_MARKERS]
    all_done = all((jc.run_dir(g) / "DONE").exists() for g in jc.GROUPS)
    checks = {"acceptance_final_passed_remote_verified": str(acc.get("status", "")).startswith("final_passed") and int(acc.get("n_failed", 99)) == 0 and int(acc.get("n_pass", 0)) >= 20,
              "github_verify_remote_verified": bool(ghv.get("remote_verified") and ghv.get("all_stages_remote_verified")),
              "all_groups_DONE": all_done, "no_active_own_trainers": len(trainers) == 0}
    if not args.force and not all(checks.values()):
        print(json.dumps({"ok": False, "reason": "precheck_failed", "missing": [k for k, v in checks.items() if not v], "checks": checks, "active_trainers": trainers}, ensure_ascii=False)); return 2
    if trainers and not args.force:
        print(json.dumps({"ok": False, "reason": "active_trainers_present", "trainers": trainers}, ensure_ascii=False)); return 3
    started = now(); targets = [r for r in own_procs(False)]; stopped = []
    jc.write_text_atomic(jc.OPS / "STOP_OPS", f"K12-Joint-DDPG-Improve completed and cleaned at {now()}; own services stopped after GitHub remote verification.\n")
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
    retained = {"runs": {}, "server_run_root": str(jc.SERVER_ROOT), "server_log_root": str(jc.SERVER_LOG), "logs_exist": jc.SERVER_LOG.exists(),
                "other_experiment_roots_exist": {p: Path(p).exists() for p in ["/data/citynav_mec/runs/p9_k/k12_joint_ddpg_hyperparam", "/data/citynav_mec/runs/p9_k/k12_joint_e_ddpg_a_eval"]}}
    for g in jc.GROUPS:
        hp = jc.history_path(g); rd = jc.run_dir(g)
        retained["runs"][g] = {"run_dir": str(rd), "exists": rd.exists(), "DONE": (rd / "DONE").exists(),
                               "history_rows": jc.count_lines(hp) if hp.exists() else 0,
                               "n_checkpoints": len(list(rd.glob("stage_*.pt"))) + (1 if (rd / "last.pt").exists() else 0)}
    retained["h2_reference_untouched"] = Path(jc.CONFIG["h2_reference"]["history"]).exists()
    rec = {"time": started, "completed_time": now(), "experiment": jc.EXP, "checks": checks,
           "terminated_service_processes": stopped, "tmux_session": SESSION, "tmux_killed": tmux_killed,
           "remaining_own_processes": remaining, "remaining_own_gpu_processes": og, "retained_server_files": retained,
           "other_users_or_experiments_touched": False, "logs_and_checkpoints_retained": True, "h2_reference_untouched": True}
    jc.write_json_atomic(jc.FINAL / "SERVICE_CLEANUP_RECORD.json", rec)
    md = ["# K12-Joint-DDPG-Improve Service Cleanup Record", "", f"- Time: {rec['completed_time']}", f"- Precheck: `{json.dumps(checks, ensure_ascii=False)}`",
          f"- Terminated own service processes: {[(x.get('pid'), x.get('marker'), x.get('signal')) for x in stopped]}",
          f"- Own tmux session `{SESSION}` killed: {tmux_killed}", f"- Remaining own processes: {remaining}",
          f"- Remaining own GPU processes: {og}",
          f"- Retained server results: {json.dumps(retained, ensure_ascii=False)}",
          "- All results/checkpoints/history/server logs retained; H2 read-only reference untouched; only own ops/reporter/watchdog/stage-runner/tmux stopped; no other user/experiment touched.", ""]
    jc.write_text_atomic(jc.FINAL / "SERVICE_CLEANUP_RECORD.md", "\n".join(md))
    ok = (len(remaining) == 0 and len(og) == 0)
    print(json.dumps({"ok": bool(ok), "record": str(jc.FINAL / "SERVICE_CLEANUP_RECORD.json"), "remaining_own_processes": len(remaining),
                      "remaining_own_gpu_processes": len(og), "tmux_killed": tmux_killed}, ensure_ascii=False)); return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
