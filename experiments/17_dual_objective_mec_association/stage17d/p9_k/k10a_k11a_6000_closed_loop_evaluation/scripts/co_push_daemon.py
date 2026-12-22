#!/usr/bin/env python3
"""Staged non-force GitHub commit/push daemon + 30-min progress sync.
Only touches paths inside this new experiment directory; never stages or
overwrites unrelated worktree changes, never force-pushes."""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from co_common import *  # noqa: E402,F403
import co_state as st  # noqa: E402

REPO = Path(CONFIG["repo_root"])
REL = str(ROOT.relative_to(REPO))
BRANCH = "exp/citynav-mec-fixed50m-topdown"
OPS = st.OPS_DIR
LOCK_P = OPS / "push_daemon.lock"
PID_P = OPS / "push_daemon.pid"
HB_P = OPS / "push_daemon_heartbeat.json"
STATUS_P = OPS / "git_push_status.json"
LOG_P = OPS / "git_push_daemon.log"
STOP_FLAG = OPS / "STOP_PUSH_DAEMON"
PROGRESS_INTERVAL = 1800.0
REPO_SLUG = "JLU-MCNS-MEC/Citynav-mec-rl"


def now():
    return now_bjt()


def git(args, timeout=300):
    try:
        r = subprocess.run(["git"] + args, cwd=str(REPO), capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout, r.stderr
    except Exception as e:
        return 1, "", f"{type(e).__name__}: {e}"


def head_sha():
    rc, out, _ = git(["rev-parse", "HEAD"], 30)
    return out.strip() if rc == 0 else None


def remote_sha():
    rc, out, err = git(["ls-remote", "origin", f"refs/heads/{BRANCH}"], 60)
    if rc == 0 and out.strip():
        return out.split()[0], ""
    return None, err


def load_status():
    if STATUS_P.exists():
        try:
            return json.loads(STATUS_P.read_text())
        except Exception:
            pass
    return {"branch": BRANCH, "synced_stages": [], "stage_commits": {}, "progress_commits": [],
            "last_success": False, "last_error": None}


def save_status(s):
    st.write_json_atomic(STATUS_P, s)


def stage_defs():
    return {
        1: {
            "name": "stage1: historical code audit, algorithm/checkpoint inventory, unified C1 rule, scheduler/evaluator scripts",
            "ready": lambda: (ROOT / "final_status/STAGE1_READY").exists(),
            "paths": [
                "configs", "scripts", "tests",
                "data/checkpoint_inventory.csv", "data/checkpoint_inventory.json",
                "data/historical_dev300_metrics.csv", "data/historical_valseen_audit.csv",
                "data/historical_c1_rule_check.csv", "data/quality_provenance.json",
                "data/historical_audit_summary.json",
                "reports/ALGORITHM_MAPPING_AND_C1_RULE.md", "reports/HISTORICAL_REUSE_AUDIT.md",
                "reports/QUALITY_PROVENANCE.md",
                "STATUS.md", "progress.json", "reports/PROGRESS_REPORT_LATEST.md",
            ],
        },
        2: {
            "name": "stage2: Dev-300 seven-DRL C1 re-screening results (154 candidates, all episodes <=6000)",
            "ready": lambda: (ROOT / "final_status/STAGE2_READY").exists(),
            "paths": [
                "data/dev300_all_candidates.csv", "data/c1_selected_checkpoints.csv",
                "data/c1_selected_checkpoints.json", "data/dev300_c1_rerescreen_summary.md",
                "dev300", "reports/DEV300_C1_RERESCREEN_REPORT.md", "manifests/STAGE2_MANIFEST.json",
            ],
        },
        3: {
            "name": "stage3: RAGA-F1 full Val-Seen + historical fixed-policy recomputed metrics",
            "ready": lambda: (ROOT / "final_status/STAGE3_READY").exists(),
            "paths": [
                "data/fixed_policy_recomputed_metrics.csv",
                "data/fixed_policy_recomputed_metrics.json",
                "fixed_policies", "reports/FIXED_POLICIES_REPORT.md",
                "manifests/STAGE3_MANIFEST.json",
            ],
        },
        4: {
            "name": "stage4: K10-A seven-DRL full Val-Seen 2498 closed-loop results",
            "ready": lambda: (ROOT / "final_status/STAGE4_READY").exists(),
            "paths": [
                "data/K10A_7DRL_VAL_SEEN_METRICS.csv", "val_seen/K10-A",
                "reports/STAGE4_K10A_VALSEEN_REPORT.md", "manifests/STAGE4_MANIFEST.json",
            ],
        },
        5: {
            "name": "stage5: K11-A seven-DRL full Val-Seen 2498 closed-loop results",
            "ready": lambda: (ROOT / "final_status/STAGE5_READY").exists(),
            "paths": [
                "data/K11A_7DRL_VAL_SEEN_METRICS.csv", "val_seen/K11-A",
                "reports/STAGE5_K11A_VALSEEN_REPORT.md", "manifests/STAGE5_MANIFEST.json",
            ],
        },
        6: {
            "name": "stage6: comprehensive metrics, statistical analysis, seven figures, Chinese final report, completion manifest",
            "ready": lambda: (ROOT / "final_status/STAGE6_READY").exists(),
            "paths": [
                "configs", "scripts", "tests", "data", "plots", "reports", "val_seen",
                "fixed_policies", "dev300", "manifests", "diagnostics", "final_status",
                "K10A_K11A_6000_CLOSED_LOOP_FINAL_REPORT.md", "K10A_K11A_6000_COMPLETION_MANIFEST.json",
                "STATUS.md", "progress.json",
            ],
        },
    }


def _existing_under_root(relpaths):
    out = []
    for rp in relpaths:
        p = ROOT / rp
        if p.exists():
            out.append(str((Path(REL) / rp)))
    return out


def _verify_remote(commit, key_files=(), timeout_sec=90):
    errs = []
    rsha = None
    for attempt in range(3):
        try:
            rsha, err = remote_sha()
            if rsha:
                break
            errs.append(f"ls-remote: {err}")
        except Exception as e:
            errs.append(f"ls-remote: {e}")
        time.sleep(2)
    warnings = []
    if rsha != commit:
        errs.append(f"remote sha {rsha} != {commit}")
    else:
        # GitHub API contents check for key files (best-effort, public repo)
        for rel in list(key_files)[:2]:
            try:
                url = f"https://api.github.com/repos/{REPO_SLUG}/contents/{rel}?ref={commit}"
                req = urllib.request.Request(url, headers={"User-Agent": "citynav-mec-audit"})
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    j = json.loads(resp.read().decode())
                    if not j.get("path"):
                        errs.append(f"API key file missing {rel}")
            except Exception as e:
                warnings.append(f"API check warning {rel}: {type(e).__name__}: {e}")
    return {"remote_verified": len(errs) == 0, "remote_commit": rsha,
            "checked_commit": commit, "errors": errs, "api_warnings": warnings, "checked_at": now()}


def commit_and_push(paths, message, stage_key=None, key_file=None):
    """Return (ok, info). Only stages paths inside this experiment dir."""
    # Ensure branch
    rc, out, err = git(["branch", "--show-current"], 30)
    if rc != 0 or out.strip() != BRANCH:
        return False, {"error": f"not on branch {BRANCH}: {out.strip()} {err[-200:]}"}
    existing = _existing_under_root(paths)
    if not existing:
        return False, {"error": "no existing paths to commit"}
    # Git add exact paths only
    rc, out, err = git(["add", "--"] + existing, 180)
    if rc != 0:
        return False, {"error": f"git add failed: {(err or out)[-500:]}"}
    rc, staged, err = git(["diff", "--cached", "--name-only"], 60)
    staged_files = [x.strip() for x in staged.splitlines() if x.strip()]
    # Safety: all staged files must be under our experiment dir.
    bad = [f for f in staged_files if not f.startswith(REL + "/")]
    if bad:
        # unstage only our accidentally added paths, do not touch others
        git(["restore", "--staged", "--"] + existing, 60)
        return False, {"error": f"refusing commit: staged files outside new dir: {bad[:5]}"}
    if not staged_files:
        commit = head_sha()
        rsha, _rerr = remote_sha()
        if rsha == commit and commit:
            return True, {"skipped": "already_synced", "commit": commit, "time": now(),
                          "remote_verified": True, "remote_commit": rsha}
        # retry pushing an existing local commit (e.g. previous push network failure)
        push_err = ""
        for attempt in range(3):
            rc, out, err = git(["-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=0",
                                "-c", "http.lowSpeedTime=999999", "-c", "http.postBuffer=524288000",
                                "push", "origin", f"HEAD:{BRANCH}"], 300)
            if rc == 0:
                ver = _verify_remote(commit, key_files=[key_file] if key_file else [], timeout_sec=60)
                ver.update({"pushed": True, "commit": commit, "time": now(), "stage_key": stage_key,
                            "message": message, "files_count": 0, "retry_existing_commit": True})
                return bool(ver.get("remote_verified")), ver
            push_err = ((err or out) or "")[-500:]
            time.sleep(3 + attempt * 5)
        return False, {"commit": commit, "pushed": False, "push_error": push_err,
                       "time": now(), "retrying_existing_commit": True}
    rc, out, err = git(["commit", "-m", message, "-m", "Co-Authored-By: Claude Code <noreply@anthropic.com>"], 180)
    if rc != 0:
        return False, {"error": f"git commit failed: {(err or out)[-600:]}"}
    commit = head_sha()
    push_ok = False
    push_err = ""
    for attempt in range(3):
        rc, out, err = git(["-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=0",
                            "-c", "http.lowSpeedTime=999999", "-c", "http.postBuffer=524288000",
                            "push", "origin", f"HEAD:{BRANCH}"], 300)
        if rc == 0:
            push_ok = True
            break
        push_err = ((err or out) or "")[-500:]
        time.sleep(3 + attempt * 5)
    if not push_ok:
        return False, {"commit": commit, "pushed": False, "push_error": push_err,
                       "files": staged_files, "time": now()}
    ver = _verify_remote(commit, key_files=[key_file] if key_file else [staged_files[0]], timeout_sec=60)
    ver.update({"pushed": True, "commit": commit, "files_count": len(staged_files),
                "message": message, "time": now(), "stage_key": stage_key})
    return bool(ver.get("remote_verified")), ver


def main():
    OPS.mkdir(parents=True, exist_ok=True)
    lockf = open(LOCK_P, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another push daemon holds lock", flush=True)
        return 3
    PID_P.write_text(str(os.getpid()) + "\n")
    status = load_status()
    status.setdefault("stage_commits", {})
    status.setdefault("progress_commits", [])
    status["branch"] = BRANCH
    save_status(status)
    defs = stage_defs()
    while not STOP_FLAG.exists():
        now_epoch = time.time()
        try:
            changed = False
            # stages in strict order
            next_stage = None
            for n in sorted(defs):
                key = str(n)
                if status["stage_commits"].get(key, {}).get("pushed") and \
                   status["stage_commits"][key].get("remote_verified"):
                    continue
                next_stage = n
                break
            if next_stage is not None and defs[next_stage]["ready"]():
                d = defs[next_stage]
                ok, info = commit_and_push(d["paths"], d["name"], stage_key=next_stage)
                info["stage"] = next_stage
                if info.get("commit"):
                    if ok:
                        status["stage_commits"][str(next_stage)] = info
                        if next_stage not in status["synced_stages"]:
                            status["synced_stages"].append(next_stage)
                        status["last_success"] = True
                        status["last_success_time"] = info.get("time")
                        status["last_success_commit"] = info.get("commit")
                        status["last_error"] = None
                    else:
                        status.setdefault("stage_attempts", {})[str(next_stage)] = info
                        status["last_error"] = info.get("push_error") or info.get("error") or info.get("errors")
                elif not ok:
                    status["last_error"] = info.get("error")
                changed = True
            # periodic 30-min progress sync after stage1, when no new stage was just committed
            if (next_stage is None or (next_stage is not None and not defs[next_stage]["ready"]())) and \
               status["stage_commits"].get("1", {}).get("pushed"):
                last_p = status.get("last_progress_push_epoch") or 0
                if now_epoch - float(last_p) >= PROGRESS_INTERVAL:
                    paths = ["STATUS.md", "progress.json", "reports/PROGRESS_REPORT_LATEST.md",
                             "reports/AUTO_REPORT_LATEST.md"]
                    msg = f"progress: 30-min evaluation progress sync ({now()})"
                    ok, info = commit_and_push(paths, msg, stage_key="progress",
                                               key_file=f"{REL}/STATUS.md")
                    if info.get("commit"):
                        if ok:
                            status["progress_commits"].append(info)
                            status["last_progress_push_epoch"] = now_epoch
                            status["last_success"] = True
                            status["last_success_time"] = info.get("time")
                            status["last_success_commit"] = info.get("commit")
                            status["last_error"] = None
                        else:
                            status["last_error"] = info.get("push_error") or info.get("error") or info.get("errors")
                    elif info.get("skipped") == "no staged changes":
                        status["last_progress_push_epoch"] = now_epoch
                        status["last_progress_attempt_time"] = now()
                    elif not ok and info.get("error"):
                        status["last_error"] = info.get("error")
                    status["last_progress_attempt_time"] = now()
                    changed = True
            status["last_attempt_time"] = now()
            status["last_attempt_epoch"] = now_epoch
            status["local_head"] = head_sha()
            save_status(status)
            st.write_json_atomic(HB_P, {"time": now(), "epoch": time.time(), "pid": os.getpid(),
                                        "state": "running", "next_stage": next_stage,
                                        "synced_stages": status.get("synced_stages", []),
                                        "last_error": status.get("last_error")})
        except Exception as e:
            status["last_error"] = f"{type(e).__name__}: {e}"
            save_status(status)
            try:
                st.write_json_atomic(HB_P, {"time": now(), "epoch": time.time(), "pid": os.getpid(),
                                            "state": "error", "error": str(e)})
            except Exception:
                pass
        time.sleep(10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
