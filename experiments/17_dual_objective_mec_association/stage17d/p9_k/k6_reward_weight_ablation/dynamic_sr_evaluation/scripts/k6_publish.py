#!/usr/bin/env python3
"""Staged git commit/push helper for the K6 dynamic-SR study (never force push).

Only explicitly allowed K6 directories + EXPERIMENT_STATE.md are staged.
Uses flock to serialize commits; pushes with HTTP/1.1 retries and verifies remote.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
LOGD = Path("/data/citynav_mec/logs/p9_k6d")
STATUS = LOGD / "git_push_status.json"
LOCK = LOGD / "git_publish.lock"
PREFIX = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k6_reward_weight_ablation/"
ALLOWED = [
    PREFIX + "k6d_five_algorithm_training",
    PREFIX + "history_sr_diagnostics",
    PREFIX + "dynamic_sr_evaluation",
    "EXPERIMENT_STATE.md",
]
BRANCH = "exp/citynav-mec-fixed50m-topdown"


def run(cmd, cwd=REPO, timeout=300):
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)


def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--message", default="")
    ap.add_argument("--paths", nargs="*", default=None)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--sleep", type=int, default=10)
    ap.add_argument("--push-only", action="store_true")
    args = ap.parse_args()
    LOGD.mkdir(parents=True, exist_ok=True)
    lockf = open(LOCK, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another publish in progress; exit")
        return 3
    status = {"last_attempt_time": nowstr(), "branch": BRANCH}
    if not args.push_only:
        # ensure no pre-existing staged changes from other work
        st = run(["git", "diff", "--cached", "--name-only"]).stdout.strip()
        if st:
            print("ABORT: repo already has staged changes:", st.splitlines()[:5])
            status.update({"last_success": False, "last_error": "pre-existing staged changes"})
            STATUS.write_text(json.dumps(status, indent=1))
            return 4
        paths = args.paths if args.paths else ALLOWED
        # remove non-existent paths
        paths = [p for p in paths if (REPO / p).exists()]
        r = run(["git", "add", "--"] + paths)
        if r.returncode != 0:
            print("git add failed", r.stderr); return 5
        staged = [x for x in run(["git", "diff", "--cached", "--name-only"]).stdout.splitlines() if x.strip()]
        bad = [x for x in staged if not any(x == a or x.startswith(a + "/") or x == a for a in ALLOWED)]
        if bad:
            run(["git", "reset", "--"] + staged)
            print("ABORT: staged paths outside allowed:", bad[:10])
            return 6
        if not staged:
            print("nothing to commit")
        else:
            msg = args.message or f"K6 dynamic-SR study update {nowstr()}"
            msg = msg + "\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"
            c = run(["git", "commit", "-m", msg])
            if c.returncode != 0:
                print("commit failed", c.stdout[-500:], c.stderr[-500:]); return 7
            print("COMMITTED", run(["git", "rev-parse", "--short", "HEAD"]).stdout.strip(), "files", len(staged))
    head = run(["git", "rev-parse", "HEAD"]).stdout.strip()
    ok = False; last_err = ""
    remote_sha = None
    for i in range(args.retries):
        try:
            p = run(["git", "-c", "http.version=HTTP/1.1",
                     "-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=12",
                     "push", "origin", f"HEAD:{BRANCH}"], timeout=45)
        except subprocess.TimeoutExpired:
            last_err = "push timeout 45s"
            time.sleep(args.sleep)
            continue
        if p.returncode == 0:
            try:
                ls = run(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"], timeout=30)
            except subprocess.TimeoutExpired:
                ls = None
                last_err = "ls-remote timeout"
            if ls is None:
                time.sleep(args.sleep)
                continue
            if ls.returncode == 0:
                remote_sha = ls.stdout.split()[0] if ls.stdout.strip() else None
                ok = (remote_sha == head)
                if ok:
                    break
            last_err = f"ls-remote verify failed: {ls.stderr[-300:]}"
        else:
            last_err = (p.stderr or p.stdout)[-500:]
        time.sleep(args.sleep)
    status.update({
        "last_success": ok,
        "last_success_time": nowstr() if ok else status.get("last_success_time"),
        "last_success_commit": head if ok else None,
        "attempted_commit": head,
        "remote_commit": remote_sha,
        "last_error": None if ok else last_err,
    })
    STATUS.write_text(json.dumps(status, indent=1))
    print("PUSH", "OK" if ok else "FAILED", head, remote_sha, last_err[:200])
    return 0 if ok else 8


if __name__ == "__main__":
    raise SystemExit(main())
