#!/usr/bin/env python3
"""Staged git commit/push helper for K7-D-Failure-Analysis (never force push).

Only stages explicitly allowed paths under k7d/failure_analysis; refuses to
commit pre-existing staged changes or anything outside this experiment.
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
BRANCH = "exp/citynav-mec-fixed50m-topdown"
PREFIX = ("experiments/17_dual_objective_mec_association/stage17d/p9_k/"
          "k7_reward_mechanism_ablation/k7d/failure_analysis")
LOGD = Path("/data/citynav_mec/logs/p9_k7d_fa")
STATUS = LOGD / "git_push_status.json"
LOCK = Path("/data/citynav_mec/logs/p9_k7d/git_publish.lock")
COAUTH = "\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"


def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run(cmd, timeout=300):
    return subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=timeout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--message", default="")
    ap.add_argument("--paths", nargs="*", default=None)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--sleep", type=int, default=20)
    ap.add_argument("--push-only", action="store_true")
    args = ap.parse_args()
    LOGD.mkdir(parents=True, exist_ok=True)
    lockf = open(LOCK, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another publish in progress")
        return 3
    try:
        try:
            status = json.loads(STATUS.read_text())
        except Exception:
            status = {}
        status.update({"last_attempt_time": nowstr(), "branch": BRANCH})
        if not args.push_only:
            st = run(["git", "diff", "--cached", "--name-only"]).stdout.strip()
            if st:
                print("ABORT pre-existing staged changes:", st[:500])
                return 4
            paths = args.paths if args.paths else [PREFIX]
            paths = [p for p in paths if (REPO / p).exists()]
            if not paths:
                print("no paths to stage")
                return 5
            r = run(["git", "add", "--"] + paths)
            if r.returncode != 0:
                print("git add failed", r.stderr[-1000:])
                return 5
            staged = [x for x in run(["git", "diff", "--cached", "--name-only"]).stdout.splitlines()
                      if x.strip()]
            bad = [x for x in staged if not (x == PREFIX or x.startswith(PREFIX + "/"))]
            if bad:
                run(["git", "reset", "--"] + staged)
                print("ABORT staged outside allowed:", bad[:10])
                return 6
            if staged:
                msg = (args.message or f"K7-D-Failure-Analysis update {nowstr()}") + COAUTH
                c = run(["git", "commit", "-m", msg])
                if c.returncode != 0:
                    print("commit failed", c.stdout[-500:], c.stderr[-500:])
                    return 7
                print("COMMITTED", run(["git", "rev-parse", "--short", "HEAD"]).stdout.strip(),
                      "files", len(staged))
            else:
                print("nothing to commit")
        head = run(["git", "rev-parse", "HEAD"]).stdout.strip()
        ok = False
        last_err = ""
        remote_sha = None
        for i in range(args.retries):
            try:
                p = run(["git", "-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=1000",
                         "-c", "http.lowSpeedTime=20", "push", "origin", f"HEAD:{BRANCH}"], timeout=180)
            except subprocess.TimeoutExpired:
                last_err = "push timeout 180s"
                time.sleep(args.sleep)
                continue
            if p.returncode == 0:
                try:
                    ls = run(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"], timeout=60)
                except subprocess.TimeoutExpired:
                    last_err = "ls-remote timeout"
                    time.sleep(args.sleep)
                    continue
                if ls.returncode == 0 and ls.stdout.strip():
                    remote_sha = ls.stdout.split()[0]
                    ok = (remote_sha == head)
                    if ok:
                        break
                    last_err = f"ls-remote mismatch {remote_sha} vs {head}"
                else:
                    last_err = "ls-remote failed"
            else:
                last_err = (p.stderr or p.stdout)[-500:]
            time.sleep(args.sleep)
        status.update({
            "last_success": ok,
            "last_success_time": nowstr() if ok else status.get("last_success_time"),
            "last_success_commit": head if ok else status.get("last_success_commit"),
            "attempted_commit": head,
            "remote_commit": remote_sha if ok else status.get("remote_commit"),
            "last_error": None if ok else last_err,
        })
        STATUS.write_text(json.dumps(status, indent=1))
        print("PUSH", "OK" if ok else "FAILED", head, remote_sha, last_err[:300])
        return 0 if ok else 8
    finally:
        fcntl.flock(lockf, fcntl.LOCK_UN)
        lockf.close()


if __name__ == "__main__":
    raise SystemExit(main())
