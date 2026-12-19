#!/usr/bin/env python3
"""Staged git commit/push for K11. Never force push; only explicit paths under
the new K11 experiment directory are staged. Never touches unrelated repo files."""
from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
import time
from pathlib import Path

REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
BRANCH = "exp/citynav-mec-fixed50m-topdown"
NEW_REL = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior"
LOGD = Path("/data/citynav_mec/logs/p9_k11")
STATUS = LOGD / "git_push_status.json"
LOCK = LOGD / "git_publish.lock"
COAUTH = "\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"


def nowstr():
    from datetime import datetime, timezone, timedelta
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")


def run(cmd, timeout=300):
    return subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=timeout)


def normalize_paths(paths):
    out = []
    for p in paths:
        p = str(p).strip()
        if not p:
            continue
        pp = Path(p)
        if pp.is_absolute():
            try:
                rel = str(pp.resolve().relative_to(REPO.resolve()))
            except Exception:
                raise SystemExit(f"path outside repo: {p}")
        else:
            rel = p
            if not (rel == NEW_REL or rel.startswith(NEW_REL + "/")):
                cand = NEW_REL + "/" + rel.lstrip("/")
                if (REPO / cand).exists():
                    rel = cand
        norm = str(Path(rel))
        if not (norm == NEW_REL or norm.startswith(NEW_REL + "/")):
            raise SystemExit(f"refuse path outside K11 prefix: {rel}")
        if not (REPO / norm).exists():
            continue
        out.append(norm)
    ded = []
    for p in out:
        if p in ded:
            continue
        if any(p.startswith(d + "/") for d in ded):
            continue
        ded = [d for d in ded if not d.startswith(p + "/")]
        ded.append(p)
    return ded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--message", default="")
    ap.add_argument("--paths", nargs="*", default=[])
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--sleep", type=int, default=10)
    ap.add_argument("--push-timeout", type=int, default=150)
    ap.add_argument("--tag", default="")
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
        staged_pre = [x for x in run(["git", "diff", "--cached", "--name-only"]).stdout.splitlines() if x.strip()]
        if staged_pre:
            print("ABORT pre-existing staged changes:", staged_pre[:10])
            status["last_error"] = f"pre-existing staged changes: {staged_pre[:5]}"
            STATUS.write_text(json.dumps(status, indent=1) + "\n")
            return 4
        paths = normalize_paths(args.paths)
        if not paths:
            print("no paths to stage")
            return 5
        r = run(["git", "add", "--"] + paths, timeout=600)
        if r.returncode != 0:
            print("git add failed", r.stderr[-1500:])
            return 5
        staged = [x for x in run(["git", "diff", "--cached", "--name-only"]).stdout.splitlines() if x.strip()]
        bad = [x for x in staged if not (x == NEW_REL or x.startswith(NEW_REL + "/"))]
        if bad:
            run(["git", "reset", "--"] + staged)
            print("ABORT staged outside allowed:", bad[:10])
            return 6
        if staged:
            # guard: no large checkpoints / replay / credentials staged
            large = []
            for x in staged:
                fp = REPO / x
                if fp.suffix in (".pt", ".pth", ".ckpt") or "replay" in fp.name.lower() and fp.stat().st_size > 5_000_000:
                    large.append(x)
                if fp.stat().st_size > 20_000_000:
                    large.append(x)
            if large:
                run(["git", "reset", "--"] + staged)
                print("ABORT large/checkpoint files:", large[:10])
                return 9
            msg = (args.message or f"K11 update {nowstr()}") + COAUTH
            c = run(["git", "commit", "-m", msg], timeout=600)
            if c.returncode != 0:
                print("commit failed", c.stdout[-1000:], c.stderr[-1000:])
                return 7
            print("COMMITTED", run(["git", "rev-parse", "--short", "HEAD"]).stdout.strip(), "files", len(staged))
        else:
            print("nothing to commit")
        head = run(["git", "rev-parse", "HEAD"]).stdout.strip()
        ok = False; last_err = ""; remote_sha = None
        for i in range(args.retries):
            try:
                p = run(["git", "-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=1000",
                         "-c", "http.lowSpeedTime=20", "push", "origin", f"HEAD:{BRANCH}"],
                        timeout=args.push_timeout)
            except subprocess.TimeoutExpired:
                last_err = f"push timeout {args.push_timeout}s"; time.sleep(args.sleep); continue
            if p.returncode == 0:
                try:
                    ls = run(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"], timeout=40)
                except subprocess.TimeoutExpired:
                    last_err = "ls-remote timeout"; time.sleep(args.sleep); continue
                if ls.returncode == 0 and ls.stdout.strip():
                    remote_sha = ls.stdout.split()[0]
                    ok = remote_sha == head
                    if ok: break
                    last_err = f"ls-remote mismatch {remote_sha} vs {head}"
                else:
                    last_err = "ls-remote failed"
            else:
                last_err = (p.stderr or p.stdout)[-600:]
            time.sleep(args.sleep)
        status.update({
            "last_success": ok,
            "last_success_time": nowstr() if ok else status.get("last_success_time"),
            "last_success_commit": head if ok else status.get("last_success_commit"),
            "attempted_commit": head,
            "remote_commit": remote_sha if ok else status.get("remote_commit"),
            "last_error": None if ok else last_err,
            "tag": args.tag or status.get("tag"),
            "staged_files": len(staged),
            "staged_file_list": staged,
        })
        STATUS.write_text(json.dumps(status, indent=1) + "\n")
        print("PUSH", "OK" if ok else "FAILED", head, remote_sha, last_err[:400])
        return 0 if ok else 8
    finally:
        fcntl.flock(lockf, fcntl.LOCK_UN)
        lockf.close()


if __name__ == "__main__":
    raise SystemExit(main())
