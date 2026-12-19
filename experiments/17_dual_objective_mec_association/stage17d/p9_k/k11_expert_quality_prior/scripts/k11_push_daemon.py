#!/usr/bin/env python3
"""Autonomous GitHub push retry daemon for K11. Never force-pushes; only pushes
current HEAD to the configured branch; updates git_push_status.json."""
from __future__ import annotations
import fcntl, json, os, subprocess, time, sys
from pathlib import Path
REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
BRANCH = "exp/citynav-mec-fixed50m-topdown"
LOGD = Path("/data/citynav_mec/logs/p9_k11")
STATUS = LOGD / "git_push_status.json"
LOCK = LOGD / "git_push_daemon.lock"

def now():
    from datetime import datetime, timezone, timedelta
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")

def run(cmd, timeout=90):
    return subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=timeout)

def main():
    lockf = open(LOCK, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return 3
    last_try = 0.0
    last_head_try = None
    while True:
        try:
            if (LOGD / "STOP_PUSH_DAEMON").exists():
                break
            head = run(["git", "rev-parse", "HEAD"], 10).stdout.strip()
            try:
                st = json.loads(STATUS.read_text())
            except Exception:
                st = {}
            need = (st.get("last_success_commit") != head) or (st.get("last_success") is not True)
            # do not repeatedly retry the same head more often than every 60s
            if need and (time.time() - last_try >= 60.0 or last_head_try != head):
                last_try = time.time(); last_head_try = head
                ok = False; err = ""; remote = None
                try:
                    p = run(["git", "-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=0",
                             "-c", "http.postBuffer=524288000", "push", "origin", f"HEAD:{BRANCH}"], timeout=240)
                    if p.returncode == 0:
                        r2 = run(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"], timeout=30)
                        if r2.returncode == 0 and r2.stdout.strip():
                            remote = r2.stdout.split()[0]
                            ok = (remote == head)
                            if not ok: err = f"remote mismatch {remote} vs {head}"
                        else:
                            err = "ls-remote failed after push"
                    else:
                        err = (p.stderr or p.stdout)[-500:]
                except subprocess.TimeoutExpired as e:
                    err = f"timeout {e}"
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
                st.update({
                    "last_attempt_time": now(), "branch": BRANCH,
                    "attempted_commit": head, "last_success": bool(ok),
                    "last_success_time": now() if ok else st.get("last_success_time"),
                    "last_success_commit": head if ok else st.get("last_success_commit"),
                    "remote_commit": remote if ok else st.get("remote_commit"),
                    "last_error": None if ok else err,
                })
                STATUS.write_text(json.dumps(st, indent=1, ensure_ascii=False) + "\n")
                with open(LOGD / "push_daemon.log", "a") as f:
                    f.write(f"{now()} head={head} ok={ok} remote={remote} err={err[:200]}\n")
        except Exception as e:
            with open(LOGD / "push_daemon.log", "a") as f:
                f.write(f"{now()} daemon_exception {type(e).__name__}: {e}\n")
        time.sleep(20)

if __name__ == "__main__":
    sys.exit(main())
