#!/usr/bin/env python3
"""Autonomous non-force GitHub push retry daemon for K11-A Extension."""
from __future__ import annotations
import fcntl, json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ext_common as ec
LOGD = ec.SERVER_LOG_DIR; LOGD.mkdir(parents=True, exist_ok=True)
REPO = ec.REPO; BRANCH = "exp/citynav-mec-fixed50m-topdown"
STATUS = LOGD / "git_push_status.json"; LOCK = LOGD / "ext_push_daemon.lock"
STOP = LOGD / "STOP_PUSH_DAEMON"


def now():
    return ec.now_bjt()


def run(cmd, timeout):
    try:
        return subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=timeout)
    except Exception as e:
        class R: returncode = 1; stdout = ""; stderr = str(e)
        return R()


def main():
    lockf = open(LOCK, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another push daemon holds lock", flush=True); return 3
    while True:
        if STOP.exists(): break
        head = run(["git", "rev-parse", "HEAD"], 30).stdout.strip()
        try:
            st = json.loads(STATUS.read_text())
            if st.get("last_success_commit") == head and st.get("last_success") is True:
                time.sleep(10); continue
        except Exception:
            st = {}
        p = run(["git", "-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=0",
                 "-c", "http.lowSpeedTime=999999", "-c", "http.postBuffer=524288000",
                 "push", "origin", f"HEAD:{BRANCH}"], 240)
        ok = False; remote = None; err = ""
        if p.returncode == 0:
            ls = run(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"], 45)
            if ls.returncode == 0 and ls.stdout.strip():
                remote = ls.stdout.split()[0]
                ok = remote == head
                if not ok: err = f"remote {remote} != head {head}"
            else:
                err = "ls-remote failed after push: " + (ls.stderr or "")[-200:]
        else:
            err = (p.stderr or p.stdout)[-300:]
        new = {"last_attempt_time": now(), "last_attempt_epoch": time.time(), "branch": BRANCH,
               "last_success": ok, "last_success_time": (now() if ok else st.get("last_success_time")),
               "last_success_commit": (head if ok else st.get("last_success_commit")),
               "attempted_commit": head, "remote_commit": remote, "last_error": (None if ok else err)}
        tmp = STATUS.with_name(STATUS.name + ".tmp")
        tmp.write_text(json.dumps(new, indent=2) + "\n"); os.replace(tmp, STATUS)
        with open(LOGD / "push_daemon.log", "a") as f:
            f.write(f"{now()} head={head} ok={ok} remote={remote} err={err.replace(chr(10),' ')}\n")
        time.sleep(15)


if __name__ == "__main__":
    sys.exit(main())
