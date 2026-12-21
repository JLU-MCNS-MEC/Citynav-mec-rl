#!/usr/bin/env python3
"""Non-force GitHub push retry daemon for dqn_comparison commits."""
from __future__ import annotations
import fcntl, json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dqn_common as dc
LOGD = dc.LOGD; REPO = dc.REPO; LOCK_P = LOGD / "push.lock"
BRANCH = "exp/citynav-mec-fixed50m-topdown"
STATUS_P = LOGD / "git_push_status.json"


def ls_remote():
    rc, out, err = dc.git_out(["ls-remote", "origin", f"refs/heads/{BRANCH}"], timeout=45)
    if rc == 0 and out.strip(): return out.split()[0], ""
    return None, err


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    lockf = open(LOCK_P, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another dqn_push_daemon holds lock", flush=True); return 3
    while True:
        if (LOGD / "STOP_PUSH_DAEMON").exists():
            break
        head = dc.git_head()
        st = {"last_attempt_time": dc.now_bjt(), "last_attempt_epoch": time.time(), "branch": BRANCH,
              "attempted_commit": head, "last_success": False}
        try:
            r = subprocess.run(["git", "-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=0",
                                "-c", "http.lowSpeedTime=999999", "-c", "http.postBuffer=524288000",
                                "push", "origin", f"HEAD:{BRANCH}"], cwd=str(REPO),
                               capture_output=True, text=True, timeout=180)
            if r.returncode == 0:
                remote, err = ls_remote()
                st.update({"last_success": True, "last_success_time": dc.now_bjt(),
                           "last_success_commit": remote or head, "remote_commit": remote,
                           "last_error": None})
            else:
                remote, err = ls_remote()
                st.update({"remote_commit": remote, "last_error": ((r.stderr or r.stdout) or "")[-400:]})
                # preserve previous success info
                old = {}
                try: old = json.loads(STATUS_P.read_text())
                except Exception: pass
                if old.get("last_success_commit"):
                    st["last_success"] = old.get("last_success"); st["last_success_time"] = old.get("last_success_time")
                    st["last_success_commit"] = old.get("last_success_commit")
        except Exception as e:
            st["last_error"] = f"{type(e).__name__}: {e}"
            old = {}
            try: old = json.loads(STATUS_P.read_text())
            except Exception: pass
            if old.get("last_success_commit"):
                st["last_success"] = old.get("last_success"); st["last_success_time"] = old.get("last_success_time")
                st["last_success_commit"] = old.get("last_success_commit")
        dc.atomic_json(STATUS_P, st)
        time.sleep(15)


if __name__ == "__main__":
    raise SystemExit(main())
