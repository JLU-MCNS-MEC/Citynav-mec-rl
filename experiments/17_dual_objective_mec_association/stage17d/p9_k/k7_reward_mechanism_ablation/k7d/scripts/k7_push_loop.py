#!/usr/bin/env python3
"""Persistent git push retry loop (independent of Claude/session). Never force pushes.
Serializes with k7_publish via git_publish.lock to avoid concurrent uploads."""
import fcntl, json, subprocess, time
from datetime import datetime
from pathlib import Path
REPO = "/home/zhangty/workspaces/Citynav-mec-rl"
BRANCH = "exp/citynav-mec-fixed50m-topdown"
LOGD = Path("/data/citynav_mec/logs/p9_k7d")
STATUS = LOGD / "git_push_status.json"
LOCK = LOGD / "git_publish.lock"


def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run(cmd, timeout=50):
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout)


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    while True:
        fail = False
        try:
            ahead = run(["git", "rev-list", "--count", f"origin/{BRANCH}..HEAD"], timeout=20)
            cnt = int(ahead.stdout.strip() or 0) if ahead.returncode == 0 else 0
            if cnt > 0:
                lf = open(LOCK, "w")
                try:
                    fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lf.close(); time.sleep(20); continue
                try:
                    head = run(["git", "rev-parse", "HEAD"], timeout=10).stdout.strip()
                    try:
                        p = run(["git", "-c", "http.version=HTTP/1.1",
                                 "-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=20",
                                 "push", "origin", f"HEAD:{BRANCH}"], timeout=180)
                        ok = p.returncode == 0
                        err = (p.stderr or p.stdout)[-400:] if not ok else None
                    except subprocess.TimeoutExpired:
                        ok = False; err = "push timeout 180s"
                    remote = None
                    if ok:
                        try:
                            ls = run(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"], timeout=60)
                            if ls.returncode == 0 and ls.stdout.strip():
                                remote = ls.stdout.split()[0]
                                ok = (remote == head)
                            else:
                                ok = False; err = "ls-remote failed"
                        except subprocess.TimeoutExpired:
                            ok = False; err = "ls-remote timeout"
                    with open(LOGD / "push_loop.log", "a") as f:
                        f.write(f"[{nowstr()}] ahead={cnt} head={head[:12]} push_ok={ok} remote={(remote or '')[:12]} err={err}\n")
                    st = {}
                    try: st = json.loads(STATUS.read_text())
                    except Exception: pass
                    if ok:
                        st.update({"last_success": True, "last_success_time": nowstr(),
                                   "last_success_commit": head, "remote_commit": remote,
                                   "last_error": None})
                    else:
                        st.update({"last_success": False, "last_error": err,
                                   "attempted_commit": head})
                        fail = True
                    STATUS.write_text(json.dumps(st, indent=1))
                finally:
                    fcntl.flock(lf, fcntl.LOCK_UN); lf.close()
        except Exception as e:
            with open(LOGD / "push_loop.log", "a") as f:
                f.write(f"[{nowstr()}] loop error {e}\n")
            fail = True
        time.sleep(120 if fail else 40)


if __name__ == "__main__":
    main()
