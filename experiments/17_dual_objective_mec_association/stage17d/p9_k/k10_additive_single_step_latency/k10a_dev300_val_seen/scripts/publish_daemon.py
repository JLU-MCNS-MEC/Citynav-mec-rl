#!/usr/bin/env python3
"""Persistent staged-publish request daemon; never force pushes and never
touches files outside this experiment directory."""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEW = HERE.parent
LOGD = Path("/data/citynav_mec/logs/p9_k10a_dev300_val_seen")
REQ_DIR = LOGD / "publish_requests"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
LOCK = LOGD / "publish_daemon.lock"
PIDF = LOGD / "publish_daemon.pid"
STATUS = NEW / "logs/publish_daemon_status.json"
STOP = LOGD / "STOP_SERVICES"


def now():
    from datetime import datetime, timezone, timedelta
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    REQ_DIR.mkdir(parents=True, exist_ok=True)
    lockf = open(LOCK, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("publish_daemon already running")
        return 3
    PIDF.write_text(str(os.getpid()))
    done_dir = REQ_DIR / "done"; done_dir.mkdir(exist_ok=True)
    fail_dir = REQ_DIR / "failed"; fail_dir.mkdir(exist_ok=True)
    hist = NEW / "logs/publish_history.jsonl"
    last_status = {"time": now(), "state": "idle", "pid": os.getpid()}
    status_p = STATUS
    status_p.parent.mkdir(parents=True, exist_ok=True)
    while True:
        if STOP.exists() and not list(REQ_DIR.glob("*.json")):
            last_status.update({"time": now(), "state": "stopped_by_marker"})
            status_p.write_text(json.dumps(last_status, indent=1) + "\n")
            break
        reqs = sorted(REQ_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)
        if not reqs:
            last_status.update({"time": now(), "state": "idle", "pid": os.getpid()})
            status_p.write_text(json.dumps(last_status, indent=1) + "\n")
            time.sleep(5)
            continue
        req_p = reqs[0]
        try:
            req = json.loads(req_p.read_text())
        except Exception as e:
            req_p.rename(fail_dir / (req_p.name + f".badjson.{int(time.time())}"))
            continue
        name = req.get("name") or req_p.stem
        msg = req.get("message", "")
        paths = req.get("paths", [])
        tag = req.get("tag", name)
        last_status.update({"time": now(), "state": "publishing", "request": name,
                            "pid": os.getpid(), "started": time.time()})
        status_p.write_text(json.dumps(last_status, indent=1) + "\n")
        cmd = [PY, "-I", str(HERE / "k10a_publish.py"), "--message", msg,
               "--tag", tag, "--retries", str(int(req.get("retries", 5))),
               "--sleep", str(int(req.get("sleep", 10)))] + ["--paths"] + [str(x) for x in paths]
        try:
            p = subprocess.run(cmd, cwd=str(NEW), capture_output=True, text=True, timeout=1200)
            out = (p.stdout or "")[-2000:] + "\n" + (p.stderr or "")[-1000:]
            rc = p.returncode
        except Exception as e:
            out = f"{type(e).__name__}: {e}"; rc = 99
        rec = {"time": now(), "name": name, "tag": tag, "rc": rc, "output_tail": out}
        with open(hist, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if rc == 0:
            req_p.rename(done_dir / f"{req_p.stem}.json")
            last_status.update({"time": now(), "state": "last_ok", "request": name, "rc": 0, "output_tail": out[-800:]})
        else:
            req_p.rename(fail_dir / f"{req_p.stem}.{int(time.time())}.json")
            last_status.update({"time": now(), "state": "last_failed", "request": name, "rc": rc, "output_tail": out[-800:]})
        status_p.write_text(json.dumps(last_status, indent=1) + "\n")
    fcntl.flock(lockf, fcntl.LOCK_UN); lockf.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
