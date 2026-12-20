#!/usr/bin/env python3
"""Independent K12-B watchdog process: supervises ops daemon and report staleness."""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import k12b_common as k12
ROOT = k12.K12B_ROOT; LOGD = k12.SERVER_LOG_DIR; PY = "/home/zhangty/envs/citynav-mec/bin/python"
OPS_HB = LOGD / "k12b_ops_heartbeat.json"; LAST_REPORT = LOGD / "last_report.json"; RECOVERY = LOGD / "recovery.log"
STOP = LOGD / "STOP_SERVICES"; FORCE = LOGD / "FORCE_REPORT"


def rec(msg):
    with open(RECOVERY, "a") as f: f.write(f"[{k12.now_bjt()}] WATCHDOG {msg}\n")
    print(f"[{k12.now_bjt()}] {msg}", flush=True)


def alive(pid):
    try:
        st = open(f"/proc/{int(pid)}/stat").read().split()
        return len(st) > 2 and st[2] != "Z"
    except Exception:
        return False


def cmdline(pid):
    try: return open(f"/proc/{int(pid)}/cmdline", "rb").read().replace(b"\x00", b" ").decode("utf-8", "replace")
    except Exception: return ""


def start_ops():
    logf = open(LOGD / "ops.log", "a")
    p = subprocess.Popen([PY, "-u", "-I", str(HERE / "k12b_ops.py")], cwd=str(ROOT), stdout=logf,
                         stderr=subprocess.STDOUT, start_new_session=True)
    rec(f"started k12b_ops pid={p.pid}"); return p.pid


def main():
    while True:
        if STOP.exists(): break
        now = time.time()
        # 1) supervise ops
        try:
            hb = json.loads(OPS_HB.read_text())
            age = now - float(hb.get("epoch", 0)); pid = int(hb.get("pid", 0))
            if age > 180 and not (pid and alive(pid) and "k12b_ops.py" in cmdline(pid)):
                rec(f"ops heartbeat stale {age:.0f}s pid={pid} not alive; restarting ops (training/eval processes untouched)")
                start_ops()
            elif age > 900 and pid and alive(pid) and "k12b_ops.py" in cmdline(pid):
                rec(f"ops heartbeat stale {age:.0f}s but pid {pid} alive; terminating hung ops and restarting (workers untouched)")
                try: os.kill(pid, 15); time.sleep(5)
                except Exception: pass
                if alive(pid):
                    try: os.kill(pid, 9)
                    except Exception: pass
                start_ops()
        except Exception as e:
            rec(f"ops heartbeat read fail {e}; checking processes")
            # if no ops process found, start
            try:
                r = subprocess.run(["pgrep", "-f", "k12b_ops.py"], capture_output=True, text=True, timeout=10)
                if not r.stdout.strip():
                    rec("no k12b_ops process found; starting"); start_ops()
            except Exception: pass
        # 2) report staleness -> force report through ops flag
        try:
            if LAST_REPORT.exists():
                lr = json.loads(LAST_REPORT.read_text()); age = now - float(lr.get("epoch", 0))
                if age > 2700:
                    rec(f"report stale {age/60:.1f}min >45min; requesting forced report regeneration; training continues")
                    FORCE.write_text(k12.now_bjt() + "\n")
            elif time.time() - os.path.getmtime(LOGD / "k12b_ops.lock") > 2700:
                FORCE.write_text(k12.now_bjt() + "\n")
        except Exception as e:
            rec(f"report check error {e}")
        time.sleep(60)


if __name__ == "__main__":
    main()
