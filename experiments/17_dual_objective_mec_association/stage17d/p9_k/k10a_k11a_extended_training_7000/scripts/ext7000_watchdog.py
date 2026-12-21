#!/usr/bin/env python3
"""Independent EXT7000 watchdog: every 5 min checks ops heartbeat/report freshness and
restarts only the ops scheduler if dead/hung; never kills healthy training processes."""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import ext7000_common as ec
LOGD=ec.LOGD; ROOT=ec.ROOT; PY="/home/zhangty/envs/citynav-mec/bin/python"
OPS_HB=LOGD/"ext7000_ops_heartbeat.json"; LAST_REPORT=LOGD/"last_report.json"; RECOVERY=LOGD/"recovery.log"
RECOVERY_MD=ROOT/"EXT7000_RECOVERY_LOG.md"; STOP=LOGD/"STOP_SERVICES"; FORCE=LOGD/"FORCE_REPORT"

def rec(msg):
    line=f"[{ec.now_bjt()}] WATCHDOG {msg}"
    with open(RECOVERY,"a") as f: f.write(line+"\n")
    try:
        if not RECOVERY_MD.exists():
            RECOVERY_MD.write_text("# EXT7000 自动恢复日志 / Recovery Log\n\n记录 ops/watchdog 自动检测、隔离、恢复事件；正常训练不会被无故终止。\n\n",encoding="utf-8")
        with open(RECOVERY_MD,"a",encoding="utf-8") as f: f.write(f"- {line}\n")
    except Exception: pass
    print(f"[{ec.now_bjt()}] {msg}",flush=True)

def alive(pid):
    try:
        st=open(f"/proc/{int(pid)}/stat").read().split(); return len(st)>2 and st[2]!="Z"
    except Exception: return False

def cmdline(pid):
    try: return open(f"/proc/{int(pid)}/cmdline","rb").read().replace(b"\x00",b" ").decode("utf-8","replace")
    except Exception: return ""

def start_ops():
    logf=open(LOGD/"ops.log","a")
    p=subprocess.Popen([PY,"-u","-I",str(HERE/"ext7000_ops.py")],cwd=str(ROOT),stdout=logf,stderr=subprocess.STDOUT,start_new_session=True)
    rec(f"started ext7000_ops pid={p.pid}"); return p.pid

def main():
    last_wd=0
    while True:
        if STOP.exists(): break
        now=time.time()
        try:
            hb=json.loads(OPS_HB.read_text()); age=now-float(hb.get("epoch",0)); pid=int(hb.get("pid",0))
            if age>180 and not (pid and alive(pid) and "ext7000_ops.py" in cmdline(pid)):
                rec(f"ops heartbeat stale {age:.0f}s pid={pid} not alive; restarting ops (training untouched)")
                start_ops()
            elif age>900 and pid and alive(pid) and "ext7000_ops.py" in cmdline(pid):
                rec(f"ops heartbeat stale {age:.0f}s pid={pid} alive hung; terminating/restarting ops (training untouched)")
                try: os.kill(pid,15); time.sleep(5)
                except Exception: pass
                if alive(pid):
                    try: os.kill(pid,9)
                    except Exception: pass
                start_ops()
        except Exception as e:
            try:
                r=subprocess.run(["pgrep","-f","ext7000_ops.py"],capture_output=True,text=True,timeout=10)
                if not r.stdout.strip(): rec(f"ops heartbeat read fail {e}; no ops found, starting"); start_ops()
            except Exception: pass
        try:
            if LAST_REPORT.exists():
                lr=json.loads(LAST_REPORT.read_text()); age=now-float(lr.get("epoch",0))
                if age>2700:
                    rec(f"report stale {age/60:.1f}min >45min; requesting forced report regeneration; training continues")
                    FORCE.write_text(ec.now_bjt()+"\n")
                    # immediately invoke one-shot report via ops will handle within seconds; also record independent check
            else:
                try:
                    if now-os.path.getmtime(LOGD/"ext7000_ops.lock")>2700:
                        FORCE.write_text(ec.now_bjt()+"\n"); rec("no report yet >45min; forced report requested")
                except Exception: pass
        except Exception as e: rec(f"report staleness check error {e}")
        # independent 5-min watchdog status snapshot from ops files
        if now-last_wd>=300:
            last_wd=now
            try:
                wd=json.loads((LOGD/"watchdog_status.json").read_text()) if (LOGD/"watchdog_status.json").exists() else {}
                if wd and not wd.get("all_pass", True):
                    rec(f"ops watchdog checks failed: {[c['check'] for c in wd.get('checks',[]) if not c.get('pass')]}")
            except Exception: pass
        time.sleep(60)

if __name__=="__main__": main()
