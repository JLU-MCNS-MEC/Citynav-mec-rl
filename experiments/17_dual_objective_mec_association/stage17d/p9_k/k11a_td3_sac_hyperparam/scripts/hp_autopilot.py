#!/usr/bin/env python3
"""Independent autopilot daemon for K11-A-TD3-SAC-Hyperparam.
Maintains heartbeat, refreshes reports, and invokes staged pipeline (milestone/task final/plots/final report/pushes) when available.
Never touches other experiments/users.
"""
from __future__ import annotations
import argparse, fcntl, json, os, subprocess, sys, time, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import hp_common as hc
STATE_P=hc.OPS/"autopilot_state.json"; HB_P=hc.OPS/"autopilot_heartbeat.json"; LOCK_P=hc.OPS/"autopilot.lock"; PID_P=hc.OPS/"autopilot.pid"
LOG_P=hc.SERVER_LOG/"autopilot.log"

def log(m):
    line=f"{hc.now_bjt()} {m}"
    try:
        with open(LOG_P,"a",encoding="utf-8") as f: f.write(line+"\n")
    except Exception: pass
    print(line,flush=True)

def save(st):
    st["updated_at"]=hc.now_bjt(); st["updated_epoch"]=time.time()
    hc.write_json_atomic(STATE_P,st)
    hc.write_json_atomic(HB_P,{"time":hc.now_bjt(),"epoch":time.time(),"pid":os.getpid(),"phase":st.get("phase"),"status":st.get("status"),"last_push":st.get("last_push")})

def run_script(script,args,timeout=600):
    p=hc.ROOT/"scripts"/script
    if not p.exists(): return None
    try:
        r=subprocess.run([hc.PY,"-I",str(p)]+list(args),cwd=str(hc.ROOT),capture_output=True,text=True,timeout=timeout)
        if r.returncode!=0:
            log(f"SCRIPT_FAIL {script} rc={r.returncode} out={(r.stdout or '')[-500:]} err={(r.stderr or '')[-500:]}")
        return r
    except Exception as e:
        log(f"SCRIPT_EXC {script} {type(e).__name__}: {e}")
        return None

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--interval",type=int,default=120); args=ap.parse_args()
    hc.ensure_dirs(); lf=open(LOCK_P,"w")
    try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: print("ANOTHER AUTOPILOT HOLDS LOCK",flush=True); return 3
    PID_P.write_text(str(os.getpid())+"\n")
    st=hc.read_json(STATE_P,{}) or {}
    st.setdefault("status","running"); st.setdefault("phase","init"); st.setdefault("errors",[]); st.setdefault("stages",{})
    st["pid"]=os.getpid(); save(st)
    log(f"HP_AUTOPILOT START pid={os.getpid()}")
    while True:
        try:
            if (hc.OPS/"STOP_AUTOPILOT").exists(): log("STOP_AUTOPILOT detected; exiting"); break
            if (hc.OPS/"PIPELINE_DONE").exists():
                st["phase"]="completed"; st["status"]="completed"; save(st); log("PIPELINE_DONE seen; autopilot exiting"); break
            st["status"]="running"; save(st)
            # report refresh (fast; reads tail only)
            run_script("hp_state.py",["--report","--trigger","autopilot_loop","--json"],timeout=120)
            # staged pipeline if implemented
            p=hc.ROOT/"scripts"/"hp_pipeline.py"
            if p.exists():
                r=run_script("hp_pipeline.py",["--once"],timeout=3600)
                ps=hc.read_json(hc.OPS/"pipeline_state.json",{}) or {}
                st["stages"]={k:(v.get("status") if isinstance(v,dict) else v) for k,v in (ps.get("stages") or {}).items()}
                if ps.get("last_push"): st["last_push"]=ps.get("last_push")
                if r is not None and r.returncode==0:
                    try:
                        j=json.loads((r.stdout or "").strip().splitlines()[-1]) if (r.stdout or "").strip() else {}
                        if j.get("all_done"): st["phase"]="all_done"
                    except Exception: pass
            save(st)
        except Exception as e:
            log(f"AUTOPILOT EXC {type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}")
            st.setdefault("errors",[]).append({"time":hc.now_bjt(),"error":str(e)[:500]})
            try: save(st)
            except Exception: pass
        time.sleep(args.interval)
    return 0
if __name__=="__main__": sys.exit(main())
