#!/usr/bin/env python3
"""K12-Joint-D watchdog: every 5 min check ops/reporter/worker progress; recover own stuck/dead services; never touch others."""
from __future__ import annotations
import argparse, json, os, shutil, signal, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import d_common as dc
PYEXE="/home/zhangty/envs/citynav-mec/bin/python"
OPS_DIR=dc.SERVER_ROOT/"ops"; STATE_PATH=OPS_DIR/"ops_state.json"; DONE_P=OPS_DIR/"PIPELINE_DONE.json"; STOP=OPS_DIR/"STOP_OPS"
WATCH_STATE=OPS_DIR/"watchdog_state.json"; RECOVERY=dc.ROOT/"RECOVERY_LOG.md"; WLOG=dc.SERVER_LOG/"watchdog.log"
def log(msg):
    line=f"{dc.now_bjt()} {msg}\n"
    try:
        with open(WLOG,"a",encoding="utf-8") as f: f.write(line)
    except Exception: pass
    print(line,end="",flush=True)
def recovery(issue,action,detail=""):
    p=RECOVERY if RECOVERY.exists() else RECOVERY
    txt=f"\n## {dc.now_bjt()} — {issue}\n- Action: {action}\n- Detail: {detail}\n"
    with open(p,"a",encoding="utf-8") as f: f.write(txt)
    log(f"RECOVERY issue={issue} action={action}")
def pid_alive(pid):
    try: return bool(pid) and Path(f"/proc/{int(pid)}").exists()
    except Exception: return False
def cmdline(pid):
    try: return Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\x00",b" ").decode("utf-8","replace")
    except Exception: return ""
def restart_proc(script,logname,extra=None):
    cmd=[PYEXE,"-I",str(HERE/script)]+(extra or [])
    logp=dc.SERVER_LOG/logname; logp.parent.mkdir(parents=True,exist_ok=True)
    lf=open(logp,"a",encoding="utf-8"); lf.write(f"\n=== WATCHDOG RESTART {dc.now_bjt()} {' '.join(cmd)} ===\n"); lf.flush()
    p=subprocess.Popen(cmd,cwd=str(dc.ROOT),stdout=lf,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL); lf.close()
    return p.pid
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--interval",type=float,default=300.0); ap.add_argument("--stuck-min",type=float,default=45.0); args=ap.parse_args()
    dc.ensure_dirs(); OPS_DIR.mkdir(parents=True,exist_ok=True)
    if not RECOVERY.exists():
        RECOVERY.write_text("# K12-Joint-D RECOVERY_LOG\n\n- Initialized: "+dc.now_bjt()+"\n",encoding="utf-8")
    wpid=os.getpid(); dc.write_json_atomic(OPS_DIR/"watchdog_pid.json",{"pid":wpid,"started":dc.now_bjt()})
    log(f"WATCHDOG_START pid={wpid} interval={args.interval}s stuck={args.stuck_min}min")
    last_stuck_check={}; events=[]
    while True:
        if DONE_P.exists():
            log("PIPELINE_DONE present; watchdog final check and exit")
            dc.write_json_atomic(WATCH_STATE,{"time":dc.now_bjt(),"done":True}); return 0
        if STOP.exists():
            log("STOP_OPS present; exiting"); return 0
        st=dc.read_json(STATE_PATH,{}) or {}; jobs=st.get("jobs",{}) or {}
        issues=[]
        # ops alive?
        if not pid_alive(st.get("pid")) or "d_ops.py" not in cmdline(st.get("pid")):
            npid=restart_proc("d_ops.py","ops.log",["--interval","10"]); issues.append("ops_restarted")
            recovery("ops scheduler missing/dead",f"restarted ops pid={npid}",f"old_pid={st.get('pid')} time={dc.now_bjt()}")
        # reporter alive?
        rp=dc.read_json(OPS_DIR/"reporter_pid.json",{}) or {}
        if not (pid_alive(rp.get("pid")) and "d_reporter.py" in cmdline(rp.get("pid"))):
            npid=restart_proc("d_reporter.py","reporter.log",["--interval","1800"]); issues.append("reporter_restarted")
            recovery("reporter missing/dead",f"restarted reporter pid={npid}",f"old_pid={rp.get('pid')}")
        # workers
        now=time.time(); jobs_summary=[]
        for jid,j in jobs.items():
            if j.get("status")!="running": continue
            pid=j.get("pid"); out=Path(j["out_dir"]); jp=out/"journal.jsonl"; sp=out/"state.json"
            alive=pid_alive(pid) and "d_eval_worker.py" in cmdline(pid) and str(out) in cmdline(pid)
            rows=0
            try:
                if sp.exists(): rows=int((dc.read_json(sp,{}) or {}).get("completed_tasks",0))
            except Exception: rows=0
            mtime=jp.stat().st_mtime if jp.exists() else (out.stat().st_mtime if out.exists() else 0)
            age=(now-mtime)/60.0
            jobs_summary.append({"job_id":jid,"pid":pid,"alive":alive,"tasks":rows,"journal_age_min":round(age,2),"gpu":j.get("gpu")})
            if not alive:
                issues.append(f"{jid}_dead"); log(f"WATCHDOG_DEAD {jid} pid={pid}; ops will relaunch/resume")
                # do not kill anything; ops scan handles
            elif age>args.stuck_min:
                prev=last_stuck_check.get(jid)
                if prev is not None and prev[0]==rows and now-prev[1]>args.stuck_min*60:
                    # kill only own verified worker pid
                    try: os.kill(int(pid),signal.SIGTERM); okkill=True
                    except Exception as e: okkill=False
                    issues.append(f"{jid}_stuck_killed")
                    recovery(f"worker {jid} no progress > {args.stuck_min}min",f"sent SIGTERM to own worker pid={pid} (ops will resume from validated journal)",f"tasks={rows} journal_age_min={age:.1f} gpu={j.get('gpu')}")
                else:
                    last_stuck_check[jid]=(rows,now)
            else:
                last_stuck_check[jid]=(rows,now)
            # scan own worker log for OOM/traceback (informational)
            lp=Path(j.get("log_path",""))
            if lp.exists():
                tail=lp.read_text(encoding="utf-8",errors="replace")[-4000:]
                if "CUDA out of memory" in tail or "Traceback (most recent call last)" in tail:
                    issues.append(f"{jid}_log_error")
        # disks / gpu / memory
        try:
            dup=shutil.disk_usage(str(dc.SERVER_ROOT)); disk_free_gb=dup.free/1e9
            if disk_free_gb<20: recovery("disk free low",f"disk_free_gb={disk_free_gb:.1f}",str(dc.SERVER_ROOT))
        except Exception: disk_free_gb=None
        gpus=dc.get_gpu_snapshot(); gpu_issues=[]
        for g in gpus:
            if float(g.get("memory_free_mib",0))<1500: gpu_issues.append(f"gpu{g['index']}_low_mem")
        ws={"time":dc.now_bjt(),"pid":wpid,"ops_pid":st.get("pid"),"jobs":jobs_summary,"issues":issues,"gpu_issues":gpu_issues,
            "disk_free_gb":disk_free_gb,"memory_available":None,"events":events[-100:]}
        try:
            for ln in open('/proc/meminfo'):
                if ln.startswith('MemAvailable'): ws["memory_available"]=ln.split()[1]+" kB"; break
        except Exception: pass
        dc.write_json_atomic(WATCH_STATE,ws)
        log(f"WATCHDOG_CHECK jobs={len(jobs_summary)} issues={issues} gpu_issues={gpu_issues} disk_free_gb={disk_free_gb}")
        time.sleep(args.interval)
if __name__=="__main__": sys.exit(main())
