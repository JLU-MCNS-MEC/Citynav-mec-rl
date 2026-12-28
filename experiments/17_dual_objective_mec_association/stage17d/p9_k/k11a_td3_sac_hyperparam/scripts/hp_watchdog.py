#!/usr/bin/env python3
"""Independent watchdog (every 5 min) for K11-A-TD3-SAC-Hyperparam.
Never kills training; distinguishes report/monitor failure from training errors; repairs only own report/scheduler if needed.
"""
from __future__ import annotations
import argparse, fcntl, json, os, subprocess, sys, time, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import hp_common as hc
LOG_P=hc.SERVER_LOG/"watchdog.log"; STATE_P=hc.OPS/"watchdog_state.json"; HB_P=hc.OPS/"watchdog_heartbeat.json"
LOCK_P=hc.SERVER_LOG/"watchdog.lock"; ANOM_P=hc.SERVER_LOG/"watchdog_anomalies.jsonl"

def log(m):
    line=f"{hc.now_bjt()} {m}"
    try:
        with open(LOG_P,"a",encoding="utf-8") as f: f.write(line+"\n")
    except Exception: pass
    print(line,flush=True)

def own_procs():
    out={}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit(): continue
        try:
            if p.stat().st_uid!=os.getuid(): continue
            raw=(p/"cmdline").read_bytes().decode("utf-8","replace").replace("\x00"," ")
        except Exception: continue
        if "k11a_td3_sac_hyperparam" in raw:
            if "scripts/hp_td3_train.py" in raw or "scripts/hp_sac_train.py" in raw:
                for tid,t in hc.TASK_BY_ID.items():
                    if t["task_name"] in raw: out.setdefault(tid,[]).append(int(p.name))
            elif "scripts/hp_ops.py" in raw: out.setdefault("__ops__",[]).append(int(p.name))
            elif "scripts/hp_watchdog.py" in raw: out.setdefault("__watchdog__",[]).append(int(p.name))
            elif "scripts/hp_autopilot.py" in raw: out.setdefault("__autopilot__",[]).append(int(p.name))
    return out

def read_tail_lines(p,n=80):
    try:
        lines=Path(p).read_text(errors="replace").splitlines()
        return lines[-n:]
    except Exception: return []

def check_once(st_prev):
    t0=time.time(); checks={}; anomalies=[]; actions=[]
    jobs=hc.read_json(hc.OPS/"state.json",{}) or {}
    jstate=jobs.get("jobs",{}) or {}
    # ops
    hb=hc.read_json(hc.OPS/"heartbeat.json",{}) or {}
    age=time.time()-float(hb.get("epoch",0) or 0)
    ops_procs=own_procs().get("__ops__",[])
    checks["ops_alive"]={"pass":bool(ops_procs),"detail":f"ops_procs={ops_procs}, hb_age={age:.1f}s"}
    if not ops_procs:
        anomalies.append("ops_not_running")
        try:
            lf=open(hc.SERVER_LOG/"ops_console.log","a",encoding="utf-8")
            p=subprocess.Popen([hc.PY,"-I",str(hc.ROOT/"scripts/hp_ops.py"),"--interval","45"],stdout=lf,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,cwd=str(hc.ROOT),start_new_session=True)
            lf.close(); actions.append(f"restarted_ops pid={p.pid}")
            log(f"REPAIR restarted own ops pid={p.pid}")
        except Exception as e:
            anomalies.append(f"ops_restart_failed:{e}")
    # report freshness
    rp=hc.MONITOR/"latest.md"; rstate=hc.read_json(hc.MONITOR/"report_state.json",{}) or {}
    rage=time.time()-float(rstate.get("epoch",0) or 0) if rstate else 1e9
    checks["report_fresh_45min"]={"pass":bool(rage<=2700),"detail":f"age={rage:.1f}s last={rstate.get('time')}"}
    if rage>2700:
        anomalies.append(f"report_stale_{rage:.0f}s")
        try:
            r=subprocess.run([hc.PY,"-I",str(hc.ROOT/"scripts/hp_state.py"),"--report","--trigger","watchdog_report_repair"],cwd=str(hc.ROOT),capture_output=True,text=True,timeout=120)
            actions.append(f"report_repair_rc={r.returncode}")
            log(f"REPAIR report regenerated rc={r.returncode}")
        except Exception as e:
            anomalies.append(f"report_repair_failed:{e}")
    # jobs progress / errors
    procs=own_procs(); job_checks={}
    for tid,t in hc.TASK_BY_ID.items():
        rd=Path(t["run_dir"]); rows=hc.count_lines(rd/"history.jsonl") if (rd/"history.jsonl").exists() else 0
        pids=procs.get(tid,[]); j=jstate.get(tid,{}) or {}
        done=bool((rd/"DONE").exists() and rows>=int(t["episodes"]))
        prev=(st_prev.get("job_progress",{}) or {}).get(tid,{}) or {}
        last_rows=int(prev.get("rows",rows)); last_time=float(prev.get("time",time.time()))
        logp=hc.SERVER_LOG/f"{tid}_{t['task_name']}.log"
        errs=[]
        tail="\n".join(read_tail_lines(logp,120)) if logp.exists() else ""
        for pat in ("Traceback (most recent call last)","CUDA out of memory","RuntimeError: CUDA","non-finite update; diagnostic saved","NUMERIC_FAILURE"):
            if pat in tail: errs.append(pat)
        dup=len(pids)>1
        stall=False
        if j.get("status")=="running" and not done and rows==last_rows and (time.time()-last_time)>600:
            stall=True
        ckpt_age=None
        ck=list(rd.glob("*.pt"))
        if ck: ckpt_age=time.time()-max(p.stat().st_mtime for p in ck)
        status_ok=done or bool(pids) or j.get("status") in ("pending",)
        if not done and not pids and j.get("status")=="running": anomalies.append(f"{tid}_running_but_pid_missing")
        if dup: anomalies.append(f"{tid}_duplicate_pids_{pids}")
        if errs: anomalies.append(f"{tid}_log_error_{errs}")
        if stall: anomalies.append(f"{tid}_no_progress_gt600s_rows={rows}")
        job_checks[tid]={"done":done,"rows":rows,"pids":pids,"errors":errs,"duplicate":dup,"stall_600s":stall,
                         "state_status":j.get("status"),"ckpt_age_sec":ckpt_age,"log_age_sec":(time.time()-logp.stat().st_mtime if logp.exists() else None)}
    checks["jobs"]={"pass": True, "detail": job_checks}
    # autopilot
    autp=own_procs().get("__autopilot__",[])
    ahb=hc.read_json(hc.OPS/"autopilot_heartbeat.json",{}) or {}
    aage=time.time()-float(ahb.get("epoch",0) or 0) if ahb else None
    checks["autopilot_alive"]={"pass":bool(autp),"detail":f"pids={autp}, hb_age={aage}"}
    if not autp: anomalies.append("autopilot_not_running")
    # gpu / disk / mem
    snap=hc.gpu_snapshot()
    gpus=[{"index":g.get("index"),"util":g.get("util_pct"),"free_mib":g.get("mem_free_mib"),"temp":g.get("temp_c")} for g in snap.get("gpus",[])]
    checks["gpu"]={"pass":all((g.get("mem_free_mib") or 0)>500 for g in snap.get("gpus",[])),"detail":gpus}
    try:
        stv=os.statvfs("/data"); disk_free_gb=stv.f_bavail*stv.f_frsize/1e9
    except Exception: disk_free_gb=None
    checks["disk"]={"pass":bool(disk_free_gb is None or disk_free_gb>20),"detail":f"data_free_gb={disk_free_gb}"}
    checks["watchdog_alive"]={"pass":True,"detail":f"pid={os.getpid()}"}
    # report check content completeness
    try:
        rtxt=(hc.MONITOR/"latest.md").read_text(errors="replace") if (hc.MONITOR/"latest.md").exists() else ""
        checks["report_sections"]={"pass":all(x in rtxt for x in ("GPU","T1","T2","S3","S4","GitHub","异常","预计完成时间")),"detail":f"bytes={len(rtxt)}"}
    except Exception as e: checks["report_sections"]={"pass":False,"detail":str(e)}
    failed=[k for k,v in checks.items() if isinstance(v,dict) and not v.get("pass")]
    out={"time":hc.now_bjt(),"epoch":time.time(),"pid":os.getpid(),"checks":checks,"failed":failed,"n_failed":len(failed),
         "anomalies":anomalies,"actions":actions,"job_progress":{tid:{"rows":v["rows"],"time":time.time()} for tid,v in job_checks.items()}}
    hc.write_json_atomic(STATE_P,out); hc.write_json_atomic(HB_P,{"time":hc.now_bjt(),"epoch":time.time(),"pid":os.getpid(),"n_failed":len(failed),"failed":failed})
    if anomalies:
        try:
            with open(ANOM_P,"a",encoding="utf-8") as f: f.write(json.dumps({"time":hc.now_bjt(),"anomalies":anomalies,"actions":actions},ensure_ascii=False)+"\n")
        except Exception: pass
    log(f"CHECK n_failed={len(failed)} failed={failed} anomalies={anomalies} actions={actions} duration={time.time()-t0:.2f}s")
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--interval",type=int,default=int(hc.CONFIG["reporting"]["watchdog_interval_sec"])); ap.add_argument("--once",action="store_true"); args=ap.parse_args()
    hc.ensure_dirs(); lf=open(LOCK_P,"w")
    try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: print("ANOTHER WATCHDOG HOLDS LOCK",flush=True); return 3
    log(f"HP_WATCHDOG START pid={os.getpid()} interval={args.interval}")
    st_prev=hc.read_json(STATE_P,{}) or {}
    while True:
        try:
            if (hc.OPS/"STOP_WATCHDOG").exists(): log("STOP_WATCHDOG detected; exiting"); break
            st_prev=check_once(st_prev)
        except Exception as e:
            log(f"WATCHDOG EXC {type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}")
        if args.once: break
        time.sleep(args.interval)
    return 0
if __name__=="__main__": sys.exit(main())
