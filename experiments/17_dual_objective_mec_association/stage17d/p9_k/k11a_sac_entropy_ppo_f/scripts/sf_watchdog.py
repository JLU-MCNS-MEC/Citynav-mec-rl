#!/usr/bin/env python3
"""Independent watchdog for K11-A-SAC-Entropy-PPO-F (checks every 5 min; repairs own ops/report only)."""
from __future__ import annotations
import fcntl, json, math, os, subprocess, sys, time, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import sf_common as sc
STATE_P=sc.OPS/"watchdog_state.json"; HB_P=sc.OPS/"watchdog_heartbeat.json"; LOCK_P=sc.OPS/"watchdog.lock"; PID_P=sc.OPS/"watchdog.pid"
REC_P=sc.SERVER_LOG/"RECOVERY_LOG.md"; LOG_P=sc.SERVER_LOG/"watchdog.log"; ANOM_P=sc.SERVER_LOG/"watchdog_anomalies.jsonl"
def log(msg):
    line=f"{sc.now_bjt()} {msg}"
    try:
        with open(LOG_P,"a",encoding="utf-8") as f: f.write(line+"\n")
    except Exception: pass
    print(line,flush=True)
def rec(msg):
    try:
        with open(REC_P,"a",encoding="utf-8") as f: f.write(f"- {sc.now_bjt()} SF_WATCHDOG {msg}\n")
    except Exception: pass
    log(msg)
def tail(p,n=80):
    try:
        b=Path(p).read_bytes(); return b[-200000:].decode("utf-8","replace")[-200000:]
    except Exception: return ""
def log_since_launch(p):
    t=tail(p); i=t.rfind("SF LAUNCH"); return t[t.rfind("=====",0,i):] if i!=-1 else t
def expected_lr(jid,ep):
    if jid in ("S1","S2"): return 1e-4
    frac=min((int(ep)-1)/3999.0,1.0); return 5e-4+(1e-4-5e-4)*frac
def run_report(trigger):
    r=subprocess.run([sc.PY,"-I",str(sc.ROOT/"scripts/sf_state.py"),"--report","--trigger",trigger],cwd=str(sc.ROOT),capture_output=True,text=True,timeout=120)
    return r.returncode==0,(r.stderr or r.stdout)[-300:]
def own_job_procs():
    out=[]
    for p in Path("/proc").iterdir():
        if not p.name.isdigit(): continue
        try:
            if p.stat().st_uid!=os.getuid(): continue
            raw=(p/"cmdline").read_bytes().decode("utf-8","replace").replace("\x00"," ")
            if str(sc.ROOT/"scripts") in raw and any(m in raw for m in ("sf_sac_train.py","pf_train.py","sf_eval_worker.py","sf_eval_worker_ppof.py")):
                out.append({"pid":int(p.name),"cmd":raw})
        except Exception: pass
    return out
def main():
    sc.ensure_dirs(); lf=open(LOCK_P,"w")
    try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: print("ANOTHER SF WATCHDOG HOLDS LOCK",flush=True); return 3
    PID_P.write_text(str(os.getpid())+"\n"); log(f"SF_WATCHDOG START pid={os.getpid()}")
    checks_n=0; n_fail=0
    while True:
        if (sc.OPS/"STOP_WATCHDOG").exists(): log("STOP_WATCHDOG detected; exiting"); break
        try:
            t0=time.time(); checks={}
            def put(k,ok,detail=""): checks[k]={"pass":bool(ok),"detail":str(detail),"time":sc.now_bjt()}
            ops=sc.read_json(sc.OPS/"state.json",{}) or {}; ohb=sc.read_json(sc.OPS/"ops_heartbeat.json",{}) or {}
            try: opid=int((sc.OPS/"ops.pid").read_text().strip())
            except Exception: opid=None
            ops_ok=sc.pid_alive(opid,"sf_ops.py"); stop_ops=(sc.OPS/"STOP_OPS").exists()
            oh_age=time.time()-float(ohb.get("epoch",0) or 0) if ohb else 1e9
            put("01_ops_alive",ops_ok or stop_ops,f"pid={opid} alive={ops_ok} status={ops.get('status')}")
            put("02_ops_heartbeat",(ops_ok and oh_age<=300) or stop_ops,f"age={oh_age:.0f}s")
            procs=own_job_procs(); jobs=ops.get("jobs",{}) or {}; jmap={j["id"]:j for j in __import__("sf_ops").job_specs()} if False else {}
            # duplicates by out path parsed from cmdline
            seen={}; dups=[]
            for p in procs:
                cmd=p["cmd"]; out=None; toks=cmd.split()
                for i,t in enumerate(toks):
                    if t=="--out" and i+1<len(toks): out=toks[i+1]; break
                key=out or cmd[:120]
                if key in seen: dups.append({"pid":p["pid"],"out":key})
                seen[key]=p["pid"]
            put("03_no_duplicate_own_jobs",len(dups)==0,f"procs={len(procs)} dups={dups[:5]}")
            stall=[]; errs=[]; lrbad=[]; nanbad=[]; ckbad=[]
            for jid,d in jobs.items():
                if d.get("status")!="running": continue
                pid=d.get("pid")
                if not sc.pid_alive(pid,"sf_"):
                    # eval worker marker differs; generic check
                    if not (pid and Path(f"/proc/{int(pid)}").exists() and Path(f"/proc/{int(pid)}").stat().st_uid==os.getuid()):
                        errs.append(f"{jid}: pid {pid} dead")
                out=Path(d.get("out") or "")
                # find job spec out via state job details stored? ops state doesn't store out; skip log path if unknown
                if jid in ("S1","S2","PF"):
                    rd={"S1":Path(sc.CONFIG["sac"]["tasks"][0]["run_dir"]),"S2":Path(sc.CONFIG["sac"]["tasks"][1]["run_dir"]),"PF":Path(sc.CONFIG["ppo_f"]["run_dir"])}[jid]
                    hp=rd/"history.jsonl"
                    if hp.exists():
                        age=time.time()-hp.stat().st_mtime
                        if age>600 and not (rd/"DONE").exists(): stall.append(f"{jid}: history mtime age={age:.0f}s")
                        rows=[]
                        for ln in tail(hp).splitlines()[-10:]:
                            try: rows.append(json.loads(ln))
                            except Exception: pass
                        for r in rows:
                            ep=int(r.get("episode",0)); exp=expected_lr(jid,ep); got=sc.fnum(r.get("learning_rate"))
                            if got is None or abs(got-exp)>1e-12: lrbad.append(f"{jid} ep{ep}: {got} vs {exp}")
                            for k in ("episode_reward","reward","learning_rate","q_value","td_error","critic_loss_value","actor_loss_value","gradient_norm"):
                                v=r.get(k)
                                if isinstance(v,float) and not math.isfinite(v): nanbad.append(f"{jid} ep{ep} {k}")
                        if not jid=="PF" or True:
                            last_ck=rd/"last.pt"; launch_age=time.time()-float(d.get("last_launch_epoch") or 0)
                            if not last_ck.exists():
                                if launch_age>600: ckbad.append(f"{jid}: last.pt missing")
                            elif time.time()-last_ck.stat().st_mtime>3600: ckbad.append(f"{jid}: last.pt older than3600s")
                    else: stall.append(f"{jid}: history missing")
                    # log check
                    logs=list(sc.SERVER_LOG.glob(f"{jid}_*.log"))
                    if logs:
                        txt=(triple:=log_since_launch(logs[0]))
                        for pat in ("CUDA out of memory","Traceback (most recent call last)","NUMERIC_FAILURE","non-finite","OutOfMemoryError"):
                            if pat in txt: errs.append(f"{jid}: current log contains {pat}")
                else:
                    # eval journal progress
                    jp=out/"journal.jsonl"
                    if not jp.exists(): stall.append(f"{jid}: journal missing")
                    else:
                        age=time.time()-jp.stat().st_mtime
                        if age>1800 and not (out/"DONE").exists(): stall.append(f"{jid}: journal age={age:.0f}s")
                        # check last rows finite
                        for ln in tail(jp).splitlines()[-5:]:
                            try:
                                r=json.loads(ln)
                                for k in ("reward","avg_single_step_latency_ms"):
                                    v=r.get(k)
                                    if isinstance(v,float) and not math.isfinite(v): nanbad.append(f"{jid} {k}")
                            except Exception: pass
                    logs=list(sc.SERVER_LOG.glob(f"{jid}_*.log"))
                    if logs:
                        txt=log_since_launch(logs[0])
                        for pat in ("CUDA out of memory","Traceback (most recent call last)","non-finite","OutOfMemoryError"):
                            if pat in txt: errs.append(f"{jid}: current log contains {pat}")
            put("04_training_no_stall",len(stall)==0,f"stalled={stall[:5]}")
            put("05_no_errors",len(errs)==0,f"errors={errs[:5]}")
            put("06_learning_rate_expected",len(lrbad)==0,f"bad={lrbad[:5]}")
            put("07_no_nan_inf",len(nanbad)==0,f"bad={nanbad[:5]}")
            put("08_checkpoint_cadence",len(ckbad)==0,f"bad={ckbad[:5]}")
            rp=sc.MONITOR/"latest.md"; rs=sc.read_json(sc.MONITOR/"report_state.json",{}) or {}
            r_age=time.time()-float(rs.get("epoch",0) or 0) if rs else 1e9
            put("09_report_exists",rp.exists(),str(rp)); put("10_report_fresh_45min",r_age<=2700,f"age={r_age:.0f}s")
            txt=tail(rp)
            req=["K11-A-SAC-Entropy-PPO-F","GPU资源","SAC-Entropy03","SAC-Entropy07","PPO-F","TD3","GitHub"]
            put("11_report_sections",all(k in txt for k in req),f"missing={[k for k in req if k not in txt]}")
            snap=sc.gpu_snapshot(); put("12_gpu_snapshot",snap.get("error") is None and len(snap.get("gpus",[]))>=1,f"gpus={[(g['index'],g.get('util_pct'),g.get('mem_free_mib')) for g in snap.get('gpus',[])]} own={len(procs)}")
            try:
                st=os.statvfs(str(sc.ROOT)); free_gb=st.f_bavail*st.f_frsize/1e9
                mi={ln.split(":")[0]:ln.split(":")[1].strip() for ln in Path("/proc/meminfo").read_text().splitlines() if ":" in ln}
                avail_gb=float(mi.get("MemAvailable","0 kB").split()[0])/1024/1024
            except Exception: free_gb=-1; avail_gb=-1
            put("13_disk_space",free_gb>=5.0,f"free_GB={free_gb:.1f}"); put("14_system_memory",avail_gb>=2.0,f"MemAvailable_GB={avail_gb:.1f}")
            prev=sc.read_json("/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/ops/state.json",{}) or {}
            bf=sc.read_json("/data/citynav_mec/runs/p9_k/k11a_baseline_final/ops/state.json",{}) or {}
            put("15_prior_experiments_present",bool(prev) and bool(bf),f"prev={prev.get('status')} baseline={bf.get('status')}")
            put("16_recovery_log_exists",REC_P.exists(),str(REC_P))
            nf=sum(1 for c in checks.values() if not c["pass"]); n_fail=nf; checks_n+=1
            sc.write_json_atomic(STATE_P,{"time":sc.now_bjt(),"epoch":time.time(),"pid":os.getpid(),"n_checks":len(checks),"n_failed":nf,"checks":checks,"own_job_procs":[{"pid":p["pid"],"cmd":p["cmd"][:220]} for p in procs]})
            sc.write_json_atomic(HB_P,{"time":sc.now_bjt(),"epoch":time.time(),"pid":os.getpid(),"status":"running"})
            if not ops_ok and not stop_ops:
                rec("OPS dead; restarting own sf_ops.py")
                with open(sc.SERVER_LOG/"ops_console.log","a",encoding="utf-8") as f:
                    subprocess.Popen([sc.PY,"-I",str(sc.ROOT/"scripts/sf_ops.py"),"--interval","45"],cwd=str(sc.ROOT),stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            if (not rp.exists() or r_age>2700) and (ops_ok or stop_ops):
                ok,err=run_report("watchdog_repair"); rec(f"report repaired={ok} err={err[:150]}")
            if nf:
                try:
                    with open(ANOM_P,"a",encoding="utf-8") as f: f.write(json.dumps({"time":sc.now_bjt(),"n_failed":nf,"failed":{k:v["detail"] for k,v in checks.items() if not v["pass"]}},ensure_ascii=False)+"\n")
                except Exception: pass
                log(f"CHECK FAIL n_failed={nf} "+str({k:v["detail"] for k,v in checks.items() if not v["pass"]})[:700])
        except Exception as e:
            log(f"WATCHDOG LOOP EXCEPTION {type(e).__name__}: {e}\n{traceback.format_exc()[-1000:]}")
        time.sleep(300)
    return 0
if __name__=="__main__": sys.exit(main())
