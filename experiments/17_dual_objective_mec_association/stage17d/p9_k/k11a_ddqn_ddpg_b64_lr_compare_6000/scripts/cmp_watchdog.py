#!/usr/bin/env python3
"""Persistent independent 5-minute watchdog for K11-A-DDQN-DDPG-B64-LR-Compare-6000."""
from __future__ import annotations
import fcntl, json, math, os, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import bb_common as bc
OPS=bc.OPS; LOGS=bc.LOGS; STATE_P=OPS/"watchdog_state.json"; HB_P=OPS/"watchdog_heartbeat.json"; PID_P=OPS/"watchdog.pid"; LOCK_P=OPS/"watchdog.lock"
REC_LOG=LOGS/"RECOVERY_LOG.md"; ANOM=LOGS/"watchdog_anomalies.jsonl"; INTERVAL=300

def log(msg):
    line=f"{bc.now_bjt()} {msg}"
    try:
        with open(LOGS/"watchdog.log","a",encoding="utf-8") as f: f.write(line+"\n")
    except Exception: pass
    print(line,flush=True)

def rec(msg):
    try:
        with open(REC_LOG,"a",encoding="utf-8") as f: f.write(f"- {bc.now_bjt()} WATCHDOG {msg}\n")
    except Exception: pass
    log(msg)

def tail_text(p,n=200,chunk=1024*512):
    p=Path(p)
    if not p.exists(): return ""
    try:
        size=p.stat().st_size
        with open(p,'rb') as f:
            f.seek(max(0,size-chunk)); data=f.read()
        return data.decode('utf-8','replace').splitlines()[-n:][-1] if False else "\n".join(data.decode('utf-8','replace').splitlines()[-n:])
    except Exception: return ""

def current_segment(path):
    txt=tail_text(path,400,1024*1024)
    idx=txt.rfind("LAUNCH ")
    return txt[txt.rfind("=====",0,idx):] if idx!=-1 else txt

def read_tail_rows(path,n=100,chunk=4*1024*1024):
    p=Path(path)
    if not p.exists(): return []
    try:
        size=p.stat().st_size
        with open(p,'rb') as f:
            f.seek(max(0,size-chunk)); data=f.read()
        rows=[]
        for ln in data.decode('utf-8','replace').splitlines()[-n:]:
            if ln.strip():
                try: rows.append(json.loads(ln))
                except Exception: pass
        return rows
    except Exception: return []

def own_procs():
    out=[]
    for p in Path("/proc").iterdir():
        if not p.name.isdigit(): continue
        try:
            if p.stat().st_uid!=os.getuid(): continue
            raw=(p/"cmdline").read_bytes().decode("utf-8","replace").replace("\x00"," ").strip()
            if "bb_train.py" in raw and str(bc.ROOT/"scripts"/"bb_train.py") in raw:
                toks=raw.split(); tid=None
                for i,t in enumerate(toks):
                    if t=="--task-id" and i+1<len(toks): tid=toks[i+1]
                out.append({"pid":int(p.name),"tid":tid,"cmd":raw})
        except Exception: pass
    return out

def ensure_dirs():
    for d in (OPS,LOGS,bc.DATA,bc.PLOTS,bc.SRC,bc.REPORTS,bc.AUDIT,bc.MONITOR,bc.FINAL): d.mkdir(parents=True,exist_ok=True)

def run_check(state_prev):
    checks=[]; fails=0
    def put(cid,ok,detail):
        nonlocal fails
        checks.append({"id":cid,"pass":bool(ok),"detail":str(detail)})
        if not ok: fails+=1
    ops=bc.read_json(OPS/"state.json",{}) or {}
    ops_pid=ops.get("ops_pid"); hb=bc.read_json(OPS/"ops_heartbeat.json",{}) or {}
    ops_alive=bc.pid_alive(ops_pid,"cmp_ops.py")
    put("01_ops_process_alive",ops_alive,f"pid={ops_pid} alive={ops_alive} status={ops.get('status')}")
    hb_age=time.time()-float(hb.get("epoch",0) or 0)
    put("02_ops_heartbeat_fresh",hb_age<=300,f"age={hb_age:.0f}s")
    # duplicate training
    procs=own_procs(); bytid={}
    for p in procs: bytid.setdefault(p["tid"],[]).append(p["pid"])
    dups={k:v for k,v in bytid.items() if len(v)>1}
    put("03_no_duplicate_training",not dups,f"procs={ {k:len(v) for k,v in bytid.items()} } dups={dups}")
    # task checks
    alive_bad=[]; stall=[]; errs=[]; lrbad=[]; nanbad=[]; ckbad=[]
    snap=bc.gpu_snapshot(); free={int(g['index']):g.get('mem_free_mib') for g in snap.get('gpus',[])}
    for t in bc.TASKS:
        tid=t['id']; d=ops.get("tasks",{}).get(tid,{}); st=d.get('status'); rd=Path(t['run_dir']); hp=rd/'history.jsonl'
        if st=='running':
            pid=d.get('pid'); alive=bc.pid_alive(pid)
            matches=any(p['pid']==pid and p['tid']==tid for p in procs)
            if not alive or not matches: alive_bad.append(f"{tid}: pid={pid} alive={alive} match={matches}")
            rows=read_tail_rows(hp,80)
            if hp.exists():
                age=time.time()-hp.stat().st_mtime
                if age>1200 and not (rd/'DONE').exists(): stall.append(f"{tid}: history mtime age={age:.0f}s")
            else: stall.append(f"{tid}: history missing")
            # progress delta
            cnt=bc.count_lines(hp) if hp.exists() else 0
            prev_rows=(state_prev.get("task_rows") or {}).get(tid)
            if prev_rows is not None and cnt<=int(prev_rows) and st=='running' and not (rd/'DONE').exists():
                # check if mtime older than 10min is enough; avoid false positive within first check
                if hp.exists() and time.time()-hp.stat().st_mtime>600: stall.append(f"{tid}: rows no increase ({prev_rows}->{cnt})")
            # current log segment errors
            seg=current_segment(LOGS/f"{tid}_{t['label'].replace('-','_')}_train.log")
            for pat in ("CUDA out of memory","Traceback (most recent call last)","NUMERIC_FAILURE","BATCH_FAILURE","LR_FAILURE"):
                if pat in seg: errs.append(f"{tid}: current log contains {pat}")
            for r in rows[-30:]:
                ep=r.get('episode'); lr=r.get('learning_rate')
                try: lrv=float(lr)
                except Exception: lrv=None
                if lrv is None or abs(lrv-float(t['fixed_lr']))>1e-15: lrbad.append(f"{tid} ep{ep}: lr={lr} expected={t['fixed_lr']}")
                if r.get('lr_check_ok') is False: lrbad.append(f"{tid} ep{ep}: lr_check_ok false")
                bs=r.get('batch_size'); absz=r.get('actual_batch_size')
                if bs is not None and int(bs)!=64: lrbad.append(f"{tid} ep{ep}: batch={bs}")
                if absz is not None and int(absz)!=64: lrbad.append(f"{tid} ep{ep}: actual_batch={absz}")
                for k in ('episode_reward','reward','q_value','target_q','td_error','learning_rate'):
                    v=r.get(k)
                    if isinstance(v,float) and not math.isfinite(v): nanbad.append(f"{tid} ep{ep} {k}")
            # checkpoint cadence
            lc=rd/'last.pt'; launch_ts=float(d.get('last_launch_epoch') or 0)
            if rows and (rd/'DONE').exists() is False:
                if not lc.exists():
                    if time.time()-launch_ts>900: ckbad.append(f"{tid}: last.pt missing")
                elif time.time()-lc.stat().st_mtime>1800 and time.time()-launch_ts>1800:
                    ckbad.append(f"{tid}: last.pt older than 1800s")
        elif st in ('recover','blocked_error'):
            errs.append(f"{tid}: status={st} last_error={d.get('last_error')}")
    put("04_training_processes_match",not alive_bad,f"bad={alive_bad}")
    put("05_training_history_progress",not stall,f"stalled={stall}")
    put("06_training_no_errors",not errs,f"errors={errs[:5]}")
    put("07_lr_batch_expected",not lrbad,f"bad={lrbad[:5]}")
    put("08_no_nan_or_invalid",not nanbad,f"bad={nanbad[:5]}")
    put("09_checkpoint_cadence",not ckbad,f"bad={ckbad[:5]}")
    # report freshness
    rp=bc.MONITOR/"latest.md"; rs=bc.read_json(bc.MONITOR/"report_state.json",{}) or {}
    age=time.time()-float(rs.get("epoch",0) or 0) if rs else 1e9
    req=["【K11-A-DDQN-DDPG-B64-LR-Compare-6000 实验进展】","北京时间","一、GPU资源","二、四组训练进度","三、此前实验","四、阶段、计划","五、预计完成时间","六、异常与修复"]
    txt=rp.read_text(errors="replace") if rp.exists() else ""
    put("10_report_exists_fresh",rp.exists() and age<=2700,f"exists={rp.exists()} age={age:.0f}s threshold=2700")
    put("11_report_sections",all(s in txt for s in req),f"missing={[s for s in req if s not in txt]}")
    # GPU snapshot
    put("12_gpu_snapshot",snap.get("error") is None and len(snap.get('gpus',[]))>=1,f"gpus={[(g['index'],g.get('mem_free_mib')) for g in snap.get('gpus',[])]}")
    # disk/mem
    try:
        stv=os.statvfs(str(bc.ROOT)); free_gb=stv.f_bavail*stv.f_frsize/1e9
    except Exception: free_gb=-1
    mem_avail=None
    try:
        for ln in Path('/proc/meminfo').read_text().splitlines():
            if ln.startswith('MemAvailable:'): mem_avail=float(ln.split()[1])/1024/1024
    except Exception: pass
    put("13_disk_memory",free_gb>=5 and (mem_avail or 0)>=2,f"disk_free_gb={free_gb:.1f} mem_avail_gb={mem_avail}")
    # prior experiments present read-only
    base_ok=Path('/data/citynav_mec/runs/p9_k/k11a_baseline_final/ops/state.json').exists()
    bb_ok=Path('/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr5e5/ops/state.json').exists()
    put("14_prior_experiments_present",base_ok and bb_ok,f"baseline_state={base_ok} previous_bb_state={bb_ok}")
    # recovery log exists
    put("15_recovery_log_exists",REC_LOG.exists() and REC_LOG.stat().st_size>0,str(REC_LOG))
    # repair actions
    actions=[]
    if not ops_alive and not (OPS/"STOP_OPS").exists():
        try:
            lp=open(LOGS/"ops_console.log","a")
            p=subprocess.Popen([bc.PY,"-I",str(bc.ROOT/"scripts"/"cmp_ops.py"),"--interval","45"],cwd=str(bc.ROOT),stdout=lp,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            actions.append(f"restarted ops pid={p.pid}"); rec(f"restarted own ops pid={p.pid} (was dead)")
        except Exception as e: actions.append(f"ops restart failed {e}")
    if (not rp.exists()) or age>2700:
        try:
            r=subprocess.run([bc.PY,"-I",str(bc.ROOT/"scripts"/"cmp_state.py"),"--report","--trigger","watchdog_repair"],cwd=str(bc.ROOT),capture_output=True,text=True,timeout=120)
            actions.append(f"report repair rc={r.returncode}"); rec(f"report freshness repair rc={r.returncode} old_age={age:.0f}s")
        except Exception as e: actions.append(f"report repair failed {e}")
    state={"time":bc.now_bjt(),"epoch":time.time(),"pid":os.getpid(),"full_checks":int(state_prev.get("full_checks",0))+1,
           "n_checks":len(checks),"n_failed":fails,"checks":{c["id"]:c for c in checks},"actions":actions,
           "task_rows":{t['id']:(bc.count_lines(Path(t['run_dir'])/'history.jsonl') if (Path(t['run_dir'])/'history.jsonl').exists() else 0) for t in bc.TASKS}}
    if fails:
        try:
            with open(ANOM,"a",encoding="utf-8") as f: f.write(json.dumps({"time":state["time"],"fails":[c for c in checks if not c["pass"]],"actions":actions},ensure_ascii=False)+"\n")
        except Exception: pass
    return state

def main():
    ensure_dirs(); lf=open(LOCK_P,"w"); fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    PID_P.write_text(str(os.getpid())+"\n")
    prev=bc.read_json(STATE_P,{}) or {}
    log(f"CMP WATCHDOG START pid={os.getpid()}")
    while True:
        try:
            if (OPS/"STOP_WATCHDOG").exists():
                log("STOP_WATCHDOG flag detected; exiting"); break
            st=run_check(prev); bc.write_json_atomic(STATE_P,st)
            bc.write_json_atomic(HB_P,{"time":bc.now_bjt(),"epoch":time.time(),"pid":os.getpid(),"status":"running","last_full_check_epoch":st["epoch"]})
            prev=st; log(f"CHECK n_failed={st['n_failed']} actions={st['actions']}" + ("" if not st['n_failed'] else f" fails={[c['id'] for c in st['checks'].values() if not c['pass']]}"))
        except Exception as e:
            log(f"WATCHDOG ERROR {type(e).__name__}: {e}")
        time.sleep(INTERVAL)

if __name__=="__main__": main()
