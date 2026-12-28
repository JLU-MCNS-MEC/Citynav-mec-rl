#!/usr/bin/env python3
"""Independent 5-minute watchdog for K11-A-Baseline-Completion-TD3-Width.
Repairs own report/autopilot/ops if dead; never kills training; logs anomalies/recovery."""
from __future__ import annotations
import argparse, fcntl, json, os, subprocess, sys, time, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import bc_common as hc
LOG_P=hc.SERVER_LOG/'watchdog.log'; LOCK_P=hc.SERVER_LOG/'watchdog.lock'; STATE_P=hc.OPS/'watchdog_state.json'; ANOM_P=hc.SERVER_LOG/'watchdog_anomalies.jsonl'
TRAIN_TASKS=hc.CONFIG['training_tasks']

def log(m):
    line=f"{hc.now_bjt()} {m}"
    try:
        with open(LOG_P,'a') as f: f.write(line+'\n')
    except Exception: pass
    print(line,flush=True)

def own_procs():
    out={}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit(): continue
        try:
            if p.stat().st_uid!=os.getuid(): continue
            raw=(p/'cmdline').read_bytes().decode('utf-8','replace').replace('\x00',' ').strip()
            cwd=os.readlink(str(p/'cwd'))
        except Exception: continue
        if cwd!=str(hc.ROOT): continue
        if 'scripts/bc_ops.py' in raw: out.setdefault('ops',[]).append(int(p.name))
        elif 'scripts/bc_watchdog.py' in raw: out.setdefault('watchdog',[]).append(int(p.name))
        elif 'scripts/bc_autopilot.py' in raw: out.setdefault('autopilot',[]).append(int(p.name))
        elif any(x in raw for x in ('scripts/bc_td3_train.py','scripts/bc_sac_train.py','scripts/bc_dqn_train.py')): out.setdefault('train',[]).append(int(p.name))
        elif 'scripts/bc_eval_worker.py' in raw or 'pe_eval_worker.py' in raw: out.setdefault('eval',[]).append(int(p.name))
    return out

def tail_errors(path):
    try:
        txt=Path(path).read_text(errors='replace')[-30000:]
    except Exception: return []
    return [pat for pat in ('Traceback (most recent call last)','CUDA out of memory','non-finite update','NUMERIC_FAILURE','RuntimeError:') if pat in txt]

def add_recovery(line):
    try:
        p=hc.ROOT/'RECOVERY_LOG.md'
        txt=p.read_text() if p.exists() else '# Recovery Log\n\n'
        p.write_text(txt+f"- {hc.now_bjt()} {line}\n")
    except Exception: pass

def check(st_prev):
    checks={}; anomalies=[]; actions=[]; procs=own_procs()
    ops=hc.read_json(hc.OPS/'state.json',{}) or {}
    hb=hc.read_json(hc.OPS/'heartbeat.json',{}) or {}
    checks['ops_alive']={'pass':bool(procs.get('ops')),'detail':f"pids={procs.get('ops')} hb_age={time.time()-float(hb.get('epoch',0) or 0):.1f}s"}
    if not procs.get('ops'):
        anomalies.append('ops_not_running')
        try:
            lf=open(hc.SERVER_LOG/'ops_console.log','a'); p=subprocess.Popen([hc.PY,'-I',str(hc.ROOT/'scripts/bc_ops.py'),'--interval','45'],cwd=str(hc.ROOT),stdout=lf,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True); lf.close()
            actions.append(f'restarted_ops pid={p.pid}'); add_recovery(f'restarted own ops pid={p.pid}')
        except Exception as e: anomalies.append(f'ops_restart_failed:{e}')
    # report freshness 45min
    rs=hc.read_json(hc.MONITOR/'report_state.json',{}) or {}
    rage=time.time()-float(rs.get('epoch',0) or 0) if rs else 1e9
    checks['report_fresh_45min']={'pass':rage<=2700,'detail':f'age={rage:.1f}s last={rs.get("time")}'}
    if rage>2700:
        anomalies.append(f'report_stale_{rage:.0f}s')
        try:
            r=subprocess.run([hc.PY,'-I',str(hc.ROOT/'scripts/bc_state.py'),'--report','--trigger','watchdog_report_repair'],cwd=str(hc.ROOT),capture_output=True,text=True,timeout=120)
            actions.append(f'report_repair_rc={r.returncode}'); add_recovery(f'report stale repaired rc={r.returncode}')
        except Exception as e: anomalies.append(f'report_repair_failed:{e}')
    # autopilot
    ahb=hc.read_json(hc.OPS/'autopilot_heartbeat.json',{}) or {}
    aage=time.time()-float(ahb.get('epoch',0) or 0) if ahb else None
    aut_alive=bool(procs.get('autopilot'))
    checks['autopilot_alive']={'pass':aut_alive,'detail':f"pids={procs.get('autopilot')} hb_age={aage}"}
    if not aut_alive:
        anomalies.append('autopilot_not_running')
        try:
            lf=open(hc.SERVER_LOG/'autopilot_console.log','a'); p=subprocess.Popen([hc.PY,'-I',str(hc.ROOT/'scripts/bc_autopilot.py'),'--interval','120'],cwd=str(hc.ROOT),stdout=lf,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True); lf.close()
            actions.append(f'restarted_autopilot pid={p.pid}'); add_recovery(f'restarted own autopilot pid={p.pid}')
        except Exception as e: anomalies.append(f'autopilot_restart_failed:{e}')
    # per training
    job_checks={}; jobs=ops.get('jobs',{}) or {}
    for t in TRAIN_TASKS:
        tid=t['id']; rd=Path(t['run_dir']); rows=hc.count_lines(rd/'history.jsonl') if (rd/'history.jsonl').exists() else 0
        done=bool((rd/'DONE').exists() and rows>=int(t['episodes']))
        prev=(st_prev.get('job_progress',{}) or {}).get(tid,{}) or {}
        lrows=int(prev.get('rows',rows)); ltime=float(prev.get('time',time.time()))
        stall=bool((not done) and rows==lrows and (time.time()-ltime)>600)
        errs=tail_errors(hc.SERVER_LOG/f'{tid}.log')
        if not done and not any(any(x in (hc.proc_cmdline(pid)) for x in ('bc_td3_train.py','bc_sac_train.py','bc_dqn_train.py')) for pid in procs.get('train',[])):
            anomalies.append(f'{tid}_training_process_missing')
        if errs: anomalies.append(f'{tid}_log_error_{errs}')
        if stall: anomalies.append(f'{tid}_no_progress_gt600s_rows={rows}')
        job_checks[tid]={'rows':rows,'done':done,'errors':errs,'stall_600s':stall,
                         'log_age_sec':(time.time()-(hc.SERVER_LOG/f'{tid}.log').stat().st_mtime if (hc.SERVER_LOG/f'{tid}.log').exists() else None)}
    checks['training']={'pass':True,'detail':job_checks}
    # eval errors
    eval_errs=[]
    for logp in sorted(hc.SERVER_LOG.glob('*_dev300_ep*.log'))+sorted(hc.SERVER_LOG.glob('*_val_seen_ep*.log')):
        e=tail_errors(logp)
        if e: eval_errs.append((logp.name,e))
    if eval_errs: anomalies.append(f'eval_log_errors:{eval_errs[:3]}')
    checks['eval_logs']={'pass':len(eval_errs)==0,'detail':eval_errs[:3]}
    # gpu/disk
    snap=hc.gpu_snapshot()
    gpus=[{'index':g.get('index'),'util':g.get('util_pct'),'free_mib':g.get('mem_free_mib'),'temp':g.get('temp_c')} for g in snap.get('gpus',[])]
    checks['gpu']={'pass':all((g.get('mem_free_mib') or 0)>200 for g in snap.get('gpus',[])),'detail':gpus}
    try:
        st=os.statvfs('/data'); free_gb=st.f_bavail*st.f_frsize/1e9
    except Exception: free_gb=None
    checks['disk']={'pass':bool(free_gb is None or free_gb>20),'detail':f'data_free_gb={free_gb}'}
    failed=[k for k,v in checks.items() if isinstance(v,dict) and not v.get('pass')]
    out={'time':hc.now_bjt(),'epoch':time.time(),'pid':os.getpid(),'checks':checks,'failed':failed,'n_failed':len(failed),
         'anomalies':anomalies,'actions':actions,'job_progress':{k:{'rows':v['rows'],'time':time.time()} for k,v in job_checks.items()}}
    hc.write_json_atomic(STATE_P,out); hc.write_json_atomic(hc.OPS/'watchdog_heartbeat.json',{'time':hc.now_bjt(),'epoch':time.time(),'pid':os.getpid(),'n_failed':len(failed),'failed':failed})
    if anomalies or actions:
        with open(ANOM_P,'a') as f: f.write(json.dumps({'time':hc.now_bjt(),'anomalies':anomalies,'actions':actions},ensure_ascii=False)+'\n')
    log(f"CHECK n_failed={len(failed)} failed={failed} anomalies={anomalies} actions={actions}")
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--interval',type=int,default=300); ap.add_argument('--once',action='store_true'); args=ap.parse_args()
    hc.ensure_dirs(); lf=open(LOCK_P,'w')
    try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: print('ANOTHER WATCHDOG HOLDS LOCK',flush=True); return 3
    log(f"BC_WATCHDOG START pid={os.getpid()} interval={args.interval}")
    st_prev=hc.read_json(STATE_P,{}) or {}
    while True:
        try:
            if (hc.OPS/'STOP_WATCHDOG').exists(): log('STOP_WATCHDOG detected; exiting'); break
            st_prev=check(st_prev)
        except Exception as e:
            log(f'WATCHDOG EXC {type(e).__name__}: {e}\n{traceback.format_exc()[-500:]}')
        if args.once: break
        time.sleep(args.interval)
    return 0
if __name__=='__main__': sys.exit(main())
