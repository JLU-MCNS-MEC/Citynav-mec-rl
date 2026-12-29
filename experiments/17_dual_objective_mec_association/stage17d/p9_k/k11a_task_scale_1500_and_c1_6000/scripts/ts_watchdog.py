#!/usr/bin/env python3
"""Independent watchdog (5-min): checks ops/autopilot/report freshness, job errors, GPU/disk;
repairs only own scheduler/autopilot/report services; never kills healthy training/eval."""
from __future__ import annotations
import argparse,fcntl,json,os,shutil,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import ts_common as hc
OPS=hc.OPS; LOG=hc.SERVER_LOG; PY=hc.PY
def now(): return hc.now_bjt()
def log(m):
    with open(LOG/'watchdog.log','a',encoding='utf-8') as f: f.write(f'{now()} {m}\n')
def append_recovery(m):
    p=ROOT/'RECOVERY_LOG.md'
    if not p.exists(): p.write_text('# Recovery Log — K11-A Task Scale 1500x4 + C1 6000\n\n',encoding='utf-8')
    with open(p,'a',encoding='utf-8') as f: f.write(f'- {now()} {m}\n')
def find_pid(marker):
    for ln in subprocess.run(['ps','-eo','pid,args'],capture_output=True,text=True).stdout.splitlines()[1:]:
        parts=ln.strip().split(None,1)
        if len(parts)==2 and marker in parts[1] and str(ROOT) not in parts[1] and 'ts_watchdog.py' not in parts[1]:
            try: return int(parts[0])
            except Exception: pass
    return None
def own_service_pid(script):
    for ln in subprocess.run(['ps','-eo','pid,args'],capture_output=True,text=True).stdout.splitlines()[1:]:
        parts=ln.strip().split(None,1)
        if len(parts)==2 and script in parts[1] and 'python' in parts[1]:
            try: return int(parts[0])
            except Exception: pass
    return None
def spawn_ops():
    env=dict(os.environ); env['S17C_THREADS']=env.get('S17C_THREADS','4')
    with open(LOG/'ops_console.log','a') as lf: p=subprocess.Popen([PY,'-I',str(ROOT/'scripts/ts_ops.py'),'--interval','8'],cwd=str(ROOT),stdout=lf,stderr=subprocess.STDOUT,start_new_session=True)
    return p.pid
def spawn_autopilot():
    with open(LOG/'autopilot_console.log','a') as lf: p=subprocess.Popen([PY,'-I',str(ROOT/'scripts/ts_autopilot.py'),'--interval','120'],cwd=str(ROOT),stdout=lf,stderr=subprocess.STDOUT,start_new_session=True)
    return p.pid
def run_report(trigger='watchdog_repair'):
    r=subprocess.run([PY,'-I',str(ROOT/'scripts/ts_state.py'),'--report','--trigger',trigger],cwd=str(ROOT),capture_output=True,text=True,timeout=120)
    return r.returncode==0
def main_loop(interval=300):
    hc.ensure_dirs(); lockf=open(OPS/'watchdog.lock','w')
    try: fcntl.flock(lockf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: print('ANOTHER WATCHDOG'); return 3
    wd_path=OPS/'watchdog_state.json'; prev=hc.read_json(wd_path,{}) or {}; prog_prev=prev.get('job_progress',{})
    log(f'WATCHDOG_START pid={os.getpid()}')
    while True:
        if (OPS/'STOP_OPS').exists(): break
        anomalies=[]; repairs=[]; fixes=0
        # 1 ops alive
        ops_pid=own_service_pid('scripts/ts_ops.py')
        if not ops_pid:
            new=spawn_ops(); repairs.append(f'ops_restarted pid={new}'); fixes+=1; append_recovery(f'ops missing -> restarted pid={new}')
        # 2 autopilot alive
        autopilot_enabled=not (OPS/'AUTOPILOT_DISABLED').exists()
        ap_pid=own_service_pid('scripts/ts_autopilot.py')
        if autopilot_enabled and not ap_pid and (ROOT/'scripts/ts_autopilot.py').exists():
            new=spawn_autopilot(); repairs.append(f'autopilot_restarted pid={new}'); fixes+=1; append_recovery(f'autopilot missing -> restarted pid={new}')
        # 3 report freshness >45min
        rp=hc.MONITOR/'latest.md'; rs=hc.read_json(hc.MONITOR/'report_state.json',{}) or {}
        age=time.time()-float(rs.get('epoch',0)) if rs else None
        if (not rp.exists()) or (age is not None and age>2700):
            ok=run_report(); repairs.append(f'report_refreshed rc_ok={ok}');
            if ok: fixes+=1; append_recovery(f'report stale ({age if age is None else round(age)}s) -> refreshed')
            else: anomalies.append('report_refresh_failed')
        # 3b B128 closed-loop pipeline heartbeat (runs inside existing autopilot; repair only service if stale)
        cl_root=ROOT.parent/'k11a_batch128_ablation/b128_closed_loop'
        cl_hb=Path('/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/b128_closed_loop/ops/pipeline_heartbeat.json')
        cl_done=cl_root/'final_status/CLOSED_LOOP_COMPLETE.json'
        if cl_root.exists() and not cl_done.exists() and ap_pid:
            hb=hc.read_json(cl_hb,{}) or {}; hb_age=time.time()-float(hb.get('epoch',0)) if hb else None
            if hb_age is None or hb_age>600:
                try:
                    r=subprocess.run([PY,'-I',str(cl_root/'scripts/b128cl_pipeline.py'),'--once'],cwd=str(cl_root),capture_output=True,text=True,timeout=900)
                    repairs.append(f'b128cl_pipeline_repaired rc={r.returncode}'); fixes+=1; append_recovery(f'B128 closed-loop pipeline heartbeat stale ({None if hb_age is None else round(hb_age)}s) -> rerun pipeline --once rc={r.returncode}')
                except Exception as e:
                    anomalies.append(f'b128cl_pipeline_repair_failed:{type(e).__name__}')
        # 4 job logs scan for errors since last check
        errs=[]; jobs=hc.read_json(OPS/'ops_state.json',{}).get('jobs',{})
        jobdir=LOG/'jobs'
        if jobdir.exists():
            for lf in sorted(jobdir.glob('*.log')):
                try:
                    sz=lf.stat().st_size; mtime=lf.stat().st_mtime
                    if time.time()-mtime>3600: continue
                    with open(lf,'rb') as f:
                        f.seek(max(0,sz-20000)); txt=f.read().decode('utf-8','replace')
                    for key in ['Traceback (most recent call last)','CUDA out of memory','OutOfMemoryError','NaN detected','nan detected','Killed','Segmentation fault']:
                        if key in txt: errs.append(f'{lf.name}:{key}')
                except Exception: pass
        # 5 progress tracking
        job_prog={}; stuck=[]
        for jid,ent in jobs.items():
            if ent.get('status')!='RUNNING': continue
            out=Path(ent.get('out') or '')
            if ent.get('kind') in ('train','b128_train'):
                h=out/'history.jsonl'; cnt=hc.count_lines(h)
                pval=cnt
            else:
                jp=out/'journal.jsonl'; cnt=hc.count_lines(jp)
                pval=cnt
            job_prog[jid]=pval
            old=prog_prev.get(jid)
            if old is not None and pval<=old and (time.time()-float(ent.get('updated_epoch',time.time()))) > 2700:
                stuck.append(jid)
        # 6 disk/gpu
        du=shutil.disk_usage('/data'); disk_gb=du.free/1e9
        if disk_gb<100: anomalies.append(f'disk_free_low:{disk_gb:.1f}GB')
        try:
            g=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=20).stdout.strip().splitlines()
        except Exception: g=[]
        n_failed=len(set(errs))+len(anomalies)+len(stuck)
        state={'time':now(),'epoch':time.time(),'pid':os.getpid(),'interval':interval,'ops_pid':ops_pid,'autopilot_pid':ap_pid,'n_failed':n_failed,
               'report_age_sec':age,'anomalies':sorted(set(errs))[:20]+anomalies,'stuck_jobs':stuck,'repairs':repairs,'recovery_count':int(prev.get('recovery_count',0))+fixes,
               'job_progress':job_prog,'gpu':g,'disk_free_gb':disk_gb}
        hc.write_json_atomic(wd_path,state); hc.write_json_atomic(hc.MONITOR/'watchdog_state.json',state)
        hc.write_json_atomic(OPS/'watchdog_heartbeat.json',{'time':now(),'epoch':time.time(),'pid':os.getpid()})
        log(f'WATCHDOG_CHECK n_failed={n_failed} ops={ops_pid} autopilot={ap_pid} report_age={None if age is None else round(age)} errs={len(errs)} anomalies={anomalies} repairs={repairs}')
        if (OPS/'PIPELINE_DONE.json').exists(): log('PIPELINE_DONE detected'); break
        prev=state; prog_prev=job_prog
        time.sleep(interval)
    return 0
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--interval',type=int,default=300); args=ap.parse_args(); sys.exit(main_loop(args.interval))
