#!/usr/bin/env python3
"""Autopilot loop: triggers C1/Val export/extra Val jobs, fixed audit, stage exports, report refresh, Git pipeline."""
from __future__ import annotations
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import ts_common as hc
import ts_c1
OPS=hc.OPS; LOG=hc.SERVER_LOG; PY=hc.PY
ALGO_KEYS=['ppo','sac','td3','ddqn','ddpg','dqn']; LAB={'ppo':'PPO','sac':'SAC','td3':'TD3','ddqn':'DDQN','ddpg':'DDPG','dqn':'DQN'}
def now(): return hc.now_bjt()
def log(m):
    with open(LOG/'autopilot.log','a',encoding='utf-8') as f: f.write(f'{now()} {m}\n')
def run(cmd,timeout=1800):
    r=subprocess.run(cmd,cwd=str(ROOT),capture_output=True,text=True,timeout=timeout)
    return r.returncode,(r.stdout or '')[-1500:],(r.stderr or '')[-1500:]
def val_ready_for_selected(algo):
    sel=hc.read_json(hc.DEV300/f'{algo}_selected.json',{}) or {}
    if not sel: return False,'no_selection'
    ep=int(sel['selected_episode']); sha=sel['selected_checkpoint_sha256']
    out=hc.VAL_SEEN/algo/'val_seen_completeness_audit.json'
    if out.exists():
        a=hc.read_json(out,{}) or {}
        if a.get('audit_pass') and int(a.get('selected_episode',-1))==ep and a.get('checkpoint_sha256')==sha:
            return True,'already_exported'
    meta=hc.CONFIG['eval_algorithms'][algo]; ev=meta.get('existing_val_seen') or {}
    if ev.get('server_dir') and int(ev.get('episode',-1))==ep and ev.get('checkpoint_sha256')==sha:
        d=Path(ev['server_dir']); comp=hc.read_json(d/'complete.json',{}) or {}
        if (d/'DONE').exists() and comp.get('audit_pass') and comp.get('checkpoint_sha256')==sha:
            return True,'existing_reusable'
    d=hc.SERVER_VAL_SEEN/algo/f'ep{ep}'; comp=hc.read_json(d/'complete.json',{}) or {}
    if (d/'DONE').exists() and comp.get('audit_pass') and comp.get('checkpoint_sha256')==sha:
        return True,'new_complete'
    return False,'needs_new_val'
def add_extra_val(algo,ep):
    p=OPS/'extra_eval_jobs.json'; arr=hc.read_json(p,[]) or []
    jid=f'val_seen:{algo}:ep{ep}'
    if not any(x.get('job_id')==jid for x in arr):
        arr.append({'job_id':jid,'kind':'val_seen','split':'val_seen','algo':algo,'episode':int(ep),'out':str(hc.SERVER_VAL_SEEN/algo/f'ep{ep}'),
                    'priority':0,'label':f'Val-Seen {LAB[algo]} ep{ep}','added_at':now()})
        hc.write_json_atomic(p,arr)
        return True
    return False
def maybe_train_export():
    try:
        rows={tid:hc.count_lines(Path(hc.TASK_BY_ID[tid]['run_dir'])/'history.jsonl') for tid in hc.TASK_BY_ID}
        for ms in (1500,3000,4500):
            marker=ROOT/'stages'/f'route_b_ep{ms}'/'STAGE_DONE.json'
            if marker.exists(): continue
            if all(v>=ms for v in rows.values()):
                script=ROOT/'scripts/ts_train_export.py'
                if script.exists():
                    rc,out,err=run([PY,'-I',str(script),'--milestone',str(ms)],timeout=900)
                    log(f'TRAIN_EXPORT_EP{ms} rc={rc} out={out[-200:]} err={err[-200:]}')
    except Exception as e: log(f'TRAIN_EXPORT_ERR {e}')
def main_loop(interval=120):
    hc.ensure_dirs(); lockf=open(OPS/'autopilot.lock','w')
    try: fcntl.flock(lockf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: print('ANOTHER AUTOPILOT'); return 3
    log(f'AUTOPILOT_START pid={os.getpid()} interval={interval}')
    while True:
        if (OPS/'STOP_OPS').exists(): log('STOP_OPS'); break
        actions=[]
        # fixed strategies audit once
        if not (hc.AUDIT/'FIXED_STRATEGIES_REUSE_AUDIT.json').exists():
            rc,out,err=run([PY,'-I',str(ROOT/'scripts/ts_verify_fixed.py')],300); actions.append(f'fixed_audit:{rc}')
            if rc!=0: log(f'FIXED_AUDIT_FAIL {out} {err}')
        # route A per-algo C1 / val
        for algo in ALGO_KEYS:
            selp=hc.DEV300/f'{algo}_selected.json'
            if not selp.exists():
                ready=True
                for ep in [3500,4000,4500,5000,5500,6000]:
                    d,src,kind,se=ts_c1.resolve_result(algo,ep)
                    if d is None: ready=False; break
                if ready:
                    rc,out,err=run([PY,'-I',str(ROOT/'scripts/ts_c1.py'),'--algorithm',algo],1800)
                    actions.append(f'c1_{algo}:{rc}'); log(f'C1_{algo} rc={rc} out={out[-300:]} err={err[-300:]}')
                    continue
            else:
                ready,kw=val_ready_for_selected(algo)
                if ready and kw in ('existing_reusable','new_complete'):
                    rc,out,err=run([PY,'-I',str(ROOT/'scripts/ts_export_val.py'),'--algorithm',algo],1200)
                    actions.append(f'val_export_{algo}:{rc}'); log(f'VAL_EXPORT_{algo} rc={rc} out={out[-300:]} err={err[-300:]}')
                elif not ready and kw=='needs_new_val':
                    sel=hc.read_json(selp,{}) or {}; ep=int(sel.get('selected_episode'))
                    if add_extra_val(algo,ep): actions.append(f'queue_val_{algo}:ep{ep}'); log(f'QUEUE_VAL {algo} ep{ep}')
                elif ready and kw=='already_exported':
                    pass
        maybe_train_export()
        # refresh report (autopilot heartbeat keeps latest fresh; cron/session triggers provide user reports)
        rc,out,err=run([PY,'-I',str(ROOT/'scripts/ts_state.py'),'--report','--trigger','autopilot_loop'],180)
        if rc!=0: log(f'STATE_FAIL rc={rc} {out} {err}')
        # pipeline push stages (main experiment)
        if (ROOT/'scripts/ts_pipeline.py').exists():
            rc,out,err=run([PY,'-I',str(ROOT/'scripts/ts_pipeline.py'),'--once'],3000)
            if rc!=0: log(f'PIPELINE rc={rc} out={out[-400:]} err={err[-400:]}')
        # independent Batch128 experiment pipeline stages C0/C1/C2 (same autopilot service; no duplicate scheduler/watchdog)
        b_pipe=ROOT.parent/'k11a_batch128_ablation/scripts/b128_pipeline.py'
        if b_pipe.exists():
            try:
                rc,out,err=run([PY,'-I',str(b_pipe),'--once'],3600)
                if rc!=0: log(f'B128_PIPELINE rc={rc} out={out[-400:]} err={err[-400:]}')
            except Exception as e: log(f'B128_PIPELINE_EXC {type(e).__name__}: {e}')
        # independent B128 DDQN/DQN closed-loop supplement pipeline (same autopilot service; no duplicate scheduler/watchdog)
        cl_pipe=ROOT.parent/'k11a_batch128_ablation/b128_closed_loop/scripts/b128cl_pipeline.py'
        if cl_pipe.exists():
            try:
                rc,out,err=run([PY,'-I',str(cl_pipe),'--once'],3600)
                if rc!=0: log(f'B128CL_PIPELINE rc={rc} out={out[-400:]} err={err[-400:]}')
            except Exception as e: log(f'B128CL_PIPELINE_EXC {type(e).__name__}: {e}')
        state={'time':now(),'epoch':time.time(),'pid':os.getpid(),'actions':actions}
        hc.write_json_atomic(OPS/'autopilot_state.json',state); hc.write_json_atomic(OPS/'autopilot_heartbeat.json',state)
        log(f'AUTOPILOT_LOOP actions={actions}')
        if (OPS/'PIPELINE_DONE.json').exists(): log('PIPELINE_DONE detected'); break
        time.sleep(interval)
    return 0
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--interval',type=int,default=120); args=ap.parse_args(); sys.exit(main_loop(args.interval))
