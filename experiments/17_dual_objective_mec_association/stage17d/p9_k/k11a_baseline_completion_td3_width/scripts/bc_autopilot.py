#!/usr/bin/env python3
"""Independent autopilot: refresh report, trigger C1 selection when 4 candidates done,
SAC resume audit, PPO verify, and staged export/push pipeline."""
from __future__ import annotations
import argparse, fcntl, json, os, subprocess, sys, time, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import bc_common as hc
LOCK_P=hc.OPS/'autopilot.lock'; STATE_P=hc.OPS/'autopilot_state.json'; HB_P=hc.OPS/'autopilot_heartbeat.json'; LOG_P=hc.SERVER_LOG/'autopilot.log'

def log(m):
    line=f"{hc.now_bjt()} {m}"
    try:
        with open(LOG_P,'a') as f: f.write(line+'\n')
    except Exception: pass
    print(line,flush=True)

def run(script,args,timeout=1800):
    p=hc.ROOT/'scripts'/script
    if not p.exists(): return None
    try:
        r=subprocess.run([hc.PY,'-I',str(p)]+list(args),cwd=str(hc.ROOT),capture_output=True,text=True,timeout=timeout)
        return r
    except Exception as e:
        log(f'RUN_EXC {script} {e}'); return None

def save(st):
    st['updated_at']=hc.now_bjt(); st['updated_epoch']=time.time()
    hc.write_json_atomic(STATE_P,st); hc.write_json_atomic(HB_P,{'time':hc.now_bjt(),'epoch':time.time(),'pid':os.getpid(),'status':st.get('status')})

def select_ready(st):
    st.setdefault('c1_selection',{})
    for algo in ('ddqn','ddpg','dqn','sac'):
        if st['c1_selection'].get(algo,{}).get('done'): continue
        root=hc.SERVER_DEV300/algo
        all_done=all((root/f'ep{ep}'/'DONE').exists() and hc.read_json(root/f'ep{ep}'/'complete.json',{}).get('audit_pass') for ep in hc.CANDIDATES)
        if not all_done: continue
        sel=root/'selected.json'
        if sel.exists() and hc.read_json(sel,{}).get('selected_episode'):
            st['c1_selection'][algo]={'done':True,'selected_episode':hc.read_json(sel,{}).get('selected_episode')}; continue
        log(f'C1_SELECTION_START {algo}')
        r=run('bc_c1.py',['--algorithm',algo],timeout=600)
        if r is not None and r.returncode==0:
            s=hc.read_json(sel,{}) or {}
            st['c1_selection'][algo]={'done':True,'selected_episode':s.get('selected_episode')}
            log(f'C1_SELECTION_DONE {algo} selected_episode={s.get("selected_episode")}')
        else:
            log(f'C1_SELECTION_FAIL {algo} rc={getattr(r,"returncode",None)} out={(getattr(r,"stdout","") or "")[-300:]} err={(getattr(r,"stderr","") or "")[-300:]}')
    # PPO verification retry
    if not st.get('ppo_verified'):
        r=run('bc_verify_ppo.py',[],timeout=600)
        if r is not None and r.returncode==0: st['ppo_verified']=True; log('PPO_VERIFY_DONE')
    # fixed strategy verify
    if not st.get('fixed_verified'):
        r=run('bc_verify_fixed.py',[],timeout=600)
        if r is not None and r.returncode==0: st['fixed_verified']=True; log('FIXED_VERIFY_DONE')
    # SAC resume audit refresh
    run('bc_sac_resume_audit.py',[],timeout=600)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--interval',type=int,default=120); ap.add_argument('--once',action='store_true'); args=ap.parse_args()
    hc.ensure_dirs(); lf=open(LOCK_P,'w')
    try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: print('ANOTHER AUTOPILOT HOLDS LOCK',flush=True); return 3
    st=hc.read_json(STATE_P,{}) or {'status':'running','errors':[]}
    st.setdefault('errors',[]); st['status']='running'; st['pid']=os.getpid(); save(st); log(f'BC_AUTOPILOT START pid={os.getpid()}')
    while True:
        try:
            if (hc.OPS/'STOP_AUTOPILOT').exists(): log('STOP_AUTOPILOT detected; exiting'); break
            if (hc.OPS/'PIPELINE_DONE.json').exists(): st['status']='completed'; save(st); log('PIPELINE_DONE seen; autopilot exiting'); break
            # status report refresh (every loop; cheap enough reads tails)
            run('bc_state.py',['--report','--trigger','autopilot_loop'],timeout=180)
            # C1 / verification
            select_ready(st)
            # staged exports/pipeline
            if (hc.ROOT/'scripts/bc_pipeline.py').exists():
                run('bc_pipeline.py',['--once'],timeout=1800)
                ps=hc.read_json(hc.OPS/'pipeline_state.json',{}) or {}
                st['stages']={k:(v.get('status') if isinstance(v,dict) else v) for k,v in (ps.get('stages') or {}).items()}
                if ps.get('last_push'): st['last_push']=ps.get('last_push')
            st['status']='running'; save(st)
        except Exception as e:
            log(f'AUTOPILOT EXC {type(e).__name__}: {e}\n{traceback.format_exc()[-500:]}')
            st.setdefault('errors',[]).append({'time':hc.now_bjt(),'error':f'{type(e).__name__}: {e}'[:500]}); save(st)
        if args.once: break
        time.sleep(args.interval)
    return 0
if __name__=='__main__': sys.exit(main())
