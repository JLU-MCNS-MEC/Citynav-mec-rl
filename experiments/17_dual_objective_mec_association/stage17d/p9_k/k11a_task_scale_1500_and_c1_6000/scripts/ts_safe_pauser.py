#!/usr/bin/env python3
"""Safe checkpoint-boundary pause for own Route B 1500x4 training (never kill -9)."""
from __future__ import annotations
import argparse, hashlib, json, os, signal, sys, time
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import ts_common as hc
OPS=hc.OPS; LOG=hc.SERVER_LOG; PY=hc.PY
def now(): return hc.now_bjt()
def log(jid,msg):
    p=LOG/'jobs'/f'pauser_{jid.replace(":","_")}.log'; p.parent.mkdir(parents=True,exist_ok=True)
    with open(p,'a',encoding='utf-8') as f: f.write(f'{now()} {msg}\n')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def pid_alive(pid):
    try: os.kill(int(pid),0); return True
    except Exception: return False
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--job-id',required=True); ap.add_argument('--pid',type=int,required=True); ap.add_argument('--out',required=True); ap.add_argument('--timeout-min',type=float,default=30); args=ap.parse_args()
    jid=args.job_id; out=Path(args.out); pid=int(args.pid); t0=time.time()
    log(jid,f'START pid={pid} out={out} waiting checkpoint boundary')
    result={'job_id':jid,'pid':pid,'out':str(out),'requested_at':now(),'status':'WAITING','never_kill9':True}
    resdir=OPS/'pause_results'; resdir.mkdir(parents=True,exist_ok=True)
    resp=resdir/f'{jid.replace(":","_")}.json'
    def write():
        tmp=resp.with_name(resp.name+'.tmp'); tmp.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n'); os.replace(tmp,resp)
    write()
    hp=out/'history.jsonl'; lp=out/'last.pt'; sp=out/'training_state.json'
    target=None; paused_ep=None
    while time.time()-t0 < args.timeout_min*60:
        if not pid_alive(pid):
            result.update({'status':'PROCESS_EXITED_BEFORE_PAUSE','time':now()}); write(); log(jid,'process exited before safe boundary'); return 2
        try:
            st=json.loads(sp.read_text()) if sp.exists() else {}
            ep_state=int(st.get('episode',-1))
        except Exception: ep_state=-1
        try:
            with open(hp,'rb') as f: lines=f.readlines()
            rows=len(lines); last_ep=int(json.loads(lines[-1].decode()).get('episode',-1)) if lines else -1
        except Exception:
            rows=0; last_ep=-1
        if lp.exists() and ep_state>0 and ep_state%100==0 and ep_state==last_ep and rows==ep_state:
            # checkpoint was saved atomically after history row; pause at this exact boundary
            try:
                ck=torch.load(str(lp),map_location='cpu',weights_only=False)
                ck_ep=int(ck.get('episode',-1))
                req_keys=['policy','optimizers','state','rng','replay','config','hist_sr']
                missing=[k for k in req_keys if k not in ck]
                if ck_ep==ep_state and not missing:
                    target=ep_state
                    break
            except Exception as e:
                log(jid,f'checkpoint verify before signal failed: {type(e).__name__}: {e}')
        time.sleep(0.1)
    if target is None:
        result.update({'status':'TIMEOUT_NO_BOUNDARY','time':now()}); write(); log(jid,'timeout waiting boundary'); return 3
    lp_sha_before=sha(lp)
    log(jid,f'BOUNDARY ep={target} rows={rows} pid={pid} sending SIGTERM (not kill -9)')
    try: os.kill(pid,signal.SIGTERM)
    except ProcessLookupError: pass
    waited=0.0
    while time.time()-t0 < args.timeout_min*60 and pid_alive(pid) and waited<30:
        time.sleep(0.2); waited+=0.2
    alive=pid_alive(pid)
    # verify integrity
    try:
        ck=torch.load(str(lp),map_location='cpu',weights_only=False)
        ck_ep=int(ck.get('episode',-1)); cfg=ck.get('config') or {}
        req_keys=['policy','optimizers','state','rng','replay','config','hist_sr']
        missing=[k for k in req_keys if k not in ck]
        with open(hp,'rb') as f: lines=f.readlines()
        last_ep=int(json.loads(lines[-1].decode()).get('episode',-1))
        ok=(ck_ep==target and not missing and last_ep==target and len(lines)==target)
        result.update({'status':'PAUSED_FOR_PRIORITY' if ok and not alive else 'PAUSE_VERIFY_FAILED',
                       'paused_episode':target,'checkpoint_path':str(lp),'checkpoint_sha256':sha(lp),
                       'checkpoint_episode':ck_ep,'checkpoint_required_keys_missing':missing,
                       'history_rows':len(lines),'history_last_episode':last_ep,
                       'process_alive_after_sigterm':alive,'sigterm_wait_sec':round(waited,1),
                       'config_batch':cfg.get('batch'),'config_seed':cfg.get('seed'),
                       'config_hidden_dims':cfg.get('hidden_dims'),'config_lr_dqn':cfg.get('lr_dqn'),
                       'config_lr_actor':cfg.get('lr_actor'),'config_lr_critic':cfg.get('lr_critic'),
                       'task_name':ck.get('task_name'),'experiment_name':ck.get('experiment_name'),
                       'resume_supported':'--resume last.pt (strict own checkpoint)','time':now()})
    except Exception as e:
        result.update({'status':'PAUSE_VERIFY_FAILED','paused_episode':target,'error':f'{type(e).__name__}: {e}','time':now()})
    write(); log(jid,json.dumps({k:result.get(k) for k in ['status','paused_episode','checkpoint_sha256','history_rows','process_alive_after_sigterm','checkpoint_epoch']},ensure_ascii=False))
    return 0 if result['status']=='PAUSED_FOR_PRIORITY' else 4
if __name__=='__main__': sys.exit(main())
