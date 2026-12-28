#!/usr/bin/env python3
"""Independent 3-GPU dynamic scheduler for K11-A-Baseline-Completion-TD3-Width.
Adopts already-running own training/eval processes (no duplicate launch), never
touches other users/experiments, runs four trainings + Dev-300 C1 + Val-Seen
jobs with per-GPU concurrency and real nvidia-smi memory checks.
"""
from __future__ import annotations
import argparse, fcntl, json, os, shlex, subprocess, sys, time, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import bc_common as hc

STATE_P=hc.OPS/'state.json'; HB_P=hc.OPS/'heartbeat.json'; LOCK_P=hc.OPS/'ops.lock'; LOG_P=hc.SERVER_LOG/'ops.log'
TRAIN_BY_ID={t['id']:t for t in hc.CONFIG['training_tasks']}
EVAL={k:v for k,v in hc.CONFIG['eval_algorithms'].items() if k in ('ppo','ddqn','ddpg','dqn','sac')}
CANDIDATES=[int(x) for x in hc.CONFIG['eval_protocol']['candidate_episodes']]
PY=hc.PY

def log(m):
    line=f"{hc.now_bjt()} {m}"
    try:
        with open(LOG_P,'a',encoding='utf-8') as f: f.write(line+'\n')
    except Exception: pass
    print(line,flush=True)

def load_state():
    return hc.read_json(STATE_P,{}) or {'jobs':{},'status':'starting','errors':[],'updated_at':hc.now_bjt()}
def save_state(st):
    st['updated_at']=hc.now_bjt(); st['updated_epoch']=time.time()
    hc.write_json_atomic(STATE_P,st)
    hc.write_json_atomic(HB_P,{'time':hc.now_bjt(),'epoch':time.time(),'pid':os.getpid(),'status':st.get('status')})

def own_procs():
    out=[]
    myuid=os.getuid()
    for p in Path('/proc').iterdir():
        if not p.name.isdigit(): continue
        try:
            if p.stat().st_uid!=myuid: continue
            raw=(p/'cmdline').read_bytes().decode('utf-8','replace').replace('\x00',' ').strip()
            if not raw: continue
            cwd=os.readlink(str(p/'cwd'))
        except Exception: continue
        if cwd!=str(hc.ROOT): continue
        if not raw.startswith('/home/zhangty/envs/citynav-mec/bin/python'): continue
        if ' -I ' not in raw: continue
        if any(s in raw for s in ('scripts/bc_td3_train.py','scripts/bc_sac_train.py','scripts/bc_dqn_train.py','scripts/bc_eval_worker.py','scripts/bc_c1.py','pe_eval_worker.py')):
            out.append({'pid':int(p.name),'cmdline':raw,'cwd':cwd})
    return out

def parse_job(proc):
    raw=proc['cmdline']; pid=proc['pid']
    if 'scripts/bc_sac_train.py' in raw: return ('train','sac_s3_resume',None,None)
    if 'scripts/bc_dqn_train.py' in raw: return ('train','dqn',None,None)
    if 'scripts/bc_td3_train.py' in raw:
        if 'K11-A-TD3-T3-128-128-128' in raw: return ('train','td3_t3',None,None)
        if 'K11-A-TD3-T4-128-256-128' in raw: return ('train','td3_t4',None,None)
        if 'SMOKE' in raw: return ('smoke',None,None,None)
        return ('train','td3_unknown',None,None)
    if 'scripts/bc_eval_worker.py' in raw:
        import shlex
        toks=shlex.split(raw.replace('\\',''))
        def arg(name):
            return toks[toks.index(name)+1] if name in toks else None
        split=arg('--split'); algo=arg('--algorithm'); ep=arg('--episode')
        if split and algo and ep: return (split,f"{split}:{algo}:ep{ep}",algo,int(ep))
        return ('eval','eval_unknown',None,None)
    if 'pe_eval_worker.py' in raw:
        import shlex
        toks=shlex.split(raw.replace('\\',''))
        def arg(name):
            return toks[toks.index(name)+1] if name in toks else None
        split=arg('--split'); ep=arg('--episode')
        if split=='val_seen' and ep: return ('val_seen',f"val_seen:ppo:ep{ep}",'ppo',int(ep))
        return ('eval','eval_unknown',None,None)
    if 'scripts/bc_c1.py' in raw:
        return ('c1','c1',None,None)
    return ('unknown',None,None,None)

def gpu_of_pid(snap,pid):
    for a in snap.get('apps',[]):
        if a.get('pid')==pid: return a.get('gpu_index')
    return None

def train_done(t):
    rd=Path(t['run_dir']); target=int(t['episodes'])
    return bool((rd/'DONE').exists() and hc.count_lines(rd/'history.jsonl')>=target)

def train_cmd(t):
    name=t['task_name']; out=t['run_dir']; ep=str(int(t['episodes']))
    if t['id']=='sac_s3_resume':
        return [PY,'-I',str(hc.ROOT/'scripts/bc_sac_train.py'),'--variant','K11-A','--algorithm','sac','--hidden-dims','256,256,256',
                '--task-name',name,'--episodes',ep,'--seed','42','--device','cuda','--out',out,'--save-every','100',
                '--resume',t['resume_source_checkpoint'],'--schedule','4000','--batch','128','--sac-eta','0.3','--alpha-max','0.003']
    if t['id']=='dqn':
        return [PY,'-I',str(hc.ROOT/'scripts/bc_dqn_train.py'),'--variant','K11-A','--algorithm','dqn','--hidden-dims','256,256,256',
                '--task-id','dqn','--task-name',name,'--episodes',ep,'--seed','42','--device','cuda','--out',out,'--save-every','100','--schedule','4000','--batch','64']
    if t['id'] in ('td3_t3','td3_t4'):
        dims=','.join(str(x) for x in t['hidden_dims'])
        return [PY,'-I',str(hc.ROOT/'scripts/bc_td3_train.py'),'--variant','K11-A','--algorithm','td3','--hidden-dims',dims,
                '--task-name',name,'--episodes',ep,'--seed','42','--device','cuda','--out',out,'--save-every','100','--schedule','4000',
                '--batch','128','--actor-lr','1e-4','--critic-lr','1e-4']
    raise ValueError(t['id'])

def eval_job_specs():
    """Yield ready pending evaluation job specs."""
    specs=[]
    # historical/available algorithms
    for algo,meta in EVAL.items():
        sel_path=hc.SERVER_DEV300/algo/'selected.json'
        sel=hc.read_json(sel_path,{}) if sel_path.exists() else {}
        if algo!='ppo':
            # screen any available eligible checkpoint immediately (even while training continues to 6000)
            for ep in CANDIDATES:
                ck=Path(meta['checkpoint_paths'][str(ep)])
                out=hc.SERVER_DEV300/algo/f'ep{ep}'
                if (out/'DONE').exists() and hc.read_json(out/'complete.json',{}).get('audit_pass'):
                    continue
                if not ck.exists(): continue
                specs.append({'kind':'dev300','job_id':f'dev300:{algo}:ep{ep}','algo':algo,'episode':ep,'checkpoint':str(ck),
                              'checkpoint_sha256':hc.sha256_file(ck),'out':str(out),'split':'dev300'})
        if sel:
            ep=sel.get('selected_episode')
            ck_s=sel.get('checkpoint_path') or sel.get('selected_checkpoint_path')
            if ep is None or not ck_s: continue
            ep=int(ep); ck=Path(ck_s)
            vout=hc.SERVER_VAL_SEEN/algo/f'ep{ep}'
            if not ((vout/'DONE').exists() and hc.read_json(vout/'complete.json',{}).get('audit_pass')):
                specs.append({'kind':'val_seen','job_id':f'val_seen:{algo}:ep{ep}','algo':algo,'episode':ep,'checkpoint':str(ck),
                              'checkpoint_sha256':sel.get('checkpoint_sha256') or sel.get('selected_checkpoint_sha256') or hc.sha256_file(ck),'out':str(vout),'split':'val_seen'})
    return specs

def eval_cmd(spec):
    if spec['algo']=='ppo':
        return [PY,'-I','/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_e_lr5/scripts/pe_eval_worker.py',
                '--split',spec['split'],'--task','ppo_lr5_decay','--episode',str(spec['episode']),'--checkpoint',spec['checkpoint'],
                '--checkpoint-sha256',spec['checkpoint_sha256'],'--out',spec['out'],'--device','cuda','--seed','42']
    return [PY,'-I',str(hc.ROOT/'scripts/bc_eval_worker.py'),'--split',spec['split'],'--algorithm',spec['algo'],
            '--episode',str(spec['episode']),'--checkpoint',spec['checkpoint'],'--checkpoint-sha256',spec['checkpoint_sha256'],
            '--out',spec['out'],'--device','cuda','--seed','42']

def launch(cmd,gpu,logname):
    env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']=str(gpu)
    logp=hc.SERVER_LOG/logname; logp.parent.mkdir(parents=True,exist_ok=True)
    lf=open(logp,'a',encoding='utf-8')
    p=subprocess.Popen(cmd,cwd=str(hc.ROOT),env=env,stdout=lf,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    lf.close()
    return p.pid

def update_once(st):
    snap=hc.gpu_snapshot(); procs=own_procs(); now=time.time()
    # adopt
    active={}
    for pr in procs:
        kind,jid,algo,ep=parse_job(pr)
        if jid is None: continue
        active[jid]={'pid':pr['pid'],'kind':kind,'algo':algo,'episode':ep,'gpu':gpu_of_pid(snap,pr['pid']),'cmdline':pr['cmdline']}
    jobs=st.setdefault('jobs',{})
    # update running/adopt
    for jid,a in active.items():
        rec=jobs.get(jid,{})
        rec.update(a); rec['status']='running'; rec['last_seen_epoch']=time.time(); rec['last_seen']=hc.now_bjt()
        rec.setdefault('started_at',hc.now_bjt())
        jobs[jid]=rec
    # mark stale processes stopped and jobs done if markers
    for jid,rec in jobs.items():
        if rec.get('status')=='running' and jid not in active:
            rec['status']='stopped'; rec['stopped_at']=hc.now_bjt()
            if jid in TRAIN_BY_ID:
                rec['done']=train_done(TRAIN_BY_ID[jid])
            elif rec.get('kind') in ('dev300','val_seen'):
                out=Path(rec.get('out','')); rec['done']=bool((out/'DONE').exists() and hc.read_json(out/'complete.json',{}).get('audit_pass'))
            elif rec.get('kind')=='c1':
                rec['done']=True
    # counts per gpu
    own_by_gpu={0:[],1:[],2:[]}
    for jid,a in active.items():
        g=a.get('gpu')
        if g in own_by_gpu: own_by_gpu[g].append(jid)
    # 1) ensure training jobs running (fresh/adopt); do not launch if done
    for tid,t in TRAIN_BY_ID.items():
        if train_done(t):
            if tid in jobs: jobs[tid]['done']=True; jobs[tid]['status']='done'
            continue
        if tid in active: continue
        # choose GPU (max2 own per gpu; require real free memory)
        free={g.get('index'):(g.get('mem_free_mib') or 0) for g in snap.get('gpus',[])}
        pref=[0,1,2]
        chosen=None
        for g in pref:
            n=len(own_by_gpu.get(g,[]))
            if n>=2: continue
            req=12000 if n==0 else 9600
            if free.get(g,0)>=req:
                chosen=g; break
        if chosen is None:
            continue
        cmd=train_cmd(t); logname=f"{tid}.log"
        pid=launch(cmd,chosen,logname)
        rec={'kind':'train','task_id':tid,'task_name':t['task_name'],'pid':pid,'gpu':chosen,'status':'running','log':str(hc.SERVER_LOG/logname),
             'started_at':hc.now_bjt(),'last_seen_epoch':time.time(),'attempts':0,'done':False}
        jobs[tid]=rec; active[tid]={'pid':pid,'kind':'train','gpu':chosen}; own_by_gpu.setdefault(chosen,[]).append(tid)
        log(f"LAUNCH_TRAINING {tid} pid={pid} gpu={chosen}")
    # 2) launch eval jobs if resources allow (prefer GPU2; max2 own per GPU; eval mem modest)
    # refresh gpu snapshot minimally using same snap minus 1? use latest free minus estimated reservations
    free={g.get('index'):(g.get('mem_free_mib') or 0) for g in snap.get('gpus',[])}
    # account for our launches since snapshot
    for g,lst in own_by_gpu.items():
        if len(lst)>=1 and g in free:
            # existing processes already in snapshot; newly launched training not; subtract 8500 for newly launched pid not in app pids
            # safe approximate: only launch eval if free currently >= thresholds; we'll re-snapshot next loop if unsure
            pass
    # prefer GPU2 then 0/1 if free big
    specs=eval_job_specs()
    for spec in specs:
        if spec['job_id'] in active: continue
        rec=jobs.get(spec['job_id'],{})
        if rec.get('done'): continue
        free={g.get('index'):(g.get('mem_free_mib') or 0) for g in snap.get('gpus',[])}
        chosen=None
        for g in [2,0,1]:
            n=len(own_by_gpu.get(g,[]))
            if n>=2: continue
            # require enough free memory; eval worker estimated 4000 MiB first, 3000 collocate
            req=5000 if n==0 else 3500
            if free.get(g,0)>=req:
                chosen=g; break
        if chosen is None: continue
        cmd=eval_cmd(spec); logname=f"{spec['algo']}_{spec['split']}_ep{spec['episode']}.log"
        pid=launch(cmd,chosen,logname)
        rec={'kind':spec['kind'],'job_id':spec['job_id'],'algo':spec['algo'],'episode':spec['episode'],'split':spec['split'],
             'checkpoint':spec['checkpoint'],'checkpoint_sha256':spec['checkpoint_sha256'],'out':spec['out'],
             'pid':pid,'gpu':chosen,'status':'running','log':str(hc.SERVER_LOG/logname),'started_at':hc.now_bjt(),
             'last_seen_epoch':time.time(),'done':False}
        jobs[spec['job_id']]=rec; active[spec['job_id']]={'pid':pid,'kind':spec['kind'],'gpu':chosen}
        own_by_gpu.setdefault(chosen,[]).append(spec['job_id'])
        log(f"LAUNCH_EVAL {spec['job_id']} pid={pid} gpu={chosen}")
        # only update free estimate roughly; next loop reads snapshot
        if g in free: free[g]-=3000
    # status overall
    if all(train_done(t) for t in TRAIN_BY_ID.values()):
        st['status']='all_training_done'
    else:
        st['status']='running'
    st['active']=active
    st['snapshot_time']=snap.get('time'); st['gpu_snapshot']=[{k:g.get(k) for k in ('index','util_pct','mem_used_mib','mem_free_mib','temp_c')} for g in snap.get('gpus',[])]
    st['updated_at']=hc.now_bjt(); st['updated_epoch']=time.time()
    save_state(st)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--interval',type=int,default=45); ap.add_argument('--once',action='store_true'); args=ap.parse_args()
    hc.ensure_dirs(); lf=open(LOCK_P,'w')
    try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: print('ANOTHER OPS HOLDS LOCK',flush=True); return 3
    st=load_state(); st['pid']=os.getpid(); save_state(st); log(f"BC_OPS START pid={os.getpid()} interval={args.interval}")
    while True:
        try:
            if (hc.OPS/'STOP_OPS').exists(): log('STOP_OPS detected; exiting'); break
            update_once(st)
            # stop automatically when pipeline done marker
            if (hc.OPS/'PIPELINE_DONE.json').exists(): st['status']='all_done'; save_state(st); log('PIPELINE_DONE seen; ops exiting'); break
        except Exception as e:
            st.setdefault('errors',[]).append({'time':hc.now_bjt(),'error':f"{type(e).__name__}: {e}"[:500]})
            save_state(st); log(f"OPS EXC {type(e).__name__}: {e}\n{traceback.format_exc()[-600:]}")
        if args.once: break
        time.sleep(args.interval)
    return 0
if __name__=='__main__': sys.exit(main())
