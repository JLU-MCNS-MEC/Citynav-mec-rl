#!/usr/bin/env python3
"""Independent persistent 3-GPU dynamic scheduler for K11-A task-scale experiment + Route C Batch128.

Priority (supplement 2026-12-29 09:23):
  Tier 1 parallel: Route A existing C1/Dev-300/Val-Seen evaluations  AND  Route C three new Batch128 trainings.
  Tier 2: Route B 1500x4 six trainings.
  * Before all three Batch128 trainings have been started, no new Route B 1500x4 training launch is allowed.
  * Own Route B trainings may be safely paused only via checkpoint-boundary SIGTERM (never kill -9) and
    recorded as PAUSED_FOR_PRIORITY; scheduler resumes from own last.pt only when policy/resources allow.
  * Max 2 own GPU workers per GPU, max 6 total; memory safety via nvidia-smi; never touches other users.
"""
from __future__ import annotations
import argparse, fcntl, json, os, shlex, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import ts_common as hc
OPS=hc.OPS; LOG=hc.SERVER_LOG; PY=hc.PY
B_EXP=ROOT.parent/'k11a_batch128_ablation'
B_SRV=Path('/data/citynav_mec/runs/p9_k/k11a_batch128_ablation')
B_CFG=json.loads((B_EXP/'configs/config.json').read_text(encoding='utf-8'))
B_TASKS={t['id']:t for t in B_CFG['tasks']}
B_IDS=['ddqn_b128','dqn_b128','ddpg_b128']
TRAIN_IDS=['ppo_1500x4','sac_1500x4','td3_1500x4','ddqn_1500x4','ddpg_1500x4','dqn_1500x4']
TRAIN_BY_ID={t['id']:t for t in hc.CONFIG['training_tasks']}
TASKS_FILE=str(ROOT/'configs/train1500_tasks.json'); ORDERS_FILE=str(ROOT/'configs/round_orders_1500.json')
ORIG_TASKS=B_CFG['training_data']['tasks_file']; ORIG_ORDERS=B_CFG['training_data']['orders_file']
DEV300_JOBS=[('sac',5500),('sac',6000),('ddqn',5500),('ddqn',6000),('ddpg',5500),('ddpg',6000),('dqn',5500),('dqn',6000)]
VAL_SPLIT='val_seen'
MIN_FREE_FIRST=15000; MIN_FREE_SECOND=15000; SAFETY=500; OWN_MEM_EST=9000.0

def now(): return hc.now_bjt()
def log(m):
    p=LOG/'ops.log'; p.parent.mkdir(parents=True,exist_ok=True)
    with open(p,'a',encoding='utf-8') as f: f.write(f'{now()} {m}\n')

def gpu_info():
    try:
        r=subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.total,memory.free,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=20)
        out=[]
        for ln in r.stdout.strip().splitlines():
            p=[x.strip() for x in ln.split(',')]
            if len(p)>=6:
                out.append({'index':int(p[0]),'util_pct':float(p[1]),'mem_used_mib':float(p[2]),'mem_total_mib':float(p[3]),'mem_free_mib':float(p[4]),'temp_c':float(p[5])})
        return out
    except Exception: return []

def b_job(tid):
    t=B_TASKS[tid]
    return {'job_id':f'b128:{tid}','kind':'b128_train','task_id':tid,'algo':t['algorithm'],'out':t['run_dir'],
            'priority':-30+B_IDS.index(tid),'label':f"RouteC {t['label']} Batch128 training",'route':'C'}

def initial_jobs():
    jobs=[]
    # Route C Batch128 first (priority -30..-28), Route A pending evals next (priority -10..), Route B last (priority 100+)
    for tid in B_IDS:
        jobs.append(b_job(tid))
    for idx,(algo,ep) in enumerate(DEV300_JOBS):
        jobs.append({'job_id':f'dev300:{algo}:ep{ep}','kind':'dev300','algo':algo,'episode':int(ep),
                     'out':str(hc.SERVER_DEV300/algo/f'ep{ep}'),'priority':-10+idx,'label':f'Dev-300 {algo} ep{ep}','route':'A'})
    for idx,tid in enumerate(TRAIN_IDS):
        t=TRAIN_BY_ID[tid]
        jobs.append({'job_id':f'train:{tid}','kind':'train','task_id':tid,'algo':t['algorithm'],'out':t['run_dir'],
                     'priority':100+idx,'label':f"{t['label']} 1500x4 training",'route':'B'})
    return jobs

def extra_jobs():
    p=OPS/'extra_eval_jobs.json'; arr=hc.read_json(p,[]) or []
    out=[]
    for j in arr:
        if j.get('status') in ('done','cancelled'): continue
        j=dict(j); j.setdefault('priority',-5); j.setdefault('label',f"{j.get('split')} {j.get('algo')} ep{j.get('episode')}"); j.setdefault('route','A')
        out.append(j)
    return out

def b128_cmd(j,resume=False):
    tid=j['task_id']; t=B_TASKS[tid]; out=t['run_dir']; algo=t['algorithm']
    common=['--variant','K11-A','--algorithm',algo,'--hidden-dims','256,256,256','--episodes','6000','--seed','42',
            '--device','cuda','--out',out,'--save-every','100','--schedule','4000','--tasks-file',ORIG_TASKS,'--orders-file',ORIG_ORDERS]
    if algo in ('ddqn','ddpg'):
        cmd=[PY,'-I',str(B_EXP/'scripts/b128_ddqn_ddpg_train.py'),'--task-id',tid,'--batch','128']+common
    elif algo=='dqn':
        cmd=[PY,'-I',str(B_EXP/'scripts/b128_dqn_train.py'),'--task-id',tid,'--batch','128']+common
    else: raise RuntimeError(algo)
    if resume:
        last=Path(out)/'last.pt'
        if last.exists(): cmd+=['--resume',str(last)]
    return cmd

def train_cmd(j,resume=False):
    tid=j['task_id']; t=TRAIN_BY_ID[tid]; out=t['run_dir']; algo=t['algorithm']
    cmd=[PY,'-I']
    if algo=='ppo':
        cmd+=[str(ROOT/'scripts/ts_ppo_train.py'),'--task','ppo_lr5_decay','--episodes','6000','--seed','42','--device','cuda','--out',out,'--save-every','100','--schedule','4000','--ppo-rollout','2048','--tasks-file',TASKS_FILE,'--orders-file',ORDERS_FILE,'--run-tag','formal']
    elif algo=='sac':
        cmd+=[str(ROOT/'scripts/ts_sac_train.py'),'--variant','K11-A','--algorithm','sac','--hidden-dims','256,256,256','--task-name',t['task_name'],'--episodes','6000','--seed','42','--device','cuda','--out',out,'--save-every','100','--schedule','4000','--sac-eta','0.3','--alpha-max','0.003','--tasks-file',TASKS_FILE,'--orders-file',ORDERS_FILE]
    elif algo=='td3':
        cmd+=[str(ROOT/'scripts/ts_td3_train.py'),'--variant','K11-A','--algorithm','td3','--hidden-dims','256,256,256','--task-name',t['task_name'],'--episodes','6000','--seed','42','--device','cuda','--out',out,'--save-every','100','--schedule','4000','--tasks-file',TASKS_FILE,'--orders-file',ORDERS_FILE]
    elif algo in ('ddqn','ddpg'):
        cmd+=[str(ROOT/'scripts/ts_ddqn_ddpg_train.py'),'--variant','K11-A','--algorithm',algo,'--task-id',tid,'--hidden-dims','256,256,256','--episodes','6000','--seed','42','--device','cuda','--out',out,'--save-every','100','--schedule','4000','--tasks-file',TASKS_FILE,'--orders-file',ORDERS_FILE]
    elif algo=='dqn':
        cmd+=[str(ROOT/'scripts/ts_dqn_train.py'),'--variant','K11-A','--algorithm','dqn','--task-id',tid,'--hidden-dims','256,256,256','--episodes','6000','--seed','42','--device','cuda','--out',out,'--save-every','100','--schedule','4000','--tasks-file',TASKS_FILE,'--orders-file',ORDERS_FILE]
    else: raise RuntimeError(algo)
    if resume:
        last=Path(out)/'last.pt'
        if last.exists(): cmd+=['--resume',str(last)]
    return cmd

def eval_cmd(j):
    split=j.get('split') or ('dev300' if j['kind']=='dev300' else 'val_seen'); algo=j['algo']; ep=int(j['episode'])
    if j.get('checkpoint'):
        ck=j['checkpoint']; sha=j.get('checkpoint_sha256') or (hc.sha256_file(ck) if Path(ck).exists() else '')
    else:
        ck=hc.CONFIG['eval_algorithms'][algo]['checkpoint_paths'][str(ep)]
        sha=hc.sha256_file(ck) if Path(ck).exists() else ''
    out=j['out']; script=j.get('eval_script') or str(ROOT/'scripts/ts_eval_worker.py')
    return [PY,'-I',str(script),'--split',split,'--algorithm',algo,'--episode',str(ep),'--checkpoint',ck,'--checkpoint-sha256',sha,'--out',out,'--device','cuda','--seed','42']

def build_cmd(j,state,resume_override=False):
    if j['kind'] in ('train','b128_train'):
        ent=state.get(j['job_id']) or {}
        att=int(ent.get('attempts',0))
        res=bool(resume_override or att>0 or ent.get('paused_from'))
        return b128_cmd(j,resume=res) if j['kind']=='b128_train' else train_cmd(j,resume=res)
    return eval_cmd(j)

def job_done(j):
    if j['kind'] in ('train','b128_train'):
        out=Path(j['out'])
        if not (out/'DONE').exists(): return False
        try:
            rows=hc.read_jsonl(out/'history.jsonl'); eps=[int(r.get('episode',0)) for r in rows]
            if len(rows)<6000 or eps[-1]!=6000 or len(set(eps))!=len(eps): return False
            return True
        except Exception: return False
    out=Path(j['out']); comp=hc.read_json(out/'complete.json',{}) or {}
    return (out/'DONE').exists() and comp.get('audit_pass') is True

def pause_requested(jid):
    req=hc.read_json(OPS/'pause_requests.json',[]) or []
    ids={ (r.get('job_id') if isinstance(r,dict) else r) for r in req }
    return jid in ids

def pause_result(jid):
    return hc.read_json(OPS/'pause_results'/f'{jid.replace(":","_")}.json',{}) or {}

def job_state_auto(j,st):
    jid=j['job_id']; ent=st.get(jid,{}) or {}
    if job_done(j): return 'COMPLETED'
    if ent.get('status')=='PAUSED_FOR_PRIORITY' and not ent.get('pid'):
        return 'PAUSED_FOR_PRIORITY'
    if pause_requested(jid):
        pid=ent.get('pid')
        if pid and hc.pid_alive(pid): return ent.get('status') if ent.get('status')=='RUNNING' else 'RUNNING'
        pr=pause_result(jid)
        return 'PAUSED_FOR_PRIORITY' if pr.get('status')=='PAUSED_FOR_PRIORITY' else 'PAUSED_FOR_PRIORITY'
    if ent.get('status')=='PAUSED_FOR_PRIORITY' and not ent.get('pid'):
        return 'PAUSED_FOR_PRIORITY'
    if ent and ent.get('pid'):
        if hc.pid_alive(ent['pid']): return 'RUNNING'
        return 'FAILED'
    return 'PENDING'

def all_b128_started(st,jobs):
    # started means ever launched / running / completed / paused
    for j in jobs:
        if j['kind']!='b128_train': continue
        e=st.get(j['job_id'],{}) or {}
        if not (e.get('ever_started') or int(e.get('attempts',0))>0 or e.get('status') in ('RUNNING','COMPLETED','PAUSED_FOR_PRIORITY') or job_done(j)):
            return False
    return True

def own_proc_pids():
    out=[]
    for ln in subprocess.run(['ps','-eo','pid,args'],capture_output=True,text=True).stdout.splitlines()[1:]:
        parts=ln.strip().split(None,1)
        if len(parts)<2: continue
        try: pid=int(parts[0])
        except Exception: continue
        args=parts[1]
        if (str(ROOT/'scripts') in args and any(s in args for s in ['ts_ppo_train.py','ts_sac_train.py','ts_td3_train.py','ts_ddqn_ddpg_train.py','ts_dqn_train.py','ts_eval_worker.py'])) or (str(B_EXP/'scripts') in args and any(s in args for s in ['b128_ddqn_ddpg_train.py','b128_dqn_train.py'])):
            out.append((pid,args))
    return out

def save_state(st,last_gpu=None):
    payload={'time':now(),'pid':os.getpid(),'jobs':st,'heartbeat':{'time':now(),'epoch':time.time()},
             'priority_policy':{'tier1':['routeA_evals','routeC_batch128'],'tier2':['routeB_1500x4'],
                                'no_new_routeB_before_all_b128_started':True,'paused_status':'PAUSED_FOR_PRIORITY'}}
    if last_gpu is not None: payload['gpus']=last_gpu
    hc.write_json_atomic(OPS/'ops_state.json',payload)
    hc.write_json_atomic(OPS/'heartbeat.json',{'time':now(),'epoch':time.time(),'pid':os.getpid()})

def run_loop(interval=8):
    hc.ensure_dirs(); lockf=open(OPS/'ops.lock','w')
    try: fcntl.flock(lockf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: print('ANOTHER OPS HOLDS LOCK'); return 3
    old=hc.read_json(OPS/'ops_state.json',{}) if (OPS/'ops_state.json').exists() else {}
    st=old.get('jobs',{})
    log(f'OPS_START pid={os.getpid()} interval={interval} priority=routeA+batch128>routeB')
    while True:
        if (OPS/'STOP_OPS').exists(): log('STOP_OPS'); break
        jobs=extra_jobs()+initial_jobs()
        # refresh statuses
        for j in jobs:
            jid=j['job_id']; ent=st.get(jid,{}) or {}
            status=job_state_auto(j,st)
            if status in ('COMPLETED','FAILED'):
                if ent.get('status')!=status:
                    if status=='COMPLETED':
                        ent.update({'status':status,'updated':now(),'ever_started':True}); log(f'JOB_COMPLETED {jid}')
                    else:
                        log(f'JOB_FAILED {jid} pid={ent.get("pid")} attempts={ent.get("attempts")}')
                        if int(ent.get('attempts',0))>=3:
                            ent['status']='FAILED_FINAL'; ent['updated']=now()
                        else:
                            ent.update({'status':'PENDING','pid':None,'gpu':None,'updated':now()})
                st[jid]=ent
                continue
            if status in ('RUNNING','PAUSED_FOR_PRIORITY'):
                ent.setdefault('status',status)
                if status=='PAUSED_FOR_PRIORITY':
                    pr=pause_result(jid)
                    if ent.get('status')!='PAUSED_FOR_PRIORITY':
                        ent['status']='PAUSED_FOR_PRIORITY'; ent['paused_from']=ent.get('pid'); ent['pid']=None; ent['gpu']=None
                        ent['paused_episode']=pr.get('paused_episode'); ent['paused_time']=now()
                        log(f'PAUSED_FOR_PRIORITY {jid} prev_pid={ent.get("paused_from")} ep={pr.get("paused_episode")} ckpt={pr.get("checkpoint_path")} sha={pr.get("checkpoint_sha256")}')
                st[jid]=ent
                continue
            if not ent.get('status'): ent['status']=status; st[jid]=ent
        # active counts
        active_by_gpu={g:[] for g in hc.CONFIG['gpu_scheduler']['gpus']}; active_total=0
        active_by_kind={'train':0,'b128_train':0,'eval':0}
        for j in jobs:
            ent=st.get(j['job_id'],{}) or {}
            status=job_state_auto(j,st)
            if status=='RUNNING' and ent.get('pid') and hc.pid_alive(ent['pid']):
                g=ent.get('gpu'); active_total+=1
                if g is not None: active_by_gpu.setdefault(int(g),[]).append(j['job_id'])
                if j['kind']=='train': active_by_kind['train']+=1
                elif j['kind']=='b128_train': active_by_kind['b128_train']+=1
                else: active_by_kind['eval']+=1
        routeA_unfinished=any(j['kind'] in ('dev300','val_seen') and j.get('group')!='b128_closed_loop' and job_state_auto(j,st)!='COMPLETED' for j in jobs)
        routeB_unfinished=any(j['kind']=='train' and job_state_auto(j,st)!='COMPLETED' for j in jobs)
        routeC_unfinished=any(j['kind']=='b128_train' and job_state_auto(j,st)!='COMPLETED' for j in jobs)
        b_started=all_b128_started(st,jobs)
        # launch candidates: PENDING plus paused routeB eligible for resume
        pending=[]
        for j in jobs:
            status=job_state_auto(j,st)
            if status=='PENDING': pending.append((j,False))
            elif status=='PAUSED_FOR_PRIORITY' and j['kind']=='train' and b_started:
                pending.append((j,True))
        pending.sort(key=lambda x:(int(x[0].get('priority',99)),x[0]['job_id']))
        gpus=gpu_info(); gmap={g['index']:dict(g) for g in gpus}
        launched=0
        for j,is_resume in pending:
            if active_total>=6: break
            if j['kind']=='train':
                if not b_started: continue  # hard gate: no 1500x4 launch before all three Batch128 started
                routeB_limit=1 if routeA_unfinished else max(1,6-active_by_kind['b128_train'])
                if active_by_kind['train']>=routeB_limit: continue
                # do not take the slot while a higher-priority routeA/routeC job is still pending
                higher_pending=any(k['kind'] in ('b128_train','dev300','val_seen') and job_state_auto(k,st)=='PENDING' for k in jobs)
                if higher_pending: continue
            jid=j['job_id']; ent=st.get(jid,{}) or {}
            cands=[]
            for g in hc.CONFIG['gpu_scheduler']['gpus']:
                gi=gmap.get(g); cnt=len(active_by_gpu.get(g,[]))
                if gi is None or cnt>=2: continue
                req=MIN_FREE_FIRST if cnt==0 else MIN_FREE_SECOND
                if gi['mem_free_mib']>=req:
                    cands.append((cnt,-gi['mem_free_mib'],g,gi))
            if not cands: continue
            cands.sort(); cnt,maxfree,g,gi=cands[0]
            if gi['mem_free_mib']<(MIN_FREE_FIRST if cnt==0 else MIN_FREE_SECOND): continue
            cmd=build_cmd(j,st,resume_override=is_resume)
            logp=LOG/'jobs'/f"{jid.replace(':','_').replace('/','_')}.log"; logp.parent.mkdir(parents=True,exist_ok=True)
            env=dict(os.environ); env['CUDA_VISIBLE_DEVICES']=str(g); env['S17C_THREADS']=env.get('S17C_THREADS','4')
            with open(logp,'a',encoding='utf-8') as lf:
                lf.write(f'\n=== {now()} LAUNCH {jid} gpu={g} resume={is_resume} cmd={shlex.join(cmd)} ===\n')
                proc=subprocess.Popen(cmd,cwd=str(ROOT),env=env,stdout=lf,stderr=subprocess.STDOUT,start_new_session=True)
            ent=st.get(jid,{}) or {}
            ent.update({'status':'RUNNING','pid':proc.pid,'gpu':g,'started':ent.get('started') or now(),'last_launch':now(),'updated':now(),'updated_epoch':time.time(),
                        'attempts':int(ent.get('attempts',0))+1,'log_path':str(logp),'label':j.get('label'),'kind':j.get('kind'),'out':j.get('out'),'ever_started':True})
            if is_resume:
                ent['resumed_from_pause']=True; ent['resume_time']=now(); ent.pop('paused_from',None)
                # consume pause request/result so a later crash retries normally instead of being treated as paused
                try:
                    reqp=OPS/'pause_requests.json'; arr=hc.read_json(reqp,[]) or []
                    arr=[r for r in arr if (r.get('job_id') if isinstance(r,dict) else r)!=jid]
                    hc.write_json_atomic(reqp,arr)
                    rp=OPS/'pause_results'/f'{jid.replace(":","_")}.json'
                    if rp.exists():
                        arc=OPS/'pause_results'/'archive'; arc.mkdir(parents=True,exist_ok=True)
                        rp.replace(arc/f'{jid.replace(":","_")}_{int(time.time())}.json')
                except Exception as e: log(f'RESUME_CLEANUP_WARN {jid} {e}')
            st[jid]=ent; active_by_gpu[g].append(jid); active_total+=1; launched+=1
            if j['kind']=='train': active_by_kind['train']+=1
            elif j['kind']=='b128_train': active_by_kind['b128_train']+=1
            else: active_by_kind['eval']+=1
            gmap[g]['mem_free_mib']=max(0.0,float(gmap[g]['mem_free_mib'])-OWN_MEM_EST)
            log(f'LAUNCH {jid} pid={proc.pid} gpu={g} free_before={gi["mem_free_mib"]:.0f} attempts={ent["attempts"]} resume={is_resume} kind={j["kind"]} out={j.get("out")}')
        # update episode progress
        for j in jobs:
            if j['kind'] not in ('train','b128_train'): continue
            jid=j['job_id']; ent=st.get(jid,{})
            if job_state_auto(j,st)=='RUNNING':
                out=Path(j['out']); h=out/'history.jsonl'
                if h.exists():
                    try:
                        size=h.stat().st_size; pos=ent.get('hist_pos',0)
                        if size!=pos:
                            with open(h,'rb') as f:
                                f.seek(0); lines=f.readlines()
                            if lines:
                                last=json.loads(lines[-1]); ent['episode']=int(last.get('episode',0)); ent['hist_rows']=len(lines); ent['hist_pos']=size; ent['updated']=now(); ent['updated_epoch']=time.time()
                    except Exception: pass
        save_state(st,gpu_info())
        hc.write_json_atomic(OPS/'gpu_snapshot.json',{'time':now(),'gpus':gpu_info()})
        hc.write_json_atomic(OPS/'pipeline_heartbeat.json',{'time':now(),'epoch':time.time(),'pid':os.getpid(),
            'states':{j['job_id']:job_state_auto(j,st) for j in jobs},
            'priority':{'b_started':b_started,'routeA_unfinished':routeA_unfinished,'routeB_unfinished':routeB_unfinished,'routeC_unfinished':routeC_unfinished,
                        'active':active_by_kind,'active_total':active_total}})
        if (hc.OPS/'PIPELINE_DONE.json').exists(): log('PIPELINE_DONE detected'); break
        time.sleep(interval)
    return 0
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--interval',type=int,default=8); args=ap.parse_args()
    sys.exit(run_loop(args.interval))
