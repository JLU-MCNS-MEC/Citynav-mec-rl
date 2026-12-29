#!/usr/bin/env python3
"""Independent persistent 3-GPU dynamic scheduler for K11-A task-scale experiment.
Max 2 own GPU workers per GPU, max 6 total; memory safety checked via nvidia-smi.
Interleaves route-B training (6x6000) and route-A new Dev-300/Val-Seen jobs; extra Val jobs
are added by autopilot via ops/extra_eval_jobs.json. Never touches other users/processes."""
from __future__ import annotations
import argparse, fcntl, json, os, shlex, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import ts_common as hc
OPS=hc.OPS; LOG=hc.SERVER_LOG; PY=hc.PY
TRAIN_IDS=['ppo_1500x4','sac_1500x4','td3_1500x4','ddqn_1500x4','ddpg_1500x4','dqn_1500x4']
TRAIN_BY_ID={t['id']:t for t in hc.CONFIG['training_tasks']}
TASKS_FILE=str(ROOT/'configs/train1500_tasks.json'); ORDERS_FILE=str(ROOT/'configs/round_orders_1500.json')
DEV300_JOBS=[('sac',5500),('sac',6000),('ddqn',5500),('ddqn',6000),('ddpg',5500),('ddpg',6000),('dqn',5500),('dqn',6000)]
VAL_SPLIT='val_seen'
MIN_FREE_FIRST=12000; MIN_FREE_SECOND=10500; SAFETY=500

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

def initial_jobs():
    jobs=[]
    # interleaved queue order: route-B training and route-A new Dev300 evals
    seq=[('train','ppo_1500x4'),('dev300',('sac',5500)),('train','sac_1500x4'),('dev300',('sac',6000)),('train','td3_1500x4'),('dev300',('ddqn',5500)),
         ('train','ddqn_1500x4'),('dev300',('ddqn',6000)),('train','ddpg_1500x4'),('dev300',('ddpg',5500)),('train','dqn_1500x4'),('dev300',('ddpg',6000)),
         ('dev300',('dqn',5500)),('dev300',('dqn',6000))]
    for kind,payload in seq:
        if kind=='train':
            tid=payload; t=TRAIN_BY_ID[tid]
            jobs.append({'job_id':f'train:{tid}','kind':'train','task_id':tid,'algo':t['algorithm'],'out':t['run_dir'],'priority':20+len(jobs),'label':f"{t['label']} training"})
        else:
            algo,ep=payload; jobs.append({'job_id':f'dev300:{algo}:ep{ep}','kind':'dev300','algo':algo,'episode':int(ep),'out':str(hc.SERVER_DEV300/algo/f'ep{ep}'),'priority':20+len(jobs),'label':f'Dev-300 {algo} ep{ep}'})
    return jobs

def extra_jobs():
    p=OPS/'extra_eval_jobs.json'; arr=hc.read_json(p,[]) or []
    out=[]
    for j in arr:
        if j.get('status') in ('done','cancelled'): continue
        j=dict(j); j.setdefault('priority',0); j.setdefault('label',f"{j.get('split')} {j.get('algo')} ep{j.get('episode')}")
        out.append(j)
    return out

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
    ck=hc.CONFIG['eval_algorithms'][algo]['checkpoint_paths'][str(ep)]
    sha=hc.sha256_file(ck) if Path(ck).exists() else ''
    out=j['out']
    return [PY,'-I',str(ROOT/'scripts/ts_eval_worker.py'),'--split',split,'--algorithm',algo,'--episode',str(ep),'--checkpoint',ck,'--checkpoint-sha256',sha,'--out',out,'--device','cuda','--seed','42']
def build_cmd(j,state):
    if j['kind']=='train':
        att=int((state.get(j['job_id']) or {}).get('attempts',0)); return train_cmd(j,resume=(att>0))
    return eval_cmd(j)

def job_done(j):
    if j['kind']=='train':
        out=Path(j['out']); t=TRAIN_BY_ID[j['task_id']]
        if not (out/'DONE').exists(): return False
        # verify history has contiguous 1..6000 rows and last episode 6000
        try:
            rows=hc.read_jsonl(out/'history.jsonl'); eps=[int(r.get('episode',0)) for r in rows]
            if len(rows)<6000 or eps[-1]!=6000 or len(set(eps))!=len(eps): return False
            return True
        except Exception: return False
    out=Path(j['out']); comp=hc.read_json(out/'complete.json',{}) or {}
    return (out/'DONE').exists() and comp.get('audit_pass') is True
def job_state_auto(j,st):
    d=job_done(j)
    if d: return 'COMPLETED'
    ent=st.get(j['job_id'])
    if ent and ent.get('pid'):
        if hc.pid_alive(ent['pid']): return 'RUNNING'
        return 'FAILED'
    return 'PENDING'

def own_proc_pids():
    out=[]
    for ln in subprocess.run(['ps','-eo','pid,args'],capture_output=True,text=True).stdout.splitlines()[1:]:
        parts=ln.strip().split(None,1)
        if len(parts)<2: continue
        try: pid=int(parts[0])
        except Exception: continue
        args=parts[1]
        if str(ROOT/'scripts') in args and any(s in args for s in ['ts_ppo_train.py','ts_sac_train.py','ts_td3_train.py','ts_ddqn_ddpg_train.py','ts_dqn_train.py','ts_eval_worker.py']):
            out.append((pid,args))
    return out

def save_state(st):
    hc.write_json_atomic(OPS/'ops_state.json',{'time':now(),'pid':os.getpid(),'jobs':st,'heartbeat':{'time':now(),'epoch':time.time()}})
    hc.write_json_atomic(OPS/'heartbeat.json',{'time':now(),'epoch':time.time(),'pid':os.getpid()})

def run_loop(interval=8):
    hc.ensure_dirs(); lockf=open(OPS/'ops.lock','w')
    try: fcntl.flock(lockf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: print('ANOTHER OPS HOLDS LOCK'); return 3
    st=hc.read_json(OPS/'ops_state.json',{}).get('jobs',{}) if (OPS/'ops_state.json').exists() else {}
    log(f'OPS_START pid={os.getpid()} interval={interval}')
    while True:
        if (OPS/'STOP_OPS').exists(): log('STOP_OPS'); break
        jobs=extra_jobs()+initial_jobs()
        # refresh active
        active_by_gpu={}
        active_total=0
        for j in jobs:
            jid=j['job_id']; ent=st.get(jid,{})
            status=job_state_auto(j,st)
            if status in ('COMPLETED','FAILED'):
                if ent.get('status')!=status:
                    ent.update({'status':status,'updated':now()})
                    if status=='COMPLETED': log(f'JOB_COMPLETED {jid}')
                    else: log(f'JOB_FAILED {jid} pid={ent.get("pid")} attempts={ent.get("attempts")}')
                st[jid]=ent
                if status=='COMPLETED': continue
                # failed: retry up to 2 attempts
                if int(ent.get('attempts',0))>=2:
                    ent['status']='FAILED_FINAL'; st[jid]=ent; continue
                ent['status']='PENDING'; ent['pid']=None; ent['gpu']=None; st[jid]=ent
            elif status=='RUNNING':
                ent.setdefault('status','RUNNING'); st[jid]=ent
        # recompute active counts
        active_by_gpu={g:[] for g in hc.CONFIG['gpu_scheduler']['gpus']}; active_total=0
        for j in jobs:
            ent=st.get(j['job_id'],{})
            if job_state_auto(j,st)=='RUNNING' and ent.get('pid') and hc.pid_alive(ent['pid']):
                g=ent.get('gpu'); active_total+=1
                if g is not None: active_by_gpu.setdefault(int(g),[]).append(j['job_id'])
        # launch pending while slots/memory available
        gpus=gpu_info(); gmap={g['index']:g for g in gpus}
        pending=[j for j in jobs if job_state_auto(j,st)=='PENDING']
        pending.sort(key=lambda j:(int(j.get('priority',99)),j['job_id']))
        active_train=sum(1 for j in jobs if j['kind']=='train' and job_state_auto(j,st)=='RUNNING')
        routeA_unfinished=any(j['kind'] in ('dev300','val_seen') and job_state_auto(j,st)!='COMPLETED' for j in jobs)
        launched=0
        for j in pending:
            if active_total>=6: break
            if j['kind']=='train' and active_train>=4 and routeA_unfinished:
                continue
            jid=j['job_id']
            # choose gpu: max free memory among eligible with <2 own jobs and enough free
            cands=[]
            for g in hc.CONFIG['gpu_scheduler']['gpus']:
                gi=gmap.get(g); cnt=len(active_by_gpu.get(g,[]))
                if gi is None or cnt>=2: continue
                req=MIN_FREE_FIRST if cnt==0 else MIN_FREE_SECOND
                if gi['mem_free_mib']>=req:
                    cands.append((cnt, -gi['mem_free_mib'], g, gi))
            if not cands: continue
            cands.sort(); cnt,maxfree,g,gi=cands[0]
            cmd=build_cmd(j,st)
            logp=LOG/'jobs'/f"{jid.replace(':','_').replace('/','_')}.log"; logp.parent.mkdir(parents=True,exist_ok=True)
            env=dict(os.environ); env['CUDA_VISIBLE_DEVICES']=str(g); env['S17C_THREADS']=env.get('S17C_THREADS','4')
            with open(logp,'a',encoding='utf-8') as lf:
                lf.write(f'\n=== {now()} LAUNCH {jid} gpu={g} cmd={shlex.join(cmd)} ===\n')
                proc=subprocess.Popen(cmd,cwd=str(ROOT),env=env,stdout=lf,stderr=subprocess.STDOUT,start_new_session=True)
            ent=st.get(jid,{})
            ent.update({'status':'RUNNING','pid':proc.pid,'gpu':g,'started':ent.get('started') or now(),'last_launch':now(),'updated':now(),
                        'attempts':int(ent.get('attempts',0))+1,'log_path':str(logp),'label':j.get('label'),'kind':j.get('kind'),'out':j.get('out')})
            st[jid]=ent; active_by_gpu[g].append(jid); active_total+=1; launched+=1
            if j['kind']=='train': active_train+=1
            gmap[g]['mem_free_mib']=max(0.0,float(gmap[g]['mem_free_mib'])-9000.0)
            log(f'LAUNCH {jid} pid={proc.pid} gpu={g} free_before={gi["mem_free_mib"]:.0f} attempts={ent["attempts"]} out={j.get("out")}')
        # update progress metrics for active training jobs (episode, rate etc.) periodically every loop
        for j in jobs:
            if j['kind']!='train': continue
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
                                last=json.loads(lines[-1]); ent['episode']=int(last.get('episode',0)); ent['hist_rows']=len(lines); ent['hist_pos']=size; ent['updated']=now()
                    except Exception: pass
        save_state(st)
        # write heartbeat progress state with gpu snapshot
        hc.write_json_atomic(OPS/'gpu_snapshot.json',{'time':now(),'gpus':gpu_info()})
        hc.write_json_atomic(OPS/'pipeline_heartbeat.json',{'time':now(),'epoch':time.time(),'pid':os.getpid(),'states':{j['job_id']:job_state_auto(j,st) for j in jobs}})
        if (hc.OPS/'PIPELINE_DONE.json').exists():
            log('PIPELINE_DONE detected'); break
        time.sleep(interval)
    return 0
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--interval',type=int,default=8); args=ap.parse_args()
    sys.exit(run_loop(args.interval))
