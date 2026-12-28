#!/usr/bin/env python3
"""Idempotent staged export/push pipeline for K11-A-Baseline-Completion-TD3-Width.
Training milestone/task-final exports, C1 exports, Val-Seen exports, final
figures/report/Stage5/5b selective GitHub pushes with remote verification.
"""
from __future__ import annotations
import argparse, fcntl, json, os, subprocess, sys, time, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import bc_common as hc
import bc_git_push as gp

STATE_P=hc.OPS/'pipeline_state.json'; LOCK_P=hc.OPS/'pipeline.lock'; LOG_P=hc.SERVER_LOG/'pipeline.log'
REL=str(hc.ROOT.relative_to(hc.REPO))
TRAIN_BY_ID={t['id']:t for t in hc.CONFIG['training_tasks']}
TRAIN_STAGE_MS={'sac_s3_resume':[5000,6000],'dqn':[1000,2000,3000,4000,5000,6000],'td3_t3':[1000,2000,3000,4000,5000],'td3_t4':[1000,2000,3000,4000,5000]}
EVAL_ALGOS=['ppo','ddqn','ddpg','dqn','sac']

def log(m):
    line=f"{hc.now_bjt()} {m}"
    try:
        with open(LOG_P,'a') as f: f.write(line+'\n')
    except Exception: pass
    print(line,flush=True)

def load_state():
    st=hc.read_json(STATE_P,{}) or {}
    st.setdefault('stages',{}); st.setdefault('errors',[])
    if 'stage1_init_audit' not in st['stages']:
        s1=hc.read_json(hc.OPS/'stage1_push.json',{}) or {}
        if s1.get('state'):
            res=s1['state']; st['stages']['stage1_init_audit']={'status':'done','time':hc.now_bjt(),'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}
    return st
def save(st):
    st['updated_at']=hc.now_bjt(); st['updated_epoch']=time.time()
    hc.write_json_atomic(STATE_P,st)
    hc.write_json_atomic(hc.OPS/'pipeline_heartbeat.json',{'time':hc.now_bjt(),'epoch':time.time(),'pid':os.getpid(),'stages':{k:(v.get('status') if isinstance(v,dict) else v) for k,v in st.get('stages',{}).items()}})
def record_push(stage,res):
    push=hc.read_json(hc.OPS/'push_status.json',{}) or {}
    stages=dict(push.get('stages') or {}); stages[stage]={'status':'done','time':hc.now_bjt(),'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}
    push.update({'last_stage':stage,'last_commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified')),'time':hc.now_bjt(),'stages':stages})
    hc.write_json_atomic(hc.OPS/'push_status.json',push); hc.write_json_atomic(hc.MONITOR/'git_push_status.json',push)
def push(stage,message,keys,verify=None):
    keys=[k if k.startswith(REL+'/') else f'{REL}/{k}' for k in keys]
    verify=[k if k.startswith(REL+'/') else f'{REL}/{k}' for k in verify] if verify else None
    keys=[k for k in keys if (hc.REPO/k).exists()]
    if not keys: raise RuntimeError(f'no existing keys for {stage}')
    res=gp.commit_and_push(message,keys,verify_files=verify); record_push(stage,res)
    log(f"PUSH_OK stage={stage} commit={res.get('commit')} verified={res.get('remote_verified')} files={res.get('files_count')}")
    return res
def run(cmd,timeout=1800):
    log('RUN '+' '.join(str(x) for x in cmd))
    r=subprocess.run(cmd,cwd=str(hc.ROOT),capture_output=True,text=True,timeout=timeout)
    log(f'RUN_DONE rc={r.returncode} out={(r.stdout or "")[-300:]} err={(r.stderr or "")[-300:]}')
    if r.returncode!=0: raise RuntimeError(f'cmd failed {cmd} rc={r.returncode} err={(r.stderr or "")[-500:]}')
    return r
def task_rows(t): return hc.count_lines(Path(t['run_dir'])/'history.jsonl')
def task_done(t): return bool((Path(t['run_dir'])/'DONE').exists() and task_rows(t)>=int(t['episodes']))

def stage_training(tid,ms,st):
    name=f'train_{tid}_ep{ms}'
    if st['stages'].get(name,{}).get('status')=='done': return
    t=TRAIN_BY_ID[tid]
    try:
        run([hc.PY,'-I',str(hc.ROOT/'scripts/bc_export.py'),'--task',tid,'--milestone',str(ms)])
        keys=[f'training/{tid}','plots/stages',f'plots/source','scripts/bc_export.py','scripts/bc_common.py','scripts/bc_metrics.py','RECOVERY_LOG.md']
        verify=[f'training/{tid}/training_reward_raw.csv',f'training/{tid}/training_curves_source.csv',f'training/{tid}/training_window_metrics.csv',f'training/{tid}/stage_report.md',f'plots/stages/{tid}_ep{ms}_stage_curves.png']
        res=push(name,f'K11-A-BC-TD3-Width Training stage {tid} Ep{ms}: stage export/report/curves/checkpoint manifest (raw data, strict windows, supplement C1 range note)',keys,verify)
        st['stages'][name]={'status':'done','time':hc.now_bjt(),'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}; save(st)
    except Exception as e:
        st['stages'][name]={'status':'failed','time':hc.now_bjt(),'error':str(e)[:800]}; st['errors'].append({'time':hc.now_bjt(),'stage':name,'error':str(e)[:500]}); save(st); raise

def stage_task_final(tid,st):
    name=f'task_{tid}_final'
    if st['stages'].get(name,{}).get('status')=='done': return
    t=TRAIN_BY_ID[tid]; ep=int(t['episodes'])
    try:
        run([hc.PY,'-I',str(hc.ROOT/'scripts/bc_export.py'),'--task',tid,'--milestone',str(ep),'--final'])
        keys=[f'training/{tid}','plots/stages','plots/source','scripts/bc_export.py','scripts/bc_common.py','scripts/bc_metrics.py','RECOVERY_LOG.md','SAC_S3_RESUME_AUDIT.md','SAC_S3_RESUME_CONTINUITY.json']
        verify=[f'training/{tid}/training_reward_raw.csv',f'training/{tid}/training_curves_source.csv',f'training/{tid}/history.jsonl.gz',f'training/{tid}/final_report.md',f'plots/stages/{tid}_ep{ep}_stage_curves.png']
        res=push(name,f'K11-A-BC-TD3-Width Task {tid} FINAL training export: complete history/data/window metrics/curves/checkpoint manifest/final task report',keys,verify)
        st['stages'][name]={'status':'done','time':hc.now_bjt(),'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}; save(st)
    except Exception as e:
        st['stages'][name]={'status':'failed','time':hc.now_bjt(),'error':str(e)[:800]}; st['errors'].append({'time':hc.now_bjt(),'stage':name,'error':str(e)[:500]}); save(st); raise

def stage_c1(algo,st):
    name=f'c1_{algo}'
    if st['stages'].get(name,{}).get('status')=='done': return
    sel_path=hc.SERVER_DEV300/algo/'selected.json'
    if not sel_path.exists(): return
    try:
        run([hc.PY,'-I',str(hc.ROOT/'scripts/bc_export.py'),'--c1',algo],timeout=1800)
        keys=[f'dev300/{algo}',f'dev300/{algo}_dev300_all_candidates.csv',f'dev300/{algo}_dev300_selection.csv',f'dev300/{algo}_dev300_selection.json',f'dev300/{algo}_DEV300_C1_SELECTION_REPORT.md',
              'dev300/ppo_dev300_all_candidates.csv','dev300/ppo_dev300_selection.csv','dev300/ppo_dev300_selection.json','dev300/PPO_C1_RERANK_AND_REUSE_AUDIT.md',
              'reports',f'audit/PPO_C1_RERANK_AND_REUSE_AUDIT.json','audit/FIXED_STRATEGIES_REUSE_AUDIT.json','scripts/bc_export.py','scripts/bc_common.py','scripts/bc_metrics.py','scripts/bc_c1.py','scripts/bc_verify_ppo.py']
        verify=[f'dev300/{algo}/dev300_selection.csv',f'dev300/{algo}/DEV300_C1_SELECTION_REPORT.md',f'dev300/{algo}/c1_export_audit.json']
        res=push(name,f'K11-A-BC-TD3-Width C1 Dev-300 selection {algo}: 4 candidates [3500,4000,4500,5000] complete results/report/audit, selected checkpoint & SHA',keys,verify)
        st['stages'][name]={'status':'done','time':hc.now_bjt(),'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}; save(st)
    except Exception as e:
        st['stages'][name]={'status':'failed','time':hc.now_bjt(),'error':str(e)[:800]}; st['errors'].append({'time':hc.now_bjt(),'stage':name,'error':str(e)[:500]}); save(st); raise

def stage_val(algo,st):
    name=f'val_{algo}'
    if st['stages'].get(name,{}).get('status')=='done': return
    sel=hc.read_json(hc.SERVER_DEV300/algo/'selected.json',{}) or (hc.read_json(hc.DEV300/'ppo_dev300_selection.json',{}) if algo=='ppo' else {})
    if not sel: return
    ep=sel.get('selected_episode')
    if ep is None: return
    vout=hc.SERVER_VAL_SEEN/algo/f'ep{ep}'
    if not ((vout/'DONE').exists() and hc.read_json(vout/'complete.json',{}).get('audit_pass')): return
    try:
        run([hc.PY,'-I',str(hc.ROOT/'scripts/bc_export.py'),'--val',algo],timeout=1800)
        keys=[f'val_seen/{algo}','val_seen/fixed_strategies_metrics.csv','val_seen/val_seen_all_strategies_metrics.csv','data/val_seen_all_strategies_metrics.csv','scripts/bc_export.py','scripts/bc_common.py','scripts/bc_metrics.py','scripts/bc_verify_fixed.py']
        verify=[f'val_seen/{algo}/val_seen_metrics.csv',f'val_seen/{algo}/val_seen_per_task.csv.gz',f'val_seen/{algo}/val_seen_completeness_audit.json',f'val_seen/{algo}/val_seen_report.md']
        res=push(name,f'K11-A-BC-TD3-Width Val-Seen complete 2498 closed-loop {algo}: selected C1 checkpoint, full per-task results, recomputed metrics/audit/report',keys,verify)
        st['stages'][name]={'status':'done','time':hc.now_bjt(),'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}; save(st)
    except Exception as e:
        st['stages'][name]={'status':'failed','time':hc.now_bjt(),'error':str(e)[:800]}; st['errors'].append({'time':hc.now_bjt(),'stage':name,'error':str(e)[:500]}); save(st); raise

def final_stage(st):
    if st['stages'].get('stage5_final_delivery',{}).get('status')=='done': return
    log('FINAL_PIPELINE_CHECK')
    try:
        if not all(task_done(t) for t in TRAIN_BY_ID.values()): return
        if not all(st['stages'].get(f'task_{tid}_final',{}).get('status')=='done' for tid in TRAIN_BY_ID): return
        if not all(st['stages'].get(f'c1_{a}',{}).get('status')=='done' for a in EVAL_ALGOS): return
        if not all(st['stages'].get(f'val_{a}',{}).get('status')=='done' for a in EVAL_ALGOS): return
        if not (hc.ROOT/'scripts/bc_plots.py').exists() or not (hc.ROOT/'scripts/bc_final_report.py').exists():
            log('FINAL_SCRIPTS_NOT_READY'); return
        run([hc.PY,'-I',str(hc.ROOT/'scripts/bc_plots.py'),'--all'],timeout=3600)
        run([hc.PY,'-I',str(hc.ROOT/'scripts/bc_final_report.py')],timeout=1800)
        keys=['K11A_BASELINE_COMPLETION_TD3_WIDTH_FINAL_REPORT.md','final_status','reports','data','plots','scripts','configs/config.json','audit','dev300','val_seen','training','stages','BASELINE_REGISTRY.md','README.md','EXPERIMENT_STATE.md','RECOVERY_LOG.md','monitor','progress.json','SAC_S3_RESUME_AUDIT.md','SAC_S3_RESUME_CONTINUITY.json','DQN_DDQN_IMPLEMENTATION_AUDIT.md','DQN_DDQN_TARGET_UNIT_TEST.json','DQN_DDQN_CONFIG_DIFF.csv']
        keys=[k for k in keys if (hc.ROOT/k).exists()]
        res=push('stage5_final_delivery','K11-A-Baseline-Completion-TD3-Width Stage5 FINAL: complete training/C1/Val-Seen/figures/final report/acceptance/checkpoint SHA manifest (supplement C1 candidates [3500,4000,4500,5000], curves x0-5000 y0.5-0.8)',keys,verify=['K11A_BASELINE_COMPLETION_TD3_WIDTH_FINAL_REPORT.md','final_status/acceptance_checklist.json','final_status/checkpoint_manifest.json','final_status/final_audit.json'])
        ver={'time':hc.now_bjt(),'stage':'stage5_final_delivery','commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}
        hc.write_json_atomic(hc.FINAL/'GITHUB_VERIFY.json',ver)
        hc.write_json_atomic(hc.FINAL/'FINAL_PUSHED.json',{'time':hc.now_bjt(),'stage':'stage5_final_delivery','all_done':True,'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))})
        run([hc.PY,'-I',str(hc.ROOT/'scripts/bc_final_report.py'),'--post-push'],timeout=600)
        keys2=['K11A_BASELINE_COMPLETION_TD3_WIDTH_FINAL_REPORT.md','final_status/GITHUB_VERIFY.json','final_status/FINAL_PUSHED.json','final_status/acceptance_checklist.json','final_status/ACCEPTANCE_CHECKLIST.md','final_status/final_audit.json','final_status/FINAL_AUDIT.md','final_status/checkpoint_manifest.json','final_status/checkpoint_manifest.csv','final_status/completion_manifest.json','final_status/EXPERIMENT_STATE.md']
        keys2=[k for k in keys2 if (hc.ROOT/k).exists()]
        res2=push('stage5b_final_verification_record','K11-A-Baseline-Completion-TD3-Width Stage5b: record remote-verified final delivery commit and post-push acceptance/audit',keys2,verify=['K11A_BASELINE_COMPLETION_TD3_WIDTH_FINAL_REPORT.md','final_status/GITHUB_VERIFY.json','final_status/acceptance_checklist.json'])
        ver['stage5b_commit']=res2.get('commit'); ver['stage5b_remote_verified']=bool(res2.get('remote_verified'))
        hc.write_json_atomic(hc.FINAL/'GITHUB_VERIFY.json',ver)
        st['stages']['stage5_final_delivery']={'status':'done','time':hc.now_bjt(),'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}
        st['stages']['stage5b_final_verification_record']={'status':'done','time':hc.now_bjt(),'commit':res2.get('commit'),'remote_verified':bool(res2.get('remote_verified'))}
        st['last_push']={'stage':'stage5b_final_verification_record','commit':res2.get('commit'),'remote_verified':bool(res2.get('remote_verified')),'time':hc.now_bjt()}
        save(st)
        hc.write_json_atomic(hc.OPS/'PIPELINE_DONE.json',{'time':hc.now_bjt(),'all_done':True,'results_commit':res.get('commit'),'verify_commit':res2.get('commit')})
        log(f'FINAL_DELIVERY_PUSHED commit={res.get("commit")} verify={res2.get("commit")}')
    except Exception as e:
        st['stages']['stage5_final_delivery']={'status':'failed','time':hc.now_bjt(),'error':str(e)[:800]}; st['errors'].append({'time':hc.now_bjt(),'stage':'stage5_final_delivery','error':str(e)[:500]}); save(st); log(f'FINAL_FAIL {type(e).__name__}: {e}'); raise

def run_once():
    hc.ensure_dirs(); lf=open(LOCK_P,'w')
    try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: log('ANOTHER PIPELINE HOLDS LOCK'); return 3
    st=load_state(); st['pid']=os.getpid()
    try:
        for tid,t in TRAIN_BY_ID.items():
            rows=task_rows(t)
            for ms in TRAIN_STAGE_MS.get(tid,[]):
                if rows>=int(ms):
                    try: stage_training(tid,int(ms),st)
                    except Exception: pass
            if task_done(t):
                try: stage_task_final(tid,st)
                except Exception: pass
        for a in EVAL_ALGOS:
            try: stage_c1(a,st)
            except Exception: pass
            try: stage_val(a,st)
            except Exception: pass
        st['readiness']={tid:{'rows':task_rows(t),'done':task_done(t)} for tid,t in TRAIN_BY_ID.items()}
        st['stages_summary']={k:v.get('status') for k,v in st.get('stages',{}).items()}
        try: final_stage(st)
        except Exception: pass
        save(st); return 0
    finally:
        save(st)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--once',action='store_true'); ap.add_argument('--interval',type=int,default=120); args=ap.parse_args()
    if args.once: return run_once()
    while True:
        if (hc.OPS/'STOP_PIPELINE').exists(): log('STOP_PIPELINE detected'); break
        try: run_once()
        except Exception as e: log(f'PIPELINE EXC {type(e).__name__}: {e}\n{traceback.format_exc()[-500:]}')
        time.sleep(args.interval)
    return 0
if __name__=='__main__': sys.exit(main())
