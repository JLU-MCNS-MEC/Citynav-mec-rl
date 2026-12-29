#!/usr/bin/env python3
"""Staged selective GitHub push pipeline for K11-A Task-Scale 1500x4 + C1 6000.
Stage1 setup/audit/data/code; Stage2 route-A C1; Stage3 route-A Val/plots; Stage4 route-B milestone
training stages (1500/3000/4500); Stage5 final plots/report/acceptance/manifests; Stage5b post-push verify."""
from __future__ import annotations
import argparse,fcntl,json,os,subprocess,sys,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import ts_common as hc
import ts_git_push as gp
OPS=hc.OPS; LOG=hc.SERVER_LOG; PY=hc.PY
STATE=OPS/'pipeline_state.json'; PUSH=OPS/'push_status.json'
ALGOS=['ppo','sac','td3','ddqn','ddpg','dqn']; TRAIN_IDS=['ppo_1500x4','sac_1500x4','td3_1500x4','ddqn_1500x4','ddpg_1500x4','dqn_1500x4']
def now(): return hc.now_bjt()
def log(m):
    with open(LOG/'pipeline.log','a',encoding='utf-8') as f: f.write(f'{now()} {m}\n')
def load(): return hc.read_json(STATE,{}) or {'stages':{},'errors':[]}
def save(st): hc.write_json_atomic(STATE,st)
def run(cmd,timeout=3600):
    log('RUN '+' '.join(str(x) for x in cmd))
    r=subprocess.run(cmd,cwd=str(ROOT),capture_output=True,text=True,timeout=timeout)
    log(f'RUN_DONE rc={r.returncode} out={(r.stdout or "")[-300:]} err={(r.stderr or "")[-300:]}')
    if r.returncode!=0: raise RuntimeError(f'cmd failed {cmd} rc={r.returncode} err={(r.stderr or "")[-500:]}')
    return r
def push(stage,message,keys,verify=None):
    st=load()
    keys=[k for k in keys if (ROOT/k).exists()]
    verify=[v for v in (verify or keys) if (ROOT/v).exists()]
    res=gp.commit_and_push(message,keys,verify_files=verify)
    pr=hc.read_json(PUSH,{}) or {}
    pr.setdefault('stages',{})[stage]={'status':'done','commit':res.get('commit'),'time':now(),'remote_verified':bool(res.get('remote_verified'))}
    pr['last_stage']=stage; pr['last_commit']=res.get('commit'); pr['remote_verified']=bool(res.get('remote_verified')); pr['time']=now()
    hc.write_json_atomic(PUSH,pr)
    log(f'PUSH_OK stage={stage} commit={res.get("commit")} verified={res.get("remote_verified")} files={res.get("files_count")}')
    return res
def train_done(tid):
    out=Path(hc.TASK_BY_ID[tid]['run_dir'])
    if not (out/'DONE').exists(): return False
    try:
        rows=hc.read_jsonl(out/'history.jsonl'); eps=[int(r.get('episode',0)) for r in rows]
        return len(rows)>=6000 and eps[-1]==6000 and len(set(eps))==len(eps)
    except Exception: return False
def stage1(st):
    if st['stages'].get('stage1_setup_data_audit',{}).get('status')=='done': return
    req=['configs/config.json','configs/train1500_manifest.json','configs/task_overlap_audit.json','configs/round_orders_1500.json','configs/episode_task_mapping_6000.csv',
         'reports/TRAIN1500_CONSTRUCTION_REPORT.md','audit/CONFIG_AND_ENVIRONMENT_AUDIT.md','BASELINE_CONFIG_AUDIT.md','baseline_config_registry.json','baseline_config_comparison.csv','scripts/ts_ops.py']
    if not all((ROOT/x).exists() for x in req):
        log('STAGE1_NOT_READY'); return
    keys=['configs','scripts','reports','audit','data','tests','docs','BASELINE_CONFIG_AUDIT.md','baseline_config_registry.json','baseline_config_comparison.csv','README.md','EXPERIMENT_STATE.md']
    res=push('stage1_setup_data_audit','K11-A-Task-Scale-1500x4-And-C1-6000 Stage1: independent configs, baseline audit, Train1500 nested construction, 4-round task orders/mapping, six algorithm training code, scheduler/watchdog/autopilot',keys,
             verify=['configs/train1500_manifest.json','configs/task_overlap_audit.json','reports/TRAIN1500_CONSTRUCTION_REPORT.md','BASELINE_CONFIG_AUDIT.md','scripts/ts_ops.py'])
    st['stages']['stage1_setup_data_audit']={'status':'done','time':now(),'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}; save(st)
def stage2(st):
    if st['stages'].get('stage2_route_a_c1',{}).get('status')=='done': return
    if not all((hc.DEV300/f'{a}_selected.json').exists() for a in ALGOS): log('STAGE2_NOT_READY'); return
    keys=['dev300','reports','audit','data','configs/config.json','scripts/ts_c1.py','scripts/ts_metrics.py','scripts/ts_export_val.py']
    res=push('stage2_route_a_c1','K11-A-Task-Scale-1500x4-And-C1-6000 Stage2: route-A six-algorithm 36-candidate Dev-300 C1 results (candidates 3500-6000), selection reports, checkpoint SHAs and reuse/new traceability',keys,
             verify=[f'dev300/{a}_dev300_all_candidates.csv' for a in ALGOS]+[f'dev300/{a}_selected.json' for a in ALGOS])
    st['stages']['stage2_route_a_c1']={'status':'done','time':now(),'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}; save(st)
def stage3(st):
    if st['stages'].get('stage3_route_a_val',{}).get('status')=='done': return
    if not all((hc.VAL_SEEN/a/'val_seen_completeness_audit.json').exists() for a in ALGOS): log('STAGE3_NOT_READY_VAL'); return
    if not (hc.VAL_SEEN/'fixed_strategies_metrics.csv').exists(): log('STAGE3_NOT_READY_FIXED'); return
    if not (hc.PLOTS/'route_a_manifest.json').exists():
        if (ROOT/'scripts/ts_plots.py').exists(): run([PY,'-I',str(ROOT/'scripts/ts_plots.py'),'--route-a'],1200)
        else: log('STAGE3_NOT_READY_PLOTS_SCRIPT'); return
    keys=['val_seen','data','dev300','plots','reports','audit']
    res=push('stage3_route_a_val','K11-A-Task-Scale-1500x4-And-C1-6000 Stage3: route-A formal nine-strategy Val-Seen 2498 closed-loop results (six DRL selected C1 checkpoints + three reused fixed policies), per-task/audit data, route-A closed-loop & C1 candidate figures',keys,
             verify=[f'val_seen/{a}/val_seen_metrics.csv' for a in ALGOS]+['val_seen/val_seen_all_strategies_metrics.csv','val_seen/fixed_strategies_metrics.csv','plots/route_a_manifest.json'])
    st['stages']['stage3_route_a_val']={'status':'done','time':now(),'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}; save(st)
def stage4(st,ms):
    name=f'stage4_route_b_ep{ms}'
    if st['stages'].get(name,{}).get('status')=='done': return
    marker=ROOT/'stages'/f'route_b_ep{ms}'/'STAGE_DONE.json'
    if not marker.exists(): return
    keys=['training','stages',f'stages/route_b_ep{ms}','reports','data','plots']
    res=push(name,f'K11-A-Task-Scale-1500x4-And-C1-6000 Stage4: route-B 1500x4 training milestone ep{ms} for six algorithms (training stage exports, curves/window stats, stage report)',keys,
             verify=[f'stages/route_b_ep{ms}/ROUTE_B_STAGE_REPORT.md',f'stages/route_b_ep{ms}/training_stage_metrics.csv'])
    st['stages'][name]={'status':'done','time':now(),'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}; save(st)
def _b128cl_done_verified():
    cldone=ROOT.parent/'k11a_batch128_ablation/b128_closed_loop/final_status/CLOSED_LOOP_COMPLETE.json'
    if not cldone.exists(): return False
    try:
        clj=json.loads(cldone.read_text())
        return clj.get('complete') is True and clj.get('remote_verified') is True
    except Exception: return False
def final_stage(st):
    if st['stages'].get('stage5_final_delivery',{}).get('status')=='done':
        # main 1500x4 final delivery is independent of the supplemental closed-loop;
        # only gate the global PIPELINE_DONE/cleanup marker on closed-loop completion.
        if not (OPS/'PIPELINE_DONE.json').exists() and _b128cl_done_verified():
            hc.write_json_atomic(OPS/'PIPELINE_DONE.json',{'time':now(),'all_done':True,
                'results_commit':st['stages'].get('stage5_final_delivery',{}).get('commit'),
                'verify_commit':st['stages'].get('stage5b_final_verification_record',{}).get('commit'),
                'b128_closed_loop_complete':True})
            log('PIPELINE_DONE_AFTER_B128CL')
        return
    if not all(train_done(t) for t in TRAIN_IDS): log('FINAL_WAIT_TRAINING'); return
    # overall completion requires independent Route C Batch128 ablation complete+pushed (supplement directive)
    bdone=ROOT.parent/'k11a_batch128_ablation/final_status/B128_COMPLETE.json'
    if not bdone.exists():
        log('FINAL_WAIT_B128_COMPLETION'); return
    try:
        bj=json.loads(bdone.read_text())
        if not (bj.get('complete') is True and bj.get('remote_verified') is True): log('FINAL_WAIT_B128_VERIFY'); return
    except Exception: log('FINAL_WAIT_B128_VERIFY_READ'); return
    if not all((hc.DEV300/f'{a}_selected.json').exists() for a in ALGOS): log('FINAL_WAIT_C1'); return
    if not all((hc.VAL_SEEN/a/'val_seen_completeness_audit.json').exists() for a in ALGOS): log('FINAL_WAIT_VAL'); return
    if not (hc.VAL_SEEN/'fixed_strategies_metrics.csv').exists(): log('FINAL_WAIT_FIXED'); return
    if not (ROOT/'scripts/ts_plots.py').exists() or not (ROOT/'scripts/ts_final_report.py').exists(): log('FINAL_SCRIPTS_NOT_READY'); return
    log('FINAL_PIPELINE_START')
    if (ROOT/'scripts/ts_train_export.py').exists(): run([PY,'-I',str(ROOT/'scripts/ts_train_export.py'),'--final'],3600)
    if (ROOT/'scripts/ts_td3_probe.py').exists(): run([PY,'-I',str(ROOT/'scripts/ts_td3_probe.py')],1800)
    run([PY,'-I',str(ROOT/'scripts/ts_plots.py'),'--all'],3600)
    run([PY,'-I',str(ROOT/'scripts/ts_final_report.py')],1800)
    keys=['K11A_TASK_SCALE_1500_AND_C1_6000_FINAL_REPORT.md','final_status','reports','data','plots','scripts','configs','audit','dev300','val_seen','training','stages','BASELINE_CONFIG_AUDIT.md','baseline_config_registry.json','baseline_config_comparison.csv','README.md','EXPERIMENT_STATE.md','RECOVERY_LOG.md','SAC_S3_RESUME_AUDIT.md','SAC_S3_RESUME_CONTINUITY.json','monitor','progress.json']
    keys=[k for k in keys if (ROOT/k).exists()]
    res=push('stage5_final_delivery','K11-A-Task-Scale-1500x4-And-C1-6000 Stage5 FINAL: route-A 6-algorithm six-candidate C1 + nine-strategy Val-Seen 2498; route-B six-algorithm 1500x4 36000-episode training; 1000x6 vs 1500x4 comparison; Figures 1-10; final report/acceptance/checkpoint & completion manifests',keys,
             verify=['K11A_TASK_SCALE_1500_AND_C1_6000_FINAL_REPORT.md','final_status/acceptance_checklist.json','final_status/checkpoint_manifest.json','final_status/final_audit.json'])
    hc.write_json_atomic(hc.FINAL/'GITHUB_VERIFY.json',{'time':now(),'stage':'stage5_final_delivery','commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))})
    hc.write_json_atomic(hc.FINAL/'FINAL_PUSHED.json',{'time':now(),'stage':'stage5_final_delivery','all_done':True,'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))})
    run([PY,'-I',str(ROOT/'scripts/ts_final_report.py'),'--post-push'],900)
    keys2=['K11A_TASK_SCALE_1500_AND_C1_6000_FINAL_REPORT.md','final_status/GITHUB_VERIFY.json','final_status/FINAL_PUSHED.json','final_status/acceptance_checklist.json','final_status/ACCEPTANCE_CHECKLIST.md','final_status/final_audit.json','final_status/FINAL_AUDIT.md','final_status/checkpoint_manifest.json','final_status/checkpoint_manifest.csv','final_status/completion_manifest.json','final_status/EXPERIMENT_STATE.md']
    keys2=[k for k in keys2 if (ROOT/k).exists()]
    res2=push('stage5b_final_verification_record','K11-A-Task-Scale-1500x4-And-C1-6000 Stage5b: record remote-verified final delivery commit and post-push acceptance/audit/checkpoint manifest',keys2,
              verify=['K11A_TASK_SCALE_1500_AND_C1_6000_FINAL_REPORT.md','final_status/GITHUB_VERIFY.json','final_status/acceptance_checklist.json'])
    ver=hc.read_json(hc.FINAL/'GITHUB_VERIFY.json',{}) or {}; ver.update({'stage5b_commit':res2.get('commit'),'stage5b_remote_verified':bool(res2.get('remote_verified'))}); hc.write_json_atomic(hc.FINAL/'GITHUB_VERIFY.json',ver)
    st['stages']['stage5_final_delivery']={'status':'done','time':now(),'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}
    st['stages']['stage5b_final_verification_record']={'status':'done','time':now(),'commit':res2.get('commit'),'remote_verified':bool(res2.get('remote_verified'))}
    save(st)
    if _b128cl_done_verified():
        hc.write_json_atomic(OPS/'PIPELINE_DONE.json',{'time':now(),'all_done':True,'results_commit':res.get('commit'),'verify_commit':res2.get('commit'),'b128_closed_loop_complete':True})
    else:
        log('MAIN_FINAL_PUSHED_WAIT_B128CL_FOR_PIPELINE_DONE')
    log(f'FINAL_DELIVERY_PUSHED commit={res.get("commit")} verify={res2.get("commit")}')
def run_once():
    hc.ensure_dirs(); lf=open(OPS/'pipeline.lock','w')
    try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: log('ANOTHER PIPELINE HOLDS LOCK'); return 3
    st=load(); st['time']=now(); save(st)
    for fn in (lambda:stage1(st),lambda:stage2(st),lambda:stage3(st)):
        try: fn()
        except Exception as e:
            log(f'STAGE_EXC {type(e).__name__}: {e}'); st['errors'].append({'time':now(),'error':str(e)[:500]}); save(st)
    for ms in (1500,3000,4500):
        try: stage4(st,ms)
        except Exception as e: log(f'STAGE4_{ms}_EXC {type(e).__name__}: {e}'); st['errors'].append({'time':now(),'stage':f'stage4_ep{ms}','error':str(e)[:500]}); save(st)
    try: final_stage(st)
    except Exception as e:
        log(f'FINAL_EXC {type(e).__name__}: {e}'); st['errors'].append({'time':now(),'stage':'final','error':str(e)[:500]}); save(st)
    hc.write_json_atomic(OPS/'pipeline_heartbeat.json',{'time':now(),'epoch':__import__('time').time(),'pid':os.getpid()})
    return 0
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--once',action='store_true'); args=ap.parse_args()
    sys.exit(run_once())
