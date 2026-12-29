#!/usr/bin/env python3
"""Batch128 independent staged GitHub pipeline: C0 setup/audit/priority; C1 ep2000/4000 training stages; C2 final report/plots/acceptance."""
from __future__ import annotations
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import b128_common as hc
import b128_git_push as gp
PY=hc.PY; STATE=hc.FINAL/'pipeline_state.json'; PUSH=hc.FINAL/'push_status.json'
IDS=['ddqn_b128','dqn_b128','ddpg_b128']; TASKS={t['id']:t for t in hc.CONFIG['tasks']}
def now(): return hc.now_bjt()
def log(m):
    p=hc.SERVER_LOG/'b128_pipeline.log'; p.parent.mkdir(parents=True,exist_ok=True)
    with open(p,'a',encoding='utf-8') as f: f.write(f'{now()} {m}\n')
def run(cmd,timeout=3600):
    log('RUN '+' '.join(str(x) for x in cmd))
    r=subprocess.run(cmd,cwd=str(ROOT),capture_output=True,text=True,timeout=timeout)
    log(f'RUN_DONE rc={r.returncode} out={(r.stdout or "")[-250:]} err={(r.stderr or "")[-250:]}')
    if r.returncode!=0: raise RuntimeError(f'cmd failed {cmd} rc={r.returncode} err={(r.stderr or "")[-500:]}')
    return r
def load(): return hc.read_json(STATE,{}) or {'stages':{},'errors':[]}
def save(st): hc.write_json_atomic(STATE,st)
def merge_parent_push(stage,res):
    # update parent task_scale ops push_status for unified 30min report, preserving parent stages
    pp=Path('/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000/ops/push_status.json')
    pr=hc.read_json(pp,{}) or {}; stages=dict(pr.get('stages') or {})
    stages[stage]={'status':'done','commit':res.get('commit'),'time':now(),'remote_verified':bool(res.get('remote_verified')),'experiment':'k11a_batch128_ablation'}
    pr.update({'last_stage':stage,'last_commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified')),'time':now(),'stages':stages})
    hc.write_json_atomic(pp,pr)
def push(stage,message,keys,verify=None):
    st=load()
    keys=[k for k in keys if (ROOT/k).exists()]; verify=[v for v in (verify or keys) if (ROOT/v).exists()]
    res=gp.commit_and_push(message,keys,verify_files=verify)
    pr=hc.read_json(PUSH,{}) or {}; stages=dict(pr.get('stages') or {})
    stages[stage]={'status':'done','commit':res.get('commit'),'time':now(),'remote_verified':bool(res.get('remote_verified'))}
    pr.update({'last_stage':stage,'last_commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified')),'time':now(),'stages':stages})
    hc.write_json_atomic(PUSH,pr); merge_parent_push(stage,res)
    log(f'PUSH_OK stage={stage} commit={res.get("commit")} verified={res.get("remote_verified")} files={res.get("files_count")}')
    return res
def rows(tid):
    p=Path(TASKS[tid]['run_dir'])/'history.jsonl'
    try: return sum(1 for ln in open(p,encoding='utf-8',errors='replace') if ln.strip()), (Path(TASKS[tid]['run_dir'])/'DONE').exists()
    except Exception: return 0,False
def stage_c0(st):
    name='C0_setup_audit_priority'
    if st['stages'].get(name,{}).get('status')=='done': return
    rv=hc.read_json(ROOT/'batch128_runtime_audit.json',{}) or {}
    if rv.get('all_formal_pass') is not True: log('C0_WAIT_RUNTIME_VALIDATION'); return
    req=['configs/config.json','DDQN_B64_VS_B128_CONFIG_DIFF.json','DQN_B64_VS_B128_CONFIG_DIFF.json','DDPG_B64_VS_B128_CONFIG_DIFF.json','configs/task_order_audit.json','configs/episode_task_mapping_6000.csv','BATCH128_RUNTIME_VALIDATION.md','batch128_runtime_audit.json','docs/SCHEDULING_PRIORITY_CHANGE_RECORD.md','scripts/b128_ddqn_ddpg_train.py','scripts/b128_dqn_train.py']
    if not all((ROOT/x).exists() for x in req): log('C0_NOT_READY'); return
    keys=['configs','scripts','audit','docs','data','tests','README.md','EXPERIMENT_STATE.md','REPRODUCE.md','DDQN_B64_VS_B128_CONFIG_DIFF.json','DQN_B64_VS_B128_CONFIG_DIFF.json','DDPG_B64_VS_B128_CONFIG_DIFF.json','BATCH128_RUNTIME_VALIDATION.md','batch128_runtime_audit.json']
    res=push('C0_setup_audit_priority','K11-A-Batch128-Ablation Stage C0: strict single-variable B64 vs B128 config diffs, original 1000x6 task/order audit+SHA+mapping, actual batch128 runtime validation, scheduler priority/pause record, training code/config',keys,
             verify=['DDQN_B64_VS_B128_CONFIG_DIFF.json','DQN_B64_VS_B128_CONFIG_DIFF.json','DDPG_B64_VS_B128_CONFIG_DIFF.json','configs/task_order_audit.json','BATCH128_RUNTIME_VALIDATION.md','batch128_runtime_audit.json','docs/SCHEDULING_PRIORITY_CHANGE_RECORD.md'])
    st['stages'][name]={'status':'done','time':now(),'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}; save(st)
def stage_c1(st,ms):
    name=f'C1_ep{ms}_training_stage'
    if st['stages'].get(name,{}).get('status')=='done': return
    if not st['stages'].get('C0_setup_audit_priority',{}).get('status')=='done': return
    rs={tid:rows(tid) for tid in IDS}
    if not all(v[0]>=ms for v in rs.values()): return
    marker=ROOT/'stages'/f'route_c_ep{ms}'/'STAGE_DONE.json'
    if not marker.exists():
        run([PY,'-I',str(ROOT/'scripts/b128_train_export.py'),'--milestone',str(ms)],1200)
    sd=hc.read_json(marker,{}) or {}
    # stage report
    L=[f'# Route C Batch128 Training Stage Report — Episode {ms}','',f'Generated: {hc.now_bjt()}','',f'- All three Batch128 runs reached >= {ms} episodes; partial stage metrics (training-stage only; final report uses full 6000 rows and raw Ep5501–6000).','',
       '| Algorithm | Rows | Last500 Reward | Last500 Reward Std | Last500 SR | Last500 L(ms) | Last500 Training SLE | Total Env Steps | Total Updates |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in sd.get('results',[]):
        m=r.get('last500',{}); L.append(f"| {r.get('task_id')} | {r.get('n_rows')} | {m.get('reward_mean'):.6f} | {m.get('reward_std'):.6f} | {m.get('sr',0)*100:.2f}% | {m.get('successful_single_step_latency_ms'):.3f} | {m.get('training_sle'):.6f} | {r.get('total_env_steps')} | {r.get('total_updates')} |")
    L+=['','Stage metrics/windows/reward curves are under `stages/route_c_ep%d/`.'%ms,'']
    rp=ROOT/'stages'/f'route_c_ep{ms}'/f'ROUTE_C_STAGE_EP{ms}_REPORT.md'; hc.write_text_atomic(rp,'\n'.join(L))
    keys=[f'stages/route_c_ep{ms}']
    res=push(name,f'K11-A-Batch128-Ablation Stage C1 ep{ms}: three training stage stats/windows/reward curves at {ms} episodes (DDQN-D3-B128/DQN-B128/DDPG-D2-B128; training-stage partial milestone)',keys,
             verify=[f'stages/route_c_ep{ms}/STAGE_DONE.json',f'stages/route_c_ep{ms}/stage_summary.json',f'stages/route_c_ep{ms}/ROUTE_C_STAGE_EP{ms}_REPORT.md'])
    st['stages'][name]={'status':'done','time':now(),'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}; save(st)
def stage_c2(st):
    name='C2_final_delivery'
    if st['stages'].get(name,{}).get('status')=='done': return
    if not st['stages'].get('C0_setup_audit_priority',{}).get('status')=='done': return
    rs={tid:rows(tid) for tid in IDS}
    if not all(v[0]>=6000 and v[1] for v in rs.values()): return
    log('C2_FINAL_PIPELINE_START')
    run([PY,'-I',str(ROOT/'scripts/b128_runtime_validation.py'),'--include-smoke'],600)
    run([PY,'-I',str(ROOT/'scripts/b128_train_export.py'),'--final'],3600)
    run([PY,'-I',str(ROOT/'scripts/b128_plots.py')],3600)
    # first report generation (GitHub check pending) ensures files exist before push
    run([PY,'-I',str(ROOT/'scripts/b128_final_report.py')],1800)
    keys=['configs','scripts','audit','data','docs','plots','reports','training','stages','final_status','README.md','EXPERIMENT_STATE.md','REPRODUCE.md','K11A_BATCH128_ABLATION_FINAL_REPORT.md','BATCH128_FINAL_ACCEPTANCE_CHECKLIST.md','BATCH128_RUNTIME_VALIDATION.md','DDQN_B64_VS_B128_CONFIG_DIFF.json','DQN_B64_VS_B128_CONFIG_DIFF.json','DDPG_B64_VS_B128_CONFIG_DIFF.json','batch128_runtime_audit.json','BATCH128_COMPLETION_MANIFEST.json']
    res=push(name,'K11-A-Batch128-Ablation Stage C2 FINAL: DDQN-D3-B128/DQN-B128/DDPG-D2-B128 full 6000-episode logs/metrics, B64 vs B128 comparisons, Figures C1-C6, independent final report/acceptance/checkpoint & completion manifests, REPRODUCE',keys,
             verify=['K11A_BATCH128_ABLATION_FINAL_REPORT.md','BATCH128_FINAL_ACCEPTANCE_CHECKLIST.md','BATCH128_RUNTIME_VALIDATION.md','plots/plots_manifest.json','audit/checkpoint_manifest.csv','BATCH128_COMPLETION_MANIFEST.json','training/ddqn_b128/training_summary.json','training/dqn_b128/training_summary.json','training/ddpg_b128/training_summary.json'])
    hc.write_json_atomic(hc.FINAL/'GITHUB_VERIFY.json',{'time':now(),'stage':'C2','commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified')),'verified':bool(res.get('remote_verified')),'stage_c2_commit':res.get('commit'),'stage_c2_verified':bool(res.get('remote_verified'))})
    # regenerate report/acceptance with verified github check then push status update
    run([PY,'-I',str(ROOT/'scripts/b128_final_report.py'),'--allow-partial'],1200)
    keys2=['K11A_BATCH128_ABLATION_FINAL_REPORT.md','BATCH128_FINAL_ACCEPTANCE_CHECKLIST.md','final_status','reports/K11A_BATCH128_ABLATION_FINAL_REPORT.md','reports/BATCH128_FINAL_ACCEPTANCE_CHECKLIST.md']
    res2=push('C2_status_update','K11-A-Batch128-Ablation Stage C2b: record remote-verified final delivery commit and final acceptance/status manifests',keys2,
              verify=['K11A_BATCH128_ABLATION_FINAL_REPORT.md','BATCH128_FINAL_ACCEPTANCE_CHECKLIST.md','final_status/GITHUB_VERIFY.json','final_status/BATCH128_COMPLETION_MANIFEST.json'])
    gv=hc.read_json(hc.FINAL/'GITHUB_VERIFY.json',{}) or {}; gv.update({'stage':'C2','stage_c2_commit':res.get('commit'),'stage_c2_verified':bool(res.get('remote_verified')),'stage_c2b_commit':res2.get('commit'),'stage_c2b_verified':bool(res2.get('remote_verified')),'verified':bool(res.get('remote_verified') and res2.get('remote_verified'))})
    hc.write_json_atomic(hc.FINAL/'GITHUB_VERIFY.json',gv)
    cm=hc.read_json(hc.FINAL/'BATCH128_COMPLETION_MANIFEST.json',{}) or {}; cm['github']=gv; hc.write_json_atomic(hc.FINAL/'BATCH128_COMPLETION_MANIFEST.json',cm); hc.write_json_atomic(ROOT/'BATCH128_COMPLETION_MANIFEST.json',cm)
    st['stages'][name]={'status':'done','time':now(),'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}
    st['stages']['C2_status_update']={'status':'done','time':now(),'commit':res2.get('commit'),'remote_verified':bool(res2.get('remote_verified'))}
    save(st); hc.write_json_atomic(hc.FINAL/'B128_COMPLETE.json',{'time':now(),'complete':True,'stage_c2_commit':res.get('commit'),'stage_c2b_commit':res2.get('commit'),'remote_verified':bool(res.get('remote_verified') and res2.get('remote_verified')),'report':'K11A_BATCH128_ABLATION_FINAL_REPORT.md','figures_manifest':'plots/plots_manifest.json'})
    log(f'C2_COMPLETE commit={res.get("commit")} update={res2.get("commit")}')
def run_once():
    hc.ensure_dirs(); lf=open(hc.OPS/'b128_pipeline.lock','w')
    try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: return 3
    st=load(); st['time']=now(); save(st)
    for fn in (lambda:stage_c0(st),lambda:stage_c1(st,2000),lambda:stage_c1(st,4000),lambda:stage_c2(st)):
        try: fn()
        except Exception as e:
            log(f'STAGE_EXC {type(e).__name__}: {e}'); st['errors'].append({'time':now(),'error':str(e)[:500]}); save(st)
    try: run([PY,'-I',str(ROOT/'scripts/b128_state.py')],120)
    except Exception as e: log(f'B128_STATE_EXC {type(e).__name__}: {e}')
    hc.write_json_atomic(hc.FINAL/'pipeline_heartbeat.json',{'time':now(),'epoch':time.time(),'pid':os.getpid()})
    return 0
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--once',action='store_true'); args=ap.parse_args(); sys.exit(run_once())
