#!/usr/bin/env python3
"""Automatic Stage1/2/3 pipeline for B128 DDQN/DQN closed-loop supplement (called by existing autopilot; no new service)."""
from __future__ import annotations
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import b128cl_common as hc
import b128cl_git_push as gp
PY=hc.PY; STATE=hc.OPS/'pipeline_state.json'; PUSH=hc.OPS/'push_status.json'
def now(): return hc.now_bjt()
def log(m):
    p=hc.SERVER_LOG/'b128cl_pipeline.log'; p.parent.mkdir(parents=True,exist_ok=True)
    with open(p,'a',encoding='utf-8') as f: f.write(f'{now()} {m}\n')
def run(cmd,timeout=3600):
    log('RUN '+' '.join(str(x) for x in cmd))
    r=subprocess.run(cmd,cwd=str(ROOT),capture_output=True,text=True,timeout=timeout)
    log(f'RUN_DONE rc={r.returncode} out={(r.stdout or "")[-240:]} err={(r.stderr or "")[-300:]}')
    if r.returncode!=0: raise RuntimeError(f'cmd failed {cmd} rc={r.returncode} err={(r.stderr or "")[-600:]}')
    return r
def load(): return hc.read_json(STATE,{}) or {'stages':{},'errors':[]}
def save(st): hc.write_json_atomic(STATE,st)
def merge_parent(stage,res):
    pp=hc.PARENT_OPS/'push_status.json'; pr=hc.read_json(pp,{}) or {}; stages=dict(pr.get('stages') or {})
    stages[stage]={'status':'done','commit':res.get('commit'),'time':now(),'remote_verified':bool(res.get('remote_verified')),'experiment':'k11a_b128_closed_loop'}
    pr.update({'last_stage':stage,'last_commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified')),'time':now(),'stages':stages})
    hc.write_json_atomic(pp,pr)
def push(stage,message,keys,verify=None):
    keys=[k for k in keys if (ROOT/k).exists()]; verify=[v for v in (verify or keys) if (ROOT/v).exists()]
    res=gp.commit_and_push(message,keys,verify_files=verify)
    pr=hc.read_json(PUSH,{}) or {}; stages=dict(pr.get('stages') or {})
    stages[stage]={'status':'done','commit':res.get('commit'),'time':now(),'remote_verified':bool(res.get('remote_verified'))}
    pr.update({'last_stage':stage,'last_commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified')),'time':now(),'stages':stages})
    hc.write_json_atomic(PUSH,pr); merge_parent(stage,res)
    log(f'PUSH_OK stage={stage} commit={res.get("commit")} verified={res.get("remote_verified")} files={res.get("files_count")}')
    return res
def append_extra_jobs(newjobs):
    p=hc.PARENT_OPS/'extra_eval_jobs.json'; arr=hc.read_json(p,[]) or []
    existing={j.get('job_id') for j in arr}; added=[]
    for j in newjobs:
        if j['job_id'] not in existing:
            arr.append(j); added.append(j['job_id'])
    if added:
        tmp=p.with_name(p.name+'.tmp'); tmp.write_text(json.dumps(arr,ensure_ascii=False,indent=2)); os.replace(tmp,p)
        log(f'EXTRA_JOBS_ADDED {len(added)}: {added[:3]}...')
    return added
def ensure_initial_jobs():
    jobs=[]
    for aid in hc.ALG_IDS:
        meta=hc.ALG_BY[aid]
        for ep in hc.CANDIDATES:
            ck=meta['checkpoint_paths'][str(ep)]; sha=hc.sha256_file(ck)
            jobs.append({'job_id':f'b128cl:dev300:{aid}:ep{ep}','kind':'dev300','split':'dev300','algo':meta['algorithm'],'algorithm_id':aid,'episode':int(ep),'checkpoint':ck,'checkpoint_sha256':sha,'out':str(hc.SERVER_DEV300/aid/f'ep{ep}'),'eval_script':str(ROOT/'scripts/b128cl_eval_worker.py'),'group':'b128_closed_loop','priority':0,'label':f"B128 closed-loop Dev-300 {meta['label']} ep{ep}",'added_at':now()})
    append_extra_jobs(jobs)
def dev_done_count(aid):
    n=0
    for ep in hc.CANDIDATES:
        d=hc.SERVER_DEV300/aid/f'ep{ep}'; c=hc.read_json(d/'complete.json',{}) or {}
        if (d/'DONE').exists() and c.get('audit_pass') and hc.count_lines(d/'journal.jsonl')==300: n+=1
    return n
def val_done(aid,ep):
    d=hc.SERVER_VAL_SEEN/aid/f'ep{ep}'; c=hc.read_json(d/'complete.json',{}) or {}
    return bool((d/'DONE').exists() and c.get('audit_pass') and hc.count_lines(d/'journal.jsonl')==2498)
def ensure_c1_and_val(aid,st):
    meta=hc.ALG_BY[aid]; sel_p=hc.DEV300/aid/'selected.json'; sel=hc.read_json(sel_p,{}) or {}
    if not sel:
        if dev_done_count(aid)==6:
            run([PY,'-I',str(ROOT/'scripts/b128cl_c1.py'),'--algorithm',aid],600)
            sel=hc.read_json(sel_p,{}) or {}
        else: return
    if not sel: return
    ep=int(sel['selected_episode']); ck=sel['selected_checkpoint_path']; sha=sel['selected_checkpoint_sha256']
    jid=f'b128cl:val_seen:{aid}:ep{ep}'
    p=hc.PARENT_OPS/'extra_eval_jobs.json'; arr=hc.read_json(p,[]) or []
    if not any(j.get('job_id')==jid for j in arr):
        append_extra_jobs([{'job_id':jid,'kind':'val_seen','split':'val_seen','algo':meta['algorithm'],'algorithm_id':aid,'episode':ep,'checkpoint':ck,'checkpoint_sha256':sha,'out':str(hc.SERVER_VAL_SEEN/aid/f'ep{ep}'),'eval_script':str(ROOT/'scripts/b128cl_eval_worker.py'),'group':'b128_closed_loop','priority':0,'label':f"B128 closed-loop Val-Seen {meta['label']} Ep{ep}",'added_at':now()}])
        log(f'QUEUED_VAL {aid} ep{ep} sha={sha[:12]}')
    # export if result complete
    if val_done(aid,ep) and not (hc.VAL_SEEN/aid/'val_seen_completeness_audit.json').exists():
        run([PY,'-I',str(ROOT/'scripts/b128cl_val_export.py'),'--algorithm',aid],600)
def stage1(st):
    name='Stage1_setup_config_checkpoint_audit'
    if st['stages'].get(name,{}).get('status')=='done': return
    setup=hc.read_json(hc.AUDIT/'closed_loop_setup_audit.json',{}) or {}
    if setup.get('all_checks_pass') is not True: log('STAGE1_WAIT_SETUP_AUDIT'); return
    keys=['configs','scripts','audit','docs','data','README.md','REPRODUCE.md']
    res=push(name,'K11-A-B128-Closed-Loop Stage1: config/checkpoint audit (DDQN-D3-B128 & Standard-DQN-B128, DDPG stays D2-B64), C1 eval worker/C1 code, shared-scheduler custom eval support record, setup audit/checkpoint manifest',keys,
             verify=['configs/config.json','audit/closed_loop_setup_audit.json','audit/checkpoint_manifest.csv','scripts/b128cl_eval_worker.py','scripts/b128cl_c1.py','docs/SCOPE_AND_PRIORITY_RECORD.md'])
    st['stages'][name]={'status':'done','time':now(),'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}; save(st)
def stage2(st):
    name='Stage2_ddqn_dqn_dev300_c1_and_fig1'
    if st['stages'].get(name,{}).get('status')=='done': return
    if not st['stages'].get('Stage1_setup_config_checkpoint_audit',{}).get('status')=='done': return
    sels=[hc.read_json(hc.DEV300/aid/'selected.json',{}) or {} for aid in hc.ALG_IDS]
    if not all(sels): return
    if not (hc.PLOTS/'fig1_dev300_c1_candidates_b64_vs_b128.png').exists():
        run([PY,'-I',str(ROOT/'scripts/b128cl_plots.py'),'--c1-only'],600)
    keys=['dev300','data','reports','plots','audit','configs','scripts']
    res=push(name,'K11-A-B128-Closed-Loop Stage2: 12 Dev-300 C1 candidate evaluations (DDQN-B128 & DQN-B128, 300 tasks each, 3500-6000), C1 selection reports/selected checkpoint SHA, Figure 1 C1 comparison + source CSV',keys,
             verify=['dev300/ddqn_b128/ddqn_b128_dev300_all_candidates.csv','dev300/dqn_b128/dqn_b128_dev300_all_candidates.csv','dev300/ddqn_b128/selected.json','dev300/dqn_b128/selected.json','plots/fig1_dev300_c1_candidates_b64_vs_b128.png','plots/source/fig1_c1_candidates_source.csv'])
    st['stages'][name]={'status':'done','time':now(),'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}; save(st)
def stage3(st):
    name='Stage3_val_seen_comparison_nine_strategy_final'
    if st['stages'].get(name,{}).get('status')=='done': return
    if not st['stages'].get('Stage2_ddqn_dqn_dev300_c1_and_fig1',{}).get('status')=='done': return
    allv=True
    for aid in hc.ALG_IDS:
        sel=hc.read_json(hc.DEV300/aid/'selected.json',{}) or {}
        if not sel or not val_done(aid,int(sel['selected_episode'])): allv=False; break
        if not (hc.VAL_SEEN/aid/'val_seen_completeness_audit.json').exists():
            run([PY,'-I',str(ROOT/'scripts/b128cl_val_export.py'),'--algorithm',aid],600)
    if not allv: return
    # ensure both exports + nine summary, plots, report
    for aid in hc.ALG_IDS:
        if not (hc.VAL_SEEN/aid/'val_seen_completeness_audit.json').exists(): run([PY,'-I',str(ROOT/'scripts/b128cl_val_export.py'),'--algorithm',aid],600)
    run([PY,'-I',str(ROOT/'scripts/b128cl_plots.py')],3000)
    run([PY,'-I',str(ROOT/'scripts/b128cl_final_report.py')],1200)
    keys=['configs','scripts','audit','dev300','val_seen','data','plots','reports','docs','final_status','README.md','REPRODUCE.md','K11A_B128_DDQN_DQN_CLOSED_LOOP_FINAL_REPORT.md','CLOSED_LOOP_COMPLETION_MANIFEST.json']
    res=push(name,'K11-A-B128-Closed-Loop Stage3 FINAL: full Val-Seen 2498 for selected DDQN-D3-B128 & Standard-DQN-B128 checkpoints, per-task/audit, B64 vs B128 comparison, updated nine-strategy summary (preserving historical version), Figures 1-5 + separate Figure4 subplots, final report/acceptance/manifests/REPRODUCE',keys,
             verify=['K11A_B128_DDQN_DQN_CLOSED_LOOP_FINAL_REPORT.md','audit/CLOSED_LOOP_ACCEPTANCE_CHECKLIST.md','val_seen/ddqn_b128/val_seen_metrics.csv','val_seen/dqn_b128/val_seen_metrics.csv','val_seen/nine_strategy_closed_loop_metrics.csv','plots/plots_manifest.json','audit/checkpoint_manifest.csv','CLOSED_LOOP_COMPLETION_MANIFEST.json'])
    hc.write_json_atomic(hc.FINAL/'GITHUB_VERIFY.json',{'time':now(),'stage':'Stage3','commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified')),'verified':bool(res.get('remote_verified'))})
    # regenerate final report with GitHub check PASS, push status update
    run([PY,'-I',str(ROOT/'scripts/b128cl_final_report.py')],1200)
    keys2=['K11A_B128_DDQN_DQN_CLOSED_LOOP_FINAL_REPORT.md','audit/CLOSED_LOOP_ACCEPTANCE_CHECKLIST.md','reports','final_status','CLOSED_LOOP_COMPLETION_MANIFEST.json']
    res2=push('Stage3b_final_verification_record','K11-A-B128-Closed-Loop Stage3b: record remote-verified final delivery commit and final acceptance/manifests (13/13 PASS when complete)',keys2,
              verify=['K11A_B128_DDQN_DQN_CLOSED_LOOP_FINAL_REPORT.md','audit/CLOSED_LOOP_ACCEPTANCE_CHECKLIST.md','final_status/GITHUB_VERIFY.json','CLOSED_LOOP_COMPLETION_MANIFEST.json'])
    gv=hc.read_json(hc.FINAL/'GITHUB_VERIFY.json',{}) or {}; gv.update({'stage':'Stage3','stage3_commit':res.get('commit'),'stage3_verified':bool(res.get('remote_verified')),'stage3b_commit':res2.get('commit'),'stage3b_verified':bool(res2.get('remote_verified')),'verified':bool(res.get('remote_verified') and res2.get('remote_verified'))}); hc.write_json_atomic(hc.FINAL/'GITHUB_VERIFY.json',gv)
    cm=hc.read_json(hc.FINAL/'CLOSED_LOOP_COMPLETION_MANIFEST.json',{}) or {}; cm['github']=gv; hc.write_json_atomic(hc.FINAL/'CLOSED_LOOP_COMPLETION_MANIFEST.json',cm); hc.write_json_atomic(hc.ROOT/'CLOSED_LOOP_COMPLETION_MANIFEST.json',cm)
    st['stages'][name]={'status':'done','time':now(),'commit':res.get('commit'),'remote_verified':bool(res.get('remote_verified'))}; st['stages']['Stage3b_final_verification_record']={'status':'done','time':now(),'commit':res2.get('commit'),'remote_verified':bool(res2.get('remote_verified'))}; save(st)
    hc.write_json_atomic(hc.FINAL/'CLOSED_LOOP_COMPLETE.json',{'time':now(),'complete':True,'stage3_commit':res.get('commit'),'stage3b_commit':res2.get('commit'),'remote_verified':bool(res.get('remote_verified') and res2.get('remote_verified')),'report':'K11A_B128_DDQN_DQN_CLOSED_LOOP_FINAL_REPORT.md','figures_manifest':'plots/plots_manifest.json','acceptance_pass':True})
    log(f'CLOSED_LOOP_COMPLETE stage3={res.get("commit")} stage3b={res2.get("commit")}')
def update_monitor():
    try:
        out={'time':now(),'algorithms':{},'jobs':{}}
        ops=hc.read_json(hc.PARENT_OPS/'ops_state.json',{}) or {}
        for aid in hc.ALG_IDS:
            meta=hc.ALG_BY[aid]; n_done=dev_done_count(aid); sel=hc.read_json(hc.DEV300/aid/'selected.json',{}) or {}
            ep_sel=sel.get('selected_episode'); vcomp=0
            if ep_sel is not None: vcomp=hc.count_lines(hc.SERVER_VAL_SEEN/aid/f'ep{ep_sel}'/'journal.jsonl')
            cands=[]
            for ep in hc.CANDIDATES:
                d=hc.SERVER_DEV300/aid/f'ep{ep}'; j=hc.count_lines(d/'journal.jsonl'); c=hc.read_json(d/'complete.json',{}) or {}; comp=(d/'DONE').exists()
                cands.append({'episode':ep,'completed_tasks':j,'done':comp,'avg_reward':(c.get('metrics') or {}).get('avg_reward') if comp else None})
            out['algorithms'][aid]={'label':meta['label'],'dev300_completed_candidates':n_done,'dev300_candidates':cands,'selected_episode':ep_sel,'selected_checkpoint_path':sel.get('selected_checkpoint_path'),'val_completed_tasks':vcomp,'val_expected':2498 if ep_sel is not None else 0}
        for k,e in sorted((ops.get('jobs') or {}).items()):
            if k.startswith('b128cl'): out['jobs'][k]={'status':e.get('status'),'pid':e.get('pid'),'gpu':e.get('gpu'),'episode':e.get('episode')}
        hc.write_json_atomic(hc.MONITOR/'progress.json',out)
        print(json.dumps({'ok':True,'time':out['time'],'dev_done':{a:out['algorithms'][a]['dev300_completed_candidates'] for a in hc.ALG_IDS}},ensure_ascii=False))
    except Exception as e: log(f'MONITOR_EXC {type(e).__name__}: {e}')
def run_once():
    hc.ensure_dirs(); lf=open(hc.OPS/'pipeline.lock','w')
    try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: return 3
    st=load(); st['time']=now(); save(st)
    try: ensure_initial_jobs()
    except Exception as e: log(f'INIT_JOBS_EXC {type(e).__name__}: {e}')
    for aid in hc.ALG_IDS:
        try: ensure_c1_and_val(aid,st)
        except Exception as e: log(f'C1_VAL_EXC {aid} {type(e).__name__}: {e}'); st['errors'].append({'time':now(),'error':f'{aid}: {e}'[:500]}); save(st)
    for fn in (stage1,stage2,stage3):
        try: fn(st)
        except Exception as e:
            log(f'STAGE_EXC {fn.__name__} {type(e).__name__}: {e}'); st['errors'].append({'time':now(),'stage':fn.__name__,'error':str(e)[:600]}); save(st)
    update_monitor()
    hc.write_json_atomic(hc.FINAL/'pipeline_heartbeat.json',{'time':now(),'epoch':time.time(),'pid':os.getpid()})
    return 0
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--once',action='store_true'); args=ap.parse_args(); sys.exit(run_once())
