#!/usr/bin/env python3
"""Audit/export full Val-Seen 2498 closed-loop result for B128 DDQN/DQN selected C1 checkpoint."""
from __future__ import annotations
import argparse,csv,gzip,json,math,sys
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import b128cl_common as hc
import ts_metrics as bm
HIST=Path('/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/scripts')
if str(HIST) not in sys.path: sys.path.insert(0,str(HIST))
import co_common as cc

def export_one(aid):
    meta=hc.ALG_BY[aid]; algo=meta['algorithm']; lab=meta['label']
    sel=hc.read_json(hc.DEV300/aid/'selected.json',{}) or hc.read_json(hc.AUDIT/f'{aid}_c1_selected.json',{}) or {}
    if not sel: raise SystemExit(f'no C1 selection for {aid}')
    ep=int(sel['selected_episode']); ck=Path(sel['selected_checkpoint_path']); ck_sha=hc.sha256_file(ck)
    if ck_sha!=sel.get('selected_checkpoint_sha256'): raise SystemExit(f'selected checkpoint SHA mismatch {aid}')
    d=hc.SERVER_VAL_SEEN/aid/f'ep{ep}'; comp=hc.read_json(d/'complete.json',{}) or {}
    if not ((d/'DONE').exists() and comp.get('audit_pass') and comp.get('checkpoint_sha256')==ck_sha and int(comp.get('checkpoint_episode',-1))==int(ep)):
        raise SystemExit(f'Val-Seen result not complete/audited for {aid} ep{ep} at {d}')
    rows=hc.read_jsonl(d/'journal.jsonl')
    tasks,mp,ms,ids=cc.load_tasks('val_seen'); ec=CFG=hc.CONFIG['eval_protocol']['val_seen']
    if len(tasks)!=2498 or ms!=CFG['manifest_sha256'] or ids!=CFG['task_ids_sha256']: raise SystemExit('val manifest mismatch')
    if len(rows)!=2498: raise SystemExit(f'rows {len(rows)} != 2498 at {d}')
    try: aud=bm.audit_rows(rows,tasks,'val_seen',checkpoint_episode=ep,checkpoint_sha256=ck_sha,algorithm=algo,require_deterministic=True)
    except TypeError: aud=bm.audit_rows(rows,tasks,'val_seen',checkpoint_episode=ep,checkpoint_sha256=ck_sha,algorithm=algo)
    if not aud['audit_pass']: raise SystemExit(f'val independent audit failed {aid}: {aud["errors"][:5]}')
    m=aud['metrics']; cm=comp.get('metrics') or {}; diffs={}
    for a,b in (('avg_reward','avg_reward'),('sr','sr'),('success_avg_single_step_latency_ms','L_success_ms'),('success_avg_cumulative_latency_ms','C_success_ms'),('swse','sle_primary')):
        if cm.get(a) is not None and m.get(b) is not None: diffs[a]=abs(float(cm[a])-float(m[b]))
    if diffs and max(diffs.values())>1e-7: raise SystemExit(f'val recompute mismatch {aid}: {diffs}')
    ext=cc.compute_extended_metrics(rows)
    order_ok=all(str(r.get('task_id'))==str(t['episode_id']) and int(r.get('task_index',-1))==int(t['index']) and int(r.get('order_idx',-1))==i for i,(r,t) in enumerate(zip(rows,tasks)))
    if not order_ok: raise SystemExit('val task order mismatch')
    uniq=len({str(r.get('task_id')) for r in rows})
    # additional detailed stats from raw rows
    nav=[int(r.get('navigation_steps',r.get('decision_steps',r.get('valid_service_steps',0))) or 0) for r in rows]
    succ=[bool(r.get('success')) for r in rows]
    nav_succ=[n for n,s in zip(nav,succ) if s]
    node_tot=defaultdict(float); exp_tot=defaultdict(float); term=Counter()
    for r in rows:
        mc=r.get('selected_mec_counts') or r.get('mec_selection_counts') or {}
        if isinstance(mc,str):
            try: mc=json.loads(mc)
            except Exception: mc={}
        if isinstance(mc,dict):
            for k,v in mc.items():
                try: node_tot[str(k)]+=float(v)
                except Exception: pass
        elif isinstance(mc,list):
            for i,v in enumerate(mc): node_tot[str(i)]+=float(v or 0)
        ec_=r.get('expert_selection_counts') or r.get('selected_expert_counts') or {}
        if isinstance(ec_,str):
            try: ec_=json.loads(ec_)
            except Exception: ec_={}
        if isinstance(ec_,dict):
            for k,v in ec_.items():
                try: exp_tot[str(k)]+=float(v)
                except Exception: pass
        term[str(r.get('termination_reason') or r.get('failure_reason') or r.get('terminal_reason') or ('success' if r.get('success') else 'unknown'))]+=1
    node_sum=sum(node_tot.values()); node_ratios={str(i):(node_tot.get(str(i),0.0)/node_sum if node_sum>0 else 0.0) for i in range(10)}
    exp_sum=sum(exp_tot.values()); exp_ratios={k:(exp_tot.get(k,0.0)/exp_sum if exp_sum>0 else 0.0) for k in sorted(exp_tot)}
    p=np.asarray([node_ratios[str(i)] for i in range(10) if node_ratios[str(i)]>0],float)
    ent=float(-(p*np.log(p)).sum()/math.log(10)) if len(p)>0 else None
    max_share=max(node_ratios.values()) if node_ratios else None
    outdir=hc.VAL_SEEN/aid; outdir.mkdir(parents=True,exist_ok=True)
    keys=[]
    for r in rows[:1]:
        for k,v in r.items():
            if not isinstance(v,(dict,list)): keys.append(k)
    with gzip.open(outdir/'val_seen_per_task.csv.gz','wt',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore'); w.writeheader()
        for r in rows: w.writerow({k:r.get(k) for k in keys})
    metric_row={'algorithm_key':algo,'algorithm_id':aid,'algorithm':lab,'batch_size':128,'selected_checkpoint_episode':ep,'checkpoint_path':str(ck),'checkpoint_sha256':ck_sha,
      'C1_candidates':'3500,4000,4500,5000,5500,6000','result_source':'new_b128_closed_loop_val_seen_20261229','source_val_journal_path':str(d/'journal.jsonl'),'source_val_journal_sha256':hc.sha256_file(d/'journal.jsonl'),'source_val_dir':str(d),
      'n_tasks':m['n'],'n_success':m['n_success'],'n_failure':m['n_failure'],'n_zero_service':m['n_zero_service'],
      'avg_reward':m['avg_reward'],'sr':m['sr'],'sr_pct':m['sr_pct'],'L_success_ms':m['L_success_ms'],'C_success_ms':m['C_success_ms'],
      'sle':m['sle_primary'],'SLE':m['sle_primary'],'sle_per_task':m['sle_per_task'],'sle_formula_abs_diff':m['sle_formula_abs_diff'],
      'sle_swse_per_task_sum_div_n':ext.get('swse'),'sle_swse_sr_formula':ext.get('swse_sr_times_latency_formula'),'sle_swse_formula_abs_diff':ext.get('swse_formula_max_abs_diff'),
      'avg_navigation_steps':float(np.mean(nav)) if nav else None,'success_avg_navigation_steps':float(np.mean(nav_succ)) if nav_succ else None,
      'max_node_share':m.get('max_node_share'),'aggregate_normalized_entropy':m.get('aggregate_normalized_entropy'),'aggregate_hhi':m.get('hhi'),
      'max_node_share_manual':max_share,'normalized_entropy_manual':ent,'most_selected_mec_node':m.get('most_selected_mec_node'),'high_concentration_task_share':m.get('single_node_high_concentration_task_share'),
      'mec_counts':json.dumps({str(i):int(node_tot.get(str(i),0)) for i in range(10)},ensure_ascii=False),'expert_counts':json.dumps({k:int(v) for k,v in sorted(exp_tot.items())},ensure_ascii=False),
      'node_selection_ratios':json.dumps(node_ratios,ensure_ascii=False),'expert_selection_ratios':json.dumps(exp_ratios,ensure_ascii=False),
      'failure_reason_distribution':json.dumps(dict(term),ensure_ascii=False),'reward_formula_max_abs_error':m.get('reward_formula_max_abs_error'),
      'recompute_vs_complete_max_abs_diff':max(diffs.values()) if diffs else 0.0,'audit_pass':True,'unique_task_ids':uniq}
    hc.write_csv(outdir/'val_seen_metrics.csv',[metric_row],fieldnames=list(metric_row.keys()))
    hc.write_json_atomic(outdir/'val_seen_metrics.json',metric_row)
    act=[{'task_id':r.get('task_id'),'order_idx':r.get('order_idx'),'success':r.get('success'),'selected_mec_counts':json.dumps(r.get('selected_mec_counts'),ensure_ascii=False) if isinstance(r.get('selected_mec_counts'),(dict,list)) else r.get('selected_mec_counts'),'expert_selection_counts':json.dumps(r.get('expert_selection_counts'),ensure_ascii=False) if isinstance(r.get('expert_selection_counts'),(dict,list)) else r.get('expert_selection_counts')} for r in rows]
    hc.write_csv(outdir/'action_distribution.csv',act,fieldnames=['task_id','order_idx','success','selected_mec_counts','expert_selection_counts'])
    fs=[{'algorithm_key':aid,'termination_reason':k,'count':v,'share':v/len(rows)} for k,v in sorted(term.items(),key=lambda kv:-kv[1])]
    hc.write_csv(outdir/'failure_statistics.csv',fs,fieldnames=['algorithm_key','termination_reason','count','share'])
    audit={'schema':'k11a_b128_closed_loop_val_seen_audit_v1','time':hc.now_bjt(),'algorithm_id':aid,'algorithm':algo,'label':lab,'selected_episode':ep,'checkpoint_path':str(ck),'checkpoint_sha256':ck_sha,'result_source':'new_b128_closed_loop_val_seen_20261229','source_val_dir':str(d),'n_rows':len(rows),'n_tasks_expected':2498,'unique_task_ids':uniq,'task_order_matches_manifest':order_ok,'audit_pass':True,'errors':aud['errors'],'metrics':m,'extended_metrics_swse_check':ext.get('swse_formula_max_abs_diff'),'recompute_vs_complete_diffs':diffs,'C1_candidates_used':[3500,4000,4500,5000,5500,6000],'val_seen_used_for_selection':False,'sharding':False}
    hc.write_json_atomic(outdir/'val_seen_completeness_audit.json',audit)
    # update summary
    summ=[]; order=['ppo','sac','ddqn_b128','ddpg','dqn_b128','td3']
    # reuse seven known audited metrics from parent task_scale (read csv)
    porder=[('ppo','PPO-LR5-Decay','PPO'),('sac','SAC-S3','SAC'),('ddpg','DDPG-D2-B64','DDPG'),('td3','TD3-T0','TD3')]
    for key,disp,srcname in porder:
        p=hc.PARENT/'val_seen'/key/'val_seen_metrics.csv'
        if p.exists():
            rr=list(csv.DictReader(open(p)))
            if rr:
                r=rr[0]; summ.append({'strategy':disp,'group':'DRL','algorithm_key':key,'selected_checkpoint_episode':r.get('selected_checkpoint_episode'),'checkpoint_path':r.get('checkpoint_path'),'checkpoint_sha256':r.get('checkpoint_sha256'),'n_tasks':r.get('n_tasks'),'avg_reward':float(r['avg_reward']),'sr':float(r['sr']),'sr_pct':float(r['sr_pct']),'L_success_ms':float(r['L_success_ms']),'C_success_ms':float(r['C_success_ms']),'sle':float(r['sle']),'max_node_share':r.get('max_node_share'),'aggregate_normalized_entropy':r.get('aggregate_normalized_entropy'),'result_source':r.get('result_source'),'audit_pass':str(r.get('audit_pass')).lower()=='true'})
    for aid2 in hc.ALG_IDS:
        p=hc.VAL_SEEN/aid2/'val_seen_metrics.csv'
        if p.exists():
            r=list(csv.DictReader(open(p)))[0]
            summ.append({'strategy':hc.ALG_BY[aid2]['label'],'group':'DRL','algorithm_key':aid2,'selected_checkpoint_episode':r.get('selected_checkpoint_episode'),'checkpoint_path':r.get('checkpoint_path'),'checkpoint_sha256':r.get('checkpoint_sha256'),'n_tasks':r.get('n_tasks'),'avg_reward':float(r['avg_reward']),'sr':float(r['sr']),'sr_pct':float(r['sr_pct']),'L_success_ms':float(r['L_success_ms']),'C_success_ms':float(r['C_success_ms']),'sle':float(r['sle']),'max_node_share':r.get('max_node_share'),'aggregate_normalized_entropy':r.get('aggregate_normalized_entropy'),'result_source':r.get('result_source'),'audit_pass':True})
    fp=hc.PARENT/'val_seen'/'fixed_strategies_metrics.csv'
    if fp.exists():
        for r in csv.DictReader(open(fp)):
            summ.append({'strategy':r.get('strategy_label'),'group':'FIXED','algorithm_key':r.get('strategy_key'),'selected_checkpoint_episode':'','checkpoint_path':'','checkpoint_sha256':'','n_tasks':int(r['n_tasks']),'avg_reward':float(r['avg_reward']),'sr':float(r['sr']),'sr_pct':float(r['sr_pct']),'L_success_ms':float(r['L_success_ms']),'C_success_ms':float(r['C_success_ms']),'sle':float(r['sle']),'max_node_share':r.get('max_node_share'),'aggregate_normalized_entropy':r.get('aggregate_normalized_entropy'),'result_source':r.get('result_source'),'audit_pass':str(r.get('audit_pass')).lower()=='true'})
    order9=['PPO-LR5-Decay','SAC-S3','DDQN-D3-B128','DDPG-D2-B64','Standard-DQN-B128','TD3-T0','Min-Latency','Max-Quality-SR','RAGA-SR']
    by={r['strategy']:r for r in summ}; fmt9=[by[k] for k in order9 if k in by]
    if len(fmt9)==9:
        hc.write_csv(hc.VAL_SEEN/'nine_strategy_closed_loop_metrics.csv',fmt9,fieldnames=list(fmt9[0].keys())); hc.write_csv(hc.DATA/'nine_strategy_closed_loop_metrics.csv',fmt9,fieldnames=list(fmt9[0].keys()))
    rep=[f'# {lab} — Val-Seen 2498 Complete Closed-Loop Report (B128 Supplement)','',f'- Generated: {hc.now_bjt()}',f'- Selected C1 checkpoint: Episode {ep}; candidates strictly 3500–6000; new B128 checkpoint only',f'- Checkpoint: `{ck}` SHA256 `{ck_sha}`',f'- Result: n=2498 unique={uniq} order_match={order_ok} audit_pass=True; no sharding, no online learning/replay updates',f"- **AvgReward={m['avg_reward']:.10f}; SR={m['sr_pct']:.4f}% ({m['n_success']}/{m['n']}); L_success={m['L_success_ms']:.4f} ms; C_success={m['C_success_ms']:.4f} ms; SLE={m['sle_primary']:.6f}**",f"- SLE dual verification: per-task sum(S_i*R_i)/N={ext.get('swse')} vs SR*(1-0.9*L/400)={ext.get('swse_sr_times_latency_formula')} diff={ext.get('swse_formula_max_abs_diff')}",f'- max_node_share={m.get("max_node_share")}, norm_entropy={m.get("aggregate_normalized_entropy")}, node ratios={json.dumps(node_ratios,ensure_ascii=False)}',f'- failure distribution={dict(term)}','']
    hc.write_text_atomic(outdir/'val_seen_report.md','\n'.join(rep)+'\n')
    print(json.dumps({'ok':True,'algorithm_id':aid,'selected_episode':ep,'audit_pass':True,'metrics':{k:m.get(k) for k in ('n','avg_reward','sr_pct','L_success_ms','C_success_ms','sle_primary')},'swse':ext.get('swse'),'swse_formula_diff':ext.get('swse_formula_max_abs_diff'),'nine_summary_written':len(fmt9)==9},ensure_ascii=False))
    return 0
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--algorithm',choices=hc.ALG_IDS,required=True); args=ap.parse_args(); hc.ensure_dirs(); return export_one(args.algorithm)
if __name__=='__main__': sys.exit(main())
