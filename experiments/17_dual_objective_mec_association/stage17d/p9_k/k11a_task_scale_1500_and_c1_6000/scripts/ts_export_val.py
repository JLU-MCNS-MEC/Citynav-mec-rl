#!/usr/bin/env python3
"""Audit and export Val-Seen 2498 closed-loop result for selected C1 checkpoint.
Uses new route-A val result if present; otherwise reuses a verified existing result whose checkpoint
episode/SHA, config, 2498 unique tasks/order, deterministic mode, and raw audit all match."""
import argparse,csv,gzip,json,sys
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import ts_common as hc, ts_metrics as bm
HIST=Path('/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/scripts')
if str(HIST) not in sys.path: sys.path.insert(0,str(HIST))
import co_common as cc
LAB={'ppo':'PPO','sac':'SAC','td3':'TD3','ddqn':'DDQN','ddpg':'DDPG','dqn':'DQN'}
def resolve_val_dir(algo,ep,ck_sha):
    meta=hc.CONFIG['eval_algorithms'][algo]
    cands=[]
    cands.append((hc.SERVER_VAL_SEEN/algo/f'ep{ep}','new_route_a_val_seen_20261229','new'))
    ev=meta.get('existing_val_seen') or {}
    if ev.get('server_dir') and int(ev.get('episode',-1))==int(ep) and ev.get('checkpoint_sha256')==ck_sha:
        src='reused_'+str(ev.get('source_tag') or ('k11a_ppo_e_lr5' if algo=='ppo' else 'k11a_td3_c1_late' if algo=='td3' else 'k11a_baseline_completion'))+'_val_seen_verified'
        cands.append((Path(ev['server_dir']),src,'reused'))
    for d,src,kind in cands:
        cp=d/'complete.json'; dp=d/'DONE'
        if cp.exists() and dp.exists():
            comp=hc.read_json(cp,{}) or {}
            if comp.get('audit_pass') and comp.get('checkpoint_sha256')==ck_sha and int(comp.get('checkpoint_episode',-1))==int(ep):
                return d,src,kind,comp
    return None,None,None,None
def load_rows(d):
    for fn in ('journal.jsonl','journal.jsonl.gz'):
        p=d/fn
        if p.exists():
            if fn.endswith('.gz'):
                with gzip.open(p,'rt',encoding='utf-8') as f: return [json.loads(l) for l in f if l.strip()],str(p)
            return hc.read_jsonl(p),str(p)
    p=d/'task_rows.csv.gz'
    if p.exists():
        with gzip.open(p,'rt',encoding='utf-8') as f: return list(csv.DictReader(f)),str(p)
    return [],None
def export_one(algo):
    meta=hc.CONFIG['eval_algorithms'][algo]; lab=meta['label']
    sel=hc.read_json(hc.SERVER_DEV300/algo/'selected.json',{}) or hc.read_json(hc.DEV300/f'{algo}_selected.json',{}) or {}
    if not sel: raise SystemExit(f'no C1 selection for {algo}')
    ep=int(sel['selected_episode']); ck=Path(sel['selected_checkpoint_path']); ck_sha=hc.sha256_file(ck)
    if ck_sha!=sel.get('selected_checkpoint_sha256'): raise SystemExit(f'selected checkpoint SHA mismatch {algo}')
    d,src,kind,comp=resolve_val_dir(algo,ep,ck_sha)
    if d is None: raise SystemExit(f'Val-Seen result not available for {algo} ep{ep} sha {ck_sha[:12]}; must run new Val-Seen')
    rows,jp=load_rows(d); tasks,mp,ms,ids=cc.load_tasks('val_seen'); ec=hc.CONFIG['eval_protocol']['val_seen']
    if len(tasks)!=2498 or ms!=ec['manifest_sha256'] or ids!=ec['task_ids_sha256']: raise SystemExit('val manifest mismatch')
    if len(rows)!=2498: raise SystemExit(f'rows {len(rows)} != 2498 at {d}')
    try: aud=bm.audit_rows(rows,tasks,'val_seen',checkpoint_episode=ep,checkpoint_sha256=ck_sha,algorithm=algo,require_deterministic=True)
    except TypeError: aud=bm.audit_rows(rows,tasks,'val_seen',checkpoint_episode=ep,checkpoint_sha256=ck_sha,algorithm=algo)
    if not aud['audit_pass']: raise SystemExit(f'val independent audit failed {algo}: {aud["errors"][:5]}')
    m=aud['metrics']; cm=comp.get('metrics') or {}; diffs={}
    for a,b in (('avg_reward','avg_reward'),('sr','sr'),('success_avg_single_step_latency_ms','L_success_ms'),('success_avg_cumulative_latency_ms','C_success_ms'),('swse','sle_primary')):
        if cm.get(a) is not None and m.get(b) is not None: diffs[a]=abs(float(cm[a])-float(m[b]))
    if diffs and max(diffs.values())>1e-7: raise SystemExit(f'val recompute mismatch {algo}: {diffs}')
    outdir=hc.VAL_SEEN/algo; outdir.mkdir(parents=True,exist_ok=True)
    # per task csv.gz
    keys=[]
    for r in rows[:1]:
        for k,v in r.items():
            if not isinstance(v,(dict,list)): keys.append(k)
    with gzip.open(outdir/'val_seen_per_task.csv.gz','wt',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore'); w.writeheader()
        for r in rows: w.writerow({k:r.get(k) for k in keys})
    ids_seen=[str(r.get('task_id')) for r in rows]; uniq=len(set(ids_seen))
    metric_row={'algorithm_key':algo,'algorithm':lab,'selected_checkpoint_episode':ep,'checkpoint_path':str(ck),'checkpoint_sha256':ck_sha,
      'C1_candidates':'3500,4000,4500,5000,5500,6000','result_source':src,'source_val_journal_path':jp,'source_val_journal_sha256':hc.sha256_file(jp),
      'source_val_dir':str(d),'n_tasks':m['n'],'n_success':m['n_success'],'n_failure':m['n_failure'],'n_zero_service':m['n_zero_service'],
      'avg_reward':m['avg_reward'],'sr':m['sr'],'sr_pct':m['sr_pct'],'L_success_ms':m['L_success_ms'],'C_success_ms':m['C_success_ms'],
      'sle':m['sle_primary'],'SLE':m['sle_primary'],'sle_per_task':m['sle_per_task'],'sle_formula_abs_diff':m['sle_formula_abs_diff'],
      'max_node_share':m.get('max_node_share'),'aggregate_normalized_entropy':m.get('aggregate_normalized_entropy'),'aggregate_hhi':m.get('hhi'),
      'most_selected_mec_node':m.get('most_selected_mec_node'),'high_concentration_task_share':m.get('single_node_high_concentration_task_share'),
      'mec_counts':json.dumps(m.get('mec_counts',{}),ensure_ascii=False),'expert_counts':json.dumps(m.get('expert_counts',{}),ensure_ascii=False),
      'reward_formula_max_abs_error':m.get('reward_formula_max_abs_error'),'recompute_vs_complete_max_abs_diff':max(diffs.values()) if diffs else 0.0,
      'audit_pass':True,'unique_task_ids':uniq}
    hc.write_csv(outdir/'val_seen_metrics.csv',[metric_row],fieldnames=list(metric_row.keys())); hc.write_json_atomic(hc.VAL_SEEN/f'{algo}_val_seen_metrics.json',metric_row)
    act=[]
    for r in rows:
        act.append({'task_id':r.get('task_id'),'order_idx':r.get('order_idx'),'success':r.get('success'),
                    'selected_mec_counts':json.dumps(r.get('selected_mec_counts'),ensure_ascii=False) if isinstance(r.get('selected_mec_counts'),(dict,list)) else r.get('selected_mec_counts'),
                    'expert_selection_counts':json.dumps(r.get('expert_selection_counts'),ensure_ascii=False) if isinstance(r.get('expert_selection_counts'),(dict,list)) else r.get('expert_selection_counts')})
    hc.write_csv(outdir/'action_distribution.csv',act,fieldnames=['task_id','order_idx','success','selected_mec_counts','expert_selection_counts'])
    terms=Counter(str(r.get('termination_reason') or r.get('failure_reason') or r.get('terminal_reason') or ('success' if r.get('success') else 'unknown')) for r in rows)
    fs=[{'algorithm_key':algo,'termination_reason':k,'count':v,'share':v/len(rows)} for k,v in sorted(terms.items(),key=lambda kv:-kv[1])]
    hc.write_csv(outdir/'failure_statistics.csv',fs,fieldnames=['algorithm_key','termination_reason','count','share'])
    audit={'schema':'k11a_task_scale_val_seen_export_audit_v1','time':hc.now_bjt(),'algorithm':algo,'selected_episode':ep,'checkpoint_path':str(ck),
      'checkpoint_sha256':ck_sha,'result_source':src,'source_val_dir':str(d),'n_rows':len(rows),'n_tasks_expected':2498,'unique_task_ids':uniq,
      'task_order_matches_manifest':all(str(r.get('task_id'))==str(t['episode_id']) and int(r.get('task_index',-1))==int(t['index']) for r,t in zip(rows,tasks)),
      'audit_pass':True,'errors':aud['errors'],'metrics':m,'recompute_vs_complete_diffs':diffs,'C1_candidates_used':[3500,4000,4500,5000,5500,6000],
      'val_seen_used_for_selection':False,'sharding':False}
    hc.write_json_atomic(outdir/'val_seen_completeness_audit.json',audit)
    rep=[f'# {lab} — Val-Seen Complete 2498 Closed-Loop Report','',f'- Generated: {hc.now_bjt()}',
         f'- Selected C1 checkpoint: Episode {ep} (C1 candidates strictly 3500–6000)',
         f'- Checkpoint: `{ck}` SHA256 `{ck_sha}`',
         f'- Result source: **{src}**; source dir `{d}`; tasks={m["n"]} (expected 2498), unique={uniq}, order_match={audit["task_order_matches_manifest"]}, audit_pass=True',
         f'- **AvgReward={m["avg_reward"]:.10f}; SR={m["sr_pct"]:.4f}% ({m["n_success"]}/{m["n"]}); L_success={m["L_success_ms"]:.4f} ms; C_success={m["C_success_ms"]:.4f} ms; SLE={m["sle_primary"]:.6f}**',
         f'- Action concentration: node={m.get("most_selected_mec_node")}, max_node_share={m.get("max_node_share")}, norm_entropy={m.get("aggregate_normalized_entropy")}, HHI={m.get("hhi")}',
         f'- Failure stats: {fs}','']
    hc.write_text_atomic(outdir/'val_seen_report.md','\n'.join(rep)+'\n')
    rebuild_summary()
    print(json.dumps({'ok':True,'algorithm':algo,'selected_episode':ep,'result_source':src,'audit_pass':True,'metrics':{k:m.get(k) for k in ('n','avg_reward','sr_pct','L_success_ms','C_success_ms','sle_primary')}},ensure_ascii=False))
    return 0
def rebuild_summary():
    summ=[]
    order=['ppo','sac','td3','ddqn','ddpg','dqn']
    for a in order:
        p=hc.VAL_SEEN/a/'val_seen_metrics.csv'
        if p.exists():
            rr=list(csv.DictReader(open(p)));
            if rr: summ.append(rr[0])
    fp=hc.VAL_SEEN/'fixed_strategies_metrics.csv'
    if fp.exists():
        for r in csv.DictReader(open(fp)):
            summ.append({'algorithm_key':r.get('strategy_key'),'algorithm':r.get('strategy_label'),'selected_checkpoint_episode':'','checkpoint_path':'','checkpoint_sha256':'',
             'C1_candidates':'','result_source':r.get('result_source','historical_fixed_policy_reused'),'n_tasks':r.get('n_tasks'),'n_success':r.get('n_success'),'n_failure':r.get('n_failure'),'n_zero_service':r.get('n_zero_service'),
             'avg_reward':r.get('avg_reward'),'sr':r.get('sr'),'sr_pct':r.get('sr_pct'),'L_success_ms':r.get('L_success_ms'),'C_success_ms':r.get('C_success_ms'),'sle':r.get('sle'),'SLE':r.get('SLE'),
             'max_node_share':r.get('max_node_share'),'aggregate_normalized_entropy':r.get('aggregate_normalized_entropy'),'aggregate_hhi':r.get('aggregate_hhi'),'most_selected_mec_node':r.get('most_selected_mec_node'),
             'high_concentration_task_share':r.get('high_concentration_task_share'),'mec_counts':r.get('mec_counts'),'expert_counts':r.get('expert_counts'),'reward_formula_max_abs_error':r.get('reward_formula_max_abs_error'),'audit_pass':r.get('audit_pass')})
    if summ:
        fields=[]
        for r in summ:
            for k in r:
                if k not in fields: fields.append(k)
        hc.write_csv(hc.VAL_SEEN/'val_seen_all_strategies_metrics.csv',summ,fieldnames=fields); hc.write_csv(hc.DATA/'val_seen_all_strategies_metrics.csv',summ,fieldnames=fields)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--algorithm',choices=list(LAB)); args=ap.parse_args(); hc.ensure_dirs()
    return export_one(args.algorithm)
if __name__=='__main__': sys.exit(main())
