#!/usr/bin/env python3
"""Unified Dev-300 C1 selection for six formal DRL algorithms over candidates [3500..6000].
Reuses independently audited historical results when configuration/SHA/journal valid; supports new
route-A evaluations in this experiment's server dev300 dir. C1 = max unrounded Dev-300 AvgReward;
tie higher SR -> lower success latency -> lower episode -> fixed algorithm order.
No Val-Seen/SLE/training-reward selection."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, shutil, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(HERE))
import ts_common as hc
import ts_metrics as bm
HIST=Path('/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/scripts')
if str(HIST) not in sys.path: sys.path.insert(0,str(HIST))
import co_common as cc
CANDIDATES=[int(x) for x in hc.CONFIG['eval_protocol']['candidate_episodes']]
ALGO_ORDER=['ppo','sac','td3','ddqn','ddpg','dqn']
KEYS=['ppo','sac','td3','ddqn','ddpg','dqn']

def load_tasks():
    tasks,mp,ms,ids=cc.load_tasks('dev300'); ec=hc.CONFIG['eval_protocol']['dev300']
    if len(tasks)!=int(ec['n_tasks']) or ms!=ec['manifest_sha256'] or ids!=ec['task_ids_sha256']:
        raise RuntimeError(f'dev300 manifest mismatch n={len(tasks)} sha={ms} ids={ids}')
    return tasks,mp,ms,ids

def resolve_result(algo,ep):
    meta=hc.CONFIG['eval_algorithms'][algo]; cands=[]
    # new result in this experiment first
    cands.append((hc.SERVER_DEV300/algo/f'ep{ep}','new_route_a_eval_20261229','new',meta.get('source_experiment','')))
    ex=meta.get('existing_dev300') or {}
    eps=ex.get('episodes')
    if ex.get('source')=='k11a_ppo_e_lr5':
        cands.append((Path(ex['dir_template'].format(ep=ep)),'reused_k11a_ppo_e_lr5_verified','reused',ex.get('source_experiment','K11-A-PPO-E-LR5')))
    elif ex.get('source')=='k11a_baseline_final':
        cands.append((Path(ex['dir_template'].format(ep=ep)),'reused_k11a_baseline_final_verified','reused','K11-A-Baseline-Final'))
    elif ex.get('dir_template'):
        if eps is None or int(ep) in [int(x) for x in eps]:
            cands.append((Path(ex['dir_template'].format(ep=ep)),'reused_k11a_baseline_completion_verified','reused','K11-A-Baseline-Completion-TD3-Width'))
    for d,src,kind,se in cands:
        cp=d/'complete.json'; jp=d/'journal.jsonl'; dp=d/'DONE'
        if cp.exists() and dp.exists() and (jp.exists() or (d/'journal.jsonl.gz').exists()):
            return d,src,kind,se
    return None,None,None,None

def candidate_ck(algo,ep):
    meta=hc.CONFIG['eval_algorithms'][algo]; return Path(meta['checkpoint_paths'][str(ep)])

def select_one(algo):
    meta=hc.CONFIG['eval_algorithms'][algo]; lab=meta['label']
    tasks,mp,ms,ids=load_tasks()
    rows=[]; errors=[]; resolved=[]
    for ep in CANDIDATES:
        d,src,kind,se=resolve_result(algo,ep)
        if d is None:
            errors.append(f'missing Dev-300 result ep{ep}'); continue
        cp=d/'complete.json'; jp=d/'journal.jsonl'
        comp=hc.read_json(cp,{}) or {}
        if not comp.get('audit_pass'):
            errors.append(f'complete audit_pass false ep{ep} at {d}'); continue
        ck=candidate_ck(algo,ep)
        if not ck.exists():
            errors.append(f'checkpoint missing ep{ep}: {ck}'); continue
        ck_sha=hc.sha256_file(ck)
        if ck_sha!=comp.get('checkpoint_sha256'):
            errors.append(f'checkpoint SHA mismatch ep{ep}: {ck_sha} vs {comp.get("checkpoint_sha256")} at {d}'); continue
        if int(comp.get('checkpoint_episode',-1))!=int(ep):
            errors.append(f'complete checkpoint_episode mismatch ep{ep} at {d}: {comp.get("checkpoint_episode")}'); continue
        raw=hc.read_jsonl(jp) if jp.exists() else []
        if len(raw)!=300:
            errors.append(f'journal rows {len(raw)} != 300 ep{ep} at {d}'); continue
        try:
            aud=bm.audit_rows(raw,tasks,'dev300',checkpoint_episode=ep,checkpoint_sha256=ck_sha,algorithm=algo,require_deterministic=True)
        except TypeError:
            aud=bm.audit_rows(raw,tasks,'dev300',checkpoint_episode=ep,checkpoint_sha256=ck_sha,algorithm=algo)
        if not aud['audit_pass']:
            errors.append(f'independent audit failed ep{ep} at {d}: {aud["errors"][:4]}'); continue
        m=aud['metrics']; cm=comp.get('metrics') or {}
        maxdiff=0.0
        for ck_m,new_m in (('avg_reward','avg_reward'),('sr','sr'),('success_avg_single_step_latency_ms','L_success_ms'),('success_avg_cumulative_latency_ms','C_success_ms'),('swse','sle_primary')):
            a=cm.get(ck_m); b=m.get(new_m)
            if a is None or b is None:
                if a!=b: maxdiff=max(maxdiff,1.0)
            else: maxdiff=max(maxdiff,abs(float(a)-float(b)))
        if maxdiff>1e-7:
            errors.append(f'recompute mismatch ep{ep} maxdiff={maxdiff} at {d}'); continue
        ph=comp.get('model_param_sha256_at_start')
        row={'algorithm':lab,'algorithm_key':algo,'experiment_name':se or meta.get('source_experiment',''),'task_name':meta.get('task_name',''),
             'candidate_index':CANDIDATES.index(ep),'episode':int(ep),'checkpoint_episode':int(ep),
             'checkpoint_path':str(ck),'checkpoint_sha256':ck_sha,'checkpoint_param_sha256':ph,'checkpoint_source':meta.get('algorithm_family',algo),
             'n_tasks':m['n'],'n_success':m['n_success'],'n_failure':m['n_failure'],'n_zero_service':m['n_zero_service'],
             'average_reward':m['avg_reward'],'dev300_avg_reward':m['avg_reward'],'dev300_avg_reward_unrounded':m['avg_reward'],
             'success_rate':m['sr'],'dev300_sr':m['sr'],'dev300_sr_pct':m['sr_pct'],
             'successful_single_step_latency':m['L_success_ms'],'dev300_success_avg_single_step_latency_ms':m['L_success_ms'],
             'successful_cumulative_latency':m['C_success_ms'],'dev300_success_avg_cumulative_latency_ms':m['C_success_ms'],
             'SLE':m['sle_primary'],'dev300_sle':m['sle_primary'],'dev300_sle_per_task':m['sle_per_task'],
             'dev300_sle_formula_abs_diff':m['sle_formula_abs_diff'],'dev300_sle_auxiliary_only':True,
             'max_node_share':m.get('max_node_share'),'aggregate_normalized_entropy':m.get('aggregate_normalized_entropy'),
             'aggregate_hhi':m.get('hhi'),'most_selected_mec_node':m.get('most_selected_mec_node'),
             'high_concentration_task_share':m.get('single_node_high_concentration_task_share'),
             'mec_counts':json.dumps(m.get('mec_counts',{}),ensure_ascii=False),'expert_counts':json.dumps(m.get('expert_counts',{}),ensure_ascii=False),
             'reward_formula_max_abs_error':m.get('reward_formula_max_abs_error'),'recompute_vs_complete_max_abs_diff':maxdiff,
             'audit_pass':True,'result_source':src,'source_result_dir':str(d),'journal_path':str(jp),'journal_sha256':hc.sha256_file(jp),
             'complete_path':str(cp),'complete_sha256':hc.sha256_file(cp),'selected_by_C1':False,'selected_flag':False,
             'selection_rank':None,'selected_checkpoint_path':None,'selected_checkpoint_sha256':None}
        rows.append(row); resolved.append({'ep':ep,'source_dir':str(d),'result_source':src,'kind':kind})
    if errors or len(rows)!=6:
        raise SystemExit(f'C1 {algo} cannot proceed: rows={len(rows)}/6 errors={errors[:10]}')
    def key(r):
        L=r['successful_single_step_latency']; L=float('inf') if L is None else float(L)
        return (-float(r['average_reward']),-float(r['success_rate']),L,int(r['episode']),ALGO_ORDER.index(algo))
    ranked=sorted(rows,key=key); best=ranked[0]
    for idx,r in enumerate(ranked,1): r['selection_rank']=idx
    for r in rows:
        r['selected_by_C1']=bool(r['episode']==best['episode']); r['selected_flag']=r['selected_by_C1']
        r['selected_checkpoint_path']=best['checkpoint_path']; r['selected_checkpoint_sha256']=best['checkpoint_sha256']
    # canonical selected copy in our server selected_checkpoints
    dst_dir=hc.SERVER_SELECTED/algo; dst_dir.mkdir(parents=True,exist_ok=True); dst=dst_dir/f'{lab}-C1.pt'; tmp=dst.with_name(dst.name+'.tmp')
    shutil.copy2(best['checkpoint_path'],tmp); os.replace(tmp,dst); dsha=hc.sha256_file(dst)
    if dsha!=best['checkpoint_sha256']: raise SystemExit('selected copy SHA mismatch')
    fields=list(rows[0].keys())
    hc.write_csv(hc.DEV300/f'{algo}_dev300_all_candidates.csv',rows,fieldnames=fields)
    hc.write_csv(hc.SERVER_DEV300/algo/'dev300_all_candidates.csv',rows,fieldnames=fields)
    sel=dict(best); sel.update({'model_name':f'{lab}-C1','selected_episode':best['episode'],'selected_server_copy_path':str(dst),
        'selected_server_copy_sha256':dsha,'selected_copy_sha_matches':True,'selection_criterion':hc.CONFIG['eval_protocol']['c1_rule'],
        'selected_at':hc.now_bjt()})
    hc.write_csv(hc.DEV300/f'{algo}_dev300_selection.csv',[sel],fieldnames=list(sel.keys()))
    hc.write_csv(hc.SERVER_DEV300/algo/'dev300_selection.csv',[sel],fieldnames=list(sel.keys()))
    out={'schema':'k11a_task_scale_c1_selection_v1','time':hc.now_bjt(),'algorithm':algo,'label':lab,'candidates':CANDIDATES,'n_candidates':6,
         'all_audit_pass':True,'selected_episode':best['episode'],'selected_checkpoint_path':best['checkpoint_path'],
         'selected_checkpoint_sha256':best['checkpoint_sha256'],'selected_server_copy_path':str(dst),'selected_server_copy_sha256':dsha,
         'selected_metrics':best,'all_candidates':rows,'resolved_sources':resolved,'selection_criterion':hc.CONFIG['eval_protocol']['c1_rule'],
         'used_val_seen_for_selection':False,'sle_used_for_selection':False}
    hc.write_json_atomic(hc.SERVER_DEV300/algo/'selected.json',out); hc.write_json_atomic(hc.DEV300/f'{algo}_selected.json',out)
    L=[f'# {lab} — Dev-300 C1 Selection Report (Six Candidates 3500–6000)','',f'- Generated: {hc.now_bjt()}',
       f'- Candidates: 3500,4000,4500,5000,5500,6000; each 300 Dev-300 tasks, fixed original task order.',
       f'- Selection rule: {hc.CONFIG["eval_protocol"]["c1_rule"]}',
       f'- **Selected: Episode {best["episode"]}**; Dev AvgReward **{best["average_reward"]:.10f}**; SR {best["dev300_sr_pct"]:.2f}%; L_success {best["successful_single_step_latency"]} ms; C_success {best["successful_cumulative_latency"]} ms; SLE(aux) {best["SLE"]}',
       f'- Checkpoint: `{best["checkpoint_path"]}` SHA `{best["checkpoint_sha256"]}`; server selected copy `{dst}` SHA `{dsha}`.',
       '- Resolved sources: '+', '.join(f'Ep{r["ep"]}={r["result_source"]}({r["source_dir"]})' for r in resolved),'',
       '| Rank | Ep | AvgReward | SR% | L ms | C ms | SLE(aux) | maxshare | entropy | Selected | Source |','|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|']
    for r in ranked:
        L.append(f"| {r['selection_rank']} | {r['episode']} | {r['average_reward']:.10f} | {r['dev300_sr_pct']:.2f} | {r['successful_single_step_latency']} | {r['successful_cumulative_latency']} | {r['SLE']} | {r['max_node_share']} | {r['aggregate_normalized_entropy']} | {'YES' if r['selected_by_C1'] else ''} | {r['result_source']} |")
    md='\n'.join(L)+'\n'
    for p in (hc.DEV300/f'{algo}_DEV300_C1_SELECTION_REPORT.md',hc.REPORTS/f'{algo}_DEV300_C1_SELECTION_REPORT.md',hc.SERVER_DEV300/algo/'DEV300_C1_SELECTION_REPORT.md'):
        hc.write_text_atomic(p,md)
    print(json.dumps({'ok':True,'algorithm':algo,'selected_episode':best['episode'],'dev300_average_reward':best['average_reward'],'selected_sha256':best['checkpoint_sha256']},ensure_ascii=False))
    return 0

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--algorithm',choices=KEYS); ap.add_argument('--all',action='store_true'); args=ap.parse_args()
    hc.ensure_dirs()
    if args.all:
        ok=True
        for a in KEYS:
            try: select_one(a)
            except SystemExit as e: ok=False; print('FAIL',a,e)
        return 0 if ok else 1
    if not args.algorithm: raise SystemExit('need --algorithm or --all')
    return select_one(args.algorithm)
if __name__=='__main__': sys.exit(main())
