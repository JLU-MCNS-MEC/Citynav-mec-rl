#!/usr/bin/env python3
"""Unified Dev-300 C1 selection for 5 DRL algorithms (PPO reused; DDQN/DDPG/DQN/SAC new).
C1 = maximize unrounded mean K10-A reward on fixed Dev-300 (300 tasks); tie:
higher SR -> lower L_success -> lower episode -> fixed algorithm order.
No SLE/SR-only/Val-Seen used for selection. Independent recomputation from raw journals."""
from __future__ import annotations
import argparse, hashlib, json, math, shutil, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(HERE))
import bc_common as hc
import bc_metrics as bm
HIST_SCRIPTS=Path('/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/scripts')
if str(HIST_SCRIPTS) not in sys.path: sys.path.insert(0,str(HIST_SCRIPTS))
import co_common as cc

CANDIDATES=[int(x) for x in hc.CONFIG['eval_protocol']['candidate_episodes']]
ALGO_ORDER=['ppo','ddqn','ddpg','dqn','sac']

def load_split_tasks(split):
    tasks,mpath,msha,ids_sha=cc.load_tasks(split)
    cfg=hc.CONFIG['eval_protocol'][split]
    if len(tasks)!=int(cfg['n_tasks']): raise RuntimeError(f'{split} n_tasks mismatch {len(tasks)} vs {cfg["n_tasks"]}')
    if msha!=cfg['manifest_sha256']: raise RuntimeError(f'{split} manifest sha mismatch {msha} vs {cfg["manifest_sha256"]}')
    if ids_sha!=cfg['task_ids_sha256']: raise RuntimeError(f'{split} task_ids sha mismatch {ids_sha} vs {cfg["task_ids_sha256"]}')
    return tasks,mpath,msha,ids_sha

def candidate_ckpt(algo,ep):
    meta=hc.CONFIG['eval_algorithms'][algo]
    return Path(meta['checkpoint_paths'][str(ep)])

def select_one(algo):
    if algo=='ppo': raise SystemExit('PPO handled by bc_verify_ppo.py (reuse existing result after verification)')
    meta=hc.CONFIG['eval_algorithms'][algo]; lab=meta['label']
    tasks,mpath,msha,ids_sha=load_split_tasks('dev300')
    rows=[]; errs=[]; param_hashes={}
    out_root=hc.SERVER_DEV300/algo
    for idx,ep in enumerate(CANDIDATES):
        cdir=out_root/f'ep{ep}'; comp_p=cdir/'complete.json'; jp=cdir/'journal.jsonl'; done_p=cdir/'DONE'
        if not (comp_p.exists() and jp.exists() and done_p.exists()):
            errs.append(f'missing complete Dev-300 result ep{ep}: {cdir}'); continue
        comp=hc.read_json(comp_p,{}) or {}
        if not comp.get('audit_pass'): errs.append(f'complete audit_pass false ep{ep}'); continue
        ck=candidate_ckpt(algo,ep)
        if not ck.exists(): errs.append(f'checkpoint missing ep{ep}: {ck}'); continue
        ck_sha=hc.sha256_file(ck)
        if ck_sha!=comp.get('checkpoint_sha256'): errs.append(f'checkpoint SHA mismatch ep{ep}: {ck_sha} vs {comp.get("checkpoint_sha256")}'); continue
        raw=hc.read_jsonl(jp)
        if len(raw)!=300: errs.append(f'journal rows {len(raw)} != 300 ep{ep}'); continue
        aud=bm.audit_rows(raw,tasks,'dev300',checkpoint_episode=ep,checkpoint_sha256=ck_sha,algorithm=algo,require_deterministic=True)
        if not aud['audit_pass']: errs.append(f'independent audit failed ep{ep}: {aud["errors"][:5]}'); continue
        m=aud['metrics']; cm=comp.get('metrics') or {}
        maxdiff=0.0
        for ck_m,new_m in (('avg_reward','avg_reward'),('sr','sr'),('success_avg_single_step_latency_ms','L_success_ms'),
                           ('success_avg_cumulative_latency_ms','C_success_ms'),('swse','sle_primary')) if False else (('avg_reward','avg_reward'),('sr','sr'),('success_avg_single_step_latency_ms','L_success_ms'),('success_avg_cumulative_latency_ms','C_success_ms'),('sle','sle_primary')):
            a=cm.get(ck_m); b=m.get(new_m)
            if a is None or b is None:
                if a!=b: maxdiff=max(maxdiff,1.0)
            else: maxdiff=max(maxdiff,abs(float(a)-float(b)))
        if maxdiff>1e-7: errs.append(f'recompute mismatch ep{ep}: maxdiff={maxdiff}'); continue
        ph=comp.get('model_param_sha256_at_start'); param_hashes[ep]=ph
        row={
          'algorithm_key':algo,'algorithm':lab,'task_name':meta['source_task_name'],'experiment':meta['source_experiment'],
          'candidate_index':idx,'episode':int(ep),'checkpoint_path':str(ck),'checkpoint_sha256':ck_sha,
          'checkpoint_param_sha256':ph,'checkpoint_source':meta['checkpoint_source'],
          'n_tasks':m['n'],'n_success':m['n_success'],'n_failure':m['n_failure'],'n_zero_service':m['n_zero_service'],
          'dev300_avg_reward':m['avg_reward'],'dev300_avg_reward_unrounded':m['avg_reward'],
          'dev300_sr':m['sr'],'dev300_sr_pct':m['sr_pct'],
          'dev300_success_avg_single_step_latency_ms':m['L_success_ms'],
          'dev300_success_avg_cumulative_latency_ms':m['C_success_ms'],
          'dev300_sle':m['sle_primary'],'dev300_sle_per_task':m['sle_per_task'],
          'dev300_sle_formula_abs_diff':m['sle_formula_abs_diff'],'dev300_sle_auxiliary_only':True,
          'max_node_share':m.get('aggregate_normalized_entropy') is not None and m.get('max_node_share') or m.get('max_node_share'),
          'aggregate_normalized_entropy':m.get('aggregate_normalized_entropy'),
          'aggregate_hhi':m.get('hhi'),'most_selected_mec_node':m.get('most_selected_mec_node'),
          'high_concentration_task_share':m.get('single_node_high_concentration_task_share'),
          'mec_counts':json.dumps(m.get('mec_counts',{}),ensure_ascii=False),
          'expert_counts':json.dumps(m.get('expert_counts',{}),ensure_ascii=False),
          'reward_formula_max_abs_error':m.get('reward_formula_max_abs_error'),
          'recompute_vs_complete_max_abs_diff':maxdiff,
          'audit_pass':True,'journal_path':str(jp),'journal_sha256':hc.sha256_file(jp),
          'complete_path':str(comp_p),'complete_sha256':hc.sha256_file(comp_p),
          'selected_by_C1':False,'selected_flag':False,
        }
        rows.append(row)
    if errs or len(rows)!=len(CANDIDATES):
        raise SystemExit(f'C1 {algo} cannot proceed: errors={errs[:10]} rows={len(rows)}/{len(CANDIDATES)}')
    # duplicate-result diagnostic: compare param hashes & exact metric tuples across checkpoints
    dup_checks=[]
    for i in range(len(rows)):
        for j in range(i+1,len(rows)):
            a,b=rows[i],rows[j]
            if a['checkpoint_param_sha256'] and a['checkpoint_param_sha256']==b['checkpoint_param_sha256']:
                dup_checks.append({'episodes':[a['episode'],b['episode']],'same_param_sha':True})
            if abs(a['dev300_avg_reward']-b['dev300_avg_reward'])<=1e-15 and abs(a['dev300_sr']-b['dev300_sr'])<=1e-15:
                dup_checks.append({'episodes':[a['episode'],b['episode']],'identical_metrics_possible':True,
                                   'checkpoint_shas_differ':a['checkpoint_sha256']!=b['checkpoint_sha256'],
                                   'param_shas_differ':a['checkpoint_param_sha256']!=b['checkpoint_param_sha256']})
    # ensure all param hashes distinct across candidates unless genuinely identical files/params (still document)
    def key(r):
        L=r['dev300_success_avg_single_step_latency_ms']; L=float('inf') if L is None else float(L)
        return (-float(r['dev300_avg_reward']),-float(r['dev300_sr']),L,int(r['episode']),ALGO_ORDER.index(algo))
    ranked=sorted(rows,key=key); best=ranked[0]
    for idx,r in enumerate(ranked,1): r['c1_rank_within_algorithm']=idx
    for r in rows:
        r['selected_by_C1']=bool(r['episode']==best['episode']); r['selected_flag']=r['selected_by_C1']
        r['selected_checkpoint_path']=best['checkpoint_path']; r['selected_checkpoint_sha256']=best['checkpoint_sha256']
    fields=list(rows[0].keys())
    # save selected checkpoint canonical copy
    dst_dir=hc.SERVER_SELECTED/algo; dst_dir.mkdir(parents=True,exist_ok=True)
    dst=dst_dir/f"{lab}-C1.pt"; tmp=dst.with_name(dst.name+'.tmp')
    shutil.copy2(best['checkpoint_path'],tmp); os.replace(tmp,dst) if False else Path(str(tmp)).replace(dst)
    dst_sha=hc.sha256_file(dst)
    if dst_sha!=best['checkpoint_sha256']: raise SystemExit('selected copy SHA mismatch')
    sel_row=dict(best); sel_row.update({'model_name':f'{lab}-C1','selected_episode':best['episode'],
        'selected_server_copy_path':str(dst),'selected_server_copy_sha256':dst_sha,'selected_copy_sha_matches':True,
        'selection_criterion':hc.CONFIG['eval_protocol']['c1_rule'],'selected_at':hc.now_bjt(),
        'duplicate_result_diagnostics':json.dumps(dup_checks,ensure_ascii=False)})
    for p in (hc.DEV300/f'{algo}_dev300_all_candidates.csv',):
        hc.write_csv(p,rows,fieldnames=fields)
    # also write into SERVER_DEV300/algo
    hc.write_csv(out_root/'dev300_all_candidates.csv',rows,fieldnames=fields)
    hc.write_csv(hc.DEV300/f'{algo}_dev300_selection.csv',[sel_row],fieldnames=list(sel_row.keys()))
    hc.write_csv(out_root/'dev300_selection.csv',[sel_row],fieldnames=list(sel_row.keys()))
    out={'schema':'k11a_bc_c1_selection_v1','time':hc.now_bjt(),'algorithm':algo,'label':lab,'candidates':CANDIDATES,
         'n_candidates':len(rows),'all_audit_pass':True,'selected_episode':best['episode'],
         'selected_checkpoint_path':best['checkpoint_path'],'selected_checkpoint_sha256':best['checkpoint_sha256'],
         'selected_server_copy_path':str(dst),'selected_server_copy_sha256':dst_sha,'selected_metrics':best,
         'all_candidates':rows,'duplicate_result_diagnostics':dup_checks,'selection_criterion':hc.CONFIG['eval_protocol']['c1_rule'],
         'used_val_seen_for_selection':False,'sle_used_for_selection':False}
    hc.write_json_atomic(out_root/'selected.json',out)
    hc.write_json_atomic(hc.DEV300/f'{algo}_selected.json',out)
    L=[f"# {lab} — Dev-300 C1 Selection Report","",
       f"- Generated: {hc.now_bjt()}","- Candidates: 3500,4000,4500,5000,5500,6000 (all 300 Dev-300 tasks each, fixed original order)",
       f"- Selection rule: {hc.CONFIG['eval_protocol']['c1_rule']}",
       f"- **Selected checkpoint: Episode {best['episode']}**; Dev-300 AvgReward **{best['dev300_avg_reward']:.10f}**, SR {best['dev300_sr_pct']:.2f}%, L_success {best['dev300_success_avg_single_step_latency_ms']} ms, C_success {best['dev300_success_avg_cumulative_latency_ms']} ms, SLE(aux) {best['dev300_sle']}",
       f"- Checkpoint: `{best['checkpoint_path']}` SHA256 `{best['checkpoint_sha256']}` paramSHA `{best['checkpoint_param_sha256']}`",
       f"- Selected server copy: `{dst}` SHA256 `{dst_sha}` (match={dst_sha==best['checkpoint_sha256']})",
       f"- Duplicate-result diagnostics: {dup_checks if dup_checks else 'none (all candidate checkpoint param hashes distinct)'}","",
       "| Rank | Episode | AvgReward(unrounded) | SR% | L_success ms | C_success ms | SLE(aux) | max_node_share | norm_entropy | Selected |","|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in ranked:
        L.append(f"| {r['c1_rank_within_algorithm']} | {r['episode']} | {r['dev300_avg_reward']:.10f} | {r['dev300_sr_pct']:.2f} | {r['dev300_success_avg_single_step_latency_ms']} | {r['dev300_success_avg_cumulative_latency_ms']} | {r['dev300_sle']} | {r['max_node_share']} | {r['aggregate_normalized_entropy']} | {'YES' if r['selected_by_C1'] else ''} |")
    md="\n".join(L)+"\n"
    hc.write_text_atomic(hc.DEV300/f'{algo}_DEV300_C1_SELECTION_REPORT.md',md)
    hc.write_text_atomic(hc.REPORTS/f'{algo}_DEV300_C1_SELECTION_REPORT.md',md)
    hc.write_text_atomic(out_root/'DEV300_C1_SELECTION_REPORT.md',md)
    print(json.dumps({'ok':True,'algorithm':algo,'selected_episode':best['episode'],'dev300_avg_reward':best['dev300_avg_reward'],'selected_sha256':best['checkpoint_sha256']},ensure_ascii=False))
    return 0

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--algorithm',choices=['ppo','ddqn','ddpg','dqn','sac']); ap.add_argument('--all',action='store_true'); args=ap.parse_args()
    hc.ensure_dirs()
    if args.all:
        for a in ['ddqn','ddpg','dqn','sac']:
            try: select_one(a)
            except SystemExit as e: print('SKIP',a,e)
        return 0
    return select_one(args.algorithm)
if __name__=='__main__': sys.exit(main())
