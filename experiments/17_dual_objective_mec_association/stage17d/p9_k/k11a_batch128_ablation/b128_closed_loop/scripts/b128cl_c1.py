#!/usr/bin/env python3
"""Unified Dev-300 C1 selection for DDQN-D3-B128 and Standard-DQN-B128 over candidates [3500..6000].
Only new audited B128 Dev-300 results are accepted; no B64 substitution, no final checkpoint fallback,
no Val-Seen/SLE/training-reward selection. C1 = max unrounded mean K10-A reward over fixed Dev-300 300 tasks;
tie: higher SR -> lower successful single-step latency -> lower episode."""
from __future__ import annotations
import argparse,json,math,os,shutil,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import b128cl_common as hc
import ts_metrics as bm
HIST=Path('/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/scripts')
if str(HIST) not in sys.path: sys.path.insert(0,str(HIST))
import co_common as cc
CFG=hc.CONFIG; CAND=[int(x) for x in CFG['eval_protocol']['candidate_episodes']]
def load_tasks_checked():
    tasks,mp,ms,ids=cc.load_tasks('dev300'); ec=CFG['eval_protocol']['dev300']
    if len(tasks)!=int(ec['n_tasks']) or ms!=ec['manifest_sha256'] or ids!=ec['task_ids_sha256']:
        raise SystemExit(f'dev300 manifest mismatch n={len(tasks)} sha={ms} ids={ids}')
    return tasks,mp,ms,ids
def result_dir(aid,ep): return hc.SERVER_DEV300/aid/f'ep{ep}'
def select_one(aid):
    meta=hc.ALG_BY[aid]; algo=meta['algorithm']; lab=meta['label']
    tasks,mp,ms,ids=load_tasks_checked(); rows=[]; errors=[]
    for ep in CAND:
        d=result_dir(aid,ep); comp_p=d/'complete.json'; jp=d/'journal.jsonl'; done_p=d/'DONE'
        if not (comp_p.exists() and jp.exists() and done_p.exists()):
            errors.append(f'missing Dev-300 complete result ep{ep}: {d}'); continue
        comp=hc.read_json(comp_p,{}) or {}
        if comp.get('audit_pass') is not True: errors.append(f'complete audit_pass != true ep{ep}'); continue
        ck=Path(meta['checkpoint_paths'][str(ep)])
        if not ck.exists(): errors.append(f'checkpoint missing ep{ep}: {ck}'); continue
        ck_sha=hc.sha256_file(ck)
        if ck_sha!=comp.get('checkpoint_sha256'): errors.append(f'checkpoint SHA mismatch ep{ep}'); continue
        if int(comp.get('checkpoint_episode',-1))!=int(ep): errors.append(f'complete checkpoint_episode mismatch ep{ep}'); continue
        raw=hc.read_jsonl(jp)
        if len(raw)!=300: errors.append(f'journal rows {len(raw)} != 300 ep{ep}'); continue
        try: aud=bm.audit_rows(raw,tasks,'dev300',checkpoint_episode=ep,checkpoint_sha256=ck_sha,algorithm=algo,require_deterministic=True)
        except TypeError: aud=bm.audit_rows(raw,tasks,'dev300',checkpoint_episode=ep,checkpoint_sha256=ck_sha,algorithm=algo)
        if not aud['audit_pass']: errors.append(f'independent audit failed ep{ep}: {aud["errors"][:3]}'); continue
        m=aud['metrics']; cm=comp.get('metrics') or {}
        maxdiff=0.0
        for ck_m,new_m in (('avg_reward','avg_reward'),('sr','sr'),('success_avg_single_step_latency_ms','L_success_ms'),('success_avg_cumulative_latency_ms','C_success_ms'),('swse','sle_primary')):
            a=cm.get(ck_m); b=m.get(new_m)
            if a is None or b is None:
                if a!=b: maxdiff=max(maxdiff,1.0)
            else: maxdiff=max(maxdiff,abs(float(a)-float(b)))
        if maxdiff>1e-7: errors.append(f'recompute mismatch ep{ep}: maxdiff={maxdiff}'); continue
        ph=comp.get('model_param_sha256_at_start')
        row={'Algorithm':lab,'Batch Size':128,'Checkpoint Episode':int(ep),'Checkpoint Path':str(ck),'Checkpoint SHA256':ck_sha,
             'Dev-300 Average Reward':m['avg_reward'],'Dev-300 SR':m['sr'],'Dev-300 SR %':m['sr_pct'],
             'Successful Single-step Latency':m['L_success_ms'],'Successful Cumulative Latency':m['C_success_ms'],'SLE':m['sle_primary'],
             'Audit Status':'PASS','Selection Rank':None,'Selected Flag':False,
             'algorithm':lab,'algorithm_key':algo,'algorithm_id':aid,'batch_size':128,'checkpoint_episode':int(ep),'checkpoint_path':str(ck),'checkpoint_sha256':ck_sha,
             'checkpoint_param_sha256':ph,'n_tasks':m['n'],'n_success':m['n_success'],'n_failure':m['n_failure'],'n_zero_service':m['n_zero_service'],
             'average_reward':m['avg_reward'],'dev300_avg_reward':m['avg_reward'],'dev300_avg_reward_unrounded':m['avg_reward'],
             'success_rate':m['sr'],'dev300_sr':m['sr'],'dev300_sr_pct':m['sr_pct'],
             'successful_single_step_latency':m['L_success_ms'],'dev300_success_avg_single_step_latency_ms':m['L_success_ms'],
             'successful_cumulative_latency':m['C_success_ms'],'dev300_success_avg_cumulative_latency_ms':m['C_success_ms'],
             'SLE_secondary':m['sle_primary'],'dev300_sle':m['sle_primary'],'dev300_sle_per_task':m['sle_per_task'],'dev300_sle_formula_abs_diff':m['sle_formula_abs_diff'],'dev300_sle_auxiliary_only':True,
             'max_node_share':m.get('max_node_share'),'aggregate_normalized_entropy':m.get('aggregate_normalized_entropy'),'aggregate_hhi':m.get('hhi'),
             'most_selected_mec_node':m.get('most_selected_mec_node'),'high_concentration_task_share':m.get('single_node_high_concentration_task_share'),
             'mec_counts':json.dumps(m.get('mec_counts',{}),ensure_ascii=False),'expert_counts':json.dumps(m.get('expert_counts',{}),ensure_ascii=False),
             'reward_formula_max_abs_error':m.get('reward_formula_max_abs_error'),'recompute_vs_complete_max_abs_diff':maxdiff,'audit_pass':True,'Audit Status': 'PASS',
             'result_source':'k11a_b128_closed_loop_new_20261229','source_result_dir':str(d),'journal_path':str(jp),'journal_sha256':hc.sha256_file(jp),'complete_path':str(comp_p),'complete_sha256':hc.sha256_file(comp_p)}
        rows.append(row)
    if errors or len(rows)!=len(CAND):
        raise SystemExit(f'C1 {aid} cannot proceed: rows={len(rows)}/{len(CAND)} errors={errors[:10]}')
    def key(r):
        L=r.get('successful_single_step_latency'); L=float('inf') if L is None else float(L)
        return (-float(r['average_reward']),-float(r['success_rate']),L,int(r['checkpoint_episode']))
    ranked=sorted(rows,key=key); best=ranked[0]
    for idx,r in enumerate(ranked,1): r['Selection Rank']=idx; r['selection_rank']=idx
    for r in rows:
        sel=bool(int(r['checkpoint_episode'])==int(best['checkpoint_episode'])); r['Selected Flag']=sel; r['selected_flag']=sel; r['selected_by_C1']=sel
        r['selected_checkpoint_path']=best['checkpoint_path']; r['selected_checkpoint_sha256']=best['checkpoint_sha256']
    dst_dir=hc.SERVER_SELECTED/aid; dst_dir.mkdir(parents=True,exist_ok=True); dst=dst_dir/f'{lab}-C1.pt'; tmp=dst.with_name(dst.name+'.tmp')
    shutil.copy2(best['checkpoint_path'],tmp); os.replace(tmp,dst); dsha=hc.sha256_file(dst)
    if dsha!=best['checkpoint_sha256']: raise SystemExit('selected copy SHA mismatch')
    outdir=hc.DEV300/aid; outdir.mkdir(parents=True,exist_ok=True)
    fields=list(rows[0].keys())
    hc.write_csv(outdir/f'{aid}_dev300_all_candidates.csv',rows,fieldnames=fields)
    hc.write_csv(hc.DATA/f'c1_{aid}_dev300_all_candidates.csv',rows,fieldnames=fields)
    sel_row=dict(best); sel_row.update({'model_name':f'{lab}-C1','selected_episode':int(best['checkpoint_episode']),'selected_server_copy_path':str(dst),'selected_server_copy_sha256':dsha,'selected_copy_sha_matches':dsha==best['checkpoint_sha256'],'selection_criterion':CFG['eval_protocol']['c1_rule'],'selected_at':hc.now_bjt(),'used_val_seen_for_selection':False,'sle_used_for_selection':False})
    hc.write_json_atomic(outdir/'selected.json',{'schema':'k11a_b128_closed_loop_c1_selection_v1','time':hc.now_bjt(),'algorithm_id':aid,'algorithm':lab,'algorithm_key':algo,'batch_size':128,'candidates':CAND,'n_candidates':len(rows),'all_audit_pass':True,'selected_episode':int(best['checkpoint_episode']),'selected_checkpoint_path':best['checkpoint_path'],'selected_checkpoint_sha256':best['checkpoint_sha256'],'selected_server_copy_path':str(dst),'selected_server_copy_sha256':dsha,'selected_metrics':sel_row,'all_candidates':rows,'selection_criterion':CFG['eval_protocol']['c1_rule'],'used_val_seen_for_selection':False,'sle_used_for_selection':False})
    hc.write_json_atomic(hc.AUDIT/f'{aid}_c1_selected.json',{'time':hc.now_bjt(),'algorithm_id':aid,'selected_episode':int(best['checkpoint_episode']),'selected_checkpoint_path':best['checkpoint_path'],'selected_checkpoint_sha256':best['checkpoint_sha256'],'selected_server_copy_path':str(dst),'selected_metrics':sel_row})
    L=[f'# {lab} — Dev-300 C1 Selection Report (B128 Closed-Loop Supplement)','',f'- Generated: {hc.now_bjt()}','- Candidates: 3500,4000,4500,5000,5500,6000 (all 300 Dev-300 tasks each, fixed original order; new B128 checkpoints only)','- Selection rule: '+CFG['eval_protocol']['c1_rule'],f"- **Selected checkpoint: Episode {best['checkpoint_episode']}**; Dev-300 AvgReward {best['average_reward']:.10f}, SR {best['dev300_sr_pct']:.2f}%, L_success {best['successful_single_step_latency']} ms, C_success {best['successful_cumulative_latency']} ms, SLE(aux) {best['SLE']}",f"- Checkpoint: `{best['checkpoint_path']}` SHA256 `{best['checkpoint_sha256']}`",'', '| Rank | Episode | Dev-300 AvgReward(unrounded) | SR% | L_success ms | C_success ms | SLE(aux) | max_node_share | norm_entropy | Audit | Selected |','|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|']
    for r in ranked:
        L.append(f"| {r['Selection Rank']} | {r['checkpoint_episode']} | {r['average_reward']:.10f} | {r['dev300_sr_pct']:.2f} | {r['successful_single_step_latency']} | {r['successful_cumulative_latency']} | {r['SLE']} | {r['max_node_share']} | {r['aggregate_normalized_entropy']} | PASS | {'YES' if r['Selected Flag'] else ''} |")
    md='\n'.join(L)+'\n'; hc.write_text_atomic(hc.REPORTS/f'{aid}_DEV300_C1_SELECTION_REPORT.md',md); hc.write_text_atomic(outdir/'DEV300_C1_SELECTION_REPORT.md',md)
    print(json.dumps({'ok':True,'algorithm_id':aid,'selected_episode':int(best['checkpoint_episode']),'dev300_avg_reward':best['average_reward'],'selected_sha256':best['checkpoint_sha256']},ensure_ascii=False))
    return 0
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--algorithm',choices=hc.ALG_IDS); ap.add_argument('--all',action='store_true'); args=ap.parse_args(); hc.ensure_dirs()
    if args.all:
        for aid in hc.ALG_IDS:
            try: select_one(aid)
            except SystemExit as e: print('SKIP',aid,e)
        return 0
    return select_one(args.algorithm)
if __name__=='__main__': sys.exit(main())
