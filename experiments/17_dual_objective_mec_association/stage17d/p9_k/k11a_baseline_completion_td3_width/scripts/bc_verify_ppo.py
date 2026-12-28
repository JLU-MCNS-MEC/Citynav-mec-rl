#!/usr/bin/env python3
"""Verify/re-rank historical PPO-LR5-Decay Dev-300 C1 within [3500,4000,4500,5000].
Reuses existing verified Dev-300 evaluations; checks 2498 Val-Seen ep5500 as historical-only
(not eligible under new C1 range), queues no Val-Seen here (scheduler runs selected ep)."""
from __future__ import annotations
import gzip, hashlib, json, math, shutil, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(HERE))
import bc_common as hc
import bc_metrics as bm
HIST=Path('/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/scripts')
if str(HIST) not in sys.path: sys.path.insert(0,str(HIST))
import co_common as cc
CANDIDATES=[int(x) for x in hc.CONFIG['eval_protocol']['candidate_episodes']]  # [3500,4000,4500,5000]
PPO=hc.CONFIG['eval_algorithms']['ppo']; LABEL='PPO'; ALGO='ppo'
OLD_DEV=Path('/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/dev300/ppo_lr5_decay'); OLD_CK_DIR=Path(PPO['run_dir'])
OLD_VAL=Path(PPO['existing_val_seen_dir'])

def load_rows(p):
    p=Path(p)
    if not p.exists(): return []
    op=gzip.open if p.suffix=='.gz' else open
    out=[]
    with op(p,'rt',encoding='utf-8',errors='replace') as f:
        for ln in f:
            if ln.strip():
                try: out.append(json.loads(ln))
                except Exception: pass
    return out
def load_tasks(split):
    tasks,mpath,msha,ids=cc.load_tasks(split)
    cfg=hc.CONFIG['eval_protocol'][split]
    assert len(tasks)==int(cfg['n_tasks']) and msha==cfg['manifest_sha256'] and ids==cfg['task_ids_sha256'], 'task manifest mismatch'
    return tasks

def main():
    hc.ensure_dirs(); tasks_dev=load_tasks('dev300'); tasks_val=load_tasks('val_seen')
    rows_out=[]; all_ok=True; errs=[]
    for idx,ep in enumerate(CANDIDATES):
        ck=OLD_CK_DIR/f'stage_{ep}.pt'; jp=OLD_DEV/f'ep{ep}'/'journal.jsonl'; comp_p=OLD_DEV/f'ep{ep}'/'complete.json'
        if not ck.exists(): errs.append(f'PPO checkpoint missing ep{ep}: {ck}'); continue
        if not jp.exists(): errs.append(f'PPO dev300 journal missing ep{ep}: {jp}'); continue
        sha=hc.sha256_file(ck); raw=load_rows(jp)
        comp=hc.read_json(comp_p,{}) or {}
        aud=bm.audit_rows(raw,tasks_dev,'dev300',checkpoint_episode=ep,checkpoint_sha256=sha,algorithm='ppo',require_deterministic=True)
        if not aud['audit_pass']:
            errs.append(f'PPO dev300 audit fail ep{ep}: {aud["errors"][:5]}')
        m=aud['metrics']; cm=comp.get('metrics') or {}
        maxdiff=0.0
        for a,b in (('avg_reward','avg_reward'),('sr','sr'),('success_avg_single_step_latency_ms','L_success_ms'),('success_avg_cumulative_latency_ms','C_success_ms'),('swse','sle_primary')):
            va=cm.get(a); vb=m.get(b)
            if va is None or vb is None:
                if va!=vb: maxdiff=1.0
            else: maxdiff=max(maxdiff,abs(float(va)-float(vb)))
        if maxdiff>1e-7: errs.append(f'PPO dev metrics diff ep{ep}: {maxdiff}')
        row={'algorithm_key':ALGO,'algorithm':LABEL,'task_name':PPO['source_task_name'],'experiment':PPO['source_experiment'],
             'candidate_index':idx,'episode':int(ep),'checkpoint_path':str(ck),'checkpoint_sha256':sha,
             'checkpoint_param_sha256':comp.get('model_param_sha256_at_start'),
             'checkpoint_source':'historical_PPO_LR5_Decay_read_only_reused',
             'n_tasks':m['n'],'n_success':m['n_success'],'n_failure':m['n_failure'],'n_zero_service':m['n_zero_service'],
             'dev300_avg_reward':m['avg_reward'],'dev300_avg_reward_unrounded':m['avg_reward'],
             'dev300_sr':m['sr'],'dev300_sr_pct':m['sr_pct'],
             'dev300_success_avg_single_step_latency_ms':m['L_success_ms'],
             'dev300_success_avg_cumulative_latency_ms':m['C_success_ms'],
             'dev300_sle':m['sle_primary'],'dev300_sle_per_task':m['sle_per_task'],
             'dev300_sle_formula_abs_diff':m['sle_formula_abs_diff'],'dev300_sle_auxiliary_only':True,
             'max_node_share':m.get('max_node_share'),'aggregate_normalized_entropy':m.get('aggregate_normalized_entropy'),
             'aggregate_hhi':m.get('hhi'),'most_selected_mec_node':m.get('most_selected_mec_node'),
             'high_concentration_task_share':m.get('single_node_high_concentration_task_share'),
             'mec_counts':json.dumps(m.get('mec_counts',{}),ensure_ascii=False),
             'expert_counts':json.dumps(m.get('expert_counts',{}),ensure_ascii=False),
             'reward_formula_max_abs_error':m.get('reward_formula_max_abs_error'),
             'recompute_vs_complete_max_abs_diff':maxdiff,'audit_pass':bool(aud['audit_pass'] and maxdiff<=1e-7),
             'journal_path':str(jp),'journal_sha256':hc.sha256_file(jp),'complete_path':str(comp_p),
             'reuse_source':'k11a_ppo_e_lr5 verified Dev-300 result (read-only reuse)',
             'selected_by_C1':False,'selected_flag':False}
        rows_out.append(row)
    if errs or len(rows_out)!=len(CANDIDATES):
        raise SystemExit(f'PPO verification failed: errors={errs} rows={len(rows_out)}/{len(CANDIDATES)}')
    def key(r):
        L=r['dev300_success_avg_single_step_latency_ms']; L=float('inf') if L is None else float(L)
        return (-float(r['dev300_avg_reward']),-float(r['dev300_sr']),L,int(r['episode']))
    ranked=sorted(rows_out,key=key); best=ranked[0]
    for i,r in enumerate(ranked,1): r['c1_rank_within_algorithm']=i
    for r in rows_out: r['selected_by_C1']=bool(r['episode']==best['episode']); r['selected_flag']=r['selected_by_C1']
    # copy selected canonically
    dst_dir=hc.SERVER_SELECTED/ALGO; dst_dir.mkdir(parents=True,exist_ok=True); dst=dst_dir/'PPO-C1.pt'
    shutil.copy2(best['checkpoint_path'],dst); dsha=hc.sha256_file(dst)
    if dsha!=best['checkpoint_sha256']: raise SystemExit('PPO selected copy SHA mismatch')
    sel=dict(best); sel.update({'model_name':'PPO-C1','selected_episode':best['episode'],
        'selected_server_copy_path':str(dst),'selected_server_copy_sha256':dsha,'selected_copy_sha_matches':True,
        'selection_criterion':hc.CONFIG['eval_protocol']['c1_rule'],'selected_at':hc.now_bjt(),
        'previous_larger_range_selected_episode':5500,'new_four_candidate_selection_episode':best['episode']})
    out_root=hc.SERVER_DEV300/ALGO; out_root.mkdir(parents=True,exist_ok=True)
    hc.write_csv(hc.DEV300/'ppo_dev300_all_candidates.csv',rows_out,fieldnames=list(rows_out[0].keys()))
    hc.write_csv(hc.DEV300/'ppo_dev300_selection.csv',[sel],fieldnames=list(sel.keys()))
    hc.write_json_atomic(hc.DEV300/'ppo_dev300_selection.json',{'schema':'k11a_bc_c1_selection_v1','time':hc.now_bjt(),'algorithm':ALGO,'label':LABEL,'candidates':CANDIDATES,'n_candidates':len(rows_out),'all_audit_pass':True,'selected_episode':best['episode'],'selected_checkpoint_path':best['checkpoint_path'],'selected_checkpoint_sha256':best['checkpoint_sha256'],'selected_metrics':best,'all_candidates':rows_out,'selection_criterion':hc.CONFIG['eval_protocol']['c1_rule'],'used_val_seen_for_selection':False,'sle_used_for_selection':False,'reuse_basis':'existing verified k11a_ppo_e_lr5 Dev-300 all 300 tasks x 4 candidates'})
    hc.write_json_atomic(out_root/'selected.json',{'selected_episode':best['episode'],'checkpoint_path':best['checkpoint_path'],'checkpoint_sha256':best['checkpoint_sha256'],'selected_metrics':best,'all_candidates':rows_out,'selection_criterion':hc.CONFIG['eval_protocol']['c1_rule']})
    hc.write_csv(out_root/'dev300_all_candidates.csv',rows_out,fieldnames=list(rows_out[0].keys()))
    hc.write_csv(out_root/'dev300_selection.csv',[sel],fieldnames=list(sel.keys()))
    # verify historical ep5500 Val-Seen result as historical-only (not eligible now)
    old_val_summary={'historical_checkpoint_episode':5500,'eligible_under_new_c1':False,'reuse_for_formal_comparison':False,'path':str(OLD_VAL)}
    try:
        old_j=OLD_VAL/'journal.jsonl.gz'; old_rows=load_rows(old_j)
        audv=bm.audit_rows(old_rows,tasks_val,'val_seen',checkpoint_episode=5500,checkpoint_sha256=hc.sha256_file(OLD_CK_DIR/'stage_5500.pt'),algorithm='ppo',require_deterministic=True)
        old_val_summary.update({'rows':len(old_rows),'audit_pass':audv['audit_pass'],'metrics':{k:audv['metrics'].get(k) for k in ('n','avg_reward','sr','sr_pct','L_success_ms','C_success_ms','sle_primary')}})
    except Exception as e:
        old_val_summary['error']=f'{type(e).__name__}: {e}'
    selected_val_dir=hc.SERVER_VAL_SEEN/ALGO/f'ep{best["episode"]}'
    selected_val_exists=bool((selected_val_dir/'DONE').exists() and hc.read_json(selected_val_dir/'complete.json',{}).get('audit_pass'))
    L=["# PPO-LR5-Decay — C1 Re-ranking and Val-Seen Reuse Audit (Supplement: candidates [3500,4000,4500,5000])","",
       f"- Generated: {hc.now_bjt()}",
       "- Algorithm: `K11-A-PPO-LR5-Decay` (original PPO = 2-layer [256,256], linear LR 5e-4->1e-4 over Ep1-4000 then constant1e-4 to6000, 6000 episodes, no dominance mask).",
       f"- Eligible candidates only: {CANDIDATES} (<=3000 and >5000 excluded).",
       f"- Existing Dev-300 results reused read-only after independent 300-task raw-journal audit; no re-evaluation needed for these four.",
       f"- **New C1 selection within four candidates: Episode {best['episode']}** — Dev-300 AvgReward **{best['dev300_avg_reward']:.10f}**, SR {best['dev300_sr_pct']:.2f}%, L_success {best['dev300_success_avg_single_step_latency_ms']} ms, C_success {best['dev300_success_avg_cumulative_latency_ms']} ms, SLE(aux) {best['dev300_sle']}.",
       f"- Previous larger-range C1 selected Ep5500 (historical only; now ineligible). Historical Val-Seen Ep5500 audit (not used in formal comparison): `{json.dumps(old_val_summary,ensure_ascii=False)[:600]}`",
       f"- Selected Ep{best['episode']} Val-Seen complete result exists already: **{selected_val_exists}**; new Val-Seen required={not selected_val_exists}. If required, scheduler runs full 2498-task val_seen for PPO Ep{best['episode']} with original feasible mask (no PPO-E dominance mask).",
       f"- Selected checkpoint path: `{best['checkpoint_path']}`; SHA256 `{best['checkpoint_sha256']}`; canonical copy `{dst}` SHA256 `{dsha}`.","",
       "| Rank | Episode | Dev-300 AvgReward | SR% | L_success ms | C_success ms | SLE(aux) | max_node_share | norm_entropy | Selected |","|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in ranked:
        L.append(f"| {r['c1_rank_within_algorithm']} | {r['episode']} | {r['dev300_avg_reward']:.10f} | {r['dev300_sr_pct']:.2f} | {r['dev300_success_avg_single_step_latency_ms']} | {r['dev300_success_avg_cumulative_latency_ms']} | {r['dev300_sle']} | {r['max_node_share']} | {r['aggregate_normalized_entropy']} | {'YES' if r['selected_by_C1'] else ''} |")
    L+=["","- Note: `new Val-Seen required` is determined only by whether the selected Ep4000 has a verified complete 2498-task result in this experiment's independent directory; historical Ep5500 result remains preserved but excluded from formal comparison.",""] 
    md="\n".join(L)+"\n"
    hc.write_text_atomic(hc.DEV300/'PPO_C1_RERANK_AND_REUSE_AUDIT.md',md); hc.write_text_atomic(hc.REPORTS/'PPO_C1_RERANK_AND_REUSE_AUDIT.md',md)
    hc.write_json_atomic(hc.AUDIT/'PPO_C1_RERANK_AND_REUSE_AUDIT.json',{'time':hc.now_bjt(),'selected':sel,'all_candidates':rows_out,'historical_ep5500_val_seen_audit':old_val_summary,'selected_ep_val_seen_exists':selected_val_exists,'new_val_seen_required':not selected_val_exists,'reuse_basis':'historical PPO-LR5-Decay read-only verified results'})
    print(json.dumps({'ok':True,'selected_episode':best['episode'],'dev300_avg_reward':best['dev300_avg_reward'],'selected_val_exists':selected_val_exists,'new_val_seen_required':not selected_val_exists,'historical_ep5500_audit_pass':old_val_summary.get('audit_pass')},ensure_ascii=False))
    return 0
if __name__=='__main__': sys.exit(main())
