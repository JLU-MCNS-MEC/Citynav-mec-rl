#!/usr/bin/env python3
"""Verify historical fixed policies Min-Latency, Max-Quality-SR, RAGA-SR from raw 2498-task journals."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(HERE))
import bc_common as hc
import bc_metrics as bm
HIST=Path('/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/scripts')
if str(HIST) not in sys.path: sys.path.insert(0,str(HIST))
import co_common as cc

def main():
    hc.ensure_dirs(); tasks,mpath,msha,ids=cc.load_tasks('val_seen'); cfg=hc.CONFIG['eval_protocol']['val_seen']
    assert len(tasks)==2498 and msha==cfg['manifest_sha256'] and ids==cfg['task_ids_sha256']
    out=[]; details=[]
    for name,meta in hc.CONFIG['eval_protocol']['fixed_strategies'].items():
        jp=Path(meta['journal']); rows=hc.read_jsonl(jp)
        errs=[]
        if len(rows)!=2498: errs.append(f'rows {len(rows)} != 2498')
        # uniqueness/order check (task order may be exact manifest order)
        ids_seen=[str(r.get('task_id')) for r in rows]
        if len(set(ids_seen))!=len(ids_seen): errs.append('duplicate task ids')
        expected_ids={str(t['episode_id']) for t in tasks}
        if set(ids_seen)!=expected_ids: errs.append('task id set mismatch')
        order_ok=all(str(r.get('task_id'))==str(t['episode_id']) and int(r.get('task_index',-1))==int(t['index']) for r,t in zip(rows,tasks))
        if not order_ok: errs.append('task order/index mismatch')
        m=bm.compute_metrics(rows)
        if m.get('reward_formula_max_abs_error',0)>1e-7: errs.append(f'reward formula err {m.get("reward_formula_max_abs_error")}')
        ref=meta.get('reference_metrics',{})
        diffs={}
        # consistency vs reference approximations (not hardcoded as results; only tolerance checks)
        if ref:
            for k,key in (('avg_reward','avg_reward'),('sr','sr'),('L_success_ms','L_success_ms'),('sle','sle_primary')):
                a=ref.get(k); b=m.get(key)
                if a is not None and b is not None: diffs[k]=abs(float(a)-float(b))
        row={'strategy_key':name,'strategy_label':name,'algorithm':name,'strategy_type':'fixed_policy_historical_reused',
             'source_journal_path':str(jp),'source_journal_sha256':hc.sha256_file(jp),
             'n_tasks':m['n'],'n_success':m['n_success'],'n_failure':m['n_failure'],'n_zero_service':m['n_zero_service'],
             'avg_reward':m['avg_reward'],'sr':m['sr'],'sr_pct':m['sr_pct'],
             'L_success_ms':m['L_success_ms'],'C_success_ms':m['C_success_ms'],
             'sle':m['sle_primary'],'SLE':m['sle_primary'],'sle_per_task':m['sle_per_task'],
             'sle_formula_abs_diff':m['sle_formula_abs_diff'],
             'max_node_share':m.get('max_node_share'),'aggregate_normalized_entropy':m.get('aggregate_normalized_entropy'),
             'aggregate_hhi':m.get('hhi'),'most_selected_mec_node':m.get('most_selected_mec_node'),
             'high_concentration_task_share':m.get('single_node_high_concentration_task_share'),
             'mec_counts':json.dumps(m.get('mec_counts',{}),ensure_ascii=False),
             'expert_counts':json.dumps(m.get('expert_counts',{}),ensure_ascii=False),
             'reward_formula_max_abs_error':m.get('reward_formula_max_abs_error'),
             'reference_approx_max_abs_diff':max(diffs.values()) if diffs else None,
             'task_order_matches_manifest':order_ok,'unique_task_ids':len(set(ids_seen)),
             'audit_pass':len(errs)==0,'errors':errs,'reuse_only':True}
        out.append(row); details.append({'name':name,'errors':errs,'diffs_vs_reference':diffs,'metrics':{k:m.get(k) for k in ('avg_reward','sr','L_success_ms','C_success_ms','sle_primary')}})
    hc.write_csv(hc.VAL_SEEN/'fixed_strategies_metrics.csv',out,fieldnames=list(out[0].keys()))
    hc.write_csv(hc.DATA/'fixed_strategies_metrics.csv',out,fieldnames=list(out[0].keys()))
    hc.write_json_atomic(hc.AUDIT/'FIXED_STRATEGIES_REUSE_AUDIT.json',{'schema':'k11a_bc_fixed_strategies_audit_v1','time':hc.now_bjt(),'all_pass':all(r['audit_pass'] for r in out),'strategies':details,'full':out,'reference_note':'historical verified fixed-policy journals reused read-only; no re-run; references only consistency cross-checks'})
    print(json.dumps({'ok':all(r['audit_pass'] for r in out),'strategies':{r['strategy_key']:{'reward':r['avg_reward'],'sr':r['sr_pct'],'L':r['L_success_ms'],'C':r['C_success_ms'],'sle':r['sle'],'audit':r['audit_pass']} for r in out}},ensure_ascii=False))
    return 0
if __name__=='__main__': sys.exit(main())
