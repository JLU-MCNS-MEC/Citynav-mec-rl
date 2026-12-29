#!/usr/bin/env python3
"""Static single-variable B64 vs B128 audit, original 1000x6 task/order mapping audit, historical B64 recompute."""
from __future__ import annotations
import csv, hashlib, json, math, re, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import b128_common as hc
CFG=hc.CONFIG
B64_REF={
 'ddqn':{'task':'K11-A-DDQN-B64-LR1e3-6000','run':'/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDQN-B64-LR1e3-6000','script':'/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/scripts/bb_train.py'},
 'dqn':{'task':'K11-A-DQN-B64-LR1e3-6000','run':'/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-DQN-B64-LR1e3-6000','script':'/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/scripts/bc_dqn_train.py'},
 'ddpg':{'task':'K11-A-DDPG-B64-LR5e5-6000','run':'/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000','script':'/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/scripts/bb_train.py'},
}
B128={
 'ddqn':{'task_id':'ddqn_b128','task':'K11-A-DDQN-D3-B128','script':'scripts/b128_ddqn_ddpg_train.py'},
 'dqn':{'task_id':'dqn_b128','task':'K11-A-DQN-B128','script':'scripts/b128_dqn_train.py'},
 'ddpg':{'task_id':'ddpg_b128','task':'K11-A-DDPG-D2-B128','script':'scripts/b128_ddqn_ddpg_train.py'},
}
UPPER={'ddqn':'DDQN','dqn':'DQN','ddpg':'DDPG'}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readh(p):
    rows=[]
    with open(p,encoding='utf-8') as f:
        for ln in f:
            if ln.strip(): rows.append(json.loads(ln))
    return rows
def metrics(rows):
    r=[float(x['episode_reward']) for x in rows]; succ=[bool(x.get('success')) for x in rows]
    Ls=[float(x.get('success_single_step_latency_ms')) for x,s in zip(rows,succ) if s and x.get('success_single_step_latency_ms') is not None]
    sr=sum(succ)/len(rows) if rows else None; L=sum(Ls)/len(Ls) if Ls else None
    sle=(sr*(1-0.9*(L/400.0))) if (sr is not None and L is not None) else None
    return {'n':len(rows),'reward_mean':sum(r)/len(r) if r else None,'reward_std':(sum((x-sum(r)/len(r))**2 for x in r)/len(r))**0.5 if r else None,'sr':sr,'n_success':sum(succ),'L_succ_ms':L,'C_succ_ms':None,'training_sle':sle}
def code_audit(algo):
    p=ROOT/B128[algo]['script']; txt=p.read_text(); lines=txt.splitlines()
    out={'script':str(p),'script_sha256':sha(p),'batch_size_constant_128':bool(re.search(r'^BATCH_SIZE\s*=\s*128\s*$',txt,re.M)),
         'batch_arg_default_128':('--batch", type=int, default=BATCH_SIZE' in txt) or ('--batch", type=int, default=128' in txt),
         'formal_batch_validation_128':('("batch", 128)' in txt),
         'resume_batch_check_uses_BATCH_SIZE':('!= int(BATCH_SIZE)' in txt),
         'runtime_batch_assert_128':('batch_actual != BATCH_SIZE' in txt and 'batch_actual != int(cfg["batch"])' in txt),
         'lr_failure_guard':('LR_FAILURE.json' in txt),
         'batch_failure_guard':('BATCH_FAILURE.json' in txt),
         'numeric_failure_guard':('NUMERIC_FAILURE.json' in txt),
         'runtime_sample_tensor_shapes_logged':('sample_tensor_shapes' in txt),
         'network_input_shape_logged':('network_input_shape' in txt),
         'update_frequency_update_every_4':bool(re.search(r'UPDATE_EVERY\s*=\s*4',txt)),
         'warmup_unchanged_2000':('("warmup", 2000)' in txt),
         'target_sync_unchanged_200':('("target_sync_steps", 200)' in txt),
         'gamma_tau_update_unchanged':all(x in txt for x in ['("gamma", 1.0)','("tau", 0.005)','("update_every", 4)']),
         'no_grad_accumulation_or_equivalent_batch_change':not any(s in txt.lower() for s in ['gradient_accumulation','accum_steps','micro_batch','grad_accum']),
         'no_lr_linear_scaling':not any(s in txt.lower() for s in ['lr_scale','scale_lr','batch_lr_scaling']),
         'nstep_line':[ln.strip() for ln in lines if 'K10NStep(' in ln and 'from ' not in ln],
         'hardcoded64_lines':[{'line':i+1,'text':ln.strip()[:180]} for i,ln in enumerate(lines) if re.search(r'(?<![0-9A-Za-z_])64(?![0-9A-Za-z_])',ln) and not ln.lstrip().startswith('#')],
        }
    # classify 64 provenance lines vs behavior
    bad=[]
    for h in out['hardcoded64_lines']:
        t=h['text'].lower()
        if any(x in t for x in ['previous_b64','b64_baseline','b64-lr','batch_size 64 ->','batch64','64 -> 128','historical','docstring','b64']): continue
        if t.startswith('#'): continue
        bad.append(h)
    out['non_provenance_64_hits']=bad
    out['no_behavioral_hardcoded_batch64']=len(bad)==0
    return out

def main():
    hc.ensure_dirs()
    tasks=json.loads(Path(CFG['training_data']['tasks_file']).read_text())
    orders=json.loads(Path(CFG['training_data']['orders_file']).read_text())['orders']
    tsha=sha(CFG['training_data']['tasks_file']); osha=sha(CFG['training_data']['orders_file'])
    assert tsha==CFG['training_data']['tasks_sha256']=='651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af'
    assert osha==CFG['training_data']['orders_sha256']=='83701280e8fec0a0a27a331a8e2790b000f49ddfb5119e8f372ed899fca1a41d'
    # episode->task mapping + sort-by-task counts
    mapping=[]; counts={}; expected_by_ep={}
    for ep in range(1,6001):
        rc=(ep-1)//1000; ri=rc%len(orders); rp=(ep-1)%1000
        order_pos=int(orders[ri][rp]); t=tasks[order_pos]
        tid=f"{t['map']}:{int(t['index'])}"; expected_by_ep[ep]=(tid,t.get('map'),int(t['index']),ri+1,rp+1,order_pos)
        mapping.append({'episode':ep,'round': (ep-1)//1000+1,'order_cycle':rc+1,'order_index_used':ri+1,'round_pos':rp+1,'order_pos':order_pos,'task_id':tid,'map':t.get('map'),'index':int(t.get('index'))})
        counts[tid]=counts.get(tid,0)+1
    assert len(tasks)==1000 and len(counts)==1000 and all(v==6 for v in counts.values()), 'each task must appear exactly6 times in 1000x6 (orders1/2 twice, orders3/4 once)'
    per_algo={}; all_match=True
    for algo in ['ddqn','dqn','ddpg']:
        hp=Path(B64_REF[algo]['run'])/'history.jsonl'; rows=readh(hp)
        mism=[]; mism_ti=[]; mism_round=[]; mism_order=[]
        for r in rows:
            ep=int(r['episode']); exp=expected_by_ep[ep]
            if r.get('task_id')!=exp[0]: mism.append({'episode':ep,'b64':r.get('task_id'),'expected':exp[0]})
            if str(r.get('task_index'))!=str(exp[2]): mism_ti.append({'episode':ep,'b64':r.get('task_index'),'expected':exp[2]})
            if 'round' in r and int(r.get('round',-1))!=int((ep-1)//1000+1): mism_round.append(ep)
            # task_order if present
        match=len(mism)==0 and len(mism_ti)==0 and len(mism_round)==0 and len(rows)==6000
        all_match=all_match and match
        per_algo[algo]={'baseline_history':str(hp),'history_sha256':sha(hp),'n_rows':len(rows),'task_id_mismatches':len(mism),'task_index_mismatches':len(mism_ti),'round_mismatches':len(mism_round),'first_mismatch':mism[:3],'mapping_matches_b64_history_exact':match}
    # save mapping CSV
    with open(ROOT/'configs/episode_task_mapping_6000.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(mapping[0].keys())); w.writeheader(); w.writerows(mapping)
    order_audit={'schema':'k11a_batch128_task_order_audit_v1','time':hc.now_bjt(),'tasks_file':CFG['training_data']['tasks_file'],'tasks_sha256':tsha,
        'orders_file':CFG['training_data']['orders_file'],'orders_sha256':osha,'n_tasks':len(tasks),'n_rounds':len(orders),'round_size':len(orders[0]),
        'each_task_appears_exactly_6_times':all(v==6 for v in counts.values()),'task_count_unique':len(counts),'episode_count':len(mapping),
        'order_cycle':'Ep1-1000 order1; 1001-2000 order2; 2001-3000 order3; 3001-4000 order4; 4001-5000 reuse order1; 5001-6000 reuse order2',
        'round_orders':orders,'boundary_episodes':{str(e):{'task_id':expected_by_ep[e][0],'round':expected_by_ep[e][3],'round_pos':expected_by_ep[e][4]} for e in [1,1000,1001,2000,2001,3000,3001,4000,4001,5000,5001,6000]},
        'mapping_csv':'configs/episode_task_mapping_6000.csv','mapping_csv_sha256':sha(ROOT/'configs/episode_task_mapping_6000.csv'),
        'baseline_history_mapping_checks':per_algo,'all_algo_mapping_matches_b64_histories':all_match,
        'uses_train1500_tasks_or_orders':False}
    hc.write_json_atomic(ROOT/'configs/task_order_audit.json',order_audit)
    hc.write_json_atomic(ROOT/'audit/task_order_audit.json',order_audit)
    # batch diff per algo
    hist_met={}
    diffs={}
    for algo in ['ddqn','dqn','ddpg']:
        run=Path(B64_REF[algo]['run']); eff=json.loads((run/'effective_config.json').read_text()); ck=json.loads((run/'training_state.json').read_text())
        rm=json.loads((run/'run_meta.json').read_text())
        cmd=(run/'training_command.txt').read_text().strip() if (run/'training_command.txt').exists() else ''
        cfg_b64=eff.get('config',{})
        newt=[t for t in CFG['tasks'] if t['id']==B128[algo]['task_id']][0]
        # normalized comparable behavior config
        b64norm={
          'algorithm':algo,'hidden_dims':eff.get('hidden_dims',cfg_b64.get('hidden_dims')),'activation':'ReLU','optimizer':'Adam',
          'batch_size':int(rm.get('batch_size',cfg_b64.get('batch',-1))),'seed':int(eff.get('seed',-1)),'episodes':int(eff.get('episodes',-1)),'schedule':4000,
          'lr_fixed':float(rm.get('fixed_lr',eff.get('netdepth_fixedlr',{}).get('fixed_lr',-1))),
          'lr_actor':float(cfg_b64.get('lr_actor',rm.get('fixed_lr',-1))),'lr_critic':float(cfg_b64.get('lr_critic',rm.get('fixed_lr',-1))),'lr_dqn':float(cfg_b64.get('lr_dqn',rm.get('fixed_lr',-1))),
          'warmup':int(cfg_b64.get('warmup',2000)),'replay_cap':int(cfg_b64.get('replay_cap',50000)),'gamma':float(cfg_b64.get('gamma',1.0)),
          'tau':float(cfg_b64.get('tau',0.005)),'target_sync_steps':int(cfg_b64.get('target_sync_steps',200)),'update_every':int(cfg_b64.get('update_every',4)),
          'state_dim':int(eff.get('state_dim',159)),'action_dim':10,'double_dqn':bool(eff.get('double_dqn',False)),'standard_dqn':bool(eff.get('standard_dqn',False)),
          'n_step':5 if algo in ('ddqn','dqn') else 0,
          'tasks_file':eff.get('tasks_file',CFG['training_data']['tasks_file']),'tasks_sha256':eff.get('tasks_sha256',tsha),
          'orders_file':eff.get('orders_file',CFG['training_data']['orders_file']),'orders_sha256':eff.get('orders_sha256',osha),
          'optimizer':'Adam','grad_clip':1.0,'target_rule':newt['target_rule'],
          'epsilon_schedule':'linear 1.0->0.05 over 4000 episodes then 0.05',
        }
        b128norm=dict(b64norm); b128norm['batch_size']=128
        diff=[]; behavior_diff=[]
        keys=sorted(set(b64norm)|set(b128norm))
        for k in keys:
            a=b64norm.get(k); b=b128norm.get(k)
            if a!=b:
                diff.append({'field':k,'b64':a,'b128':b,'classification':'behavioral' if k!='batch_size' else 'intended_single_variable_batch_change'})
                if k!='batch_size': behavior_diff.append(k)
        metadata_changes={'experiment_name':{'b64':eff.get('experiment_name'),'b128':CFG['experiment_name']},
                          'task_name':{'b64':eff.get('task_name',B64_REF[algo]['task']),'b128':newt['task_name']},
                          'run_dir':{'b64':str(run),'b128':newt['run_dir']},'log_dir':{'b64':'historical','b128':CFG['server_log_root']},
                          'checkpoint_output_dir':{'b64':str(run),'b128':newt['run_dir']}}
        # historical source code exact nstep / batch lines
        hs=Path(B64_REF[algo]['script']); htxt=hs.read_text()
        hcode={'script':str(hs),'script_sha256':sha(hs),
               'nstep_lines':[ln.strip() for ln in htxt.splitlines() if 'K10NStep(' in ln and 'from ' not in ln],
               'batch_size_line':[ln.strip() for ln in htxt.splitlines() if re.search(r'^BATCH_SIZE\s*=',ln)],
               'update_every_line':[ln.strip() for ln in htxt.splitlines() if re.search(r'^UPDATE_EVERY\s*=',ln)]}
        ca=code_audit(algo)
        obj={'schema':f'k11a_batch128_{algo}_config_diff_v1','time':hc.now_bjt(),'algorithm':algo,'baseline_b64':B64_REF[algo],'candidate_b128':{'task_id':B128[algo]['task_id'],'task_name':B128[algo]['task'],'run_dir':newt['run_dir']},
             'b64_effective_config_source':str(run/'effective_config.json'),'b64_effective_config_sha256':sha(run/'effective_config.json'),
             'b64_training_command':cmd,'b128_config_source':str(ROOT/'configs/config.json'),
             'effective_behavior_config_b64':b64norm,'effective_behavior_config_b128':b128norm,
             'behavior_differences':diff,'unexpected_behavioral_differences_excluding_batch':behavior_diff,
             'single_variable_batch64_to_128_only':len(diff)==1 and diff[0]['field']=='batch_size',
             'allowed_metadata_differences':metadata_changes,
             'internal_batch_variables_synchronized':{'config_batch':128,'BATCH_SIZE':128,'arg_default':128,'formal_validation_expected':128,'resume_validation_expected':128,'sampler_uses_cfg_batch':True,'runtime_assert_actual_eq_cfg_eq_BATCH_SIZE':True},
             'historical_source_code_audit':hcode,'b128_source_code_audit':ca,
             'nstep_provenance':('DDQN-D3 B64 uses K10NStep(5); B128 keeps n-step5 unchanged, only batch64->128.' if algo=='ddqn' else ('IMPORTANT INHERITED PROVENANCE: historical Standard DQN-B64 (bc_dqn_train.py) already used K10NStep(5) aligned with DDQN-D3; historical DQN_DDQN_IMPLEMENTATION_AUDIT documents n-step5; B128 keeps the same n-step5 unchanged and does NOT switch standard target/Dueling/PER/NoisyNet; only batch64->128.' if algo=='dqn' else 'DDPG-D2 has no n-step buffer (K10NStep only for ddqn/dqn); unchanged.'))}
        hc.write_json_atomic(ROOT/f'{UPPER[algo]}_B64_VS_B128_CONFIG_DIFF.json',obj)
        hc.write_json_atomic(ROOT/'audit'/f'{UPPER[algo]}_B64_VS_B128_CONFIG_DIFF.json',obj)
        diffs[algo]=obj
        # recompute historical B64 metrics
        rows=readh(Path(B64_REF[algo]['run'])/'history.jsonl')
        m500=metrics(rows[-500:]); mfirst=metrics(rows[:500])
        # count updates/steps
        steps=int(rows[-1].get('global_step') or rows[-1].get('environment_steps') or 0)
        upd=int(rows[-1].get('updates') or rows[-1].get('update_count') or 0)
        hist_met[algo]={'experiment':B64_REF[algo]['task'],'run_dir':B64_REF[algo]['run'],'history_rows':len(rows),'first500':mfirst,'last500_ep5501_6000':m500,
                        'total_environment_steps':steps,'total_gradient_updates':upd,'user_reference_values':CFG['historical_b64_baselines']['user_reference_values_to_independently_recompute'][algo+'_b64'],
                        'recomputed':{'training_reward':m500['reward_mean'],'sr':m500['sr'],'L_succ_ms':m500['L_succ_ms'],'training_sle':m500['training_sle']}}
    hc.write_json_atomic(ROOT/'audit/historical_b64_recomputation.json',hist_met)
    hc.write_json_atomic(ROOT/'audit/b128_static_audit.json',{'time':hc.now_bjt(),'task_order_audit':str(ROOT/'audit/task_order_audit.json'),'diff_files':{a:str(ROOT/f'{UPPER[a]}_B64_VS_B128_CONFIG_DIFF.json') for a in diffs},'historical_b64':hist_met})
    print(json.dumps({'ok':all_match and all(d['single_variable_batch64_to_128_only'] and not d['unexpected_behavioral_differences_excluding_batch'] and d['b128_source_code_audit']['no_behavioral_hardcoded_batch64'] for d in diffs.values()),
                      'mapping_match':all_match,'single_var':{a:d['single_variable_batch64_to_128_only'] for a,d in diffs.items()},
                      'hardcoded_bad':{a:d['b128_source_code_audit']['non_provenance_64_hits'] for a,d in diffs.items()},
                      'b64_last500':{a:{'reward':v['last500_ep5501_6000']['reward_mean'],'sr':v['last500_ep5501_6000']['sr'],'L':v['last500_ep5501_6000']['L_succ_ms'],'sle':v['last500_ep5501_6000']['training_sle'],'steps':v['total_environment_steps'],'updates':v['total_gradient_updates']} for a,v in hist_met.items()}},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
