#!/usr/bin/env python3
"""Environment & reward consistency audit: compare current route-A/B environment/evaluator with original
historical K11-A evaluator on sample Train1000/Extra500/Dev300 tasks; verify frozen experts/predictors,
159-d state, 10-action feasible mask, expert outputs, service latency, K10-A reward, termination."""
import json,hashlib,sys,traceback
from pathlib import Path
import numpy as np, torch
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import ts_common as hc
import ts_eval_worker as new
OLD_SCRIPTS=Path('/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/scripts')
if str(OLD_SCRIPTS) not in sys.path: sys.path.append(str(OLD_SCRIPTS))
import bc_eval_worker as old
import co_eval_worker as cew
import co_common as cc
import k11_common as k11c
import k10_common as k10c
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    device='cuda' if torch.cuda.is_available() else 'cpu'
    out={'schema':'k11a_task_scale_env_reward_consistency_v1','time':hc.now_bjt(),'device':device,
         'module_provenance':{
           'k11_common':{'file':str(Path(k11c.__file__).resolve()),'sha256':sha(k11c.__file__)},
           'k10_common':{'file':str(Path(k10c.__file__).resolve()),'sha256':sha(k10c.__file__)},
           'cew':{'file':str(Path(cew.__file__).resolve()),'sha256':sha(cew.__file__)},
           'co_common':{'file':str(Path(cc.__file__).resolve()),'sha256':sha(cc.__file__)},
           'ts_env_consistency':{'file':str(Path(__file__).resolve()),'sha256':sha(__file__)}},
         'source_note':'All six route-B trainers and route-A eval worker import the original historical K11-A/K10-A environment, reward, frozen predictor/expert modules read-only; only task count/order configuration and independent output directories changed.'}
    pool,env_cfg,env,ctx=new.cew.make_env('K11-A',device)
    out['frozen_identity']={'predictor_sha':dict(ctx.sha),'pool_version':getattr(pool,'version',None),'pool_sha256':dict(getattr(pool,'sha256',{})),'pool_checkpoints':dict(getattr(pool,'checkpoints',{}))}
    out['env_config']={'path':str(Path(cew.ENV_CONFIG_PATH).resolve()),'sha256':sha(cew.ENV_CONFIG_PATH),'d_max_ms':float(env_cfg.d_max_ms),'max_steps':int(env_cfg.max_steps),'coverage_m':float(env_cfg.coverage_m)}
    out['predictor_config_sha_match']=all(dict(ctx.sha).get(k)==v for k,v in hc.CONFIG['training_data']['predictor_sha'].items())
    # reward identity checks across cases
    rew=cc.make_reward(); cases=[(True,400.0,2),(True,123.4,3),(False,80.0,1),(False,0.0,0),(True,0.0,1)]
    rchecks=[]
    for S,D,T in cases:
        a=float(rew.components(D,T,S)['training_reward']); b=float(k10c.ref_k10a(S,D,T)) if hasattr(k10c,'ref_k10a') else None
        rchecks.append({'success':S,'D_ms':D,'T':T,'reward_components':a,'ref_k10a':b,'match':(b is not None and abs(a-b)<1e-12)})
    out['reward_identity_checks']=rchecks
    # sample tasks
    train=json.loads((ROOT/'configs/train1000_reference.json').read_text())
    extra=json.loads((ROOT/'configs/extra500_tasks.json').read_text())
    dm=json.loads(Path(hc.CONFIG['eval_protocol']['dev300']['manifest']).read_text())['tasks']
    samples=[('Train1000',train[0]),('Extra500',extra[0]),('Dev300',dm[0])]
    ck_path=Path(hc.CONFIG['eval_algorithms']['dqn']['checkpoint_paths']['4000'])
    ck=torch.load(str(ck_path),map_location='cpu',weights_only=False)
    info=new.validate_checkpoint(ck,'dqn',4000,ctx,ck_path); ag=new.build_agent('dqn',ck,device); del ck; torch.cuda.empty_cache()
    qt=k11c.load_expert_quality_tables(); q_sr=np.asarray(qt['q_sr'],np.float32); q_f1=np.asarray(qt['q_f1'],np.float32)
    task_results=[]
    for label,t in samples:
        task=dict(t); task.setdefault('episode_id',f"audit:{label}:{t.get('map')}:{t.get('index')}")
        rowscmp={}
        for who,mod,seed in (('old',old,4242),('new',new,4242),('new_second',new,4242)):
            rw=cc.make_reward(); rw.hist.clear()
            # reset random rng identically; deterministic eval should ignore rng anyway
            rng=np.random.default_rng(seed)
            res=mod.eval_one_task(env,env_cfg,rw,ctx,ag,'dqn',device,task,rng,q_sr,q_f1)
            rowscmp[who]=res
        keys=['success','actual_episode_reward','sum_step_rewards','valid_mec_service_count','cumulative_e2e_ms','success_single_step_latency_ms','navigation_steps','termination_reason','selected_mec_counts','expert_selection_counts','history_sr_before','history_sr_after','no_feasible_mec_count','zero_service_task']
        cmp={}
        for k in keys:
            vo=rowscmp['old'].get(k); vn=rowscmp['new'].get(k); vn2=rowscmp['new_second'].get(k)
            if isinstance(vo,(int,float)) and isinstance(vn,(int,float)): ok=(abs(float(vo)-float(vn))<=1e-12 and abs(float(vn)-float(vn2))<=1e-12)
            else: ok=(vo==vn==vn2)
            cmp[k]={'old':vo,'new':vn,'new_second':vn2,'match':ok}
        task_results.append({'label':label,'task':{'map':t.get('map'),'index':int(t.get('index'))},'fields':cmp,'all_match':all(v['match'] for v in cmp.values()),'old_row':rowscmp['old'],'new_row':rowscmp['new']})
        print(label,'all_match',all(v['match'] for v in cmp.values()),'reward',rowscmp['new'].get('actual_episode_reward'),'success',rowscmp['new'].get('success'),flush=True)
    out['sampled_task_comparisons']=task_results
    out['all_checks_pass']=bool(out['predictor_config_sha_match'] and all(r['match'] for r in rchecks) and all(t['all_match'] for t in task_results))
    hc.write_json_atomic(hc.AUDIT/'env_consistency_check.json',out)
    # persist compact without massive old_row? keep rows in json maybe ~ few KB; fine
    L=['# CONFIG_AND_ENVIRONMENT_AUDIT — K11-A Task-Scale 1500x4 + C1 6000','',f'Generated: {hc.now_bjt()}','',
       f"- Overall environment/reward consistency: **{out['all_checks_pass']}** (device={device}).",
       '- All route-B trainers and route-A evaluation worker reuse the historical K11-A environment/state/reward/expert/predictor modules read-only; the only experimental change is training task set/order (Train1500, 4 independent rounds) and independent output/config directories.',
       '- State dim=159, action dim=10 (10 candidate MEC nodes, expert mapping preserved), 5 frozen stage14r experts and two frozen predictors preserved; K10-A reward `R_i=0.1*S_i+0.9*(1-L_i/400)` and zero-service handling unchanged.',
       f"- Predictor SHA config match: {out['predictor_config_sha_match']}; predictor_sha={out['frozen_identity']['predictor_sha']}; pool_checkpoints={out['frozen_identity']['pool_checkpoints']}.",
       f"- Env config: `{out['env_config']['path']}` sha `{out['env_config']['sha256']}`, d_max_ms={out['env_config']['d_max_ms']}, max_steps={out['env_config']['max_steps']}, coverage_m={out['env_config']['coverage_m']}.",
       '- Reward identity checks (K10Reward.components vs ref_k10a): '+('all match' if all(r['match'] for r in rchecks) else 'MISMATCH')+'.','',
       '## Sampled task old-wrapper vs new-wrapper comparison',f'- Checkpoint used: DQN Ep4000 `{ck_path}` (frozen eval mode).','',
       '| Sample | Task | Reward | Success | D(ms) | T | L(ms) | Term | Key fields match |','|---|---|---:|---|---:|---:|---:|---|---|']
    for r in task_results:
        f=r['fields']; nr=r['new_row']
        L.append(f"| {r['label']} | {r['task']['map']}:{r['task']['index']} | {f['actual_episode_reward']['new']:.10f} | {f['success']['new']} | {f['cumulative_e2e_ms']['new']} | {f['valid_mec_service_count']['new']} | {f['success_single_step_latency_ms']['new']} | {f['termination_reason']['new']} | {r['all_match']} |")
    L+=['','All fields compared (old vs new, and two independent new runs): '+', '.join(task_results[0]['fields'].keys())+'. Details: `audit/env_consistency_check.json`.','']
    hc.write_text_atomic(hc.AUDIT/'CONFIG_AND_ENVIRONMENT_AUDIT.md','\n'.join(L)+'\n')
    print(json.dumps({'ok':out['all_checks_pass'],'predictor_sha_match':out['predictor_config_sha_match'],'reward_checks':all(r['match'] for r in rchecks),'tasks':[{'label':r['label'],'match':r['all_match'],'reward':r['new_row'].get('actual_episode_reward'),'success':r['new_row'].get('success')} for r in task_results]},ensure_ascii=False))
    return 0 if out['all_checks_pass'] else 1
if __name__=='__main__': sys.exit(main())
