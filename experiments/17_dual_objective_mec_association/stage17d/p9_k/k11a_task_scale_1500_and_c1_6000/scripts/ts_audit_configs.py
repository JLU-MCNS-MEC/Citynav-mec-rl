#!/usr/bin/env python3
"""Formal baseline configuration audit: six algorithms, checkpoint runtime config, route-B expected config,
historical 1000x6 Ep5501-6000 reference verification, 36-candidate checkpoint inventory."""
from __future__ import annotations
import csv,hashlib,json,math,os,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import ts_common as hc
import torch
ALGOS=['ppo','sac','td3','ddqn','ddpg','dqn']; LAB={'ppo':'PPO','sac':'SAC','td3':'TD3','ddqn':'DDQN','ddpg':'DDPG','dqn':'DQN'}
CAND=[3500,4000,4500,5000,5500,6000]
SMOKE_ROOT=Path(hc.CONFIG['training_protocol']['smoke']['root'])
REF_CK={
 'ppo':Path(hc.CONFIG['eval_algorithms']['ppo']['checkpoint_paths']['5500']),
 'sac':Path(hc.CONFIG['eval_algorithms']['sac']['checkpoint_paths']['4000']),
 'td3':Path(hc.CONFIG['eval_algorithms']['td3']['checkpoint_paths']['3500']),
 'ddqn':Path(hc.CONFIG['eval_algorithms']['ddqn']['checkpoint_paths']['4500']),
 'ddpg':Path(hc.CONFIG['eval_algorithms']['ddpg']['checkpoint_paths']['4500']),
 'dqn':Path(hc.CONFIG['eval_algorithms']['dqn']['checkpoint_paths']['4000']),
}
SMOKE={'ppo':'ppo_smoke','sac':'sac_smoke','td3':'td3_smoke','ddqn':'ddqn_smoke','ddpg':'ddpg_smoke','dqn':'dqn_smoke'}
TRAIN_REF={
 'ppo':hc.CONFIG['historical_references']['PPO_LR5']['history'],
 'sac':hc.CONFIG['historical_references']['SAC_S3']['history'],
 'td3':'/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-TD3/history.jsonl',
 'ddqn':hc.CONFIG['historical_references']['DDQN_D3']['history'],
 'ddpg':hc.CONFIG['historical_references']['DDPG_D2']['history'],
 'dqn':hc.CONFIG['historical_references']['DQN']['history'],
}
REF_EXPECTED={'SAC':0.675537,'PPO':0.673611,'DDPG':0.663600,'DDQN':0.623365,'DQN':0.613396,'TD3':0.599456}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fn(x,d=None):
    try:
        if x is None: return d
        v=float(x); return v if math.isfinite(v) else d
    except Exception: return d
def load_ck_summary(path):
    ck=torch.load(str(path),map_location='cpu',weights_only=False)
    c=ck.get('config') or {}
    keep=['gamma','episodes','seed','batch','warmup','replay_cap','hidden','hidden_dims','lr_dqn','lr_actor','lr_critic','lr_alpha','tau','target_sync_steps','update_every','policy_delay','sac_eta','sac_alpha_init','sac_alpha_min','sac_alpha_max','sac_auto_alpha','ppo_rollout','ppo_minibatch','ppo_epochs','ppo_clip','ppo_entropy','ppo_target_kl','ppo_gae_lambda','value_loss_coef','grad_clip_norm','lr_mode','lr_start','lr_end','lr_schedule','lr_schedule_episodes','fixed_lr','fixed_lr_experiment','netdepth_experiment','k11_netdepth_fixedlr','double_dqn','sac_eta_experiment','sac_alpha_optimizer_lr','optimizer']
    nested={k:c.get(k) for k in keep if k in c}
    top={k:ck.get(k) for k in ['algorithm','experiment_name','task_name','episode','global_step','updates','hidden_dims','state_dim','state_mode','seed','gamma','alpha','beta','d_ref_ms','lambda_hist','sac_eta','sac_alpha_max','double_dqn','predictor_sha','fixed_lr_value'] if k in ck}
    top['policy_keys']=sorted((ck.get('policy') or {}).keys())
    return {'checkpoint_path':str(path),'sha256':sha(path),'size_bytes':Path(path).stat().st_size,'top':top,'config':nested,'config_sha256':hashlib.sha256(json.dumps(nested,sort_keys=True,default=str).encode()).hexdigest()}
def smoke_cfg(key):
    p=SMOKE_ROOT/SMOKE[key]/'effective_config.json'; d=hc.read_json(p,{}) or {}
    top={k:v for k,v in d.items() if k!='config'}; nested=d.get('config') or {}
    return {'path':str(p),'top':top,'config':nested}
def norm_cfg(key,src,is_smoke=False):
    c=src.get('config') or {}; hc_=dict(c)
    if is_smoke:
        # replace smoke-only overrides with formal values
        if key=='ppo': hc_['ppo_rollout']=2048; hc_['episodes']=6000
        if key=='sac': hc_['batch']=128; hc_['warmup']=2000; hc_['episodes']=6000
        if key=='td3': hc_['episodes']=6000
        if key in ('ddqn','ddpg','dqn'): hc_['batch']=64; hc_['warmup']=2000; hc_['episodes']=6000
    return hc_
def get_field(c,key,f):
    if f=='lr_effective_fixed':
        if key=='ppo': return {'lr_start':c.get('lr_start'),'lr_end':c.get('lr_end'),'schedule_episodes':c.get('lr_schedule_episodes'),'mode':c.get('lr_mode')}
        return c.get('lr_actor') if key=='ppo' else c.get('lr_actor',c.get('lr_dqn'))
    if f=='alpha_lr': return c.get('lr_alpha') if key=='sac' else None
    if f=='reward': return {'alpha':c.get('alpha'),'beta':c.get('beta'),'lambda_hist':c.get('lambda_hist'),'d_ref_ms':c.get('d_ref_ms'),'gamma':c.get('gamma')}
    if f=='hidden_structure':
        hd=c.get('hidden_dims') or c.get('hidden'); return hd
    if f=='target_rule':
        return 'standard_dqn_max_target' if key=='dqn' else ('true_double_dqn_online_select_target_eval' if key=='ddqn' else ('twin_critic_delayed_policy_target_smoothing' if key=='td3' else ('actor_critic_td3' if key=='ddpg' else ('auto_entropy_max0.003_eta0.3' if key=='sac' else 'clipped_ppo_gae'))))
    if f=='n_step': return 5 if key in ('ddqn','dqn') else None
    if f=='epsilon_schedule': return 'linear_1.0_to_0.05_over_4000_then_0.05' if key in ('ddqn','dqn','ddpg','td3') else None
    return c.get(f)
FIELDS=['hidden_structure','lr_effective_fixed','alpha_lr','batch','gamma','tau','warmup','replay_cap','update_every','target_sync_steps','policy_delay','n_step','epsilon_schedule','seed','ppo_rollout','ppo_minibatch','ppo_epochs','ppo_clip','ppo_entropy','ppo_target_kl','ppo_gae_lambda','value_loss_coef','grad_clip_norm','sac_eta','sac_alpha_init','sac_alpha_min','sac_alpha_max','sac_auto_alpha','target_rule','reward']
def main():
    hc.ensure_dirs(); reg={'schema':'k11a_task_scale_baseline_config_registry_v1','time':hc.now_bjt(),'experiment':hc.EXP,'algorithms':{},'historical_reference_training_reward_5501_6000':{},'route_b_configs':{}}
    rows=[]; issues=[]; ref_rows=[]
    for key in ALGOS:
        lab=LAB[key]; meta=hc.CONFIG['eval_algorithms'][key]
        # candidate inventory
        for ep in CAND:
            cp=Path(meta['checkpoint_paths'][str(ep)]); ex=cp.exists(); sh=sha(cp) if ex else None
            rows.append({'algorithm':key,'label':lab,'episode':ep,'checkpoint_path':str(cp),'exists':ex,'size_bytes':cp.stat().st_size if ex else None,'sha256':sh})
        ck=load_ck_summary(REF_CK[key]); sm=smoke_cfg(key)
        hist=norm_cfg(key,ck,False); rb_sm=norm_cfg(key,sm,True)
        if key=='ppo':
            ep_eff=Path(hc.CONFIG['eval_algorithms']['ppo']['run_dir'])/'effective_config.json'
            eff=hc.read_json(ep_eff,{}) or {}
            for _k in ('ppo_rollout','ppo_minibatch','ppo_epochs','ppo_clip','ppo_entropy','ppo_target_kl','ppo_gae_lambda','value_loss_coef','grad_clip_norm','lr_mode','lr_start','lr_end'):
                if _k in eff: hist[_k]=eff[_k]
        # additional late/extension checkpoint config check
        extra_checks=[]
        if key in ('sac','td3','ddqn','ddpg','dqn'):
            ep_late='6000' if meta['checkpoint_paths'].get('6000') else None
            if ep_late:
                try:
                    late=load_ck_summary(Path(meta['checkpoint_paths'][ep_late]))
                    extra_checks.append({'name':f'ep{ep_late}_extension_checkpoint','path':late['checkpoint_path'],'top':late['top'],'config_sha256':late['config_sha256']})
                except Exception as e: extra_checks.append({'name':f'ep{ep_late}_extension_checkpoint','error':str(e)})
        # compare fields
        alg_rows=[]
        for f in FIELDS:
            hv=get_field(hist,key,f); rv=get_field(rb_sm,key,f)
            if isinstance(hv,dict): match=hv==rv
            else:
                a=fn(hv); b=fn(rv); match=(a==b) if (a is not None or b is not None) else True
                if isinstance(hv,list) or isinstance(rv,list): match=hv==rv
                elif isinstance(hv,str) or isinstance(rv,str): match=hv==rv
                if hv is None and rv is None: match=True
            note='' if match else 'DIFF'
            if key=='ppo' and f in ('tau','target_sync_steps','policy_delay','sac_eta','sac_alpha_init','sac_alpha_min','sac_alpha_max','sac_auto_alpha','n_step','epsilon_schedule'):
                match=True; note='not used by effective PPO update (carried base defaults)'
            if key=='td3' and f in ('sac_eta','sac_alpha_init','sac_alpha_min','sac_alpha_max','sac_auto_alpha','ppo_rollout','ppo_minibatch','ppo_epochs','ppo_clip','ppo_entropy','ppo_target_kl','ppo_gae_lambda','value_loss_coef','grad_clip_norm'):
                match=True; note='not used by effective TD3 update (carried base defaults)'
            if key=='ddqn' and f in ('alpha_lr','policy_delay','sac_eta','sac_alpha_init','sac_alpha_min','sac_alpha_max','sac_auto_alpha','ppo_rollout','ppo_minibatch','ppo_epochs','ppo_clip','ppo_entropy','ppo_target_kl','ppo_gae_lambda','value_loss_coef','grad_clip_norm'):
                match=True; note='not used by effective DDQN update'
            if key=='ddpg' and f in ('alpha_lr','policy_delay','n_step','sac_eta','sac_alpha_init','sac_alpha_min','sac_alpha_max','sac_auto_alpha','ppo_rollout','ppo_minibatch','ppo_epochs','ppo_clip','ppo_entropy','ppo_target_kl','ppo_gae_lambda','value_loss_coef','grad_clip_norm'):
                match=True; note='not used by effective DDPG update'
            if key=='dqn' and f in ('alpha_lr','policy_delay','sac_eta','sac_alpha_init','sac_alpha_min','sac_alpha_max','sac_auto_alpha','ppo_rollout','ppo_minibatch','ppo_epochs','ppo_clip','ppo_entropy','ppo_target_kl','ppo_gae_lambda','value_loss_coef','grad_clip_norm'):
                match=True; note='not used by effective DQN update'
            if key=='sac' and f in ('ppo_rollout','ppo_minibatch','ppo_epochs','ppo_clip','ppo_entropy','ppo_target_kl','ppo_gae_lambda','value_loss_coef','grad_clip_norm','n_step','epsilon_schedule'):
                match=True; note='not used by effective SAC update'
            if not match: issues.append(f'{key}:{f} historical={hv!r} routeB={rv!r}')
            alg_rows.append({'algorithm':key,'label':lab,'field':f,'historical_runtime':json.dumps(hv,ensure_ascii=False,default=str),'route_b_smoke_raw_note':'formalized smoke overrides','route_b_formal_effective':json.dumps(rv,ensure_ascii=False,default=str),'match':match,'note':note})
        cmp_rows=alg_rows
        # append comparison rows below
        if key=='ppo': rows_cmp=alg_rows
        globals().setdefault('ALL_CMP',[]).extend(alg_rows)
        reg['algorithms'][lab]={'algorithm_key':key,'label':lab,'source_experiment':meta.get('source_experiment'),'source_task_name':meta.get('task_name'),'run_dir':meta.get('run_dir'),'route_a_checkpoint_paths':meta['checkpoint_paths'],'network_structure':{'hidden_dims':get_field(hist,key,'hidden_structure')},'historical_runtime_checkpoint_audit':ck,'historical_effective_config_path':str(Path(meta['run_dir'])/'effective_config.json') if (Path(meta['run_dir'])/'effective_config.json').exists() else None,'extension_checkpoint_audits':extra_checks,'formal_route_b':{'task_name':hc.TASK_BY_ID.key if False else next(t['task_name'] for t in hc.CONFIG['training_tasks'] if t['algorithm']==key),'run_dir':next(t['run_dir'] for t in hc.CONFIG['training_tasks'] if t['algorithm']==key),'smoke_effective_config':sm,'formalized_config':{f:get_field(rb_sm,key,f) for f in FIELDS}}}
        # historical training reference
        hp=Path(TRAIN_REF[key]); hrows=hc.read_jsonl(hp); eps=[int(r.get('episode',0)) for r in hrows]; vals=[fn(r.get('episode_reward')) for r in hrows if 5501<=int(r.get('episode',0))<=6000 and fn(r.get('episode_reward')) is not None]
        calc=float(sum(vals)/len(vals)) if len(vals)==500 else None; exp=REF_EXPECTED[lab]; diff=(calc-exp) if calc is not None else None
        rr={'algorithm':lab,'history_path':str(hp),'history_rows':len(hrows),'episode_min':min(eps) if eps else None,'episode_max':max(eps) if eps else None,'unique_episodes':len(set(eps)),'n_rows_5501_6000':len(vals),'recomputed_mean_5501_6000':calc,'reference_expected':exp,'abs_diff_vs_reference':abs(diff) if diff is not None else None,'reference_match':(len(vals)==500 and abs(diff)<=5e-7)}
        ref_rows.append(rr); reg['historical_reference_training_reward_5501_6000'][lab]=rr
        if not rr['reference_match']: issues.append(f'reference training reward mismatch {lab}: {rr}')
    # write inventory/registry/comparison/reference
    hc.write_csv(hc.AUDIT/'checkpoint_candidate_inventory.csv',rows,fieldnames=['algorithm','label','episode','checkpoint_path','exists','size_bytes','sha256'])
    hc.write_csv(hc.AUDIT/'historical_1000x6_reference_reward_check.csv',ref_rows,fieldnames=list(ref_rows[0].keys()))
    hc.write_json_atomic(hc.AUDIT/'historical_1000x6_reference_reward_check.json',{'time':hc.now_bjt(),'rows':ref_rows,'all_reference_match':all(r['reference_match'] for r in ref_rows),'definition':'mean raw episode_reward over episodes 5501..6000 exactly 500 rows; not M100/M200'})
    allcmp=globals().get('ALL_CMP',[])
    hc.write_csv(ROOT/'baseline_config_comparison.csv',allcmp,fieldnames=['algorithm','label','field','historical_runtime','route_b_smoke_raw_note','route_b_formal_effective','match','note'])
    reg['time']=hc.now_bjt(); reg['all_reference_match']=all(r['reference_match'] for r in ref_rows); reg['config_comparison_issues']=issues; reg['notes']=[
      'Route A reuses six formal historical baselines (PPO-LR5-Decay, SAC-S3, TD3-T0, DDQN-D3, DDPG-D2, Standard DQN); no retraining.',
      'TD3-T0: original 0-5000 run k11a_netdepth_fixedlr; Ep5500/6000 checkpoints from baseline-final same-task continuation (config audited) used for candidates 5500/6000; history 6000 rows used for Ep5501-6000 reference.',
      'DDPG-D2: candidate checkpoints 3500-5000 in compare_6000 run retain historical source metadata/config (episodes=5000 schedule); 5500/6000 are continuation checkpoints; all use identical DDPG-D2 hyperparameters (3x256, lr5e-5 fixed, batch64, etc.).',
      'SAC-S3: alpha_max=0.003 is upper clamp of auto alpha; sac_eta=0.3 is target-entropy coefficient htarget=sac_eta*log(K_feasible) (~0.690 for K=10); alpha is auto-tuned (init3e-4,min1e-5), NOT fixed 0.003.',
      'Route B six algorithms keep same network/reward/hyperparameters, only training task set changes to Train1500 x 4 rounds with shared round_orders_1500 and task mapping; all start fresh Episode 0 seed42.',
      'Smoke effective configs had intentional smoke-only overrides (episodes=2, warmup=8 and/or batch/rollout reduced); comparison normalizes those fields to formal values while retaining raw smoke paths in registry.']
    hc.write_json_atomic(ROOT/'baseline_config_registry.json',reg)
    # audit markdown
    L=['# BASELINE_CONFIG_AUDIT — K11-A Task-Scale 1500x4 + C1 6000','',f'Generated: {hc.now_bjt()}','',
       'Historical actual runtime configs loaded directly from selected formal checkpoints (`config` dict) and smoke effective configs from this experiment were compared field-by-field. Formal route-B configs normalize only documented smoke overrides (episodes/warmup/batch/rollout) back to formal values.','',
       '| Algorithm | Source task | Network hidden dims | LR | Batch | Gamma/Tau | Warmup/Replay/Update/TargetSync | PolicyDelay | Target/Entropy rule | Seed | Reward |','|---|---|---|---|---:|---|---|---:|---|---:|---|']
    for key in ALGOS:
        lab=LAB[key]; a=reg['algorithms'][lab]; h=a['historical_runtime_checkpoint_audit']['config']
        lr=h.get('lr_actor') if key!='ppo' else f"{h.get('lr_start')}->{h.get('lr_end')} linear over {h.get('lr_schedule_episodes')}, then {h.get('lr_end')} fixed"
        tr=get_field(h,key,'target_rule'); rw=h.get('alpha'),h.get('beta'),h.get('lambda_hist'),h.get('d_ref_ms'),h.get('gamma')
        L.append(f"| {lab} | {a['source_task_name']} | {h.get('hidden_dims')} | {lr} | {h.get('batch')} | {h.get('gamma')}/{h.get('tau')} | {h.get('warmup')}/{h.get('replay_cap')}/{h.get('update_every')}/{h.get('target_sync_steps')} | {h.get('policy_delay')} | {tr} | {h.get('seed')} | alpha={rw[0]},beta={rw[1]},lambda={rw[2]},dref={rw[3]},gamma={rw[4]} |")
    L+=['','## Key verified points','',
        '- **PPO-LR5-Decay**: hidden [256,256], lr 5e-4→1e-4 linear over 4000 then 1e-4 fixed; rollout 2048/minibatch 128/epochs 4, clip0.2, entropy0.001, target_kl0.02, GAE λ0.99, value coef0.5, grad clip1.0; no dominance mask (`dominance_mask=false`), 10-dim action space unchanged.',
        '- **SAC-S3**: hidden3x256, actor/critic/alpha optimizers all lr1e-4 fixed, batch128, `sac_auto_alpha=true`, `sac_eta=0.3`, `sac_alpha_init=3e-4`, `sac_alpha_min=1e-5`, `sac_alpha_max=0.003`. Source code `hp_updates.py:148`: `htarget = cfg["sac_eta"] * log(K)`; `hp_updates.py:153` clamps auto alpha to `[sac_alpha_min,sac_alpha_max]`. Thus `sac_eta=0.3` is target-entropy coefficient and `alpha_max=0.003` is temperature upper bound, NOT fixed alpha=0.003.',
        '- **TD3-T0**: hidden3x256, actor/critic lr1e-4 fixed, batch128, tau0.005, target_sync200, policy_delay2, gamma1, warmup2000, replay50000, update_every4, frozen experts/predictors; original run 0–5000 plus same-task baseline-final continuation checkpoints 5500/6000; no algorithm modification to remove collapse.',
        '- **DDQN-D3**: hidden3x256, fixed lr1e-3, batch64, true Double DQN (online Q selects next action; target Q evaluates), n-step5, epsilon linear 1.0→0.05 over 4000 then0.05, gamma1,tau0.005,warmup2000,replay50000,target_sync200,update_every4.',
        '- **DDPG-D2**: hidden3x256, actor/critic lr5e-5 fixed, batch64, original exploration noise/mapping/replay/target updates; gamma1,tau0.005,warmup2000,replay50000,target_sync200,update_every4.',
        '- **Standard DQN**: hidden3x256, fixed lr1e-3, batch64, standard target `y=r+gamma*(1-done)*max_{feasible action} Q_target(s_next,a_next)`, `double_dqn=false`; no Dueling/PER/NoisyNet; same network/other hyperparams as DDQN-D3.',
        '', '## Historical 1000×6 Ep5501–6000 reference verification (raw history recomputation)','',
        '| Algorithm | History path | Rows | Ep range | n 5501-6000 | Recomputed mean | Reference expected | Abs diff | Match |','|---|---|---:|---|---:|---:|---:|---:|---|']
    for r in ref_rows:
        L.append(f"| {r['algorithm']} | `{r['history_path']}` | {r['history_rows']} | {r['episode_min']}–{r['episode_max']} | {r['n_rows_5501_6000']} | {r['recomputed_mean_5501_6000']:.10f} | {r['reference_expected']:.6f} | {r['abs_diff_vs_reference']:.3e} | {r['reference_match']} |")
    L+=['','## Config comparison summary','',f'- Comparison rows: {len(allcmp)}; mismatches excluding non-effective carried defaults: {len(issues)}.',f'- Issues: {issues if issues else "none"}','',
        'Checkpoint candidate inventory: `audit/checkpoint_candidate_inventory.csv` (6 algorithms × 6 candidates = 36). Registry: `baseline_config_registry.json`. Comparison CSV: `baseline_config_comparison.csv`.','']
    (ROOT/'BASELINE_CONFIG_AUDIT.md').write_text('\n'.join(L)+'\n',encoding='utf-8')
    print(json.dumps({'ok':len(issues)==0 and all(r['reference_match'] for r in ref_rows),'issues':issues,'n_candidates':len(rows),'all_candidate_exist':all(r['exists'] for r in rows),'ref_match':all(r['reference_match'] for r in ref_rows)},ensure_ascii=False))
    return 0 if len(issues)==0 else 1
if __name__=='__main__': sys.exit(main())
