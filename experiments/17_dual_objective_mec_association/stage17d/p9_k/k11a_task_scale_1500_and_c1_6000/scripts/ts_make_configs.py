#!/usr/bin/env python3
"""Generate experiment configs (root superset for scheduler/PPO/bc-DQN and compare config for DDQN/DDPG)."""
import hashlib,json,os
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; REPO=ROOT.parents[4]
STAGE=REPO/'experiments/17_dual_objective_mec_association/stage17d'; P9K=STAGE/'p9_k'
CFG=ROOT/'configs'; SRV=Path('/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000'); LOG=Path('/data/citynav_mec/logs/p9_k/k11a_task_scale_1500_and_c1_6000')
EXP_NAME='K11-A-Task-Scale-1500x4-And-C1-6000'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text())
m=load(CFG/'train1500_manifest.json')
t1500=CFG/'train1500_tasks.json'; orders=CFG/'round_orders_1500.json'
# historical val/ref shas
dev_manifest=STAGE/'p9_k/k6_reward_weight_ablation/diagnostics/configs/dev300_manifest.json'
val_manifest=REPO/'experiments/06_closed_loop_success_rate/results/seed42/manifest.json'
# existing result dirs for route A
old_bc_srv=Path('/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width')
ppo_srv=Path('/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5')
td3_run=Path('/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3')
ppo_run=ppo_srv/'runs/K11-A-PPO-LR5-Decay'
s3_run=Path('/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-SAC-S3-Eta03-AlphaMax003')
s3_ext=old_bc_srv/'runs/K11-A-SAC-S3-Eta03-AlphaMax003-6000'
ddqn_run=Path('/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDQN-B64-LR1e3-6000')
ddpg_run=Path('/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000')
dqn_run=old_bc_srv/'runs/K11-A-DQN-B64-LR1e3-6000'
CAND=[3500,4000,4500,5000,5500,6000]
def ckmap(spec):
    out={}
    for ep in CAND:
        if 'static' in spec and str(ep) in spec['static']: out[str(ep)]=spec['static'][str(ep)]
        elif 'early' in spec and ep in spec['early']: out[str(ep)]=spec['early'][ep]
        elif 'early' in spec and str(ep) in spec['early']: out[str(ep)]=spec['early'][str(ep)]
        elif 'late' in spec: out[str(ep)]=str(spec['late'].format(ep=ep))
        else: raise RuntimeError(f'no checkpoint spec for ep{ep}: {spec}')
    return out
ppo_ck=ckmap({'static':{'3500':str(ppo_run/'stage_3500.pt'),'4000':str(ppo_run/'stage_4000.pt'),'5500':str(ppo_run/'stage_5500.pt'),'6000':str(ppo_run/'stage_6000.pt')},'early':{4500:str(ppo_run/'stage_4500.pt'),5000:str(ppo_run/'stage_5000.pt')}})
td3_late=Path('/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-TD3')
td3_ck={**{str(ep):str(td3_run/f'stage_{ep}.pt') for ep in [3500,4000,4500,5000]},**{str(ep):str(td3_late/f'stage_{ep}.pt') for ep in [5500,6000]}}
sac_early={3500:str(s3_run/'stage_3500.pt'),4000:str(s3_run/'stage_4000.pt'),4500:str(s3_ext/'stage_4500.pt'),5000:str(s3_ext/'stage_5000.pt')}
sac_ck=ckmap({'early':sac_early,'late':str(s3_ext/'stage_{ep}.pt')})
ddqn_ck={str(ep):str(ddqn_run/f'stage_{ep}.pt') for ep in CAND}
ddpg_ck={str(ep):str(ddpg_run/f'stage_{ep}.pt') for ep in CAND}
dqn_ck={str(ep):str(dqn_run/f'stage_{ep}.pt') for ep in CAND}
# smoke root dynamic
SMOKE_ROOT=SRV/'smoke'
runs={tid:str(SRV/'runs'/tn) for tid,tn in [
 ('ppo_1500x4','K11-A-1500x4-PPO-LR5-Decay'),('sac_1500x4','K11-A-1500x4-SAC-S3'),('td3_1500x4','K11-A-1500x4-TD3-T0'),
 ('ddqn_1500x4','K11-A-1500x4-DDQN-D3'),('ddpg_1500x4','K11-A-1500x4-DDPG-D2'),('dqn_1500x4','K11-A-1500x4-DQN')]}
milestones=[500,1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000]
training_tasks=[
 {'id':'ppo_1500x4','algorithm':'ppo','task_name':'K11-A-1500x4-PPO-LR5-Decay','label':'PPO','run_dir':runs['ppo_1500x4'],'mode':'fresh_ep0','episodes':6000,'start_episode':0,'hidden_dims':[256,256],'learning_rate':'linear_decay_5e-4_to_1e-4_over_4000_then_1e-4','lr_start':0.0005,'lr_end':0.0001,'lr_schedule_episodes':4000,'rollout_size':2048,'minibatch_size':128,'ppo_epochs':4,'batch_size':'rollout2048/minibatch128','seed':42,'milestones':milestones,'save_checkpoints':milestones},
 {'id':'sac_1500x4','algorithm':'sac','task_name':'K11-A-1500x4-SAC-S3','label':'SAC','run_dir':runs['sac_1500x4'],'mode':'fresh_ep0','episodes':6000,'start_episode':0,'hidden_dims':[256,256,256],'actor_lr':1e-4,'critic_lr':1e-4,'alpha_lr':1e-4,'batch_size':128,'sac_eta':0.3,'sac_alpha_init':0.0003,'sac_alpha_min':1e-5,'sac_alpha_max':0.003,'sac_auto_alpha':True,'seed':42,'milestones':milestones,'save_checkpoints':milestones},
 {'id':'td3_1500x4','algorithm':'td3','task_name':'K11-A-1500x4-TD3-T0','label':'TD3','run_dir':runs['td3_1500x4'],'mode':'fresh_ep0','episodes':6000,'start_episode':0,'hidden_dims':[256,256,256],'actor_lr':1e-4,'critic_lr':1e-4,'batch_size':128,'seed':42,'milestones':milestones,'save_checkpoints':milestones},
 {'id':'ddqn_1500x4','algorithm':'ddqn','task_name':'K11-A-1500x4-DDQN-D3','label':'DDQN','run_dir':runs['ddqn_1500x4'],'mode':'fresh_ep0','episodes':6000,'start_episode':0,'hidden_dims':[256,256,256],'fixed_lr':0.001,'lr_group':'1e-3','batch_size':64,'seed':42,'milestones':milestones,'save_checkpoints':milestones},
 {'id':'ddpg_1500x4','algorithm':'ddpg','task_name':'K11-A-1500x4-DDPG-D2','label':'DDPG','run_dir':runs['ddpg_1500x4'],'mode':'fresh_ep0','episodes':6000,'start_episode':0,'hidden_dims':[256,256,256],'fixed_lr':5e-5,'lr_group':'5e-5','batch_size':64,'seed':42,'milestones':milestones,'save_checkpoints':milestones},
 {'id':'dqn_1500x4','algorithm':'dqn','task_name':'K11-A-1500x4-DQN','label':'DQN','run_dir':runs['dqn_1500x4'],'mode':'fresh_ep0','episodes':6000,'start_episode':0,'hidden_dims':[256,256,256],'learning_rate':0.001,'fixed_lr':0.001,'lr_group':'1e-3','lr_schedule':'fixed','batch_size':64,'seed':42,'milestones':milestones,'save_checkpoints':milestones},
]
# root config derived from PPO config for pe_common compatibility + superset keys
pe_cfg_path=P9K/'k11a_ppo_e_lr5/configs/config.json'
base=load(pe_cfg_path)
cfg=dict(base)
cfg.update({'schema':'k11a_task_scale_1500_and_c1_6000_config_v1','experiment_name':EXP_NAME,'experiment_id':'K11A-TS1500-C1-6000-20261229',
 'branch':'exp/citynav-mec-fixed50m-topdown','repo':'JLU-MCNS-MEC/Citynav-mec-rl','repo_root':str(REPO),'experiment_root':str(ROOT),
 'server_run_root':str(SRV),'server_log_root':str(LOG),'created_at':'2026-12-29 09:00 CST','state_dim':159,'action_dim':10,
 'expert_order':['small','medium','ts','tm','large'],'reward':{'config_name':'K10-A','name':'K10-A','alpha':0.1,'beta':0.9,'lambda_hist':0.0,'d_ref_ms':400.0,'gamma':1.0,'formula':'R_i = 0.1*S_i + 0.9*(1 - L_i/400); L_i=D_i/T_i; zero-service -> G_i=0','implementation':'k11_common.make_k11_reward / k10_common.K10Reward unchanged'},
 'training_data':{'train_tasks':str(t1500),'train_tasks_sha256':sha(t1500),'round_orders':str(orders),'round_orders_sha256':sha(orders),
   'env_config':base['training_data']['env_config'],'norm_file':base['training_data']['norm_file'],'pool_version':'stage14r','deployment_file':base['training_data']['deployment_file'],'predictor_sha':base['training_data']['predictor_sha']},
 'tasks':[{'id':'ppo_lr5_decay','name':'PPO-LR5-Decay','task_name':'K11-A-1500x4-PPO-LR5-Decay','algorithm':'ppo','variant_key':'1500x4-LR5-Decay','priority':1,'hidden_dims':[256,256],'dominance_mask':False,'lr_mode':'linear_decay_5e-4_to_1e-4_over_4000_then_1e-4','lr_start':0.0005,'lr_end':0.0001,'fixed_lr':None,'schedule_episodes':4000,'run_dir':runs['ppo_1500x4'],'local_dir':'ppo_1500x4','preferred_gpu':0,'must_closed_loop':False}],
 'training_tasks':training_tasks,
 'common':{'state_dim':159,'action_dim':10,'expert_order':['small','medium','ts','tm','large'],'reward':{'config_name':'K10-A','alpha':0.1,'beta':0.9,'lambda_hist':0.0,'d_ref_ms':400.0,'gamma':1.0,'formula':'R_i = 0.1*S_i + 0.9*(1 - L_i/400); L_i=D_i/T_i; zero-service -> G_i=0','implementation':'k11_common.make_k11_reward / k10_common.K10Reward unchanged'}},
 'training_protocol':{'variant':'K11-A','state_dim':159,'action_dim':10,'hidden_dims_3layer':[256,256,256],'activation':'ReLU','optimizer':'Adam','gamma':1.0,'seed':42,'warmup':2000,'replay_cap':50000,'update_every':4,'tau':0.005,'target_sync_steps':200,'epsilon_schedule':'linear 1.0->0.05 over 4000 episodes; constant 0.05 after 4000','reward':{'config_name':'K10-A','alpha':0.1,'beta':0.9,'lambda_hist':0.0,'d_ref_ms':400.0,'gamma':1.0},'route_b_only':True,'smoke':{'root':str(SMOKE_ROOT),'episodes':1,'warmup_override':8,'batch':64}},
 'route_b':{'task_count':1500,'rounds':4,'episodes':6000,'per_task_repetitions':4,'algorithms':['ppo_1500x4','sac_1500x4','td3_1500x4','ddqn_1500x4','ddpg_1500x4','dqn_1500x4'],'fresh_ep0':True,'no_closed_loop':True},
 'route_a':{'description':'six formal baselines 1000x6 reused training; unified C1 over six candidates [3500..6000]; full Val-Seen 2498 for six DRLs + three fixed policies','c1_candidates':CAND,'new_dev300_jobs':['sac:5500','sac:6000','ddqn:5500','ddqn:6000','ddpg:5500','ddpg:6000','dqn:5500','dqn:6000'],'new_episode_total_expected':2400},
 'eval_protocol':{'candidate_episodes':CAND,'c1_rule':'maximize unrounded Dev-300 mean K10-A reward J_C1=(1/300)sum R_i over C1_CANDIDATES=[3500,4000,4500,5000,5500,6000]; tie: higher SR -> lower success single-step latency -> lower episode -> fixed algorithm order (PPO,SAC,TD3,DDQN,DDPG,DQN); SLE auxiliary only; exclude <=3000 and >6000; no Val-Seen feedback',
   'deterministic_actions':{'ppo':'masked argmax over logits with original feasible mask; PPO-E/PPO-F dominance mask not used','sac':'original K11-A deterministic updates_p9.act_p9 explore=False masked argmax','td3':'masked argmax actor pi logits (exploration noise off)','ddqn':'masked argmax online Q (epsilon off)','ddpg':'masked argmax actor pi logits (exploration noise off)','dqn':'masked argmax online Q (epsilon off)'},
   'dev300':{'manifest':str(dev_manifest),'manifest_sha256':sha(dev_manifest),'n_tasks':300,'task_ids_sha256':'177618dc50923d2fce93b6e693d8fdc6eb2addff706d22c040194d6f82b9983a'},
   'val_seen':{'manifest':str(val_manifest),'manifest_sha256':sha(val_manifest),'n_tasks':2498,'task_ids_sha256':'6dad0740bad5f6b796d91d894bd6e7cc70e468b5f7d389df323389410967acfa'},
   'fixed_strategies':{k:{'journal':j} for k,j in {
     'Min-Latency':str(STAGE/'p9_k/k10a_k11a_6000_closed_loop_evaluation/fixed_policies/min_latency/journal.jsonl'),
     'Max-Quality-SR':str(STAGE/'p9_k/k10a_k11a_6000_closed_loop_evaluation/fixed_policies/max_quality_sr/journal.jsonl'),
     'RAGA-SR':str(STAGE/'p9_k/k10a_k11a_6000_closed_loop_evaluation/fixed_policies/raga_sr/journal.jsonl')}.items()}},
 'eval_algorithms':{
  'ppo':{'label':'PPO','algorithm_family':'ppo','task_name':'K11-A-PPO-LR5-Decay','source_experiment':'K11-A-PPO-E-LR5','run_dir':str(ppo_run),'checkpoint_paths':ppo_ck,'hidden_dims':[256,256],'lr_mode':'linear_decay_5e-4_to_1e-4_over_4000_then_1e-4','existing_dev300':{'source':'k11a_ppo_e_lr5','dir_template':str(ppo_srv/'dev300/ppo_lr5_decay/ep{ep}'),'repo_csv':str(P9K/'k11a_ppo_e_lr5/dev300/ppo_lr5_decay_dev300_all_candidates.csv')},'existing_val_seen':{'episode':5500,'checkpoint_sha256':'8a94bfd8b90deebbfe58e6c612a1f7cbcaa38abd55367bac251da74dd4bd0eb9','server_dir':str(ppo_srv/'val_seen/ppo_lr5_decay'),'repo_dir':str(P9K/'k11a_ppo_e_lr5/val_seen/ppo_lr5_decay')}},
  'sac':{'label':'SAC','algorithm_family':'sac','task_name':'K11-A-SAC-S3-Eta03-AlphaMax003-6000','source_experiment':'K11-A-TD3-SAC-Hyperparam + baseline completion resume','run_dir':str(s3_ext),'checkpoint_paths':sac_ck,'hidden_dims':[256,256,256],'actor_lr':1e-4,'critic_lr':1e-4,'alpha_lr':1e-4,'batch_size':128,'sac_eta':0.3,'sac_alpha_max':0.003,'existing_dev300':{'episodes':[3500,4000,4500,5000],'dir_template':str(old_bc_srv/'dev300/sac/ep{ep}'),'repo_dir_template':str(P9K/'k11a_baseline_completion_td3_width/dev300/sac/ep{ep}')},'existing_val_seen':{'episode':4000,'checkpoint_sha256':'d69959e53ec0459ccc5417e828461649e2ee258d590d43179cc90be3ecff43d1','server_dir':str(old_bc_srv/'val_seen/sac/ep4000'),'repo_dir':str(P9K/'k11a_baseline_completion_td3_width/val_seen/sac')}},
  'td3':{'label':'TD3','algorithm_family':'td3','task_name':'K11-A-NetDepth-FixedLR-TD3','source_experiment':'K11-A-NetDepth-FixedLR','run_dir':str(td3_run),'checkpoint_paths':td3_ck,'hidden_dims':[256,256,256],'batch_size':128,'actor_lr':1e-4,'critic_lr':1e-4,'existing_dev300':{'source':'k11a_baseline_final','dir_template':str(Path('/data/citynav_mec/runs/p9_k/k11a_baseline_final/dev300/td3/ep{ep}')),'repo_csv':str(P9K/'k11a_baseline_final/dev300_c1_all_candidates.csv')},'existing_val_seen':{'episode':3500,'checkpoint_sha256':'767c64db7564ecdc7a11d681482342428d863c3442ec9e698a67e4304b414433','server_dir':str(Path('/data/citynav_mec/runs/p9_k/k11a_sac_entropy_ppo_f/td3_c1_late/val_seen_2498_ep3500')),'repo_summary':str(P9K/'k11a_sac_entropy_ppo_f/data/td3_val_seen_ep3500_summary.json')}},
  'ddqn':{'label':'DDQN','algorithm_family':'ddqn','task_name':'K11-A-DDQN-B64-LR1e3-6000','source_experiment':'K11-A-DDQN-DDPG-B64-LR-Compare-6000','run_dir':str(ddqn_run),'checkpoint_paths':ddqn_ck,'hidden_dims':[256,256,256],'fixed_lr':0.001,'batch_size':64,'existing_dev300':{'episodes':[3500,4000,4500,5000],'dir_template':str(old_bc_srv/'dev300/ddqn/ep{ep}'),'repo_dir_template':str(P9K/'k11a_baseline_completion_td3_width/dev300/ddqn/ep{ep}')},'existing_val_seen':{'episode':4500,'checkpoint_sha256':'e608d0e2b2cb88bb49eae723d3c74b17a81f604c83dd6ad1b3480037bb4da447','server_dir':str(old_bc_srv/'val_seen/ddqn/ep4500'),'repo_dir':str(P9K/'k11a_baseline_completion_td3_width/val_seen/ddqn')}},
  'ddpg':{'label':'DDPG','algorithm_family':'ddpg','task_name':'K11-A-DDPG-B64-LR5e5-6000','source_experiment':'K11-A-DDQN-DDPG-B64-LR-Compare-6000','run_dir':str(ddpg_run),'checkpoint_paths':ddpg_ck,'hidden_dims':[256,256,256],'fixed_lr':5e-5,'batch_size':64,'existing_dev300':{'episodes':[3500,4000,4500,5000],'dir_template':str(old_bc_srv/'dev300/ddpg/ep{ep}'),'repo_dir_template':str(P9K/'k11a_baseline_completion_td3_width/dev300/ddpg/ep{ep}')},'existing_val_seen':{'episode':4500,'checkpoint_sha256':'3b94174a5ec4ecc992157f1844db2c722f17b567edd0b3d13ea8879e2a7dd950','server_dir':str(old_bc_srv/'val_seen/ddpg/ep4500'),'repo_dir':str(P9K/'k11a_baseline_completion_td3_width/val_seen/ddpg')}},
  'dqn':{'label':'DQN','algorithm_family':'dqn','task_name':'K11-A-DQN-B64-LR1e3-6000','source_experiment':'K11-A-Baseline-Completion-TD3-Width','run_dir':str(dqn_run),'checkpoint_paths':dqn_ck,'hidden_dims':[256,256,256],'fixed_lr':0.001,'batch_size':64,'existing_dev300':{'episodes':[3500,4000,4500,5000],'dir_template':str(old_bc_srv/'dev300/dqn/ep{ep}'),'repo_dir_template':str(P9K/'k11a_baseline_completion_td3_width/dev300/dqn/ep{ep}')},'existing_val_seen':{'episode':4000,'checkpoint_sha256':'19c72b91b22f2c95f6c5163634e620bf19e64b6846c90d0d36f8e9ca88ba794e','server_dir':str(old_bc_srv/'val_seen/dqn/ep4000'),'repo_dir':str(P9K/'k11a_baseline_completion_td3_width/val_seen/dqn')}},
 },
 'historical_references':{'train1000_pool':str(STAGE/'p9_g_positive_linear_reward/configs/train1000_tasks.json'),'train4000_pool':str(STAGE/'p9/configs/train_tasks.json'),'dev300_manifest':str(dev_manifest),'val_seen_manifest':str(val_manifest),
   'PPO_LR5':{'run_dir':str(ppo_run),'history':str(ppo_run/'history.jsonl'),'current_original_1000x6':True},
   'SAC_S3':{'original_run_dir':str(s3_run),'extended_run_dir':str(s3_ext),'history':str(s3_ext/'history.jsonl')},
   'TD3_T0':{'run_dir':str(td3_run),'history':str(td3_run/'history.jsonl')},
   'DDQN_D3':{'run_dir':str(ddqn_run),'history':str(ddqn_run/'history.jsonl')},
   'DDPG_D2':{'run_dir':str(ddpg_run),'history':str(ddpg_run/'history.jsonl')},
   'DQN':{'run_dir':str(dqn_run),'history':str(dqn_run/'history.jsonl')}},
 'gpu_scheduler':{'gpus':[0,1,2],'max_own_workers_per_gpu':2,'max_total_own_workers':6,'train_request_free_mib_first':12000,'train_request_free_mib_collocate':9600,'eval_request_free_mib_first':5000,'eval_request_free_mib_collocate':3500,'memory_safety_mib':500},
 'scope_flags':{'route_a_c1_6000':True,'route_b_1500x4':True,'no_route_b_closed_loop':True,'no_val_unseen_test':True,'no_sharding':True,'no_reward_change':True,'no_hyperparam_change_except_task_scale':True,'preserve_history':True},
 'reporting':{'every_minutes':30,'watchdog_minutes':5,'stale_report_minutes':45,'bjt':True,'first_startup_report_immediate':True}
})
# remove conflicting keys from ppo base? retain historical_reference/evaluation; update evaluator task_manifests? keep original but evaluation unused. Add eval_algorithms etc.
(CFG/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
# compare config
cmp_base=load(P9K/'k11a_ddqn_ddpg_b64_lr_compare_6000/configs/config.json')
cc=dict(cmp_base)
cc.update({'schema':'k11a_task_scale_1500_and_c1_6000_compare_config_v1','experiment_name':EXP_NAME,'base_experiment':'K11-A','repo_root':str(REPO),'experiment_root':str(ROOT),'server_run_root':str(SRV),'server_log_root':str(LOG),
 'training_data':{'train_tasks':str(t1500),'train_tasks_sha256':sha(t1500),'round_orders':str(orders),'round_orders_sha256':sha(orders)},
 'tasks':[
  {'id':'ddqn_1500x4','algorithm':'ddqn','label':'DDQN-D3-1500x4','task_name':'K11-A-1500x4-DDQN-D3','lr_group':'1e-3','fixed_lr':0.001,'mode':'fresh_ep0','local_dir':'ddqn_1500x4','run_dir':runs['ddqn_1500x4'],'hidden_dims':[256,256,256],'preferred_gpu':0},
  {'id':'ddpg_1500x4','algorithm':'ddpg','label':'DDPG-D2-1500x4','task_name':'K11-A-1500x4-DDPG-D2','lr_group':'5e-5','fixed_lr':5e-5,'mode':'fresh_ep0','local_dir':'ddpg_1500x4','run_dir':runs['ddpg_1500x4'],'hidden_dims':[256,256,256],'preferred_gpu':1}],
 'training_protocol':{**cmp_base.get('training_protocol',{}),'tasks':['K11-A-1500x4-DDQN-D3','K11-A-1500x4-DDPG-D2'],'task_scale':{'n_tasks':1500,'n_rounds':4,'episodes':6000,'fresh_ep0':True},'episodes':6000,'seed':42,'batch_size':64,'fixed_lr':{'1e-3':0.001,'5e-5':5e-5},'smoke':{'root':str(SMOKE_ROOT),'episodes':1,'warmup_override':8,'batch':64}},
 'scope':{'route_b_training_only':True,'no_dev300_c1_val_seen_for_route_b':True,'no_reward_env_change':True,'fresh_from_ep0':True}
})
(CFG/'compare_config.json').write_text(json.dumps(cc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'ok':True,'root_config':str(CFG/'config.json'),'compare_config':str(CFG/'compare_config.json'),'n_training_tasks':len(training_tasks),'candidates':CAND,'train1500_sha':sha(t1500),'orders_sha':sha(orders)},ensure_ascii=False))
