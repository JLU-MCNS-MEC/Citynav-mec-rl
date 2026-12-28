# K11-A-SAC-Entropy-PPO-F — Config & Protocol Audit

- Generated: 2026-12-28 10:34:24
- All pass: **True**

| Check | Pass | Detail |
|---|---|---|
| path:train_tasks | ✅ | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/train1000_tasks.json |
| path:round_orders | ✅ | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/round_orders.json |
| path:env_config | ✅ | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/env500.json |
| path:dev300_manifest | ✅ | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k6_reward_weight_ablation/diagnostics/configs/dev300_manifest.json |
| path:val_seen_manifest | ✅ | /home/zhangty/workspaces/Citynav-mec-rl/experiments/06_closed_loop_success_rate/results/seed42/manifest.json |
| path:baseline_sac_history | ✅ | /data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-SAC/history.jsonl |
| path:ppo_lr5_decay_history | ✅ | /data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/history.jsonl |
| path:ppo_c_history | ✅ | /data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/C/history.jsonl |
| path:original_ppo_history | ✅ | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/history.jsonl |
| path:d1_history | ✅ | /data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDQN-B64-LR5e5-6000/history.jsonl |
| path:d2_history | ✅ | /data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000/history.jsonl |
| path:td3_history | ✅ | /data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-TD3/history.jsonl |
| path:sac_history | ✅ | /data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-SAC/history.jsonl |
| sac_baseline_eta05_first4000_reuse | ✅ | rows=4000 target_entropy/(0.5*ln10) min/max=0.996783/1.000000 (<=1 because sampled K_t<=10; source code formula verified=True) |
| sac_task_S1_config | ✅ | {'id': 'S1', 'task_key': 'sac_entropy_03', 'task_name': 'K11-A-SAC-Entropy03', 'algorithm': 'sac', 'sac_eta': 0.3, 'episodes': 4000, 'seed': 42, 'run_dir': '/data/citynav_mec/runs/p9_k/k11a_sac_entropy_ppo_f/runs/K11-A-SAC-Entropy03', 'local_dir': 'sac_entropy_03'} |
| sac_task_S2_config | ✅ | {'id': 'S2', 'task_key': 'sac_entropy_07', 'task_name': 'K11-A-SAC-Entropy07', 'algorithm': 'sac', 'sac_eta': 0.7, 'episodes': 4000, 'seed': 42, 'run_dir': '/data/citynav_mec/runs/p9_k/k11a_sac_entropy_ppo_f/runs/K11-A-SAC-Entropy07', 'local_dir': 'sac_entropy_07'} |
| sac_common_hyperparams_match_baseline | ✅ | hidden=[256, 256, 256] batch=128 lrs=0.0001/0.0001/0.0001 alpha=0.0003/1e-05/0.001 eta_tasks=[0.3, 0.7] |
| sac_update_target_entropy_code_formula | ✅ | H_target = sac_eta * log(K_t); temperature loss = mean(log_alpha*(ent-target)) over valid K>1.5; alpha clamp [min,max] |
| ppo_f_base_config_inherits_LR5_Decay | ✅ | hidden=[256, 256] lr=0.0005->0.0001 over 4000 then1e-4; episodes=6000; rollout=2048; mb=128; epochs=4; clip=0.2; ent=0.001; vcoef=0.5; gae=0.99 |
| ppo_f_preflight_tests_all_pass | ✅ | {'finite': True, 'params_changed': True, 'n_rows': 60, 'loss_pi': 0.059123970568180084, 'loss_vs': 0.010034673847258091, 'loss_vl': 0.9148815274238586, 'typeI_frac': 0.13333334028720856, 'typeII_frac': 0.13333334028720856, 'asym_clip_actual_trigger_frac': 0.4833333194255829, 'standard_clip_trigger_frac': 0.44999998807907104, 'policy_grad_diff_norm': 0.05571335554122925, 'decomp_errors': {'reward_d |
| td3_late_checkpoint_consistency_and_selection | ✅ | checks=12 all_pass=True; selected_episode=3500; protocol=C1_LATE_3500_6000 |
| scope_training_only_except_authorized_evals | ✅ | SAC: Dev-300 diagnostics only, no Val-Seen; TD3/PPO-F Val-Seen 2498 full no sharding; no Val-Unseen/Test/Dev-300 C1 for SAC ranking |
| prior_d1_d4_state_readonly_present | ✅ | {'D1': ('done', 6000), 'D2': ('running', 5774), 'D3': ('running', 1756), 'D4': ('running', 1720)} |

- SAC target entropy coefficient sac_eta is distinct from temperature alpha; update formula verified `H_target = sac_eta * log(K_t)`; alpha auto-tuned with optimizer LR 1e-4, init3e-4, bounds[1e-5,1e-3].
- PPO-F uses weighted additive reward branches r_S+r_L=r_t exactly; therefore A_joint=A_S+A_L without reweighting; branch advantages used for Type I/II classification are unstandardized weighted advantages; joint advantage is normalized once exactly original PPO.
- TD3 no retraining; selected Ep3500 from six late candidates (all six identical Dev-300 due every-step node5/small; distinct checkpoint/actor/logits; genuine policy saturation).
