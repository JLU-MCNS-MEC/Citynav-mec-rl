# PRETRAIN_VALIDATION_REPORT — K12-Joint-C Network Depth Ablation

- Time: 2026-12-30 21:02:35 (Beijing)
- Result: **16/16 PASS** (all_pass=True)

## Test checklist

- [x] T01_joint_physics_action_env_network_buffer_modules_identical_to_K12A
- [x] T02_PPO_Actor_and_shared_Value_trunk_hidden_256_256_256_and_outputs_unchanged
- [x] T03_DDPG_Actor_Critic_Target_Actor_Target_Critic_hidden_256_256
- [x] T04_TD3_Actor_TwinCritics_TargetActor_TargetCritics_hidden_256_256
- [x] T05_parameter_counts_online_total_training_total_target_deployment_and_MACs_FLOPs_match
- [x] T06_PPO_gradient_flow_all_hidden_linear_layers_and_MEC_P_B_branches_independent_valid
- [x] T07_DDPG_gradient_flow_all_hidden_layers_MEC_P_B_branches_and_actor_critic_target_updates
- [x] T08_TD3_gradient_flow_all_hidden_layers_actor_twin_critics_target_updates_policy_delay2
- [x] T09_PPO_joint_log_prob_ratio_identity_and_real_update_ppo_run
- [x] T10_actual_optimizer_param_group_LR_curves_and_post4000_floor_fixed_DDPG_TD3_epsilon
- [x] T11_config_consistency_only_hidden_dims_and_bookkeeping_changed_vs_K12A_B
- [x] T12_state_159_10MEC_joint_three_variable_bounds_and_K10A_reward_unchanged
- [x] T13_independent_smoke_tests_PPO_DDPG_TD3_real_updates_fresh_origin_and_formal_dir_untouched
- [x] T14_K10A_reward_identity_on_all_smoke_histories
- [x] T15_no_NaN_Inf_in_smoke_histories_and_updates
- [x] T16_all_three_fresh_episode0_seed42_random_init_no_historical_weights_optimizer_replay_and_clean_formal_dirs

## Actual optimizer LR audit

| Algorithm | Episode | Expected actor | Expected critic | Actual actor | Actual critic | Epsilon | OK |
|---|---:|---:|---:|---:|---:|---:|---|
| ppo | 1 | 0.0005 | 0.0005 | 0.0005 | 0.0005 | None | True |
| ppo | 500 | 0.000450088 | 0.000450088 | 0.000450088 | 0.000450088 | None | True |
| ppo | 1000 | 0.000400075 | 0.000400075 | 0.000400075 | 0.000400075 | None | True |
| ppo | 1500 | 0.000350063 | 0.000350063 | 0.000350063 | 0.000350063 | None | True |
| ppo | 2000 | 0.00030005 | 0.00030005 | 0.00030005 | 0.00030005 | None | True |
| ppo | 2500 | 0.000250038 | 0.000250038 | 0.000250038 | 0.000250038 | None | True |
| ppo | 3000 | 0.000200025 | 0.000200025 | 0.000200025 | 0.000200025 | None | True |
| ppo | 3500 | 0.000150013 | 0.000150013 | 0.000150013 | 0.000150013 | None | True |
| ppo | 4000 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | None | True |
| ppo | 4001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | None | True |
| ppo | 4500 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | None | True |
| ppo | 5000 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | None | True |
| ppo | 5500 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | None | True |
| ppo | 6000 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | None | True |
| ddpg | 1 | 5e-05 | 5e-05 | 5e-05 | 5e-05 | 1.0 | True |
| ddpg | 500 | 5e-05 | 5e-05 | 5e-05 | 5e-05 | 0.8814578644661165 | True |
| ddpg | 1000 | 5e-05 | 5e-05 | 5e-05 | 5e-05 | 0.7626781695423857 | True |
| ddpg | 1500 | 5e-05 | 5e-05 | 5e-05 | 5e-05 | 0.6438984746186547 | True |
| ddpg | 2000 | 5e-05 | 5e-05 | 5e-05 | 5e-05 | 0.5251187796949237 | True |
| ddpg | 2500 | 5e-05 | 5e-05 | 5e-05 | 5e-05 | 0.40633908477119285 | True |
| ddpg | 3000 | 5e-05 | 5e-05 | 5e-05 | 5e-05 | 0.287559389847462 | True |
| ddpg | 3500 | 5e-05 | 5e-05 | 5e-05 | 5e-05 | 0.16877969492373102 | True |
| ddpg | 4000 | 5e-05 | 5e-05 | 5e-05 | 5e-05 | 0.050000000000000044 | True |
| ddpg | 4001 | 5e-05 | 5e-05 | 5e-05 | 5e-05 | 0.05 | True |
| ddpg | 4500 | 5e-05 | 5e-05 | 5e-05 | 5e-05 | 0.05 | True |
| ddpg | 5000 | 5e-05 | 5e-05 | 5e-05 | 5e-05 | 0.05 | True |
| ddpg | 5500 | 5e-05 | 5e-05 | 5e-05 | 5e-05 | 0.05 | True |
| ddpg | 6000 | 5e-05 | 5e-05 | 5e-05 | 5e-05 | 0.05 | True |
| td3 | 1 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 1.0 | True |
| td3 | 500 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.8814578644661165 | True |
| td3 | 1000 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.7626781695423857 | True |
| td3 | 1500 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.6438984746186547 | True |
| td3 | 2000 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.5251187796949237 | True |
| td3 | 2500 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.40633908477119285 | True |
| td3 | 3000 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.287559389847462 | True |
| td3 | 3500 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.16877969492373102 | True |
| td3 | 4000 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.050000000000000044 | True |
| td3 | 4001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.05 | True |
| td3 | 4500 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.05 | True |
| td3 | 5000 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.05 | True |
| td3 | 5500 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.05 | True |
| td3 | 6000 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.05 | True |

## Smoke test results (independent dirs; real parameter updates; formal run dirs untouched)

- PPO-3x256: rc=0, rows=30, updates=14, checkpoint_hidden=[256, 256, 256], fresh_origin=True, dir=`/data/citynav_mec/runs/p9_k/k12_joint_c/smoke/val_c_ppo`
- DDPG-2x256: rc=0, rows=30, updates=470, checkpoint_hidden=[256, 256], fresh_origin=True, dir=`/data/citynav_mec/runs/p9_k/k12_joint_c/smoke/val_c_ddpg`
- TD3-2x256: rc=0, rows=30, updates=470, checkpoint_hidden=[256, 256], fresh_origin=True, dir=`/data/citynav_mec/runs/p9_k/k12_joint_c/smoke/val_c_td3`

Gradient flow details: `audit/GRADIENT_FLOW_AUDIT.json`; Architecture details: `NETWORK_ARCHITECTURE_AUDIT.md`, `NETWORK_PARAMETER_COMPARISON.csv`; Config consistency: `CONFIG_CONSISTENCY_AUDIT.md`.

