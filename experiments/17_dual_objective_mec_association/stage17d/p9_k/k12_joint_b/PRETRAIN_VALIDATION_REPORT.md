# PRETRAIN_VALIDATION_REPORT — K12-Joint-B

- Time: 2026-12-30 17:41:57
- Result: **14/14 PASS** (all_pass=True)

- [x] T01_joint_physics_action_env_modules_identical_to_K12A
- [x] T02_routeA_hidden_256_256_and_DQN_DDQN_output_240_online_target
- [x] T03_routeA_LR_linear_schedule_and_fixed_alpha_lr_actual_param_groups
- [x] T04_LR_endpoint_values_Ep1_and_Ep4000
- [x] T05_SAC_eta0p5_alpha_init_min_max_auto_and_alpha_lr3e-4
- [x] T06_joint_action_240_encode_decode_unchanged
- [x] T07_dynamic_power_bandwidth_physics_and_bandwidth_dependent_noise
- [x] T08_Standard_vs_Double_DQN_target_logic_difference
- [x] T09_routeB_source_checkpoint_full_state_load_and_episode4001_pointer_LR_epsilon
- [x] T10_routeB_source_integrity_audit_all_pass
- [x] T11_no_old_4000_stop_watcher_or_condition_in_K12B
- [x] T12_routeA_smoke_tests_sac_ddqn_dqn_actual_updates_and_LR_records_no_formal_pollution
- [x] T13_K10A_reward_identity_on_routeA_smoke_histories
- [x] T14_no_NaN_Inf_in_smoke_updates_and_history

## LR audit (actual optimizer param_groups)

| Algorithm | Episode | expected | actual learning_rate | lr_actor | lr_critic | lr_alpha | ok |
|---|---:|---:|---:|---:|---:|---:|---|
| sac | 1 | 0.0003 | 0.0003 | 0.0003 | 0.0003 | 0.0003 | True |
| sac | 500 | 0.000275044 | 0.000275044 | 0.000275043760940235 | 0.000275043760940235 | 0.0003 | True |
| sac | 1000 | 0.000250038 | 0.000250038 | 0.00025003750937734433 | 0.00025003750937734433 | 0.0003 | True |
| sac | 1500 | 0.000225031 | 0.000225031 | 0.0002250312578144536 | 0.0002250312578144536 | 0.0003 | True |
| sac | 2000 | 0.000200025 | 0.000200025 | 0.00020002500625156285 | 0.00020002500625156285 | 0.0003 | True |
| sac | 2500 | 0.000175019 | 0.000175019 | 0.00017501875468867213 | 0.00017501875468867213 | 0.0003 | True |
| sac | 3000 | 0.000150013 | 0.000150013 | 0.00015001250312578145 | 0.00015001250312578145 | 0.0003 | True |
| sac | 3500 | 0.000125006 | 0.000125006 | 0.0001250062515628907 | 0.0001250062515628907 | 0.0003 | True |
| sac | 4000 | 0.0001 | 0.0001 | 9.999999999999999e-05 | 9.999999999999999e-05 | 0.0003 | True |
| ddqn | 1 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | None | True |
| ddqn | 500 | 9.12653e-05 | 9.12653e-05 | 9.126531632908227e-05 | 9.126531632908227e-05 | None | True |
| ddqn | 1000 | 8.25131e-05 | 8.25131e-05 | 8.251312828207053e-05 | 8.251312828207053e-05 | None | True |
| ddqn | 1500 | 7.37609e-05 | 7.37609e-05 | 7.376094023505877e-05 | 7.376094023505877e-05 | None | True |
| ddqn | 2000 | 6.50088e-05 | 6.50088e-05 | 6.500875218804701e-05 | 6.500875218804701e-05 | None | True |
| ddqn | 2500 | 5.62566e-05 | 5.62566e-05 | 5.6256564141035256e-05 | 5.6256564141035256e-05 | None | True |
| ddqn | 3000 | 4.75044e-05 | 4.75044e-05 | 4.750437609402351e-05 | 4.750437609402351e-05 | None | True |
| ddqn | 3500 | 3.87522e-05 | 3.87522e-05 | 3.875218804701174e-05 | 3.875218804701174e-05 | None | True |
| ddqn | 4000 | 3e-05 | 3e-05 | 2.9999999999999997e-05 | 2.9999999999999997e-05 | None | True |
| dqn | 1 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | None | True |
| dqn | 500 | 9.12653e-05 | 9.12653e-05 | 9.126531632908227e-05 | 9.126531632908227e-05 | None | True |
| dqn | 1000 | 8.25131e-05 | 8.25131e-05 | 8.251312828207053e-05 | 8.251312828207053e-05 | None | True |
| dqn | 1500 | 7.37609e-05 | 7.37609e-05 | 7.376094023505877e-05 | 7.376094023505877e-05 | None | True |
| dqn | 2000 | 6.50088e-05 | 6.50088e-05 | 6.500875218804701e-05 | 6.500875218804701e-05 | None | True |
| dqn | 2500 | 5.62566e-05 | 5.62566e-05 | 5.6256564141035256e-05 | 5.6256564141035256e-05 | None | True |
| dqn | 3000 | 4.75044e-05 | 4.75044e-05 | 4.750437609402351e-05 | 4.750437609402351e-05 | None | True |
| dqn | 3500 | 3.87522e-05 | 3.87522e-05 | 3.875218804701174e-05 | 3.875218804701174e-05 | None | True |
| dqn | 4000 | 3e-05 | 3e-05 | 2.9999999999999997e-05 | 2.9999999999999997e-05 | None | True |
