# K12-Joint-E-Branch-6000 Pre-training Validation

- Time: 2026-12-31 19:08:57
- All passed: **True** (12/12)

| # | Check | Result | Key detail |
|---|---|---|---|
| 1 | 1_target_update_online_vs_target_argmax_sample | PASS | `{"q_online_next": [[1.0, 5.0, 3.0, 2.0]], "q_target_next": [[10.0, 2.0, 8.0, 1.0]], "feasible_mask": [[1.0, 1.0, 1.0, 1.0]], "r": 0.5, "gamma": 1.0, "done": 0.0, "online_argmax": 1, "target_argmax": 0, "ddqn_target": 2.5, "dqn_target": 10.5, "expected_ddqn": 2.5, "expected_dqn": 10.5, "different_as_` |
| 2 | 1b_actual_update_function_ddqn_vs_dqn_target_diff | PASS | `{"ddqn": {"loss_q": 0.4156494736671448, "mean_target_q": 0.6839158535003662, "td_error": 0.8179925084114075, "target_mode_ddqn": true, "td_error_p95": 1.7312753200531006}, "dqn": {"loss_q": 1.3650380373001099, "mean_target_q": 1.7280404567718506, "td_error": 1.8621169328689575, "target_mode_ddqn": f` |
| 3 | 2_joint_action_encode_decode_bijection | PASS | `{"n": 240, "bijection": true}` |
| 4 | 3_240_actions_resource_slots_and_mec_mapping | PASS | `{"slots_ok": true, "counts": {"mec_each_24": true, "power_each_60": true, "bandwidth_each_40": true}, "P_SET_W": [0.05, 0.1, 0.15, 0.2], "B_SET_MHZ": [2, 4, 5, 6, 8, 10]}` |
| 5 | 4_invalid_mec_actions_masked | PASS | `{"masked_target": 3.0, "expected_masked_target": 3.0, "greedy_aid": 198, "expected_aid": 198, "chosen_mec": 8, "all_invalid_returns_none": true}` |
| 6 | 5_terminal_state_no_bootstrap | PASS | `{"ddqn": 0.699999988079071, "dqn": 0.699999988079071, "expected": 0.7}` |
| 7 | 6_no_feasible_next_action_no_nan_inf_no_bootstrap | PASS | `{"ddqn": 0.30000001192092896, "dqn": 0.30000001192092896, "finite": true}` |
| 8 | 7_dqn_ddqn_network_structure_and_parameter_count_identical | PASS | `{"same_keys": true, "same_shapes": true, "params_ddqn": 112149, "params_dqn": 112149, "heads": {"value": 1, "mec": 10, "power": 4, "bw": 6, "total": 21}}` |
| 9 | 8_effective_hyperparameter_differences_only_target_mechanism | PASS | `{"unexpected_differences": [], "n_rows": 51, "differences": ["algorithm", "base_algorithm", "baseline_comparison", "checkpoint_sources", "double_dqn", "id", "label", "mode", "modification", "new_episodes_target", "origin", "route", "run_dir", "source_checkpoint", "source_checkpoint_sha256", "source_` |
| 10 | 9_same_seed_initialization_identical | PASS | `{"q_init_equal": true, "qt_init_equal": true}` |
| 11 | 10_training_and_deterministic_eval_action_mapping_consistent | PASS | `{"greedy_aid": 154, "manual_argmax_aid": 154, "decode": {"mec": 6, "power_index": 1, "bandwidth_index": 4}, "P": 0.1, "B": 8000000.0, "exploration_flag": false, "raw_exploration": false, "epsilon_zero_eval": true}` |
| 12 | extra_schedule_continuity_4000_to_4001 | PASS | `{"eps_4000": 0.050000000000000044, "eps_4001": 0.05, "eps_1_fresh": 1.0, "lr_4000": 2.9999999999999997e-05, "lr_4001": 2.9999999999999997e-05, "lr_1_fresh": 0.0001}` |

## Notes

- DQN-Branch and DDQN-Branch share identical Action Branching BranchQNet (159->256->256, Value+10 MEC+4 Power+6 BW advantages, 21 heads -> 240 joint Q), identical action set/mask/reward/environment/replay/batch/warmup/epsilon/LR/optimizer/clip/n-step/target sync/seed.
- The only algorithmic mechanism difference is bootstrap target: DDQN uses online argmax next action evaluated by target network; DQN uses target-network max over feasible next actions.
- No smoke/unit test touches formal training records, histories, checkpoints or shared environment state; formal training starts in separate fresh processes after validation.
- All tests run on CPU without GPU allocation; formal training RNG is re-seeded and full state loaded in the formal process.
