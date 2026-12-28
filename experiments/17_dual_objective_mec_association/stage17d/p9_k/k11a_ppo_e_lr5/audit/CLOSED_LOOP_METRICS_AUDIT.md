# K11-A-PPO-E-LR5 — Closed-loop Metrics & Completeness Audit

- Generated: 2026-12-28 08:12:11
- All checks pass: **True**
- Executed new Val-Seen: ['ppo_e', 'ppo_lr5_decay']; not executed (not qualified per pre-registered rules): ['ppo_lr5_fixed']

## Checks

| Check | Pass | Detail |
|---|---|---|
| historical_abc_rows_vs_metrics_verification | **True** | {'orig_ppo': 2.842170943040401e-14, 'A': 5.551115123125783e-17, 'B': 0.0, 'C': 1.1102230246251565e-16, 'min_latency': 5.551115123125783e-17, 'max_quality_sr': 5.551115123125783e-17, 'raga_sr': 9.094947017729282e-13} |
| ppo_e_2498_rows_unique_ids | **True** | n=2498 unique=2498 |
| ppo_e_order_identical_to_original_manifest | **True** | checked against manifest & Original PPO |
| ppo_e_success_plus_failure_2498 | **True** | {'n': 2498, 'n_success': 1215, 'n_failure': 1283, 'n_zero_service': 0, 'avg_reward': 0.6837009235989836, 'sr': 0.48638911128903123, 'sr_pct': 48.638911128903125, 'success_avg_single_step_latency_ms': 118.66794787813802, 'L_success_ms': 118.66794787813802, 'suc |
| ppo_e_reward_denominator_2498 | **True** |  |
| ppo_e_success_latency_denominator_success_count | **True** |  |
| ppo_e_no_nan_inf | **True** |  |
| ppo_e_sle_two_formulas_match | **True** | 5.551115123125783e-17 |
| ppo_e_deterministic_no_exploration | **True** |  |
| ppo_e_model_params_unchanged | **True** | 92f16d89627d51013cd9b0886962d4ee5d08be35b338990da9a2e1b36a1eb1ba == 92f16d89627d51013cd9b0886962d4ee5d08be35b338990da9a2e1b36a1eb1ba |
| ppo_e_selected_checkpoint_matches_c1 | **True** | selected_ep=6000 eval_ep=6000 |
| ppo_e_complete_json_matches_raw | **True** |  |
| ppo_e_mec_action_counts_sum_service_count | **True** | bad_rows=0 |
| ppo_lr5_decay_2498_rows_unique_ids | **True** | n=2498 unique=2498 |
| ppo_lr5_decay_order_identical_to_original_manifest | **True** | checked against manifest & Original PPO |
| ppo_lr5_decay_success_plus_failure_2498 | **True** | {'n': 2498, 'n_success': 1352, 'n_failure': 1146, 'n_zero_service': 0, 'avg_reward': 0.6985019334389014, 'sr': 0.5412329863891113, 'sr_pct': 54.12329863891113, 'success_avg_single_step_latency_ms': 112.80423824405446, 'L_success_ms': 112.80423824405446, 'succe |
| ppo_lr5_decay_reward_denominator_2498 | **True** |  |
| ppo_lr5_decay_success_latency_denominator_success_count | **True** |  |
| ppo_lr5_decay_no_nan_inf | **True** |  |
| ppo_lr5_decay_sle_two_formulas_match | **True** | 5.551115123125783e-17 |
| ppo_lr5_decay_deterministic_no_exploration | **True** |  |
| ppo_lr5_decay_model_params_unchanged | **True** | 11316c89d6d505476de8b61c5908cdfa27339c376271fb50bb73e01c15303cae == 11316c89d6d505476de8b61c5908cdfa27339c376271fb50bb73e01c15303cae |
| ppo_lr5_decay_selected_checkpoint_matches_c1 | **True** | selected_ep=5500 eval_ep=5500 |
| ppo_lr5_decay_complete_json_matches_raw | **True** |  |
| ppo_lr5_decay_mec_action_counts_sum_service_count | **True** | bad_rows=0 |

## Historical ABC closed-loop reuse verification (task rows recomputed vs historical metrics CSV)

| Strategy | Pass | Max abs diff |
|---|---|---:|
| Original PPO | True | 2.842e-14 |
| PPO-A | True | 5.551e-17 |
| PPO-B | True | 0.000e+00 |
| PPO-C | True | 1.110e-16 |
| Min-Latency | True | 5.551e-17 |
| Max-Quality-SR | True | 5.551e-17 |
| RAGA-SR | True | 9.095e-13 |

## Metric definitions

- AvgReward = mean_i G_i over all 2498 tasks (success+failure); G_i original K10-A formula.
- SR = N_success / 2498; L_success = task-equal mean of per-task D_i/T_i over successful tasks only (failures excluded, no zero-fill).
- C_success = task-equal mean cumulative latency over successful tasks; SLE = SR*(1-0.9*L_success/400) and per-task mean S_i*(1-0.9*L_i/400), verified equal.
- All new eval rows deterministic argmax; PPO-E uses exact training dominance mask; no exploration/online updates; params unchanged verified by checksum.
- Failure action counts for fixed strategies: selected_mec_counts UNAVAILABLE historically (reported honestly; expert counts available).
- Training SLE_train proxy is not used as closed-loop metric.
