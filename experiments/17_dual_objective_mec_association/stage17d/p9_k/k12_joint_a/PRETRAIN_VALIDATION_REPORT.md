# PRETRAIN_VALIDATION_REPORT — K12-Joint-A

- Time: 2026-12-30 12:18:46; device: `cuda`
- Overall: **PASS** (22/22 tests pass)

## Test results

| Test | Result | Evidence / detail |
|---|---|---|
| T01_physics_reproduces_comm17_latency17_energy17 | **PASS** | `{"max_abs_or_rel_errors": {"latency": 0.0, "rate": 0.0, "energy": 0.0, "uplink": 0.0, "snr_rel": 0.0}}` |
| T02_dynamic_resources_change_rate_and_latency | **PASS** | `{"low": {"uplink_rate_bps": 9479752.674259845, "uplink_snr": 25.72052293197554, "noise_power_w": 6.324555320336759e-14, "channel_gain_linear": 3.2534174030253907e-11, "uplink_latency_ms": 451.66410423616895, "uav_compute_latency_ms": 7.664742570666666, "mec_inference_latency_ms": 19.9723981, "service_latency_ms": 479.3048949068356, "hovering_energy_j": 80.75808174285274, "transmission_energy_j": 0.022583205211808448,…` |
| T03_bandwidth_updates_noise_power | **PASS** | `{"noise_2MHz": 6.324555320336759e-14, "noise_5MHz": 1.5811388300841893e-13, "noise_10MHz": 3.162277660168379e-13}` |
| T04_transmit_power_updates_energy | **PASS** | `{"e_tx_low": 0.022583205211808448, "e_tx_ref": 0.019324276517800856, "e_tx_high": 0.019324276517800856, "e_total_low": 80.89569083662454, "e_total_high": 21.071283737599757}` |
| T05_encode_decode_all_240_actions | **PASS** | `{"n_actions": 240, "mismatches": []}` |
| T06_continuous_mapping_within_feasible_bounds_and_monotonicity | **PASS** | `{"monotonicity_bad_cells": 0, "bounds_checked": 82, "bounds_bad": []}` |
| T07_network_output_dimensions | **PASS** | `{"QNetJoint_out": [3, 240], "PPO_actor": {"logits": [3, 10], "mu_p": [3], "logstd_p": [3], "mu_b": [3], "logstd_b": [3], "value": [3]}, "critic_out": [3], "param_counts": {"QJoint240": 234224, "PPO_actor": 110607, "SAC_actor": 176142, "CriticJoint": 175873}}` |
| T08_reference_resource_regression_vs_historical_K11A | **PASS** | `{"rows": [{"episode": 1, "task_id": "cambridge_block_12:11971", "node": 0, "state_max_abs_diff_all": 0.0, "state_max_abs_diff_nonmask": 0.0, "feasible_mask_changed_count": 0, "feasible_mask_old_sum": 10.0, "feasible_mask_joint_sum": 10.0, "ref_candidate_latency_maxdiff": 0.0, "ref_candidate_energy_maxdiff": 0.0, "old_reward": -0.46797479346115933, "new_reward": -0.46797479346115933, "old_cumulative_latency_ms": 207.9…` |
| T09_mec_node_index_mapping | **PASS** | `{"node_count": 10, "model_types": ["small", "medium", "ts", "tm", "large", "small", "medium", "ts", "tm", "large"]}` |
| T10_no_feasible_MEC_handling | **PASS** | `{"candidate_count": 0, "reason": "no_feasible_mec", "done": true}` |
| T11_joint_action_feasibility_240_and_continuous_bounds | **PASS** | `{"time": "2026-12-30 12:18:45", "task_id": "cambridge_block_12:11971", "state_dim": 159, "n_joint_actions": 240, "node_mask_sum": 10, "discrete_feasible_count": 229, "discrete_infeasible_count": 11, "discrete_240_consistent_with_node_mask": true, "all_feasible_discrete_actions_satisfy_deadline_and_energy": true, "all_infeasible_discrete_actions_violate_constraint": true, "continuous_bounds_all_corners_feasible": true…` |
| T12_reward_K10A_identity_audit | **PASS** | `{"max_abs": 3.3306690738754696e-16, "sum_abs": 4.773959005888173e-15, "n": 56, "abnormal": 0, "per_algo": {"ppo": {"n": 30, "max_abs_err": 3.3306690738754696e-16, "mean_abs_err": 9.251858538542972e-17}, "sac": {"n": 6, "max_abs_err": 2.220446049250313e-16, "mean_abs_err": 5.551115123125783e-17}, "ddpg": {"n": 6, "max_abs_err": 2.220446049250313e-16, "mean_abs_err": 9.251858538542972e-17}, "td3": {"n": 6, "max_abs_err…` |
| T13_six_smoke_tests_actual_updates_and_no_formal_pollution | **PASS** | `{"ppo": {"dir": "/data/citynav_mec/runs/p9_k/k12_joint_a/smoke/ppo_test", "n_episodes": 30, "n_updates": 17, "formal_dir_polluted": false, "max_episode": 30}, "sac": {"dir": "/data/citynav_mec/runs/p9_k/k12_joint_a/smoke/sac_test", "n_episodes": 6, "n_updates": 181, "formal_dir_polluted": false, "max_episode": 6}, "ddpg": {"dir": "/data/citynav_mec/runs/p9_k/k12_joint_a/smoke/ddpg_test", "n_episodes": 6, "n_updates":…` |
| T14_PPO_joint_logprob_ratio_and_gradients | **PASS** | `{"ratio_error_before_update": 0.0, "update_metrics": {"loss_pi": -0.15161465108394623, "loss_v": 2.227318525314331, "loss": 0.9620445966720581, "grad_pi": 3.853578622818309, "approx_kl": 0.009126702323584368, "clip_frac": 0.4375, "policy_entropy": 3.6327459812164307, "mec_entropy": 2.2926323413848877, "power_entropy": 0.4880210757255554, "bandwidth_entropy": 0.8520925045013428, "ratio_mean": 1.003296136856079, "ratio…` |
| T15_SAC_hybrid_gradients_and_entropy_terms | **PASS** | `{"update_metrics": {"loss_q": 0.640454888343811, "loss_q1": 0.31675106287002563, "loss_q2": 0.3237038254737854, "loss_pi": -0.002912607043981552, "loss_alpha": -32.53105163574219, "grad_q": 0.8439386459020983, "grad_pi": 0.00170540334210887, "alpha": 0.0002999700664076954, "alpha_pre": 0.00030000011063087005, "log_alpha": -8.111827850341797, "alpha_clamp_low": false, "alpha_clamp_high": false, "alpha_bound_hit": fals…` |
| T16_ddpg_MEC_power_bandwidth_gradient_flow | **PASS** | `{"update_metrics": {"loss_q": 0.5369755625724792, "loss_pi": -0.052042342722415924, "grad_q": 0.7650115476581653, "grad_pi": 0.002053718167062213, "mean_q": 0.04399895668029785, "mean_target_q": 0.41928791999816895, "actor_max_prob": 0.10673850774765015, "actor_entropy": 2.30155086517334, "critic_updates": 1, "actor_updates": 1, "target_updates": 0}, "param_deltas": {"pi": {"sum_abs_delta": 6.761474860511953, "max_ab…` |
| T16_td3_MEC_power_bandwidth_gradient_flow | **PASS** | `{"update_metrics": {"loss_q": 0.852230429649353, "loss_q1": 0.4315122663974762, "loss_q2": 0.42071813344955444, "grad_q": 1.1668420742213699, "critic_updates": 2, "actor_updated_this_step": true, "loss_pi": 0.01281723752617836, "grad_pi": 0.0017337632338532802, "actor_max_prob": 0.10938884317874908, "actor_entropy": 2.3008527755737305, "mean_target_q": -0.5310187935829163, "actor_updates": 1, "target_updates": 1}, "p…` |
| T17_dqn_240_action_Q_gradient_update | **PASS** | `{"update_metrics": {"loss_q": 0.8854979872703552, "grad_q": 0.7838863220467198, "critic_updates": 1, "target_updates": 0, "mean_q": -0.0017270231619477272, "mean_target_q": 0.8300285339355469, "td_error": 1.324172854423523, "q_action_range": 0.34548771381378174}, "param_deltas": {"q": {"sum_abs_delta": 140.154567678459, "max_abs_delta": 0.0010000020265579224}, "qt": {"sum_abs_delta": 0.0, "max_abs_delta": 0.0}}, "pas…` |
| T17_ddqn_240_action_Q_gradient_update | **PASS** | `{"update_metrics": {"loss_q": 0.43581342697143555, "grad_q": 0.6754362829312262, "critic_updates": 1, "target_updates": 0, "mean_q": -0.011329557746648788, "mean_target_q": 0.4910731911659241, "td_error": 0.8413370847702026, "q_action_range": 0.29720139503479004}, "param_deltas": {"q": {"sum_abs_delta": 138.20908533781767, "max_abs_delta": 0.0010000020265579224}, "qt": {"sum_abs_delta": 0.0, "max_abs_delta": 0.0}}, "…` |
| T18_Standard_vs_Double_DQN_target_difference | **PASS** | `{"double_target": 2.0, "standard_target": 9.0, "pass": true}` |
| T19_finiteness_units_and_constraint_sanity | **PASS** | `{"steps_checked": 3, "finite_ok": true, "units_and_bounds_ok": true}` |
| T20_baseline_config_and_SAC_0p003_semantics_audit | **PASS** | `{"files_present": {"BASELINE_CONFIG_AUDIT.md": true, "baseline_vs_joint_config.csv": true, "ACTION_SPACE_CHANGELOG.md": true, "baseline_config_registry.json": true, "audit/STATE_SEMANTICS_AUDIT.md": true}, "sac_semantics": {"sac_eta_is_target_entropy_coefficient": true, "target_entropy_formula": "H_target(s) = sac_eta * log(K_feasible(s)); K_feasible = number of feasible MEC actions (historical discrete SAC)", "sac_a…` |

## Artifacts

- `audit/unit_test_results.json`: machine-readable results of all tests
- `audit/reference_resource_regression.csv`: per-field old K11-A vs JointEnv regression at P=0.1W, B=5MHz
- `audit/gradient_flow_audit.json`: parameter deltas after real update for all six algorithms; PPO ratio check; SAC entropy components; DQN/DDQN target rule test
- `audit/joint_action_feasibility_audit.json`: 240-action consistency, continuous bounds feasibility, monotonicity audit

## Smoke test directories (separate from formal runs)

- ppo: `/data/citynav_mec/runs/p9_k/k12_joint_a/smoke/ppo_test`, episodes=30, updates=17, formal_polluted=False
- sac: `/data/citynav_mec/runs/p9_k/k12_joint_a/smoke/sac_test`, episodes=6, updates=181, formal_polluted=False
- ddpg: `/data/citynav_mec/runs/p9_k/k12_joint_a/smoke/ddpg_test`, episodes=6, updates=102, formal_polluted=False
- td3: `/data/citynav_mec/runs/p9_k/k12_joint_a/smoke/td3_test`, episodes=6, updates=102, formal_polluted=False
- dqn: `/data/citynav_mec/runs/p9_k/k12_joint_a/smoke/dqn_test5`, episodes=4, updates=78, formal_polluted=False
- ddqn: `/data/citynav_mec/runs/p9_k/k12_joint_a/smoke/ddqn_test5`, episodes=4, updates=78, formal_polluted=False

## Key validation conclusions

1. 动态功率/带宽通过原comm17/latency17/energy17公式精确复现（最大数值误差见T01），带宽改变时噪声功率同步改变（T03）。
2. P=0.1W/B=5MHz参考资源下，JointEnv与历史K11-A K2Env的状态非mask特征、通信速率、上传时延、MEC推理时延、服务时延、UAV能量、K10-A reward、终止条件逐项一致；唯一有意差异为159维状态[117:127]的可行MEC节点mask改为联合可行存在性（STATE_SEMANTICS_AUDIT与reference_resource_regression.csv记录）。
3. 六算法联合动作均通过实际smoke训练并产生有效梯度/参数更新；PPO初始ratio=1误差≤1e-10；SAC离散+连续熵项与alpha更新有限；DDPG/TD3共享Actor的MEC与连续资源头均有非零梯度；DQN/DDQN为240维Q且Standard/Double目标规则存在预期差异。
4. K10-A奖励逐episode复算误差在容差内（见unit_test_results.json reward_consistency_audit），无NaN/Inf/越界/单位错误。
5. 仅完成本阶段训练正确性验证；未开展Dev-300/C1/Val-Seen/Val-Unseen/Test。

