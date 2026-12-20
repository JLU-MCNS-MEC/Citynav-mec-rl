# K12-B 预训练代码与数据审计报告

## 审计范围与执行环境
- 实验：K12-B（专家级5维动作空间 + 选定专家内确定性最小时延可行 MEC 选择）
- 审计时间（北京时间）：2026-12-20 21:57:49；耗时 21.5s；检查项 28 项，全部通过：**True**
- 审计在正式训练启动前独立执行；不加载任何 K10/K11/K11-A/K12-A 权重，不修改历史实验原始结果、checkpoint、训练日志或报告。
- 单元测试：`data/k12b_unit_tests.txt`（7 passed）。

## 结论摘要
- 代码、数据、专家池、预测器、配置与 checkpoint 加载约束均通过审计。
- K12-B 复用 K12-A 159 维统一时延状态构造（单次候选表快照），仅将 DRL 动作空间改为 5 个专家类型，并在专家选定后按当前 `d_coll_ms` 确定性选择最低时延可行 MEC；奖励为未修改的 K10-A `K10Reward`。
- 训练/Dev-300/Val-Seen 共用同一 `build_state_k12b` 与 `choose_mec_for_expert` 实现。

## 检查项清单
| # | 检查项 | 结果 | 细节 |
|---|---|---|---|
| 1 | 01_config_and_dirs | PASS | `{'variant': 'K12-B', 'action_dim': 5, 'state_dim': 159}` |
| 2 | 02_module_imports_and_expert_order | PASS | `{'EXPERT_ORDER': ['small', 'medium', 'ts', 'tm', 'large'], 'kc.TYPES': ['small', 'medium', 'ts', 'tm', 'large']}` |
| 3 | 03_dynamic_mapping_from_model_type | PASS | `{'to_mec': [6, 8, 4, 2, 5], 'min_lat': [60.0, 15.0, 5.0, 10.0, 40.0]}` |
| 4 | 04_mask_matches_feasible_mec_by_expert | PASS | `{'mask': [1.0, 1.0, 1.0, 1.0, 1.0]}` |
| 5 | 05_infeasible_expert_excluded | PASS | `{'mask': [0.0, 1.0, 0.0, 1.0, 1.0], 'to_mec': [-1, 6, -1, 8, 4]}` |
| 6 | 06_single_feasible_same_expert_maps_itself | PASS | `{'small_single': 0, 'ts_single': 7, 'tm_single': 3}` |
| 7 | 07_two_feasible_same_expert_picks_min | PASS | `{'medium': [6, 10.0], 'large': [9, 35.0]}` |
| 8 | 08_exact_tie_lower_node_index | PASS | `{'tie_small_to_mec': 0}` |
| 9 | 09_all_infeasible_and_zero_service_inherited | PASS | `{'all_mask_sum': 0.0, 'zero_step': [0.0, 0.0, 0.0, 0.0]}` |
| 10 | 10_executed_mec_expert_matches_selected | PASS | `{'small': 0, 'medium': 6, 'ts': 7, 'tm': 3, 'large': 9}` |
| 11 | 11_forward_backward_update_dqn | PASS | `{'metrics_keys': ['critic_updates', 'grad_q', 'loss_q', 'mean_q', 'mean_target_q', 'q_action_range', 'target_updates', 'td_error'], 'finite': True}` |
| 12 | 11_forward_backward_update_ddpg | PASS | `{'metrics_keys': ['actor_entropy', 'actor_logits_std', 'actor_max_prob', 'actor_param_delta', 'grad_pi', 'grad_q', 'loss_pi', 'loss_q', 'q_action_range', 'q_action_std'], 'finite': True}` |
| 13 | 11_forward_backward_update_td3 | PASS | `{'metrics_keys': ['actor_updates', 'critic_updates', 'grad_q', 'loss_q', 'target_updates'], 'finite': True}` |
| 14 | 11_forward_backward_update_sac | PASS | `{'metrics_keys': ['actor_max_prob', 'alpha', 'critic_td_error', 'critic_updates', 'entropy', 'grad_pi', 'grad_q', 'loss_pi', 'loss_q', 'mean_abs_env_reward', 'mean_bellman_target', 'mean_entropy_bo...` |
| 15 | 11_forward_backward_update_ppo | PASS | `{'metrics_keys': ['approx_kl', 'clip_frac', 'grad_pi', 'loss_pi', 'loss_v', 'policy_entropy', 'ppo_epochs_done'], 'finite': True}` |
| 16 | 12_ckpt_save_load_dqn | PASS | `{'max_policy_output_diff': 0.0, 'marker_ok': True}` |
| 17 | 12_ckpt_save_load_ddpg | PASS | `{'max_policy_output_diff': 0.0, 'marker_ok': True}` |
| 18 | 12_ckpt_save_load_td3 | PASS | `{'max_policy_output_diff': 0.0, 'marker_ok': True}` |
| 19 | 12_ckpt_save_load_sac | PASS | `{'max_policy_output_diff': 0.0, 'marker_ok': True}` |
| 20 | 12_ckpt_save_load_ppo | PASS | `{'max_policy_output_diff': 0.0, 'marker_ok': True}` |
| 21 | 13_historical_k12a_checkpoint_rejected_by_k12b_loader | PASS | `{'hist_exists': True, 'rejected': True}` |
| 22 | 14_state_159_and_exact_vs_k12a | PASS | `{'dev': [0.0, 0.0, 0.0], 'val': [0.0, 0.0]}` |
| 23 | 15_predictor_compatibility_vs_k12a | PASS | `{'dev': [0.0, 0.0, 0.0], 'val': [0.0, 0.0]}` |
| 24 | 16_state_latency_identity_vs_env_table | PASS | `{'dev': 3.0517578125e-05, 'val': 1.52587890625e-05}` |
| 25 | 17_dynamic_mapping_consistent_dev_and_val | PASS | `{'n_tasks': 5}` |
| 26 | 18_reward_identity_fixed_trajectory_k12a_vs_k12b | PASS | `{'max_step_diff': 0.0, 'episode_diff': 0.0, 'episode_reward': 0.6818244416687795, 'D': 6593.750207343553, 'T': 68, 'success': False}` |
| 27 | 19_algorithm_config_parity_vs_k12a | PASS | `{'dqn': {}, 'ddpg': {}, 'td3': {}, 'sac': {}, 'ppo': {}}` |
| 28 | 20_csv_tests_executed_and_no_formal_training_started | PASS | `{'unit_tests': 'tests/test_k12b_unit.py 7 passed separately'}` |

## 算法配置与历史对照
- 算法超参数（hidden=256、激活、学习率、优化器、batch、replay、discount=1.0、target update、探索、PPO/SAC参数、seed=42、任务顺序、环境/专家/预测器初始化）与 K12-A 对应算法 effective_config 共享键差异为 0。
- K12-B 必要动作维度适配：全部网络/actor/critic/target 输出维度为 5；replay/PPO rollout 存储 expert action id 0..4 与 5 维 expert mask；SAC 目标熵使用现有 `sac_update_p9` 的动态 `eta*log(K_feasible)`，`log_alpha` 初始化 0.1 不变。
- 历史 K12-A checkpoint 被 K12-B `load_ckpt` 明确拒绝；K12-B 仅允许从自身 checkpoint 断点恢复。
- 单元测试覆盖动态映射、精确时延平局取低节点号、全不可行继承、同专家单可行/双可行、网络输出维度与奖励公式恒等式。

## 复现命令
```bash
cd /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_expert_level_action/k12b
/home/zhangty/envs/citynav-mec/bin/python -m pytest tests/test_k12b_unit.py -q
/home/zhangty/envs/citynav-mec/bin/python scripts/k12b_audit_pretrain.py
```
