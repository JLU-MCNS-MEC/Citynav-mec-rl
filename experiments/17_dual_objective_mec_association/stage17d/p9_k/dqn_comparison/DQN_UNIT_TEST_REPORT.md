# DQN_UNIT_TEST_REPORT — K10-A-DQN / K11-A-DQN 单元与一致性测试

生成时间：2026-12-21 15:04:08（Asia/Shanghai）
独立测试目录：`/tmp/dqn_comparison_unit_tests_cf9aujwx`（所有测试临时产物均在独立目录；正式训练尚未启动/将重新初始化）
结果：**26/26 PASS**

| # | 测试项 | 结果 | 细节 |
|---|---|---|---|
| 1 | 01_runtime_import_paths | PASS | QNet17 file=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17c/nets17.py; updates=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/dqn_comparison/scripts/dqn_updates.py |
| 2 | 02_historical_qnet_has_no_dueling_heads | PASS | plain QNet17 has only net.0/net.2/net.4 |
| 3 | 03_standard_network_params | PASS | standard total=109322 keys=['net.0.weight', 'net.0.bias', 'net.2.weight', 'net.2.bias', 'net.4.weight', 'net.4.bias'] |
| 4 | 04_dueling_network_params_and_diff | PASS | dueling total=109579, shared=106752, value=257, adv=2570, diff=257 |
| 5 | 05_dueling_value_advantage_shapes | PASS | V=(4, 1), A=(4, 10), Q=(4, 10) |
| 6 | 06_dueling_aggregation_formula | PASS | max_err=0.000e+00 |
| 7 | 07_standard_and_dueling_forward_10_actions | PASS | standard=(4, 10), dueling=(4, 10) |
| 8 | 08_standard_vs_double_requested_example | PASS | Q_online=[1,5,2], Q_target=[4,2,3] feasible=[1,1,1] => standard=4.0, DDQN=2.0 |
| 9 | 09_infeasible_action_excluded_in_target | PASS | target feasible actions [0,2] -> standard=max(4,3)=4; DDQN online feasible picks a=2 -> target[2]=3; got std=4.0, ddqn=3.0 |
| 10 | 10_no_feasible_and_terminal_no_bootstrap | PASS | reward=0.7; no_feasible standard=0.699999988079071, ddqn=0.699999988079071; terminal standard=0.699999988079071, ddqn=0.699999988079071 |
| 11 | 11_shared_body_initialization_alignment | PASS | same seed -> QNet17 net.0/net.2/net.4 equal Dueling body.0/body.2/advantage_head |
| 12 | 12a_nstep_5_nonterminal_window | PASS | size=1, d=0.0, reward=0.5 |
| 13 | 12b_nstep_terminal_suffix_flush_and_reward_identity | PASS | size=8, buf=0, audit={'size': 8, 'max_abs_reward_identity_diff': 0.0, 'nonterminal_terminal_bad': 0, 'bad_terminal_comp': 0, 'bad_zero_service_rows': 0, 'finite': True, 'pass': True}, emitted_nonterminal_rows=3, terminal_suffix_rows=5 |
| 14 | 13_reward_identity_and_zero_service | PASS | success=0.820000, fail=0.720000, zero_service=0.000000 |
| 15 | 14_historical_reward_formula_unchanged | PASS | hist ep1=0.4790369364, recomputed=0.4790369364 |
| 16 | 15_standard_gradient_update_and_target_sync | PASS | loss=0.221628, td=0.592466, critic_updates=1, synced=True |
| 17 | 16_standard_has_no_dueling_component_stats | PASS | standard diagnostics omit dueling-only stats |
| 18 | 15_dueling_gradient_update_and_target_sync | PASS | loss=0.216319, td=0.594837, critic_updates=1, synced=True |
| 19 | 16_dueling_diagnostics_present | PASS | value_mean=0.0709, adv_std=0.0914, adv_range=0.2983 |
| 20 | 17_standard_checkpoint_atomic_and_full_state | PASS | size=1777149 |
| 21 | 18_standard_checkpoint_restore_resume_state | PASS | policy=True, opt=True, replay=True, rng=True, nstep_buf=0 |
| 22 | 17_dueling_checkpoint_atomic_and_full_state | PASS | size=1784223 |
| 23 | 18_dueling_checkpoint_restore_resume_state | PASS | policy=True, opt=True, replay=True, rng=True, nstep_buf=0 |
| 24 | 19_state_space_159_and_quality_feature_slots | PASS | K10 last5=[6.0, 7.0, 8.0, 9.0, 10.0], K11 last5=[1.0, 2.0, 3.0, 4.0, 5.0] |
| 25 | 20_epsilon_lr_schedule_4000_unchanged_to_6000 | PASS | epsilon@1/4000/4001/6000=[1.0, 0.050000000000000044, 0.05, 0.05]; lr=[0.0001, 2.9999999999999997e-05, 2.9999999999999997e-05, 2.9999999999999997e-05] |
| 26 | 21_no_dueling_double_path | PASS | trainer uses standard target for both; dueling_double=False; double target not invoked in new trainer |

## 覆盖检查清单

- 159维状态输入 / 10维动作输出：网络 forward、K10-A/K11-A状态拼接、正式训练启动时还有 state_dim 断言与运行日志核验。
- 普通Q网络与Dueling网络结构、Value输出1维、Advantage输出10维、Dueling聚合公式：测试 03–07。
- Standard DQN 与 DDQN 目标值计算区分（题设 Q_online=[1,5,2], Q_target=[4,2,3] -> Standard=4, DDQN=2）：测试 08。
- 下一状态动作掩码、不可行节点不参与最大Q选择：测试 09；无可行动作及终止状态不 bootstrap：测试 10。
- N-step 经验回放逻辑不变、terminal suffix flush、reward 恒等式：测试 12a/12b/13/14。
- 奖励函数与原实现完全一致（含零服务边界）：测试 13；历史逐Episode记录抽样一致：测试 14。
- 梯度更新、目标网络同步（每 target_sync_steps=2 在测试中验证同步触发）、Dueling辅助诊断字段：测试 15/16。
- checkpoint 原子保存及完整恢复（online/target/optimizer/replay/nstep/RNG/state/episode/global_step/hist_sr）：测试 17/18。
- 学习率/epsilon 固定 schedule=4000 轨迹与6000终点兼容：测试 20；无 Dueling DDQN 路径：测试 21。

注：单元测试使用合成状态与固定样例验证机制；正式训练启动后由持久化 ops/watchdog 持续验证真实 Episode 推进、日志字段、checkpoint 写入与 GPU 状态。
