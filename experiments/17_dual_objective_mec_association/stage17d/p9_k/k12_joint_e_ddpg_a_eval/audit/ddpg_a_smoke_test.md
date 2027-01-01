# K12-Joint-E-DDPG-A Smoke Test 记录

- 生成/更新时间：2027-01-01 09:30:42（北京时间）
- 隔离性：本文件中的纯 CPU/合成测试与正式评测完全隔离；正式 Dev-300/Val-Seen 结果不会读取这些测试输出。

## A. Checkpoint strict load（6 个候选全部）

| Ep | 元数据正确 | 策略键一致 | pi/pit/q/qt 严格加载 | 参数量(pi) |
|---:|---|---|---|---:|
| 3500 | True | True | True | 114462 |
| 4000 | True | True | True | 114462 |
| 4500 | True | True | True | 114462 |
| 5000 | True | True | True | 114462 |
| 5500 | True | True | True | 114462 |
| 6000 | True | True | True | 114462 |

## B. 网络输入输出维度检查

- 输入 `(1,159)`；logits `[1, 10]`；per-node raw_u_p `[1, 10]`；per-node raw_u_b `[1, 10]`；全部有限：True；raw_u∈[-1,1]：True；所有参数 requires_grad=False：True。

## C. MEC 动作与资源对应关系 / 不同候选MEC不同P/B样本

- 在构造样本中，不可行节点2拥有最大原始 logit=100，但 masked 概率为0，最终选中可行节点 0；执行 P=0.06499999977648259 W、B=9200000.047683716 Hz，精确等于其自身 raw_u 与自身条件下界映射结果（见 resource_index_test.json）。
- 同一 raw_u 但不同节点下界（node0 vs node3）得到不同 P/B：见 `case_same_u_node0_PB` 与 `case_same_u_node3_PB`，证明执行资源来自所选节点自身输出/下界，而不是全局固定值。
- 不对候选资源平均、不独立取最大功率/最大带宽节点；全部映射断言 18/18 PASS。

## D. 掩码、无合法MEC、确定性、有限性检查

- masked_softmax 不可行概率为0：True；全零 mask 概率和为 0.0；无可行 MEC 时动作选择返回 None（由环境 step(None) 原始终止逻辑处理）；
- 同状态重复推理逐位一致：True；扰动状态输出无 NaN/Inf：True。

## E. 训练确定性分支与评测动作一致性

- 直接导入原始训练源码 `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e/scripts/e_train.py` 的 `execute_action_continuous('ddpg_a', explore=False)` 与本地评测实现逐案对比：64 组合成状态/掩码/节点下界，all_matched=True，最大误差 `{'P': 0.0, 'B': 0.0, 'u_p': 0.0, 'u_b': 0.0, 'logits': 0.0, 'nodeP': 0.0, 'nodeB': 0.0}`。

## F. 奖励计算一致性（训练加载校验）

- 训练 history 6000 条与参考 last500/4501-5000 指标重算一致：all_passed=True；K10-A 常量与评测代码一致；正式闭环内每个任务执行 `K10Reward.components == ref_k10a` 与逐 step 奖励求和恒等校验（见 evaluation_audit.json）。
## G. 真实环境隔离 Smoke Test

- 更新时间：2027-01-01 09:32:58；隔离目录：`/data/citynav_mec/runs/p9_k/k12_joint_e_ddpg_a_eval/smoke/dev300_ep3500_2tasks`（非正式输出目录，Dev-300/Val-Seen 正式结果不会混入）。
- 配置：stage_3500 checkpoint，GPU0，只跑 Dev-300 前 2 个任务（--max-tasks 2），单进程。
- 结果：完成 2/2 任务；strict load 成功（{}）；checkpoint SHA=8c8d2ea4a6b0af3e…；
- 服务步 123；候选资源差异非零步 123/123；候选资源非法步 0；资源索引映射不一致步 0；无 NaN/Inf、无 illegal MEC、无约束违反；
- Smoke 指标（仅加载/环境链路验证，非正式结果）：{"n": 2, "n_success": 2, "n_failure": 0, "n_zero_service": 0, "sr": 1.0, "sr_pct": 100.0, "avg_reward": 0.8681664934609259, "success_avg_single_step_latency_ms": 58.59266957292182, "success_avg_cumulative_latency_ms": 3711.227581637742, "success_avg_cumulative_latency_s": 3.711227581637742, "sle": 0.8681664934609259, "sle_independent_formula": 0.8681664934609259, "sle_formula_error": 0.0, "step_weighted_success_latency_ms_supplementary": 60.345163929068974, "sum_D_success_ms": 7422.455163275484, "sum_T_success": 123.0, "all_task_mean_single_step_latency_ms_supplementary": 58.59266957292182}；
- 逐任务观测：[{"task_id": "train:2503", "success": true, "actual_episode_reward": 0.8740099008472358, "valid_mec_service_count": 20, "mean_power_w": 0.19967902630726983, "mean_bandwidth_mhz": 9.979062187671662, "joint_sat95": 1.0, "candidate_nodes_varying_fraction": 1.0, "cand_power_range_mean_w": 0.06656948551535606, "cand_bandwidth_range_mean_hz": 2915256.2, "selected_is_max_power_node_fraction": 0.15, "candidate_resource_illegal_steps": 0, "resource_index_mismatch_steps": 0, "mec_node_step_counts": {"0": 0, "1": 0, "2": 0, "3": 0, "4": 0, "5": 10, "6": 0, "7": 0, "8": 10, "9": 0}}, {"task_id": "train:2538", "success": true, "actual_episode_reward": 0.8623230860746159, "valid_mec_service_count": 103, "mean_power_w": 0.19884441803665925, "mean_bandwidth_mhz": 9.827608324949024, "joint_sat95": 0.883495145631068, "candidate_nodes_varying_fraction": 1.0, "cand_power_range_mean_w": 0.06819397471483471, "cand_bandwidth_range_mean_hz": 3950499.932038835, "selected_is_max_power_node_fraction": 0.04854368932038835, "candidate_resource_illegal_steps": 0, "resource_index_mismatch_steps": 0, "mec_node_step_counts": {"0": 0, "1": 0, "2": 0, "3": 0, "4": 0, "5": 47, "6": 0, "7": 0, "8": 56, "9": 0}}]

