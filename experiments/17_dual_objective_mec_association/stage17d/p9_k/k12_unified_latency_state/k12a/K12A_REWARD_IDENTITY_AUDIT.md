# K12-A 奖励恒等式审计报告

**生成时间**：2026-12-20 15:51:14；**方法**：对同一固定轨迹（由候选真实时延独立脚本策略生成）分别使用 K10-A 状态、K11-A 状态和 K12-A 状态构造器执行，比较每步奖励、总和与最终 K10-A 奖励恒等式。

- 奖励实现严格复用 `K10Reward("K10-A")` 与 `ref_k10a`：G_i=0.1*S_i+0.9*(1-L_i/400), L_i=D_i/T_i, T_i>0；T_i=0 失败 G_i=0；alpha=0.1,beta=0.9,lambda_hist=0,d_ref=400ms,gamma=1.0。未改动奖励函数、权重、逐步分配、终止补偿或零服务边界。
| task_id | map | 轨迹一致 | 步数 | T | Reward | ref_k10a | K12-K10序列最大差 | PASS |
|---|---|---|---|---|---|---|---|---|
| train:2503 | birmingham_block_1 | True | 200 | 200 | 0.6941270604 | 0.6941270604 | 0.0e+00 | True |
| train:2993 | birmingham_block_3 | True | 101 | 101 | 0.5096865025 | 0.5096865025 | 0.0e+00 | True |
| train:4504 | birmingham_block_4 | True | 110 | 110 | 0.7594867845 | 0.7594867845 | 0.0e+00 | True |
| train:5332 | birmingham_block_7 | True | 55 | 55 | 0.7174897235 | 0.7174897235 | 0.0e+00 | True |
| train:5700 | birmingham_block_9 | True | 12 | 12 | 0.8339339159 | 0.8339339159 | 0.0e+00 | True |

- 所有 5 条轨迹三套状态构造下 MEC 动作序列、导航动作序列、终止原因均一致；K11-A 与 K10-A、K12-A 与 K10-A 奖励序列最大绝对差均为 **0**。
- 每个变体的 `episode_reward` = `ref_k10a` = `sum_step_rewards`（误差<=1e-9）；未使用状态内时延字段替代环境实际 d_coll_ms 计算奖励。
- 零服务失败返回 0、不发放 0.9 终止奖励、不除以 T；成功任务要求 T>0；失败任务的成功条件时延字段为 null；单元测试 `tests/test_k12a_state.py` 覆盖边界。

**审计结论**：PASS。机器可读结果见 `data/k12a_reward_identity_audit.json`。

