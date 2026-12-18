# K10 奖励函数单元测试报告

生成时间：2026-12-18 20:48:05。

## 1. 执行命令与结果

- 命令：`PYTHONDONTWRITEBYTECODE=1 /home/zhangty/envs/citynav-mec/bin/python -I tests/test_k10_reward.py`
- 结果：`ALL_K10_REWARD_TESTS_PASSED（全部断言通过）`
- 记录：`data/k10_unit_test_result.json`。

## 2. 覆盖的测试项

1. K10-A 数学正确性：L=150 ms → 成功 0.6625、失败 0.5625；成功-失败差 0.1。
2. K10-B 数学正确性：H=0.5→B=300 ms、L=150 ms → 成功 0.55、失败 0.45。
3. K10-B 不同历史 SR：H=0.2/0.3/0.4/0.5/0.6/0.8/1.0（B=200*(1+H) 与奖励公式）；实际窗口 H_raw Beta 平滑与 clip 边界。
4. 成功与失败奖励差 = 0.1（相同 L、H）。
5. 相同平均单步时延、不同服务步数（10/50/100 步每步 150 ms）奖励完全相同。
6. 逐步奖励求和恒等式：随机 1000 条成功 + 1000 条失败轨迹 × K10-A/K10-B，包含高时延与随机非终止无服务步，误差 <1e-6。
7. 零服务任务 T=0：奖励=0（不允许 0.9），L=null，无除零/NaN/Inf，所有参考奖励=0，T=0 成功被拒绝。
8. 非零服务后无可用 MEC 终止：T/D/L 与终止奖励准确，终止补偿仅一次。
9. 历史 SR 无当前任务信息泄露（end_episode 后才更新，下一 Episode 生效）。
10. 历史 SR 在任务执行过程中固定；六个独立实例窗口互不共享。
11. Replay Buffer 保存实际训练奖励；DQN n-step 含真实终态转移；DDPG/SAC 实际奖励一致。
12. DQN/DDPG/SAC × 2 配置 × 8 终止场景（48 组合）全部通过。
13. Checkpoint 断点恢复见 `tests/test_k10_checkpoint_resume.py`（结果见 `data/k10_checkpoint_resume_result.json`）。
14. 极端情况：高时延负奖励（不裁剪）、一步终止成功/失败、能量耗尽、越界、碰撞、最大步数。

## 3. 单元/隔离/恢复测试结果

- 奖励与 Replay/n-step 测试：`ALL_K10_REWARD_TESTS_PASSED（全部断言通过）`
- checkpoint 隔离与恢复测试：`ALL_K10_CHECKPOINT_RESUME_TESTS_PASSED`

