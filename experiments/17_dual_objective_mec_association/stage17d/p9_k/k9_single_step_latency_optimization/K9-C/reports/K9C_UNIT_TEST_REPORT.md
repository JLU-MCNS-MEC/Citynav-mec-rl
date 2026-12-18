# K9-C 单元测试与真实环境 Smoke 报告

生成时间：2026-12-18 15:54:29。

## 1. 单元测试（`tests/test_k9c_reward_replay.py`）

执行命令：`PYTHONDONTWRITEBYTECODE=1 /home/zhangty/envs/citynav-mec/bin/python -I tests/test_k9c_reward_replay.py`。

覆盖：理论奖励公式 `R=S*(1-c)` 与 β=1；成功/失败步级望远镜恒等（成功 `Σr+1=1-c_T`，失败 `Σr+c_T=0`）；正步级反馈允许性；T=0 无除零；初始无可用 MEC 不构造虚假动作；越界/提前停止/最大步数/碰撞/能量不足/动作后无可用 MEC 场景 × DQN/DDPG/SAC（24 组合）；终止补偿恰好一次；有效服务次数与实际完成次数一致；DQN n-step 包含真实终态转移（成功/失败后缀）；DDPG/SAC Replay 存储并使用实际训练奖励；Replay 拒绝错误失败补偿；R_ref_C/R_ref_A 离线公式。

- 执行结果：`PASS formulas/telescoping/reference-C-A/failure-zero/T=0/positive-step-feedback`
- `PASS scenarios/algos combos=24`
- `PASS replay stored actual rewards, rejection, DQN n-step includes terminal`
- `PASS offline K9-A/K9-C reference formulas`
- `ALL_K9C_REWARD_REPLAY_TESTS_PASSED`

## 2. 真实环境 Smoke 测试（`tests/run_k9c_smoke.py`）

- Smoke tag：k9c_smoke105；episodes=105；gpu_map={'dqn': 1, 'ddpg': 2, 'sac': 0}；结果 3/3 通过；all_pass=True；输出根目录：`/data/citynav_mec/runs/p9_k/k9c_smoke_k9c_smoke105`。

| 算法 | GPU | Episodes | 行数 | rc | 最大奖励恒等误差 | 最大步和误差 | Buffer一致 | 终止一次 | 失败奖励0 | T/c/L一致 | R_ref_C=train | R_ref_A | 条件奖励 | β=1 | 字段完整 | 更新次数 | 最终Buffer审计 | 通过 | 耗时s |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|---|---|---|---:|---|---|---|---:|
| DQN | 1 | 105 | 105 | 0 | 2.220446049250313e-16 | 2.220446049250313e-16 | True | True | True | True/True/True | True | True | True | True | True | 1336 | True | True | 239.31 |
| DDPG | 2 | 105 | 105 | 0 | 1.1102230246251565e-16 | 1.1102230246251565e-16 | True | True | True | True/True/True | True | True | True | True | True | 1362 | True | True | 244.51 |
| SAC | 0 | 105 | 105 | 0 | 1.1102230246251565e-16 | 1.1102230246251565e-16 | True | True | True | True/True/True | True | True | True | True | True | 1023 | True | True | 206.94 |

- 真实环境 smoke 同时验证：history 5000/105节奏字段、DONE、final_buffer_audit.json、training_summary.json、checkpoint last.pt 落盘；失败场景由单元测试全组合覆盖。
