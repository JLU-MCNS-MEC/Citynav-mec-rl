# K6-D 五算法有效配置审计

读取实际运行目录中的 `effective_config.json`，与对应 K6-B 算法比较；K6-D 新四算法由同一 `train_p9k6.py` 从空目录随机初始化启动。

| 算法 | Run | state_dim | reward_a | reward_b | episodes | schedule | seed | tasks | rounds | predictor_sha | mu_eta | mu_init |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D | K6-D-DQN | 159 | 0.3 | 0.7 | 5000 | 4000 | 42 | 1000 | 4 | {'J1A_M': 'a | 0.0 | 0.0 |
| D | K6-D-SAC | 159 | 0.3 | 0.7 | 5000 | 4000 | 42 | 1000 | 4 | {'J1A_M': 'a | 0.0 | 0.0 |
| D | K6-D-TD3 | 159 | 0.3 | 0.7 | 5000 | 4000 | 42 | 1000 | 4 | {'J1A_M': 'a | 0.0 | 0.0 |
| D | K6-D-DDPG | 159 | 0.3 | 0.7 | 5000 | 4000 | 42 | 1000 | 4 | {'J1A_M': 'a | 0.0 | 0.0 |
| D | K6-D-PPO | 159 | 0.3 | 0.7 | 5000 | 4000 | 42 | 1000 | 4 | {'J1A_M': 'a | 0.0 | 0.0 |
| B | K6-B-DQN | 159 | 0.1 | 0.9 | 5000 | 4000 | 42 | 1000 | 4 | {'J1A_M': 'a | 0.0 | 0.0 |
| B | K6-B-SAC | 159 | 0.1 | 0.9 | 5000 | 4000 | 42 | 1000 | 4 | {'J1A_M': 'a | 0.0 | 0.0 |
| B | K6-B-TD3 | 159 | 0.1 | 0.9 | 5000 | 4000 | 42 | 1000 | 4 | {'J1A_M': 'a | 0.0 | 0.0 |
| B | K6-B-DDPG | 159 | 0.1 | 0.9 | 5000 | 4000 | 42 | 1000 | 4 | {'J1A_M': 'a | 0.0 | 0.0 |
| B | K6-B-PPO | 159 | 0.1 | 0.9 | 5000 | 4000 | 42 | 1000 | 4 | {'J1A_M': 'a | 0.0 | 0.0 |

配置差异检查：

- DQN: 差异路径 = ['/config/p9k/reward_a', '/config/p9k/reward_b', '/reward_a', '/reward_b']；非预期差异 = 无；通过（仅奖励权重不同）。实际 K6-D a=0.3 b=0.7。
- SAC: 差异路径 = ['/config/p9k/reward_a', '/config/p9k/reward_b', '/reward_a', '/reward_b']；非预期差异 = 无；通过（仅奖励权重不同）。实际 K6-D a=0.3 b=0.7。
- TD3: 差异路径 = ['/config/p9k/reward_a', '/config/p9k/reward_b', '/reward_a', '/reward_b']；非预期差异 = 无；通过（仅奖励权重不同）。实际 K6-D a=0.3 b=0.7。
- DDPG: 差异路径 = ['/config/p9k/reward_a', '/config/p9k/reward_b', '/reward_a', '/reward_b']；非预期差异 = 无；通过（仅奖励权重不同）。实际 K6-D a=0.3 b=0.7。
- PPO: 差异路径 = ['/config/p9k/reward_a', '/config/p9k/reward_b', '/reward_a', '/reward_b']；非预期差异 = 无；通过（仅奖励权重不同）。实际 K6-D a=0.3 b=0.7。

未加载任何 K6-B/K5/K7 权重：新 Run 目录初始为空，未使用 `--resume`。
所有 Run 训练任务为 `train1000`、Seed=42、159维 `pred` 状态；5000 episodes = 1000固定任务重复5轮（round_orders 含4组预生成顺序并循环使用，与 K6-B 实际实现一致）。

