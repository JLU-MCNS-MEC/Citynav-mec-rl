# K7-D 有效配置矩阵（实际 effective_config 核对）

日期：2026-12-16。读取 `/data/citynav_mec/runs/p9_k/` 各Run实际 `effective_config.json`。

## 1. K7-D 五算法统一配置

| 算法 | state_dim | mechanism | reward_a | reward_b | d_upper_ms | episodes | schedule | seed | train_tasks | rounds | mu_init | mu_eta | mu_window | predictor_sha | tasks_sha256 | orders_sha256 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| DQN | 159 | D | 0.3 | 0.7 | 80000.0 | 5000 | 4000 | 42 | 1000 | 4 | 0.0 | 0.0 | 100 | {"J1A_M": "a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe", "J | 651d9eabb519a306… | 83701280e8fec0a0… |
| SAC | 159 | D | 0.3 | 0.7 | 80000.0 | 5000 | 4000 | 42 | 1000 | 4 | 0.0 | 0.0 | 100 | {"J1A_M": "a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe", "J | 651d9eabb519a306… | 83701280e8fec0a0… |
| TD3 | 159 | D | 0.3 | 0.7 | 80000.0 | 5000 | 4000 | 42 | 1000 | 4 | 0.0 | 0.0 | 100 | {"J1A_M": "a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe", "J | 651d9eabb519a306… | 83701280e8fec0a0… |
| DDPG | 159 | D | 0.3 | 0.7 | 80000.0 | 5000 | 4000 | 42 | 1000 | 4 | 0.0 | 0.0 | 100 | {"J1A_M": "a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe", "J | 651d9eabb519a306… | 83701280e8fec0a0… |
| PPO | 159 | D | 0.3 | 0.7 | 80000.0 | 5000 | 4000 | 42 | 1000 | 4 | 0.0 | 0.0 | 100 | {"J1A_M": "a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe", "J | 651d9eabb519a306… | 83701280e8fec0a0… |

## 2. 算法核心超参数（actual config）

| 算法 | gamma | batch | warmup | replay_cap | hidden | lr(0/末) | tau | target_sync | update_every | policy_delay | SAC alpha init/min/max/auto/eta | PPO epochs/clip/minibatch/entropy/target_kl/gae_lambda |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---|
| DQN | 1.0 | 128 | 2000 | 50000 | 256 | 1e-4→3e-5 | 0.005 | 200 | 4 | 2 | 0.0003/1e-05/0.001/True/0.5 | 4/0.2/128/0.001/0.02/0.99 |
| SAC | 1.0 | 128 | 2000 | 50000 | 256 | 3e-4→1e-4 | 0.005 | 200 | 4 | 2 | 0.0003/1e-05/0.001/True/0.5 | 4/0.2/128/0.001/0.02/0.99 |
| TD3 | 1.0 | 128 | 2000 | 50000 | 256 | 3e-4→1e-4 | 0.005 | 200 | 4 | 2 | 0.0003/1e-05/0.001/True/0.5 | 4/0.2/128/0.001/0.02/0.99 |
| DDPG | 1.0 | 128 | 2000 | 50000 | 256 | 3e-4→1e-4 | 0.005 | 200 | 4 | 2 | 0.0003/1e-05/0.001/True/0.5 | 4/0.2/128/0.001/0.02/0.99 |
| PPO | 1.0 | 128 | 2000 | 50000 | 256 | 3e-4→1e-4 | 0.005 | 200 | 4 | 2 | 0.0003/1e-05/0.001/True/0.5 | 4/0.2/128/0.001/0.02/0.99 |

## 3. 与K7-A/K6-D/K6-B实际配置差异

- K7-D-DQN vs K7-A-DQN : 差异路径 ['/config/p9k/base_reward', '/config/p9k/constraint', '/config/p9k/mechanism', '/config/p9k/reward_a', '/config/p9k/reward_b', '/config/p9k/reward_formula', '/mechanism', '/reward_a', '/reward_b', '/reward_family', '/reward_formula']
- K7-D-SAC vs K7-A-SAC : 差异路径 ['/config/p9k/base_reward', '/config/p9k/constraint', '/config/p9k/mechanism', '/config/p9k/reward_a', '/config/p9k/reward_b', '/config/p9k/reward_formula', '/mechanism', '/reward_a', '/reward_b', '/reward_family', '/reward_formula']
- K7-D-DQN vs K6-D-DQN : 差异路径 ['/config/p9k/base_reward', '/config/p9k/constraint', '/config/p9k/mechanism', '/config/p9k/reward_formula', '/mechanism', '/reward_family', '/reward_formula']
- K7-D-SAC vs K6-D-SAC : 差异路径 ['/config/p9k/base_reward', '/config/p9k/constraint', '/config/p9k/mechanism', '/config/p9k/reward_formula', '/mechanism', '/reward_family', '/reward_formula']
- K7-D-TD3 vs K6-D-TD3 : 差异路径 ['/config/p9k/base_reward', '/config/p9k/constraint', '/config/p9k/mechanism', '/config/p9k/reward_formula', '/mechanism', '/reward_family', '/reward_formula']
- K7-D-DDPG vs K6-D-DDPG: 差异路径 ['/config/p9k/base_reward', '/config/p9k/constraint', '/config/p9k/mechanism', '/config/p9k/reward_formula', '/mechanism', '/reward_family', '/reward_formula']
- K7-D-PPO vs K6-D-PPO : 差异路径 ['/config/p9k/base_reward', '/config/p9k/constraint', '/config/p9k/mechanism', '/config/p9k/reward_formula', '/mechanism', '/reward_family', '/reward_formula']
- K7-D-DQN vs K6-B-DQN : 差异路径 ['/config/p9k/base_reward', '/config/p9k/constraint', '/config/p9k/mechanism', '/config/p9k/reward_a', '/config/p9k/reward_b', '/config/p9k/reward_formula', '/mechanism', '/reward_a', '/reward_b', '/reward_family', '/reward_formula']
- K7-D-SAC vs K6-B-SAC : 差异路径 ['/config/p9k/base_reward', '/config/p9k/constraint', '/config/p9k/mechanism', '/config/p9k/reward_a', '/config/p9k/reward_b', '/config/p9k/reward_formula', '/mechanism', '/reward_a', '/reward_b', '/reward_family', '/reward_formula']

## 4. 配置结论

- K7-D 五算法均为159维 `pred` 状态、Seed=42、5000 Episode、schedule=4000、mu_eta=0、D_ref=80000、reward_a=0.3、reward_b=0.7。
- 训练任务与顺序SHA与K7-A/K6-D一致（train1000 + round_orders循环）；预测器SHA与K6/K7一致。
- K7-D与K7-A唯一奖励差异为权重0.1/0.9→0.3/0.7；K7-D固定分母奖励无历史SR分母，但159维状态仍保留动态历史SR通道。
- 保持K7-A/K6-D相同算法核心超参数与网络架构（同一make_agents_p9/train17c配置），未加载任何历史权重（新目录、新Run从Episode0初始化）。

