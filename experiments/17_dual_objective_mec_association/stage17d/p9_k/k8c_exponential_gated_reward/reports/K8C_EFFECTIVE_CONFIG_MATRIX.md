# K8-C 有效配置矩阵

生成时间：2026-12-17 22:31:11。

## 1. 运行矩阵（10 组）
| Run ID | 配置 | 奖励权重 α/β | D_ref ms | 算法 | 起始 Ep | 总 Ep | Seed | 首选 GPU | 输出目录 |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| K8-C1-DQN | K8-C1 | 0.3/0.7 | 10000 | DQN | 0 | 5000 | 42 | 0 | `/data/citynav_mec/runs/p9_k/k8c/K8-C1/D_dqn` |
| K8-C1-SAC | K8-C1 | 0.3/0.7 | 10000 | SAC | 0 | 5000 | 42 | 1 | `/data/citynav_mec/runs/p9_k/k8c/K8-C1/D_sac` |
| K8-C1-TD3 | K8-C1 | 0.3/0.7 | 10000 | TD3 | 0 | 5000 | 42 | 2 | `/data/citynav_mec/runs/p9_k/k8c/K8-C1/D_td3` |
| K8-C1-DDPG | K8-C1 | 0.3/0.7 | 10000 | DDPG | 0 | 5000 | 42 | 0 | `/data/citynav_mec/runs/p9_k/k8c/K8-C1/D_ddpg` |
| K8-C1-PPO | K8-C1 | 0.3/0.7 | 10000 | PPO | 0 | 5000 | 42 | 1 | `/data/citynav_mec/runs/p9_k/k8c/K8-C1/D_ppo` |
| K8-C2-DQN | K8-C2 | 0.2/0.8 | 10000 | DQN | 0 | 5000 | 42 | 0 | `/data/citynav_mec/runs/p9_k/k8c/K8-C2/D_dqn` |
| K8-C2-SAC | K8-C2 | 0.2/0.8 | 10000 | SAC | 0 | 5000 | 42 | 1 | `/data/citynav_mec/runs/p9_k/k8c/K8-C2/D_sac` |
| K8-C2-TD3 | K8-C2 | 0.2/0.8 | 10000 | TD3 | 0 | 5000 | 42 | 2 | `/data/citynav_mec/runs/p9_k/k8c/K8-C2/D_td3` |
| K8-C2-DDPG | K8-C2 | 0.2/0.8 | 10000 | DDPG | 0 | 5000 | 42 | 2 | `/data/citynav_mec/runs/p9_k/k8c/K8-C2/D_ddpg` |
| K8-C2-PPO | K8-C2 | 0.2/0.8 | 10000 | PPO | 0 | 5000 | 42 | 2 | `/data/citynav_mec/runs/p9_k/k8c/K8-C2/D_ppo` |

## 2. 配置一致性（两配置除权重外一致）
- 状态维度 159，两个冻结预测器，专家质量先验，历史 SR 状态通道/更新机制不变（仅作状态，不作奖励分母）。
- 五类 MEC 专家/权重，10 MEC 节点部署，通信/计算/覆盖/能耗，400ms 单步时延约束，最大 200 导航步，成功判据不变。
- 网络结构、优化器/lr 调度（DQN 1e-4→3e-5，其他 3e-4→1e-4 over schedule 4000）、探索、gamma=1、训练任务与顺序（train1000_tasks.json / round_orders.json）、seed=42 不变。
- 统一训练参数：warmup=2000（来自共享 train_config.json），batch=128，replay_cap=50000，hidden=256，update_every=4，target_sync=200，policy_delay=2，tau=0.005，DQN n-step=5，PPO rollout=2048/minibatch128/epochs4/entropy0.001/target_kl0.02/gae_lambda0.99，SAC auto alpha init=3e-4/min=1e-5/max=1e-3。
- 奖励：K8-C1 α=0.3 β=0.7；K8-C2 α=0.2 β=0.8；D_ref=10000 ms；γ=1；无动态 η、无历史 SR 分母、无拉格朗日乘子、无额外辅助奖励。
- 所有运行 Episode 0 随机初始化，禁止加载任何历史 DRL 权重/Replay/优化器。

## 3. GPU 与并发策略
- 3 × RTX 5090；每 GPU 最多 2 个训练进程；全局最多 6 并发。
- 队列顺序：K8-C1-DQN, K8-C2-DQN, K8-C1-SAC, K8-C2-SAC, K8-C1-TD3, K8-C2-TD3, K8-C1-DDPG, K8-C2-DDPG, K8-C1-PPO, K8-C2-PPO。
- 动态调度：nvidia-smi 只读检查 free MiB ≥ 16000（单进程需求估计 15000 + 安全余量 1000）；若某任务完成后 GPU 有余量则立即拉下一任务；他人进程/环境绝不触碰。
- 严格排除：Dev-300, Val-Seen, Val-Unseen, fixed-strategy re-eval, other weights, other Dref, other reward functions, state/predictor ablation。
