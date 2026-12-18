# K9 有效配置矩阵

生成时间：2026-12-18 11:19:34。全部配置仅改变优化目标/奖励机制及 K9-B 约束求解机制，其余与 K8-C 一致。

## 1. 运行矩阵（6 组，30000 Episodes）
| Run ID | 配置 | 算法 | 奖励/机制要点 | Episodes | Seed | 输出目录 |
|---|---|---|---|---:|---:|---|
| K9-A-DQN | K9-A | DQN | K9-A: R=S(1-0.7c), 无SR约束 | 5000 | 42 | `/data/citynav_mec/runs/p9_k/k9/K9-A/D_dqn` |
| K9-A-DDPG | K9-A | DDPG | K9-A: R=S(1-0.7c), 无SR约束 | 5000 | 42 | `/data/citynav_mec/runs/p9_k/k9/K9-A/D_ddpg` |
| K9-A-SAC | K9-A | SAC | K9-A: R=S(1-0.7c), 无SR约束 | 5000 | 42 | `/data/citynav_mec/runs/p9_k/k9/K9-A/D_sac` |
| K9-B-DQN | K9-B | DQN | K9-B: full=S(rho-c)+lambda(S-0.5), stripped=S(rho+lambda-c), SR>=0.5 via lambda | 5000 | 42 | `/data/citynav_mec/runs/p9_k/k9/K9-B/D_dqn` |
| K9-B-DDPG | K9-B | DDPG | K9-B: full=S(rho-c)+lambda(S-0.5), stripped=S(rho+lambda-c), SR>=0.5 via lambda | 5000 | 42 | `/data/citynav_mec/runs/p9_k/k9/K9-B/D_ddpg` |
| K9-B-SAC | K9-B | SAC | K9-B: full=S(rho-c)+lambda(S-0.5), stripped=S(rho+lambda-c), SR>=0.5 via lambda | 5000 | 42 | `/data/citynav_mec/runs/p9_k/k9/K9-B/D_sac` |

## 2. 统一保持设置
- 状态 159 维（不扩充）；预测器冻结；五类 MEC 专家；10 MEC 节点异构部署；覆盖/时延 400ms/能量约束；max_steps=200；训练任务集与顺序 `train1000_tasks.json` / `round_orders.json`；hidden=256；lr DQN 1e-4→3e-5，DDPG/SAC 3e-4→1e-4 over 4000；warmup=2000；batch=128；replay_cap=50000；update_every=4；target_sync=200；policy_delay=2；tau=0.005；gamma=1.0；DQN n-step=5；SAC auto alpha 3e-4/min1e-5/max1e-3；seed=42；探索策略不变。
- 所有 6 组从 Episode 0 随机初始化；不加载历史 DRL 权重/Replay/优化器；可加载现有冻结预测器与 MEC 专家权重。
- K9-A：α=0.3, β=0.7, D_ref=400ms；无 SR 约束/λ/ρ，历史SR不作分母，累计时延非直接目标。
- K9-B：ρ0=0.5, λ0=1.0, update_every=100, rho_momentum=0.9, lambda_lr=0.1, SR_target=0.5；每局参数固定；replay 采样时按当前参数一致重算。

## 3. 三卡六进程训练映射（GPU 编号动态确定）
| 可用 GPU 顺序 | 进程1 | 进程2 |
|---|---|---|
| 第一张可用 GPU | K9-A-DQN | K9-B-DQN |
| 第二张可用 GPU | K9-A-DDPG | K9-B-DDPG |
| 第三张可用 GPU | K9-A-SAC | K9-B-SAC |

6 进程尽可能同时启动；每卡 2 进程；不触碰其他用户进程/环境/GPU；资源不足时优先检查本项目显存/资源，必要时降低本项目并发并汇报，不改变超参数。

## 4. 严格排除
Dev-300, Val-Seen, Val-Unseen, fixed-strategy re-eval, TD3 training, PPO training, other reward weights, task difficulty classification constraints, new predictor training, state-space ablation, other unauthorized stages。
