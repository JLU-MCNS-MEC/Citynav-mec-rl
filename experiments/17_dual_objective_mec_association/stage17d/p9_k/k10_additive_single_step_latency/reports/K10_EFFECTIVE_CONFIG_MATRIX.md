# K10 有效配置矩阵与历史对照审计

生成时间：2026-12-18 20:48:05。

## 1. 历史代码/配置/奖励核查结果（只读）

- **K5**：`k5_fresh_training` / `scripts/train_p9k5.py`；SR-weighted delay reward（`reward_a=0.01, reward_b=0.99`，164维状态，`reward = a*S + b*(1 - D/(U*SR_est))`，以累积时延 D 为对象；历史 SR 分母为 `sr_est=clip(sr_base,0.2,1.0)`，`sr_base=(sum(hist)+10)/(n+20)`）。主要问题：累积时延目标 + 快速失败风险。
- **K6-B**：`k6_reward_weight_ablation/scripts/train_p9k6.py`，159维状态；沿用 `SRWeightedReward(0.01/0.99, U=80000)`，历史 SR 分母为 Beta 平滑 `sr_base=(sum(last100)+10)/(n+20)` 经 `clip(0.2,1.0)` 得 `sr_est`；奖励提升明显但目标为累积时延 D。
- **K7-A**：`k7_reward_mechanism_ablation/scripts/rewards_k7.py::FixedScaleReward`，`G=0.1*S+0.9*(1-D/80000)`，步级 `-0.9*d_t/80000`，终止 `+0.9+0.1*S`（失败也含 +0.9），固定累计时延分母 80000；无历史SR分母（但仍维护 `sr_base` 供159维状态）；相对稳定但提升幅度较小。
- **K7-D**：`G=0.1*S+0.9*(1-D/(80000*SR_est))`，`SR_est` 为历史SR估计，目标仍为累积时延；本阶段只作参考，不做动态/累积时延目标。
- **K9-A**：`k9_single_step_latency_optimization/scripts/k9_common.py::K9AReward` + `train_p9k9.py`；`R=S*(0.3+0.7*(1-L/400))`，`L=D/T`，`c=L/400`；步级 `r_latency,t=-0.7*(c_t-c_{t-1})`，成功终端 +1，失败终端补偿 +0.7*c_T（失败总回报 0）；159维状态中历史SR特征为 `reward.sr_base=H_raw=(sum+10)/(n+20)`（未截断）；K9-A 三算法末500 SR均>50%（DQN 56.0%、DDPG 53.2%、SAC 52.6%）。
- **K9-C**：同框架 `K9-C/scripts/k9_common.py::K9CReward`；`R=S*(1-L/400)`，移除0.3固定项、β=1，步级 `-(c_t-c_{t-1})`，成功+1，失败+c_T；成功门控导致失败奖励0，成功/失败奖励差距大；其实际奖励统计与绘图口径（M100 连续100局、任务等权成功单步）被 K10 沿用。K9-C 训练三算法末500 SR：DQN 55.6%、DDPG 57.8%、SAC 46.6%（SAC下降）。
- **K9-A/K9-C 共同已核验设置**：159维状态、冻结两预测器（J1A_M/J1BC_M）与五类 MEC 专家、10个MEC候选节点及异构部署、覆盖范围、单步 `d_max_ms=400.0 ms` 约束、UAV 能量 360000J、训练任务集 `train1000_tasks.json` 与顺序 `round_orders.json`、max_steps=200、K2Env 感知缓存与 extra_uav_ms/energy、DQN/DDPG/SAC 网络与更新器、seed=42。
- **核查结论**：K10 以 K9-A 框架为主要基础；状态空间 159 维与历史SR状态特征定义保持 `H_raw` 不变；K10-B 仅把奖励归一化分母改为 `B_i=400*(0.5+0.5*clip(H_raw,0.2,1.0))`；K10-A/B 均改回加性奖励（0.1/0.9）与无成功门控、无失败退款。

## 2. K10 与 K9-A/K9-C 配置对照

| 项目 | K9-A（基准） | K9-C | K10-A | K10-B | 说明 |
|---|---|---|---|---|---|
| 状态空间 | 159维 | 相同 | 相同 | 相同 | `reward.sr_base=H_raw` 未截断，历史SR特征不变 |
| 预测器/专家/节点/覆盖 | 冻结 | 相同 | 相同 | 相同 | 五专家、10节点、异构部署 |
| 单步时延约束 | d_max_ms=400ms | 相同 | 相同 | 相同 | 环境 `d_coll_ms` 每步≤400ms |
| UAV能量/最大步数 | 360000J / 200 | 相同 | 相同 | 相同 | 同 K9-A |
| 任务集与顺序/seed | train1000_tasks + round_orders / 42 | 相同 | 相同 | 相同 | SHA256 校验并记录 |
| 网络/LR/探索/Replay/batch/warmup/target_sync/τ/γ/n-step/SAC alpha | 同 K9-A | 相同 | 同 K9-A | 同 K9-A | 未做任何超参数搜索 |
| 奖励公式 | `S*(0.3+0.7*(1-L/400))` | `S*(1-L/400)` | `0.1*S+0.9*(1-L/400)` | `0.1*S+0.9*(1-L/B_i)`, `B_i=200*(1+H_i)` | 本阶段唯一改变为奖励 |
| alpha/beta/lambda_hist | 0.3/0.7/— | 0/1/— | 0.1/0.9/0 | 0.1/0.9/0.5 | 按任务指令 |
| 成功门控/失败退款 | 成功门控、失败退款0.7c_T | 成功门控、失败退款c_T | 无成功门控、无失败退款 | 同左 | 加性奖励 |
| 历史SR分母 | 无 | 无 | 无（B=400） | 有（弱化λ=0.5，clip 0.2–1.0） | 状态仍用 raw H_raw |
| 零服务 T=0 | 失败0 | 失败0 | 失败0（不代入L=0） | 失败0（不代入0） | 不除零、不虚构服务、不进单步均值 |
| 统一参考奖励 | 记录 R_ref_9A | 记录 R_ref_9C/9A | 记录 R_ref_A/9A/9C | 同左 | 仅评估，不参与训练/不进Replay |
| 训练算法 | DQN/DDPG/SAC | 相同 | 相同 | 相同 | 各5000局，从Episode0随机初始化 |

## 3. 六个 Run 实际配置

| Run | 配置 | 算法 | Episodes | Seed | 输出目录（服务器） |
|---|---|---|---:|---:|---|
| K10-A-DQN | K10-A | DQN | 5000 | 42 | `/data/citynav_mec/runs/p9_k/k10/K10-A/D_dqn` |
| K10-B-DQN | K10-B | DQN | 5000 | 42 | `/data/citynav_mec/runs/p9_k/k10/K10-B/D_dqn` |
| K10-A-DDPG | K10-A | DDPG | 5000 | 42 | `/data/citynav_mec/runs/p9_k/k10/K10-A/D_ddpg` |
| K10-B-DDPG | K10-B | DDPG | 5000 | 42 | `/data/citynav_mec/runs/p9_k/k10/K10-B/D_ddpg` |
| K10-A-SAC | K10-A | SAC | 5000 | 42 | `/data/citynav_mec/runs/p9_k/k10/K10-A/D_sac` |
| K10-B-SAC | K10-B | SAC | 5000 | 42 | `/data/citynav_mec/runs/p9_k/k10/K10-B/D_sac` |

- 所有 Run 从 Episode 0 随机初始化，禁止加载 K9-A/K9-C/任何历史策略权重、Optimizer、Replay Buffer、探索率、历史SR窗口或学习率调度器；仅加载冻结预测器与 MEC 专家。
- K9-A 与 K9-C 配置差异：K9-C 移除0.3固定项（β=1，成功门控），K9-A 为0.3/0.7成功门控；两者状态/环境/任务顺序/网络超参数一致；K10 以 K9-A 为基准，奖励改为0.1/0.9加性，K10-B 新增弱化历史SR分母。

