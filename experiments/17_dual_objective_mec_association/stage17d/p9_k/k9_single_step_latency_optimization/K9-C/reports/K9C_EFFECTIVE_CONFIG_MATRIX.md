# K9-C 有效配置矩阵（与 K9-A 一致性对照）

生成时间：2026-12-18 15:54:29。

| 项目 | K9-A（对照） | K9-C（本阶段） | 一致性 |
|---|---|---|---|
| 状态空间 | 159 维（127 基础状态 + 累积时延/10000 + 历史SR通道 + 30 预测器/质量维度） | 同 K9-A | 一致 |
| 预测器 | 两个现有冻结预测器（J1A_M、J1BC_M） | 同 K9-A 冻结权重 | 一致 |
| MEC 专家 | 五种现有 MEC 专家（冻结） | 同 K9-A | 一致 |
| MEC 节点/部署 | 10 个 MEC 候选节点异构部署、覆盖范围 | 同 K9-A | 一致 |
| 单步时延约束 | `env500.json d_max_ms=400.0 ms` | 同 K9-A；D_ref=400 ms | 一致 |
| UAV 能量约束 | initial/task budget 360000 J, enforce_energy=True | 同 K9-A | 一致 |
| 训练任务集/顺序 | `p9_g_positive_linear_reward/configs/train1000_tasks.json` + `round_orders.json`（SHA 校验） | 同 K9-A | 一致 |
| 任务采样 | 1000 任务 × 固定 round orders，5000 局 | 同 K9-A | 一致 |
| 最大导航步数 | 200 | 同 K9-A | 一致 |
| 网络架构 | 现有 DQN/DDPG/SAC 网络（hidden 256 等，`make_agents_p9`） | 同 K9-A | 一致 |
| 学习率/调度 | DQN 1e-4→3e-5，DDPG/SAC 3e-4→1e-4 over 4000 | 同 K9-A | 一致 |
| 探索 | K9-A 探索策略与 epsilon 调度（`act_p9`/`epsilon`） | 同 K9-A | 一致 |
| Replay | cap 50000、batch 128、warmup 2000、update_every 4 | 同 K9-A | 一致 |
| γ | 1.0 | 1.0 | 一致 |
| 其他超参 | target_sync=200, policy_delay=2, tau=0.005, DQN n-step=5, SAC auto alpha 3e-4/min1e-5/max1e-3 | 同 K9-A | 一致 |
| seed | 42 | 42 | 一致 |
| 初始化 | Episode 0 随机初始化，禁止加载 K9-A/K9-B/历史 DRL 权重/Replay/优化器 | 同左 | 一致 |
| Episodes | 5000/算法（K9-A 为 6 组总 30000 局） | 3 算法各 5000，共 15000 局 | 本阶段范围 |
| **奖励函数** | `R=S*[0.3+0.7*(1-c)]=S*(1-0.7c)` | **`R=S*(1-c)`，移除 0.3 固定成功项；β=1.0** | 唯一改变 |
| 步级奖励 | `r_lat,t=-0.7*(c_t-c_{t-1})`; 成功+1; 失败+0.7c_T | `r_lat,t=-(c_t-c_{t-1})`; 成功+1; 失败+c_T | 随奖励调整 |
| SR 约束/动态λ | 无 | 无 | 一致 |
| 统一评价 | R_ref_A=S(1-0.7c) | 同时记录 R_ref_C=S(1-c)（=训练奖励）与 R_ref_A；历史离线重算 R_ref_C | 新增评价口径 |
| GPU 并发 | 3 卡双进程/卡，6 进程 | 3 卡单进程/卡，3 进程同时启动，动态实际 GPU ID | 本阶段要求 |

- 说明：K9-C 仅奖励函数与步级分解系数/失败补偿系数按公式变化；其余设置与 K9-A 一致。K9-C 状态未扩充，159 维特征不含显式 T_i/c_i（仅间接包含进度、运行平均时延、累积时延等），该局限在报告中记录。
