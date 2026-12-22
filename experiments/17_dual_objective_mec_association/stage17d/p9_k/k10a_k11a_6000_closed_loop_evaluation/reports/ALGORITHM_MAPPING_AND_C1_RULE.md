# ALGORITHM_MAPPING — 七种 DRL 统一命名与历史审计

生成时间：2026-12-22 19:12:28

本表在评估开始前确定并固定，历史结果不修改、不覆盖。

| 统一算法名 | 实验组 | 检查点来源与 Episode | 目标值/网络 | 历史名称与处理 |
|---|---|---|---|---|
| DQN (Standard) | K10-A | `dqn_comparison/K10-A-DQN/standard/stage_ep.pt`，Ep1000–6000（500 间隔，含5500/6000） | QNet17；Standard target（目标网络选+评） | 新增，来自上一阶段 0→6000 独立训练 |
| DDQN | K10-A | 原始 `D_dqn` Ep1000–5000 + EXT7000 Ep5500/6000 | QNet17；Double target（在线选+目标评） | 历史名称原为 DQN；经代码与 checkpoint 审计确认为 DDQN，仅重命名并复用 |
| Dueling DQN | K10-A | `dqn_comparison/K10-A-DQN/dueling/stage_ep.pt`，Ep1000–6000 | DuelingQNet17（Q=V+A−mean(A)）；Standard target（非 Double） | 新增，来自上一阶段 0→6000 独立训练 |
| PPO | K10-A | 原始/扩展目录 Ep1000–5000 + EXT7000 Ep5500/6000 | 原网络架构不变 | 历史实现，复用历史训练权重与闭环结果（审计通过时） |
| SAC | K10-A | 原始/扩展目录 Ep1000–5000 + EXT7000 Ep5500/6000 | 原网络架构不变 | 历史实现，复用历史训练权重与闭环结果（审计通过时） |
| TD3 | K10-A | 原始/扩展目录 Ep1000–5000 + EXT7000 Ep5500/6000 | 原网络架构不变 | 历史实现，复用历史训练权重与闭环结果（审计通过时） |
| DDPG | K10-A | 原始/扩展目录 Ep1000–5000 + EXT7000 Ep5500/6000 | 原网络架构不变 | 历史实现，复用历史训练权重与闭环结果（审计通过时） |
| DQN (Standard) | K11-A | `dqn_comparison/K11-A-DQN/standard/stage_ep.pt`，Ep1000–6000（500 间隔，含5500/6000） | QNet17；Standard target（目标网络选+评） | 新增，来自上一阶段 0→6000 独立训练 |
| DDQN | K11-A | 原始 `D_dqn` Ep1000–5000 + EXT7000 Ep5500/6000 | QNet17；Double target（在线选+目标评） | 历史名称原为 DQN；经代码与 checkpoint 审计确认为 DDQN，仅重命名并复用 |
| Dueling DQN | K11-A | `dqn_comparison/K11-A-DQN/dueling/stage_ep.pt`，Ep1000–6000 | DuelingQNet17（Q=V+A−mean(A)）；Standard target（非 Double） | 新增，来自上一阶段 0→6000 独立训练 |
| PPO | K11-A | 原始/扩展目录 Ep1000–5000 + EXT7000 Ep5500/6000 | 原网络架构不变 | 历史实现，复用历史训练权重与闭环结果（审计通过时） |
| SAC | K11-A | 原始/扩展目录 Ep1000–5000 + EXT7000 Ep5500/6000 | 原网络架构不变 | 历史实现，复用历史训练权重与闭环结果（审计通过时） |
| TD3 | K11-A | 原始/扩展目录 Ep1000–5000 + EXT7000 Ep5500/6000 | 原网络架构不变 | 历史实现，复用历史训练权重与闭环结果（审计通过时） |
| DDPG | K11-A | 原始/扩展目录 Ep1000–5000 + EXT7000 Ep5500/6000 | 原网络架构不变 | 历史实现，复用历史训练权重与闭环结果（审计通过时） |

## 历史 DQN 真实实现证据

- 历史 K10-A/K11-A 原始训练入口：`train_p9k10.py` / `train_p9k11.py`；`from updates_p9 import ... dqn_update_p9`；实际调用 `dqn_update_p9`。
- `stage17d/p9/scripts/updates_p9.py::dqn_target` 第25–30行：`a_star = ag["q"](bs2)...argmax(1)`（在线选），`nxt = ag["qt"](bs2).gather(...)`（目标网络评估），为 Double DQN 目标。
- `stage17c/nets17.py::QNet17`：`Linear(159,256)-ReLU-Linear(256,256)-ReLU-Linear(256,10)`，109,322 参数，无 Value/Advantage 分支；历史 checkpoint `policy.q/qt` 的 `net.0/2/4` 键匹配。
- 新 Standard DQN：`dqn_comparison/scripts/dqn_updates.py::dqn_target_standard`（目标网络同时选择与评估），`QNet17`。
- 新 Dueling DQN：`dqn_nets.py::DuelingQNet17`（共享前两层 + Value head 257 + Advantage head 2,570，总109,579），`target_mode=standard`，`dueling_double=false`；不是 Dueling Double DQN。
- 全量 154 个候选检查点元数据、SHA、网络/目标值标志审计结果：`data/checkpoint_inventory.csv`（通过 154/154，重复 SHA 组 0，全部 Ep≤6000=True）。

## 统一 C1 tie rule（评估前固定）

- 主准则：`θ* = argmax_ep J_C1(ep)`，`J_C1 = mean_{i=1..300} R_i`（全精度原始 K10-A reward，全部300任务，成功+失败）。
- 精确平局时依次：SR 更高 → 成功任务平均单步服务时延 L_succ 更低 → candidate episode 更低 → 固定算法显示顺序 DQN<DDQN<Dueling DQN<PPO<SAC<TD3<DDPG。
- 历史冲突说明：K10-A 原代码只规定精确平局取更低 episode；K11-A 文档规定更高 SR→更低时延→更低 episode。本次在评估前统一采用上述完整字典序，仍保留更低 episode 作为次级 tie-break；历史9候选检查见 `data/historical_c1_rule_check.csv`（若历史无精确平局则两种规则结果相同）。
- 禁止：直接选 Ep6000、Val-Seen 反向筛选、用 SWSE/LCSR/Pareto 等新指标筛选、额外最低 SR 阈值、多套筛选方案择优汇报。

## 统一 C1 tie rule 历史核验

- K10-A/DDQN: 历史选中 Ep4000，统一规则对同9候选选中 Ep4000，一致=True，top2_exact_tie=False。
- K10-A/DDPG: 历史选中 Ep1500，统一规则对同9候选选中 Ep1500，一致=True，top2_exact_tie=False。
- K10-A/PPO: 历史选中 Ep5000，统一规则对同9候选选中 Ep5000，一致=True，top2_exact_tie=False。
- K10-A/SAC: 历史选中 Ep5000，统一规则对同9候选选中 Ep5000，一致=True，top2_exact_tie=False。
- K10-A/TD3: 历史选中 Ep3000，统一规则对同9候选选中 Ep3000，一致=True，top2_exact_tie=False。
- K11-A/DDQN: 历史选中 Ep5000，统一规则对同9候选选中 Ep5000，一致=True，top2_exact_tie=False。
- K11-A/DDPG: 历史选中 Ep5000，统一规则对同9候选选中 Ep5000，一致=True，top2_exact_tie=False。
- K11-A/PPO: 历史选中 Ep5000，统一规则对同9候选选中 Ep5000，一致=True，top2_exact_tie=False。
- K11-A/SAC: 历史选中 Ep5000，统一规则对同9候选选中 Ep5000，一致=True，top2_exact_tie=False。
- K11-A/TD3: 历史选中 Ep4000，统一规则对同9候选选中 Ep4000，一致=True，top2_exact_tie=False。

## 统一指标 SWSE 与原始 reward 关系

- 原奖励：`R_i=0.1*S_i+0.9*(1-L_i/400)`，`L_i=D_i/T_i`（T_i>0）；零服务失败 `T_i=0 -> R_i=0`。
- SWSE 定义：`SWSE=(1/N)Σ_i S_i*(1-0.9*L_i/400)=SR*(1-0.9*L_succ/400)`。对成功任务 `S_i=1` 时 `R_i=1-0.9L_i/400`，故 `S_i*R_i = S_i*(1-0.9L_i/400)`；失败任务 SWSE 贡献为0，但其原始 `R_i=0.9*(1-L_i/400)` 仍计入 `R_avg`（若任务有服务且提前失败）。
- 因此 `R_success_contrib=(1/N)Σ S_i R_i = SWSE`，`R_failure_contrib=(1/N)Σ(1-S_i)R_i`，`R_avg = R_success_contrib + R_failure_contrib`。评估代码在每条成功任务逐条验证 identity 误差 <1e-7，否则报错。
- 固定策略（共享环境）：Min-Latency、Max-Quality-SR、RAGA-SR、RAGA-F1 使用完全相同的任务集/环境/可行集/逐步重选；K10-A 与 K11-A 环境相同，因此每个固定策略只需一份 2498 任务结果，两个实验组共享同一结果。

