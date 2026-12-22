# K10-A / K11-A 6000-Episode 七种 DRL 统一 Checkpoint 重筛选、Val-Seen 完整闭环测试、固定策略补充测试与综合评价分析最终报告

- 生成时间（北京时间）：2026-12-23 00:52:58
- 实验目录：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation`
- 仓库分支：`exp/citynav-mec-fixed50m-topdown`；所有结果仅新增于本实验目录，未修改、覆盖或删除任何历史实验数据。
- 数据规模：每组 7 种 DRL + 4 固定策略；Val-Seen N=2498 任务（24 maps）；Dev-300 N=300 任务；候选检查点严格 Ep≤6000。
- 临时评估器未修改已有训练奖励、状态空间、动作空间或网络架构；本次不进行任何新的 DRL 训练。

## 1. 实验目的、范围与硬性约束

本实验在不重新训练任何 DRL、不修改历史训练奖励/状态/动作/网络的前提下，对 K10-A 与 K11-A 两组状态空间下的七种 DRL 算法（Standard DQN、DDQN、Dueling DQN、PPO、SAC、TD3、DDPG）进行统一候选检查点重新筛选（Episode 1000–6000，共11个候选/算法/组）、Val-Seen 2498 任务完整连续闭环测试，并补充 RAGA-F1 固定策略与固定策略重算指标，最后完成 SWSE、LCSR、奖励分解、Pareto、固定策略随机混合边界、地图簇配对 Bootstrap、7 张图与综合结论。

- **不进行新训练**；不修改原奖励 `R_i=0.1*S_i+0.9*(1-L_i/400)`（`L_i=D_i/T_i`，`T_i=0` 的失败奖励为 0）；不修改状态/动作/网络。
- **不直接选 Ep6000、不用 Val-Seen 反选、不用 SWSE/LCSR/Pareto 等新指标选 checkpoint、不加最低 SR 门槛、不做多套筛选择优汇报**。
- Dev-300 筛选统一规则在评估前固定；C1 只按全精度 Dev-300 平均原始 K10-A reward（300任务，成功+失败）取最大；仅当精确平局时使用预先登记的 tie rule。
- 历史文件只读审计；本次未覆盖历史实验结果；历史结果仅在完整检查点 SHA/任务顺序/环境/奖励/确定性动作/完整任务数审计通过后复用。

## 2. 七种 DRL 算法实现与历史命名审计

历史 K10-A/K11-A 原始 `D_dqn` 实际为 **普通 QNet17 + Double 目标更新 = DDQN**：`stage17d/p9/scripts/updates_p9.py::dqn_target` 用在线网络 `ag["q"]` 选 `a_star`、目标网络 `ag["qt"]` 评估；`train_p9k10.py` / `train_p9k11.py` 调用 `dqn_update_p9`。网络 `nets17.QNet17` 为 `Linear(159,256)-ReLU-Linear(256,256)-ReLU-Linear(256,10)`（109,322 参数，无 Value/Advantage 分支）。因此当前统一命名映射如下：

| 统一名称 | 实验组 | 检查点来源与Episode | 网络/目标值 | 历史名称与处理 |
|---|---|---|---|---|
| DQN (Standard) | K10-A / K11-A | `dqn_comparison/{exp}-DQN/standard/stage_ep.pt`，Ep1000–6000（含5500/6000） | QNet17；Standard target | 新增（上一阶段0→6000训练） |
| DDQN | K10-A / K11-A | 历史 `D_dqn` Ep1000–5000 + EXT7000 Ep5500/6000 | QNet17；Double target | 历史原名称 DQN，经代码与checkpoint审计重命名并入统一 DDQN 槽；权重不重训 |
| Dueling DQN | K10-A / K11-A | `dqn_comparison/{exp}-DQN/dueling/stage_ep.pt`，Ep1000–6000 | DuelingQNet17 (Q=V+A−mean(A))，109,579参数；Standard target（非Double） | 新增（上一阶段0→6000训练） |
| PPO | K10-A / K11-A | 历史 Ep1000–5000 + EXT7000 Ep5500/6000 | 原架构不变；确定性 argmax | 历史实现复用 |
| SAC | K10-A / K11-A | 历史 Ep1000–5000 + EXT7000 Ep5500/6000 | 原架构不变；确定性 argmax | 历史实现复用 |
| TD3 | K10-A / K11-A | 历史 Ep1000–5000 + EXT7000 Ep5500/6000 | 原架构不变；确定性 argmax | 历史实现复用 |
| DDPG | K10-A / K11-A | 历史 Ep1000–5000 + EXT7000 Ep5500/6000 | 原架构不变；确定性 argmax | 历史实现复用 |

- 检查点清单审计：154 个候选（14 DRL策略×11候选），全部 Ep≤6000=True，元数据/结构审计通过 154/154，不同路径 154，不同 SHA256 154，重复 SHA 组 0。
- 历史 DQN 与当前 Standard DQN 网络结构兼容但目标值不同；Dueling checkpoint 与普通 QNet17 参数键不兼容，不会混用；DDQN 具 Double target，Dueling 为 Dueling 结构 + Standard target，不设为 Dueling Double。
- 详见 `ALGORITHM_MAPPING_AND_C1_RULE.md`、`data/checkpoint_inventory.csv`。

## 3. 两组状态空间差异

- **K10-A** 状态为 159 维：Stage17 基础 127 维 + 累计时延/历史SR + 25维预测器特征 + 末5维专家质量 **Macro-F1 (Q_F1)**。
- **K11-A** 状态同为 159 维：相同的前154维，但末5维替换为冻结的专家闭环导航成功率先验 **Q_SR**（from fixed Dev-300 calibration prior）；其他状态/动作/奖励/网络/训练设置保持不变。
- 两组均使用同一冻结 stage14r 专家池、同一环境配置/归一化/部署（10 MEC节点，5专家每类2节点），所有闭环测试使用确定性推理（explore=False），动作空间为10个MEC节点，逐步在可行集中重选。
- 质量向量（顺序 small, medium, ts, tm, large）：
| 专家 | checkpoint SHA(前12) | Q_SR | Q_F1 (dev_macro_f1) |
|---|---|---|---|
| small | 7c6832765686 | 0.463333333333 | 0.613245410368 |
| medium | ed025abc40eb | 0.316666666667 | 0.599473990158 |
| ts | 92f7e9caf135 | 0.603333333333 | 0.645911391410 |
| tm | 2adda2fd88f3 | 0.500000000000 | 0.642129280586 |
| large | 3296183d2426 | 0.553333333333 | 0.639459163678 |

## 4. 奖励函数与训练/测试闭环一致性

- 原奖励公式（未改）：`R_i = 0.1*S_i + 0.9*(1 − L_i/400)`，`L_i = D_i/T_i`（`T_i>0`）；`T_i=0` 的失败任务无有效服务时延，奖励为 0（保留原处理，不做额外门控/重零/累计时延/历史SR分母修改）。
- 闭环测试直接调用历史 `k10_common.K10Reward` 与 `ref_k10a`；每个任务结束时 `K10Reward.components(D,T,S)` 与 `ref_k10a` 一致性校验（误差 ≤1e-12），episode 步奖励和等于 episode 奖励；历史 SR 窗口（空开始、last-100、Beta prior mean 0.5 weight 20）仅用于训练状态特征，不进入动作选择或奖励门控。
- 冒烟复现验证：统一评估器对历史 K10-A DDQN ep4000 与历史 K11-A DDQN ep5000 各前2任务，15个逐任务字段与历史日志 **EXACT MATCH**（0 差异）；详见 `diagnostics/SMOKE_EQUIVALENCE_REPORT.md`。
- SWSE 恒等式逐成功任务验证：`S_i=1` 时 `R_i=1−0.9*L_i/400`，因此 `SWSE=(1/N)Σ S_i(1−0.9L_i/400)=(1/N)Σ S_iR_i`；失败任务 SWSE 贡献为 0 但其 `R_i=0.9(1−L_i/400)` 仍计入 `R_avg`。全部策略重算的最大恒等式误差见下；
  - 全策略 `|SWSE - SR*(1-0.9*L_succ/400)|` 最大 = 7.216e-16；`|R_success_contrib+R_failure_contrib - R_avg|` 最大 = 8.882e-16。

## 5. Dev-300 C1 重筛选与统一筛选规则

- 候选范围：Ep1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000（每算法每组 11 个）。**禁止使用 Ep>6000 的检查点或训练数据参与选择**；本次所有候选均 ≤6000。
- 统一 C1 tie rule（评估前预登记）：主准则 `θ* = argmax J_C1`，`J_C1 = mean_{i=1..300} R_i`（全精度，300任务成功+失败）；精确平局依次比较：更高 SR → 更低成功平均单步时延 L_succ → 更低 candidate episode → 固定算法显示顺序 DQN<DDQN<Dueling DQN<PPO<SAC<TD3<DDPG。历史 K10 代码仅写精确平局取更低 episode，K11 文档写更高SR→更低时延→更低episode；本次在评估前统一；用统一规则对历史同9候选复核，10/10 旧算法选中检查点与历史完全一致，且旧9候选无精确 top2 平局（`data/historical_c1_rule_check.csv`）。
- 历史 Dev-300：旧5算法×2组×9 Ep=90 个任务全部通过严格审计并复用（90/90）；新评估缺失候选 64 个（新 Standard/Dueling 44 个 + 旧5算法 5500/6000 共20个），全部完成且逐任务审计通过（154/154 候选有效）。

| 实验组 | 算法 | 旧C1 Ep | 新C1 Ep | changed | Dev300 avg reward | Dev300 SR | Dev300 L_succ(ms) | Val-Seen模式 |
|---|---|---|---|---|---|---|---|---|
| K10-A | DQN | N/A | 5500 | True | 0.699029909825 | 53.67% | 108.6137 | new_full_val_seen_required |
| K10-A | DDQN | 4000 | 4000 | False | 0.700594661745 | 56.67% | 109.7731 | historical_reuse |
| K10-A | Dueling DQN | N/A | 6000 | True | 0.690192628011 | 53.33% | 115.1342 | new_full_val_seen_required |
| K10-A | PPO | 5000 | 5500 | True | 0.665012694930 | 54.00% | 126.4870 | new_full_val_seen_required |
| K10-A | SAC | 5000 | 6000 | True | 0.716338031808 | 45.67% | 97.9488 | new_full_val_seen_required |
| K10-A | TD3 | 3000 | 6000 | True | 0.686909837804 | 38.67% | 109.4507 | new_full_val_seen_required |
| K10-A | DDPG | 1500 | 6000 | True | 0.712243669658 | 54.33% | 105.0997 | new_full_val_seen_required |
| K11-A | DQN | N/A | 5500 | True | 0.695048062797 | 52.67% | 112.7231 | new_full_val_seen_required |
| K11-A | DDQN | 5000 | 5000 | False | 0.694524953683 | 53.00% | 113.7575 | historical_reuse |
| K11-A | Dueling DQN | N/A | 6000 | True | 0.691055257471 | 54.00% | 112.9521 | new_full_val_seen_required |
| K11-A | PPO | 5000 | 6000 | True | 0.690669217948 | 55.33% | 114.5070 | new_full_val_seen_required |
| K11-A | SAC | 5000 | 5000 | False | 0.716207737636 | 42.67% | 98.2676 | historical_reuse |
| K11-A | TD3 | 4000 | 5500 | True | 0.691070164945 | 42.33% | 112.4295 | new_full_val_seen_required |
| K11-A | DDPG | 5000 | 5000 | False | 0.705688417437 | 52.00% | 107.9008 | historical_reuse |

## 6. 历史结果复用审计（只读）

- 检查点清单：154/154 通过结构/元数据/SHA 审计，0 重复 SHA；全部候选路径唯一。
- 历史 Dev-300 可复用：90/90（全部严格通过：完整300行、任务顺序/ID/map一致、检查点 SHA/路径匹配、run_meta 的 manifest/task_ids/seed42/reward常量(0.1/0.9/400/λhist=0/γ=1)/n_tasks=300/无smoke截断、逐任务奖励/时延/历史SR校验通过）。
- 历史 DRL Val-Seen 审计：10 个旧C1任务（每任务2498连续）全部行级审计通过；资格为“仅当新 C1 选中检查点 Ep 与 SHA 完全一致才复用”；不一致则完整重跑新选中检查点。
- 历史固定策略复用：Min-Latency, Max-Quality-SR, RAGA-SR 全部审计通过（共享同一环境/任务）；{'min_latency': True, 'max_quality_sr': True, 'raga_sr': True}。
- 历史 Val-Seen 复用决策结果（基于新 C1）：新 C1 与旧 C1 相同且 SHA 一致的历史旧5算法任务被复用；其余新选中检查点完整重跑 2498 连续任务（绝不分片）。新算法 Standard/Dueling 4 个策略均新跑完整 2498；RAGA-F1 新跑完整 2498。
- 关键历史约束：Min-Latency 历史上 K6-B 分片日志经 K7-D 非分片等价复评与 K7-D-SR 验证后复用（见历史 source_metadata；本次再次逐任务验证 2498 完整顺序与奖励恒等式）；Max-Quality-SR 为 K7-D-SR 修正后的纯 hash 随机并列版本（无额外时延 tie-break）；RAGA-SR 为原始 K11-A-EXT 连续评估。
- 未修改任何历史文件；`data/historical_dev300_metrics.csv`、`data/historical_valseen_audit.csv`、`HISTORICAL_REUSE_AUDIT.md` 记录逐文件审计。

## 7. 14 个选中检查点与 Val-Seen 完整闭环执行

- 每个选中 DRL 检查点为一个独立完整 job：严格按 Val-Seen manifest 顺序从任务 0 连续跑至 2498（每任务独立逐步重选 MEC，不固定每任务 MEC，不将单策略拆成多片区再合并）；每个任务 journal fsync；确定性动作选择（无探索噪声）；历史 SR 窗口独立且仅作状态输入。
- 历史复用与重跑统计：详见 `data/c1_selected_checkpoints.csv` 和 `data/all_strategy_val_seen_metrics.csv`；历史旧 DRL Val-Seen 复用数 = 4，新跑 DRL Val-Seen 策略数 = 10（每组7个合计14）。
- 固定策略共享：K10-A 与 K11-A 固定策略环境相同，四个固定策略各一份 2498 任务数据被两个实验组共享（Min-Latency/Max-Quality-SR/RAGA-SR 历史复用；RAGA-F1 新完整2498）。
- 逐策略每任务 2498 行对齐审计：`data/task_alignment_audit.csv`，全部 18 个数据集（14 DRL + 4 fixed）任务集合/顺序/manifest 完全一致，无缺失/重复（详见第 15 节）。

## 8. 四种固定策略实现与质量来源/泄露风险

- **Min-Latency**：每步在可行 MEC 中 `argmin d_coll_ms`，并列取首个可行候选；无状态/历史/任务级固定。
- **Max-Quality-SR**：每步在可行 MEC 中 `argmax Q_SR`（原始0–1概率），等质量并列使用纯 `sha256(seed|task_id|decision_step)` 均匀随机 tie，无额外时延 tie-break（修正后历史版本）。
- **RAGA-SR**：`U=0.1*Q_SR+0.9*(1−d_coll_ms/400)`，原始 Q_SR、原始 d_coll_ms，固定400ms分母，不做 min-max，逐步在可行集 argmax，精确并列取首个可行候选。
- **RAGA-F1**：与 RAGA-SR 除质量向量替换为原始 `Q_F1=dev_macro_f1` 外公式完全一致；Q_F1 直接读取原冻结 pool config `expert_pool_stage14r.json` 的精确 JSON double 值（不手填、不跨专家 min-max、不归一化）：small=0.613245410368, medium=0.599473990158, ts=0.645911391410, tm=0.642129280586, large=0.639459163678。
- **来源与泄露风险**：Q_SR 为固定 Dev-300（300任务）训练侧校准先验，与 Stage14 训练池 294/300 重叠、内部 dev 6/300，不是独立外部验证（历史已披露）；Q_F1 来自 Stage14 Train-Seen 内部 2% held-out Dev（`make_dev_split(seed=42)`，370 episodes/25,089 states，`STAGE14_DATA_AUDIT.md`），不含 Val-Seen/Val-Unseen/Test 标签；两者均不使用 Val-Seen 结果，但均与原专家训练流程/分布接近，存在训练分布接近性限制，详见 `QUALITY_PROVENANCE.md`。
- 历史 RAGA-SR 计算使用 `k11_common.load_expert_quality_tables()` 的 float32 质量表（与原实现一致）；RAGA-F1 使用原 JSON 精确 double；两者 Q_SR 与 Q_F1 的表/原值差均 ≤~1.8e-8（`data/quality_provenance.json`），本次 RAGA-F1 以精确原值为准并重启完整任务。
- Weighted05 不进入主图/主表，不新增测试，不删除历史。

固定策略重算指标（所有指标从原始逐任务行重算，N=2498）：
| 固定策略 | 来源 | R_avg | SR | L_succ(ms) | C_succ(ms) | SWSE | SWSE×100 | LCSR@120 |
|---|---|---|---|---|---|---|---|---|
| Min-Latency | 历史复用 | 0.745031 | 48.24% | 91.0314 | 4265.802 | 0.383583 | 38.3583 | 43.71% |
| Max-Quality-SR | 历史复用 | 0.567215 | 58.33% | 171.9898 | 8887.207 | 0.357556 | 35.7556 | 7.21% |
| RAGA-SR | 历史复用 | 0.744879 | 49.04% | 91.0677 | 4256.592 | 0.389910 | 38.9910 | 44.44% |
| RAGA-F1 | 新跑完整2498 | 0.745129 | 48.44% | 90.9917 | 4266.670 | 0.385218 | 38.5218 | 43.92% |

## 9. Val-Seen 基础指标（每组 11 策略）

所有分母均为 N=2498（成功+失败）；SR = N_succ/N；L_succ = 成功任务平均单步时延（先每任务 D_i/T_i 再对成功任务等权平均，非服务步池化）；C_succ = 成功任务平均累计时延。

### K10-A
| 策略 | 类型 | R_avg | SR | N_succ/N_fail | L_succ(ms) | C_succ(ms) | SWSE | SWSE×100 | LCSR@120 |
|---|---|---|---|---|---|---|---|---|---|
| DQN | drl | 0.682620 | 51.72% | 1292/1206 | 115.2853 | 5785.630 | 0.383053 | 38.3053 | 34.55% |
| DDQN | drl | 0.681759 | 50.96% | 1273/1225 | 118.2345 | 5531.294 | 0.374038 | 37.4038 | 30.50% |
| Dueling DQN | drl | 0.684801 | 52.44% | 1310/1188 | 116.1958 | 5825.361 | 0.387315 | 38.7315 | 33.19% |
| PPO | drl | 0.655586 | 50.12% | 1252/1246 | 126.8729 | 6181.064 | 0.358126 | 35.8126 | 24.50% |
| SAC | drl | 0.706578 | 42.11% | 1052/1446 | 102.4192 | 4063.992 | 0.324089 | 32.4089 | 33.63% |
| TD3 | drl | 0.680233 | 38.75% | 968/1530 | 114.4688 | 3928.723 | 0.287705 | 28.7705 | 24.26% |
| DDPG | drl | 0.708983 | 50.68% | 1266/1232 | 105.7879 | 5237.310 | 0.386174 | 38.6174 | 38.91% |
| Min-Latency | fixed | 0.745031 | 48.24% | 1205/1293 | 91.0314 | 4265.802 | 0.383583 | 38.3583 | 43.71% |
| Max-Quality-SR | fixed | 0.567215 | 58.33% | 1457/1041 | 171.9898 | 8887.207 | 0.357556 | 35.7556 | 7.21% |
| RAGA-SR | fixed | 0.744879 | 49.04% | 1225/1273 | 91.0677 | 4256.592 | 0.389910 | 38.9910 | 44.44% |
| RAGA-F1 | fixed | 0.745129 | 48.44% | 1210/1288 | 90.9917 | 4266.670 | 0.385218 | 38.5218 | 43.92% |

### K11-A
| 策略 | 类型 | R_avg | SR | N_succ/N_fail | L_succ(ms) | C_succ(ms) | SWSE | SWSE×100 | LCSR@120 |
|---|---|---|---|---|---|---|---|---|---|
| DQN | drl | 0.689833 | 53.72% | 1342/1156 | 115.3194 | 5875.739 | 0.397836 | 39.7836 | 34.19% |
| DDQN | drl | 0.690177 | 51.64% | 1290/1208 | 113.9214 | 5506.287 | 0.384044 | 38.4044 | 35.71% |
| Dueling DQN | drl | 0.686028 | 53.52% | 1337/1161 | 114.6489 | 5768.599 | 0.397161 | 39.7161 | 35.43% |
| PPO | drl | 0.689099 | 54.24% | 1355/1143 | 116.7625 | 5883.610 | 0.399928 | 39.9928 | 33.79% |
| SAC | drl | 0.713284 | 42.83% | 1070/1428 | 102.1031 | 4160.710 | 0.329939 | 32.9939 | 34.95% |
| TD3 | drl | 0.677462 | 39.75% | 993/1505 | 116.7217 | 4176.509 | 0.293120 | 29.3120 | 23.18% |
| DDPG | drl | 0.700394 | 51.40% | 1284/1214 | 111.1944 | 5339.042 | 0.385412 | 38.5412 | 36.91% |
| Min-Latency | fixed | 0.745031 | 48.24% | 1205/1293 | 91.0314 | 4265.802 | 0.383583 | 38.3583 | 43.71% |
| Max-Quality-SR | fixed | 0.567215 | 58.33% | 1457/1041 | 171.9898 | 8887.207 | 0.357556 | 35.7556 | 7.21% |
| RAGA-SR | fixed | 0.744879 | 49.04% | 1225/1273 | 91.0677 | 4256.592 | 0.389910 | 38.9910 | 44.44% |
| RAGA-F1 | fixed | 0.745129 | 48.44% | 1210/1288 | 90.9917 | 4266.670 | 0.385218 | 38.5218 | 43.92% |

## 10. SWSE 与排名

- SWSE 定义：`(1/N)Σ_i S_i*(1−0.9*L_i/400) = SR*(1−0.9*L_succ/400) = (1/N)Σ S_i R_i`；原始值范围[0,1]，报告同时给 ×100。失败任务 SWSE 贡献0。SWSE 仅作分析/评价，**不用于 checkpoint C1 选择**。
- 成功任务上 SWSE 与原始奖励贡献恒等；它与 `R_avg` 的差别来自失败任务的原始奖励仍被计入 `R_avg`。
### K10-A SWSE 排名（11策略）
| 排名 | 策略 | 类型 | SWSE | SWSE×100 | SR | L_succ(ms) | LCSR@120 |
|---|---|---|---|---|---|---|---|
| 1 | RAGA-SR | fixed | 0.389910 | 38.9910 | 49.04% | 91.0677 | 44.44% |
| 2 | Dueling DQN | drl | 0.387315 | 38.7315 | 52.44% | 116.1958 | 33.19% |
| 3 | DDPG | drl | 0.386174 | 38.6174 | 50.68% | 105.7879 | 38.91% |
| 4 | RAGA-F1 | fixed | 0.385218 | 38.5218 | 48.44% | 90.9917 | 43.92% |
| 5 | Min-Latency | fixed | 0.383583 | 38.3583 | 48.24% | 91.0314 | 43.71% |
| 6 | DQN | drl | 0.383053 | 38.3053 | 51.72% | 115.2853 | 34.55% |
| 7 | DDQN | drl | 0.374038 | 37.4038 | 50.96% | 118.2345 | 30.50% |
| 8 | PPO | drl | 0.358126 | 35.8126 | 50.12% | 126.8729 | 24.50% |
| 9 | Max-Quality-SR | fixed | 0.357556 | 35.7556 | 58.33% | 171.9898 | 7.21% |
| 10 | SAC | drl | 0.324089 | 32.4089 | 42.11% | 102.4192 | 33.63% |
| 11 | TD3 | drl | 0.287705 | 28.7705 | 38.75% | 114.4688 | 24.26% |
- 该组 SWSE 最高 DRL：**Dueling DQN**（SWSE=0.387315）；最高固定策略：**RAGA-SR**（SWSE=0.389910）；gap=-0.002595。

### K11-A SWSE 排名（11策略）
| 排名 | 策略 | 类型 | SWSE | SWSE×100 | SR | L_succ(ms) | LCSR@120 |
|---|---|---|---|---|---|---|---|
| 1 | PPO | drl | 0.399928 | 39.9928 | 54.24% | 116.7625 | 33.79% |
| 2 | DQN | drl | 0.397836 | 39.7836 | 53.72% | 115.3194 | 34.19% |
| 3 | Dueling DQN | drl | 0.397161 | 39.7161 | 53.52% | 114.6489 | 35.43% |
| 4 | RAGA-SR | fixed | 0.389910 | 38.9910 | 49.04% | 91.0677 | 44.44% |
| 5 | DDPG | drl | 0.385412 | 38.5412 | 51.40% | 111.1944 | 36.91% |
| 6 | RAGA-F1 | fixed | 0.385218 | 38.5218 | 48.44% | 90.9917 | 43.92% |
| 7 | DDQN | drl | 0.384044 | 38.4044 | 51.64% | 113.9214 | 35.71% |
| 8 | Min-Latency | fixed | 0.383583 | 38.3583 | 48.24% | 91.0314 | 43.71% |
| 9 | Max-Quality-SR | fixed | 0.357556 | 35.7556 | 58.33% | 171.9898 | 7.21% |
| 10 | SAC | drl | 0.329939 | 32.9939 | 42.83% | 102.1031 | 34.95% |
| 11 | TD3 | drl | 0.293120 | 29.3120 | 39.75% | 116.7217 | 23.18% |
- 该组 SWSE 最高 DRL：**PPO**（SWSE=0.399928）；最高固定策略：**RAGA-SR**（SWSE=0.389910）；gap=+0.010018。

## 11. LCSR@120ms 与阈值敏感性

- `LCSR(τ)=(1/N)Σ_i S_i*I(L_i≤τ)`，分母始终 N=2498；`L_i` 为每任务平均单步服务时延；120ms 为预设分析预算，不是环境硬约束（原环境单步 deadline d_max=400ms）。
- 报告阈值 80,90,100,110,120,130,140,150,160,180,200,250,300,350,400ms，另保存 0–400ms 步长1ms 完整曲线（`plots/source/fig3_lcsr_curves.csv`、图3）。
### K10-A 选定阈值 LCSR(%)
| 策略 | @80ms | @100ms | @120ms | @150ms | @200ms | @300ms | @400ms |
|---|---|---|---|---|---|---|---|
| DQN | 4.28% | 19.30% | 34.55% | 46.00% | 50.00% | 51.60% | 51.72% |
| DDQN | 1.88% | 12.93% | 30.50% | 44.96% | 50.40% | 50.92% | 50.96% |
| Dueling DQN | 2.56% | 15.97% | 33.19% | 46.96% | 51.68% | 52.40% | 52.44% |
| PPO | 2.48% | 13.09% | 24.50% | 37.67% | 48.32% | 50.12% | 50.12% |
| SAC | 6.08% | 22.34% | 33.63% | 40.43% | 41.99% | 42.11% | 42.11% |
| TD3 | 5.00% | 14.21% | 24.26% | 33.51% | 38.35% | 38.75% | 38.75% |
| DDPG | 6.65% | 23.58% | 38.91% | 47.76% | 50.28% | 50.68% | 50.68% |
| Min-Latency | 15.89% | 37.15% | 43.71% | 47.16% | 48.24% | 48.24% | 48.24% |
| Max-Quality-SR | 0.12% | 1.88% | 7.21% | 17.93% | 43.03% | 58.33% | 58.33% |
| RAGA-SR | 15.93% | 37.99% | 44.44% | 47.96% | 49.04% | 49.04% | 49.04% |
| RAGA-F1 | 15.97% | 37.31% | 43.92% | 47.36% | 48.44% | 48.44% | 48.44% |

### K11-A 选定阈值 LCSR(%)
| 策略 | @80ms | @100ms | @120ms | @150ms | @200ms | @300ms | @400ms |
|---|---|---|---|---|---|---|---|
| DQN | 3.12% | 16.37% | 34.19% | 47.84% | 53.08% | 53.72% | 53.72% |
| DDQN | 3.80% | 18.49% | 35.71% | 46.20% | 50.52% | 51.60% | 51.64% |
| Dueling DQN | 3.08% | 18.45% | 35.43% | 48.20% | 52.64% | 53.52% | 53.52% |
| PPO | 4.52% | 18.29% | 33.79% | 47.20% | 52.68% | 54.24% | 54.24% |
| SAC | 6.29% | 23.30% | 34.95% | 40.95% | 42.79% | 42.83% | 42.83% |
| TD3 | 4.80% | 14.21% | 23.18% | 32.95% | 39.39% | 39.75% | 39.75% |
| DDPG | 6.08% | 22.62% | 36.91% | 45.56% | 50.04% | 51.40% | 51.40% |
| Min-Latency | 15.89% | 37.15% | 43.71% | 47.16% | 48.24% | 48.24% | 48.24% |
| Max-Quality-SR | 0.12% | 1.88% | 7.21% | 17.93% | 43.03% | 58.33% | 58.33% |
| RAGA-SR | 15.93% | 37.99% | 44.44% | 47.96% | 49.04% | 49.04% | 49.04% |
| RAGA-F1 | 15.97% | 37.31% | 43.92% | 47.36% | 48.44% | 48.44% | 48.44% |

## 12. 奖励贡献分解与失败奖励分析

- 定义：`R_success_contrib=(1/N)Σ S_i R_i`（等于 SWSE）；`R_failure_contrib=(1/N)Σ(1−S_i)R_i`；`R_avg=R_success_contrib+R_failure_contrib`。同时报告成功/失败条件平均奖励、失败任务平均时延（仅有服务失败，T>0）、成功/失败平均决策步数、失败奖励占比。
- 需要关注：失败任务若有有效服务且平均时延较低，其原始奖励 `0.9*(1−L/400)` 可正；即使任务最终失败（如 premature_stop），也计入 `R_avg` 但不计入 SWSE。
### K10-A
| 策略 | R_avg | R_success_contrib(=SWSE) | R_failure_contrib | 失败奖励占比 | 成功条件R | 失败条件R | 失败L(ms,T>0) | 成功步数 | 失败步数 |
|---|---|---|---|---|---|---|---|---|---|
| DQN | 0.682620 | 0.383053 | 0.299567 | 0.4388 | 0.7406 | 0.6205 | 124.22 | 48.9 | 105.0 |
| DDQN | 0.681759 | 0.374038 | 0.307721 | 0.4514 | 0.7340 | 0.6275 | 121.11 | 46.1 | 95.0 |
| Dueling DQN | 0.684801 | 0.387315 | 0.297486 | 0.4344 | 0.7386 | 0.6255 | 121.99 | 49.5 | 107.7 |
| PPO | 0.655586 | 0.358126 | 0.297460 | 0.4537 | 0.7145 | 0.5964 | 134.95 | 47.7 | 104.8 |
| SAC | 0.706578 | 0.324089 | 0.382489 | 0.5413 | 0.7696 | 0.6608 | 106.33 | 39.2 | 72.2 |
| TD3 | 0.680233 | 0.287705 | 0.392528 | 0.5770 | 0.7424 | 0.6409 | 115.17 | 34.7 | 65.4 |
| DDPG | 0.708983 | 0.386174 | 0.322808 | 0.4553 | 0.7620 | 0.6545 | 109.10 | 48.6 | 102.7 |
| Min-Latency | 0.745031 | 0.383583 | 0.361448 | 0.4851 | 0.7952 | 0.6983 | 89.65 | 46.2 | 91.5 |
| Max-Quality-SR | 0.567215 | 0.357556 | 0.209659 | 0.3696 | 0.6130 | 0.5031 | 176.40 | 50.5 | 114.2 |
| RAGA-SR | 0.744879 | 0.389910 | 0.354970 | 0.4765 | 0.7951 | 0.6966 | 90.42 | 46.2 | 94.2 |
| RAGA-F1 | 0.745129 | 0.385218 | 0.359911 | 0.4830 | 0.7953 | 0.6980 | 89.77 | 46.2 | 92.0 |

### K11-A
| 策略 | R_avg | R_success_contrib(=SWSE) | R_failure_contrib | 失败奖励占比 | 成功条件R | 失败条件R | 失败L(ms,T>0) | 成功步数 | 失败步数 |
|---|---|---|---|---|---|---|---|---|---|
| DQN | 0.689833 | 0.397836 | 0.291998 | 0.4233 | 0.7405 | 0.6310 | 119.57 | 49.9 | 108.4 |
| DDQN | 0.690177 | 0.384044 | 0.306132 | 0.4436 | 0.7437 | 0.6330 | 118.65 | 47.5 | 102.7 |
| Dueling DQN | 0.686028 | 0.397161 | 0.288867 | 0.4211 | 0.7420 | 0.6215 | 123.77 | 49.4 | 107.2 |
| PPO | 0.689099 | 0.399928 | 0.289171 | 0.4196 | 0.7373 | 0.6320 | 119.12 | 49.8 | 110.7 |
| SAC | 0.713284 | 0.329939 | 0.383346 | 0.5374 | 0.7703 | 0.6706 | 101.96 | 40.3 | 71.6 |
| TD3 | 0.677462 | 0.293120 | 0.384342 | 0.5673 | 0.7374 | 0.6379 | 116.48 | 36.1 | 69.0 |
| DDPG | 0.700394 | 0.385412 | 0.314982 | 0.4497 | 0.7498 | 0.6481 | 111.94 | 47.4 | 99.5 |
| Min-Latency | 0.745031 | 0.383583 | 0.361448 | 0.4851 | 0.7952 | 0.6983 | 89.65 | 46.2 | 91.5 |
| Max-Quality-SR | 0.567215 | 0.357556 | 0.209659 | 0.3696 | 0.6130 | 0.5031 | 176.40 | 50.5 | 114.2 |
| RAGA-SR | 0.744879 | 0.389910 | 0.354970 | 0.4765 | 0.7951 | 0.6966 | 90.42 | 46.2 | 94.2 |
| RAGA-F1 | 0.745129 | 0.385218 | 0.359911 | 0.4830 | 0.7953 | 0.6980 | 89.77 | 46.2 | 92.0 |

- 结论性观察（由数据直接得出）：高 `R_avg` 不一定等于高 SR/SWSE；若某策略失败奖励贡献/占比偏高且 SR 偏低，则其高原始奖励部分来自低时延失败；SWSE 排名与 R_avg 排名差异即反映此效应。
## 13. Pareto 双目标分析

- 每个实验组内对 11 策略（7 DRL + 4 固定）在双目标（最大化 SR%，最小化 L_succ ms）上计算非支配/被支配关系。
### K10-A Pareto
| 策略 | 类型 | SR | L_succ(ms) | R_avg | SWSE | 非支配 | 支配数 | 被谁支配 |
|---|---|---|---|---|---|---|---|---|
| Max-Quality-SR | fixed | 5832.67% | 171.9898 | 0.567215 | 0.357556 | True | 0 | - |
| Dueling DQN | drl | 5244.20% | 116.1958 | 0.684801 | 0.387315 | True | 2 | - |
| DQN | drl | 5172.14% | 115.2853 | 0.682620 | 0.383053 | True | 2 | - |
| DDQN | drl | 5096.08% | 118.2345 | 0.681759 | 0.374038 | False | 1 | dqn;dueling_dqn |
| DDPG | drl | 5068.05% | 105.7879 | 0.708983 | 0.386174 | True | 2 | - |
| PPO | drl | 5012.01% | 126.8729 | 0.655586 | 0.358126 | False | 0 | dqn;ddqn;dueling_dqn;ddpg |
| RAGA-SR | fixed | 4903.92% | 91.0677 | 0.744879 | 0.389910 | True | 2 | - |
| RAGA-F1 | fixed | 4843.88% | 90.9917 | 0.745129 | 0.385218 | True | 3 | - |
| Min-Latency | fixed | 4823.86% | 91.0314 | 0.745031 | 0.383583 | False | 2 | raga_f1 |
| SAC | drl | 4211.37% | 102.4192 | 0.706578 | 0.324089 | False | 1 | min_latency;raga_sr;raga_f1 |
| TD3 | drl | 3875.10% | 114.4688 | 0.680233 | 0.287705 | False | 0 | sac;ddpg;min_latency;raga_sr;raga_f1 |

### K11-A Pareto
| 策略 | 类型 | SR | L_succ(ms) | R_avg | SWSE | 非支配 | 支配数 | 被谁支配 |
|---|---|---|---|---|---|---|---|---|
| Max-Quality-SR | fixed | 5832.67% | 171.9898 | 0.567215 | 0.357556 | True | 0 | - |
| PPO | drl | 5424.34% | 116.7625 | 0.689099 | 0.399928 | True | 0 | - |
| DQN | drl | 5372.30% | 115.3194 | 0.689833 | 0.397836 | True | 1 | - |
| Dueling DQN | drl | 5352.28% | 114.6489 | 0.686028 | 0.397161 | True | 1 | - |
| DDQN | drl | 5164.13% | 113.9214 | 0.690177 | 0.384044 | True | 1 | - |
| DDPG | drl | 5140.11% | 111.1944 | 0.700394 | 0.385412 | True | 1 | - |
| RAGA-SR | fixed | 4903.92% | 91.0677 | 0.744879 | 0.389910 | True | 2 | - |
| RAGA-F1 | fixed | 4843.88% | 90.9917 | 0.745129 | 0.385218 | True | 3 | - |
| Min-Latency | fixed | 4823.86% | 91.0314 | 0.745031 | 0.383583 | False | 2 | raga_f1 |
| SAC | drl | 4283.43% | 102.1031 | 0.713284 | 0.329939 | False | 1 | min_latency;raga_sr;raga_f1 |
| TD3 | drl | 3975.18% | 116.7217 | 0.677462 | 0.293120 | False | 0 | dqn;ddqn;dueling_dqn;sac;ddpg;min_latency;raga_sr;raga_f1 |

## 14. 固定策略随机混合参考边界与 DRL 权衡

- 4 个固定策略的按任务随机混合（每任务按权重 w_j 选择固定策略 j，Σw_j=1, w_j≥0）：`p_mix=Σ w_j SR_j`；`L_mix=Σ(w_j SR_j L_succ,j)/p_mix`。我们等价在所有 w 单纯形（即固定点 `(SR_j, SR_j*L_j)` 的凸包下边界）上求：① 相同 SR 下最小 L_succ；② 相同 L_succ 预算下最大 SR。超出固定策略可达到 SR 范围或低于固定边界最低时延的标记 out_of_range/infeasible，**不做外推**。
- 固定混合下凸包顶点/点：[('min_latency', 0.482386, 91.0314), ('raga_f1', 0.484388, 90.9917), ('raga_sr', 0.490392, 91.0677), ('max_quality_sr', 0.583267, 171.9898)]；固定SR范围 [0.482386, 0.583267]。
- 该参考边界只作补充对照，不参与 checkpoint 选择、不影响任何正式指标或结论排名。
### K10-A DRL vs 固定混合边界
| DRL | 等SR可行 | 固定混合等SR最小L(ms) | DRL时延节省(ms) | 等时延可行 | 固定混合等预算最大SR% | DRL SR增益(pp) | 等SR说明 | 等时延说明 |
|---|---|---|---|---|---|---|---|---|
| DQN | True | 117.422 | 2.137 | True | 51.493 | 0.228 | feasible_fixed_mixture_equal_SR | feasible_fixed_mixture_equal_latency_budget |
| DDQN | True | 110.230 | -8.004 | True | 51.809 | -0.848 | feasible_fixed_mixture_equal_SR | feasible_fixed_mixture_equal_latency_budget |
| Dueling DQN | True | 124.043 | 7.847 | True | 51.590 | 0.852 | feasible_fixed_mixture_equal_SR | feasible_fixed_mixture_equal_latency_budget |
| PPO | True | 102.027 | -24.846 | True | 52.756 | -2.636 | feasible_fixed_mixture_equal_SR | feasible_fixed_mixture_equal_latency_budget |
| SAC | False | N/A | N/A | True | 50.160 | -8.046 | out_of_range: DRL SR outside fixed-mixture achievable [min SR, max SR]; no extrapolation | feasible_fixed_mixture_equal_latency_budget |
| TD3 | False | N/A | N/A | True | 51.406 | -12.655 | out_of_range: DRL SR outside fixed-mixture achievable [min SR, max SR]; no extrapolation | feasible_fixed_mixture_equal_latency_budget |
| DDPG | True | 107.526 | 1.738 | True | 50.502 | 0.179 | feasible_fixed_mixture_equal_SR | feasible_fixed_mixture_equal_latency_budget |

### K11-A DRL vs 固定混合边界
| DRL | 等SR可行 | 固定混合等SR最小L(ms) | DRL时延节省(ms) | 等时延可行 | 固定混合等预算最大SR% | DRL SR增益(pp) | 等SR说明 | 等时延说明 |
|---|---|---|---|---|---|---|---|---|
| DQN | True | 135.375 | 20.055 | True | 51.497 | 2.226 | feasible_fixed_mixture_equal_SR | feasible_fixed_mixture_equal_latency_budget |
| DDQN | True | 116.675 | 2.754 | True | 51.348 | 0.293 | feasible_fixed_mixture_equal_SR | feasible_fixed_mixture_equal_latency_budget |
| Dueling DQN | True | 133.640 | 18.991 | True | 51.425 | 2.097 | feasible_fixed_mixture_equal_SR | feasible_fixed_mixture_equal_latency_budget |
| PPO | True | 139.825 | 23.063 | True | 51.651 | 2.593 | feasible_fixed_mixture_equal_SR | feasible_fixed_mixture_equal_latency_budget |
| SAC | False | N/A | N/A | True | 50.128 | -7.293 | out_of_range: DRL SR outside fixed-mixture achievable [min SR, max SR]; no extrapolation | feasible_fixed_mixture_equal_latency_budget |
| TD3 | False | N/A | N/A | True | 51.646 | -11.894 | out_of_range: DRL SR outside fixed-mixture achievable [min SR, max SR]; no extrapolation | feasible_fixed_mixture_equal_latency_budget |
| DDPG | True | 114.420 | 3.225 | True | 51.061 | 0.340 | feasible_fixed_mixture_equal_SR | feasible_fixed_mixture_equal_latency_budget |

## 15. 统计可靠性：地图簇配对 Bootstrap（10000次）

- 方法：按 `map_id` 聚类（24 个唯一地图），有放回均匀重采样地图簇，同一重采样地图/任务集合在全部策略间共享（配对）；10,000 次重复，固定 seed=20261222。所有指标从重采样后的逐任务原始行重新计算，分母为当次样本任务数（LCSR@120 与 SWSE 分母随重采样任务数变化，原始全量指标分母固定2498）。95% CI 为 percentile CI。
- 多重比较校正：在每个 (比较范围, 指标) 家族内做 Holm-Bonferroni 与 Benjamini-Hochberg 校正；`significant_holm_0.05` 需同时满足 Holm 校正 p<0.05 且 95% CI 不含0。Bootstrap 双侧 p 为粗略尾部概率（最小分辨率1e-4），结论以 CI+校正为主。
- 聚焦比较包括：每组 best-SWSE DRL vs 4 个固定策略；同算法 K10-A−K11-A；RAGA-F1−RAGA-SR；每组 SWSE 前三 DRL 两两差异。完整所有组内两两比较与跨组比较见 `data/bootstrap_pairwise_all.csv`，聚焦表 `data/bootstrap_focus.csv`，点估计/CI `data/bootstrap_summary.csv`。
- **限制**：每个算法/实验仅一个训练 seed；Bootstrap 仅反映 Val-Seen 任务抽样不确定性（地图簇层面），不反映训练随机初始化/seed 间方差；固定策略共享同一批次任务；DRL 确定性动作选择，未含动作采样不确定性；结论不可过度外推为总体训练稳定性。

### 关键聚焦比较（SWSE/SR/LCSR@120/L_succ 的差值 A−B，95% CI，Holm p）
| 类别 | 实验 | A | B | 指标 | diff A−B | 95%CI | p_boot | p_holm | CI不含0 | Holm显著 |
|---|---|---|---|---|---|---|---|---|---|---|
| K10-A_best_SWSE_DRL_vs_fixed | K10-A | Dueling DQN | Min-Latency | swse | 0.003732 | [-0.011954, 0.020923] | 0.64260 | 1.00000 | False | False |
| K10-A_best_SWSE_DRL_vs_fixed | K10-A | Dueling DQN | Min-Latency | sr | 0.042034 | [0.023458, 0.062662] | 0.00000 | 0.00000 | True | True |
| K10-A_best_SWSE_DRL_vs_fixed | K10-A | Dueling DQN | Min-Latency | lcsr_120 | -0.105284 | [-0.137514, -0.063181] | 0.00000 | 0.00000 | True | True |
| K10-A_best_SWSE_DRL_vs_fixed | K10-A | Dueling DQN | Min-Latency | l_succ_ms | 25.164317 | [22.024573, 28.582832] | 0.00000 | 0.00000 | True | True |
| K10-A_best_SWSE_DRL_vs_fixed | K10-A | Dueling DQN | Max-Quality-SR | swse | 0.029759 | [0.015993, 0.040895] | 0.00040 | 0.01560 | True | True |
| K10-A_best_SWSE_DRL_vs_fixed | K10-A | Dueling DQN | Max-Quality-SR | sr | -0.058847 | [-0.075605, -0.044604] | 0.00000 | 0.00000 | True | True |
| K10-A_best_SWSE_DRL_vs_fixed | K10-A | Dueling DQN | Max-Quality-SR | lcsr_120 | 0.259808 | [0.220056, 0.299803] | 0.00000 | 0.00000 | True | True |
| K10-A_best_SWSE_DRL_vs_fixed | K10-A | Dueling DQN | Max-Quality-SR | l_succ_ms | -55.794076 | [-63.783952, -46.329251] | 0.00000 | 0.00000 | True | True |
| K10-A_best_SWSE_DRL_vs_fixed | K10-A | Dueling DQN | RAGA-SR | swse | -0.002595 | [-0.017699, 0.011767] | 0.72820 | 1.00000 | False | False |
| K10-A_best_SWSE_DRL_vs_fixed | K10-A | Dueling DQN | RAGA-SR | sr | 0.034027 | [0.016553, 0.050452] | 0.00020 | 0.00560 | True | True |
| K10-A_best_SWSE_DRL_vs_fixed | K10-A | Dueling DQN | RAGA-SR | lcsr_120 | -0.112490 | [-0.140780, -0.076720] | 0.00000 | 0.00000 | True | True |
| K10-A_best_SWSE_DRL_vs_fixed | K10-A | Dueling DQN | RAGA-SR | l_succ_ms | 25.128083 | [22.006949, 28.536495] | 0.00000 | 0.00000 | True | True |
| K10-A_best_SWSE_DRL_vs_fixed | K10-A | Dueling DQN | RAGA-F1 | swse | 0.002097 | [-0.013538, 0.019048] | 0.80520 | 1.00000 | False | False |
| K10-A_best_SWSE_DRL_vs_fixed | K10-A | Dueling DQN | RAGA-F1 | sr | 0.040032 | [0.021661, 0.060083] | 0.00000 | 0.00000 | True | True |
| K10-A_best_SWSE_DRL_vs_fixed | K10-A | Dueling DQN | RAGA-F1 | lcsr_120 | -0.107286 | [-0.139300, -0.066277] | 0.00000 | 0.00000 | True | True |
| K10-A_best_SWSE_DRL_vs_fixed | K10-A | Dueling DQN | RAGA-F1 | l_succ_ms | 25.204026 | [22.093844, 28.605657] | 0.00000 | 0.00000 | True | True |
| K11-A_best_SWSE_DRL_vs_fixed | K11-A | PPO | Min-Latency | swse | 0.016345 | [-0.003630, 0.037786] | 0.10980 | 1.00000 | False | False |
| K11-A_best_SWSE_DRL_vs_fixed | K11-A | PPO | Min-Latency | sr | 0.060048 | [0.036144, 0.088185] | 0.00000 | 0.00000 | True | True |
| K11-A_best_SWSE_DRL_vs_fixed | K11-A | PPO | Min-Latency | lcsr_120 | -0.099279 | [-0.139535, -0.062325] | 0.00000 | 0.00000 | True | True |
| K11-A_best_SWSE_DRL_vs_fixed | K11-A | PPO | Min-Latency | l_succ_ms | 25.731031 | [20.286271, 31.742344] | 0.00000 | 0.00000 | True | True |
| K11-A_best_SWSE_DRL_vs_fixed | K11-A | PPO | Max-Quality-SR | swse | 0.042372 | [0.023763, 0.057152] | 0.00020 | 0.00700 | True | True |
| K11-A_best_SWSE_DRL_vs_fixed | K11-A | PPO | Max-Quality-SR | sr | -0.040833 | [-0.061265, -0.023384] | 0.00000 | 0.00000 | True | True |
| K11-A_best_SWSE_DRL_vs_fixed | K11-A | PPO | Max-Quality-SR | lcsr_120 | 0.265813 | [0.213960, 0.307738] | 0.00000 | 0.00000 | True | True |
| K11-A_best_SWSE_DRL_vs_fixed | K11-A | PPO | Max-Quality-SR | l_succ_ms | -55.227361 | [-64.335016, -44.123104] | 0.00000 | 0.00000 | True | True |
| K11-A_best_SWSE_DRL_vs_fixed | K11-A | PPO | RAGA-SR | swse | 0.010018 | [-0.009530, 0.027910] | 0.28820 | 1.00000 | False | False |
| K11-A_best_SWSE_DRL_vs_fixed | K11-A | PPO | RAGA-SR | sr | 0.052042 | [0.030303, 0.075310] | 0.00000 | 0.00000 | True | True |
| K11-A_best_SWSE_DRL_vs_fixed | K11-A | PPO | RAGA-SR | lcsr_120 | -0.106485 | [-0.145853, -0.073090] | 0.00000 | 0.00000 | True | True |
| K11-A_best_SWSE_DRL_vs_fixed | K11-A | PPO | RAGA-SR | l_succ_ms | 25.694797 | [20.322122, 31.602228] | 0.00000 | 0.00000 | True | True |
| K11-A_best_SWSE_DRL_vs_fixed | K11-A | PPO | RAGA-F1 | swse | 0.014710 | [-0.005755, 0.036001] | 0.15920 | 1.00000 | False | False |
| K11-A_best_SWSE_DRL_vs_fixed | K11-A | PPO | RAGA-F1 | sr | 0.058046 | [0.033856, 0.085715] | 0.00000 | 0.00000 | True | True |
| K11-A_best_SWSE_DRL_vs_fixed | K11-A | PPO | RAGA-F1 | lcsr_120 | -0.101281 | [-0.141621, -0.064668] | 0.00000 | 0.00000 | True | True |
| K11-A_best_SWSE_DRL_vs_fixed | K11-A | PPO | RAGA-F1 | l_succ_ms | 25.770740 | [20.339880, 31.810717] | 0.00000 | 0.00000 | True | True |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/DQN | K11-A/DQN | swse | -0.014783 | [-0.028925, -0.000623] | 0.04040 | 0.24240 | True | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/DQN | K11-A/DQN | sr | -0.020016 | [-0.033996, -0.004335] | 0.01320 | 0.07920 | True | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/DQN | K11-A/DQN | lcsr_120 | 0.003603 | [-0.039386, 0.049787] | 0.84580 | 1.00000 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/DQN | K11-A/DQN | l_succ_ms | -0.034047 | [-5.027731, 5.708639] | 0.95280 | 1.00000 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/DDQN | K11-A/DDQN | swse | -0.010007 | [-0.025872, 0.003983] | 0.17120 | 0.85600 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/DDQN | K11-A/DDQN | sr | -0.006805 | [-0.028572, 0.012772] | 0.50900 | 1.00000 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/DDQN | K11-A/DDQN | lcsr_120 | -0.052042 | [-0.083132, -0.018938] | 0.00240 | 0.01440 | True | True |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/DDQN | K11-A/DDQN | l_succ_ms | 4.313116 | [-0.725146, 8.541172] | 0.09520 | 0.47600 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/Dueling DQN | K11-A/Dueling DQN | swse | -0.009846 | [-0.026085, 0.005416] | 0.22540 | 0.90160 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/Dueling DQN | K11-A/Dueling DQN | sr | -0.010809 | [-0.029595, 0.007576] | 0.26020 | 1.00000 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/Dueling DQN | K11-A/Dueling DQN | lcsr_120 | -0.022418 | [-0.058628, 0.012698] | 0.22320 | 1.00000 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/Dueling DQN | K11-A/Dueling DQN | l_succ_ms | 1.546886 | [-2.081461, 4.998975] | 0.41180 | 1.00000 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/PPO | K11-A/PPO | swse | -0.041802 | [-0.065012, -0.018429] | 0.00020 | 0.00140 | True | True |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/PPO | K11-A/PPO | sr | -0.041233 | [-0.062992, -0.020605] | 0.00000 | 0.00000 | True | True |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/PPO | K11-A/PPO | lcsr_120 | -0.092874 | [-0.144123, -0.034516] | 0.00140 | 0.00980 | True | True |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/PPO | K11-A/PPO | l_succ_ms | 10.110467 | [-0.336455, 19.845808] | 0.05640 | 0.33840 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/SAC | K11-A/SAC | swse | -0.005850 | [-0.030148, 0.022877] | 0.68080 | 1.00000 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/SAC | K11-A/SAC | sr | -0.007206 | [-0.036734, 0.027336] | 0.68620 | 1.00000 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/SAC | K11-A/SAC | lcsr_120 | -0.013211 | [-0.053764, 0.034456] | 0.57400 | 1.00000 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/SAC | K11-A/SAC | l_succ_ms | 0.316132 | [-2.443721, 2.719656] | 0.78240 | 1.00000 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/TD3 | K11-A/TD3 | swse | -0.005415 | [-0.016678, 0.006703] | 0.35620 | 1.00000 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/TD3 | K11-A/TD3 | sr | -0.010008 | [-0.024512, 0.006123] | 0.22260 | 1.00000 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/TD3 | K11-A/TD3 | lcsr_120 | 0.010809 | [-0.008850, 0.031469] | 0.34280 | 1.00000 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/TD3 | K11-A/TD3 | l_succ_ms | -2.252905 | [-5.155813, 0.733604] | 0.15260 | 0.61040 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/DDPG | K11-A/DDPG | swse | 0.000762 | [-0.015318, 0.020250] | 0.99300 | 1.00000 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/DDPG | K11-A/DDPG | sr | -0.007206 | [-0.027221, 0.015977] | 0.49480 | 1.00000 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/DDPG | K11-A/DDPG | lcsr_120 | 0.020016 | [-0.015729, 0.058983] | 0.30080 | 1.00000 | False | False |
| same_algo_K10_vs_K11 | K10-A_vs_K11-A | K10-A/DDPG | K11-A/DDPG | l_succ_ms | -5.406506 | [-10.497055, -0.412408] | 0.03440 | 0.24080 | True | False |
| RAGA_F1_vs_RAGA_SR | SHARED | RAGA-F1 | RAGA-SR | swse | -0.004692 | [-0.011730, 0.000846] | 0.10140 | 0.10140 | False | False |
| RAGA_F1_vs_RAGA_SR | SHARED | RAGA-F1 | RAGA-SR | sr | -0.006005 | [-0.014692, 0.000834] | 0.10280 | 0.10280 | False | False |
| RAGA_F1_vs_RAGA_SR | SHARED | RAGA-F1 | RAGA-SR | lcsr_120 | -0.005204 | [-0.014085, 0.001821] | 0.17080 | 0.17080 | False | False |
| RAGA_F1_vs_RAGA_SR | SHARED | RAGA-F1 | RAGA-SR | l_succ_ms | -0.075943 | [-0.313960, 0.135208] | 0.42280 | 0.42280 | False | False |

## 16. 训练 M100 与闭环一致性、C1 变化及新检查点影响

- 图7 M100 曲线使用 Ep1–6000 训练日志（旧5算法来自 EXT7000 `history_1_7000.jsonl` 仅截取 Ep≤6000，未使用>6000数据或检查点；新DQN来自 `history_1_6000.jsonl`）；M100 为精确滑窗 `[max(1,e-99),e]` 的均值，无平滑/归一化；时延 M100 仅窗口内成功任务。
- M100 仅用于训练稳定性/训练-闭环对照展示，不参与 C1 选择或 Val-Seen 排名。训练曲线源审计见 `data/training_history_source_audit.csv`（所有历史只使用 Ep≤6000）。
### K10-A 训练最后1000 Episode M100 与 Val-Seen 闭环
| 算法 | 训练Reward M100均值(Ep5001-6000) | 训练Reward M100标准差 | 训练SR M100%均值 | Val R_avg | Val SR | Val L_succ(ms) | Val SWSE |
|---|---|---|---|---|---|---|---|
| DQN | 0.6818 | 0.0118 | 54.48 | 0.6826 | 51.72% | 115.29 | 0.3831 |
| DDQN | 0.6832 | 0.0095 | 54.44 | 0.6818 | 50.96% | 118.23 | 0.3740 |
| Dueling DQN | 0.6778 | 0.0112 | 53.06 | 0.6848 | 52.44% | 116.20 | 0.3873 |
| PPO | 0.6451 | 0.0080 | 49.87 | 0.6556 | 50.12% | 126.87 | 0.3581 |
| SAC | 0.6963 | 0.0059 | 39.67 | 0.7066 | 42.11% | 102.42 | 0.3241 |
| TD3 | 0.6725 | 0.0069 | 38.22 | 0.6802 | 38.75% | 114.47 | 0.2877 |
| DDPG | 0.6885 | 0.0091 | 52.03 | 0.7090 | 50.68% | 105.79 | 0.3862 |

### K11-A 训练最后1000 Episode M100 与 Val-Seen 闭环
| 算法 | 训练Reward M100均值(Ep5001-6000) | 训练Reward M100标准差 | 训练SR M100%均值 | Val R_avg | Val SR | Val L_succ(ms) | Val SWSE |
|---|---|---|---|---|---|---|---|
| DQN | 0.6702 | 0.0122 | 49.04 | 0.6898 | 53.72% | 115.32 | 0.3978 |
| DDQN | 0.6806 | 0.0054 | 54.13 | 0.6902 | 51.64% | 113.92 | 0.3840 |
| Dueling DQN | 0.6825 | 0.0100 | 53.68 | 0.6860 | 53.52% | 114.65 | 0.3972 |
| PPO | 0.6729 | 0.0103 | 52.80 | 0.6891 | 54.24% | 116.76 | 0.3999 |
| SAC | 0.7002 | 0.0063 | 41.29 | 0.7133 | 42.83% | 102.10 | 0.3299 |
| TD3 | 0.6702 | 0.0056 | 37.19 | 0.6775 | 39.75% | 116.72 | 0.2931 |
| DDPG | 0.6863 | 0.0112 | 50.52 | 0.7004 | 51.40% | 111.19 | 0.3854 |

**Ep5000→6000 候选范围变化与 C1 变化（问题1/2）：**
- K10-A C1 发生变化的旧算法：PPO Ep5000→Ep5500；SAC Ep5000→Ep6000；TD3 Ep3000→Ep6000；DDPG Ep1500→Ep6000。
- K11-A C1 发生变化的旧算法：PPO Ep5000→Ep6000；TD3 Ep4000→Ep5500。

发生变化算法的新旧C1闭环对照（旧检查点历史Val-Seen vs 新检查点新Val-Seen）：
| 实验 | 算法 | 变化 | 旧SWSE | 新SWSE | ΔSWSE | 旧R_avg | 新R_avg | 旧SR% | 新SR% | 旧L_succ | 新L_succ | 新更优(SWSE) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K10-A | PPO | Ep5000→Ep5500 | 0.358792 | 0.358126 | -0.000666 | 0.651945 | 0.655586 | 50.360 | 50.120 | 127.800 | 126.873 | False |
| K10-A | SAC | Ep5000→Ep6000 | 0.321871 | 0.324089 | 0.002218 | 0.702471 | 0.706578 | 42.074 | 42.114 | 104.437 | 102.419 | True |
| K10-A | TD3 | Ep3000→Ep6000 | 0.296457 | 0.287705 | -0.008752 | 0.681417 | 0.680233 | 39.872 | 38.751 | 113.990 | 114.469 | False |
| K10-A | DDPG | Ep1500→Ep6000 | 0.363422 | 0.386174 | 0.022752 | 0.702846 | 0.708983 | 48.038 | 50.681 | 108.212 | 105.788 | True |
| K11-A | PPO | Ep5000→Ep6000 | 0.395011 | 0.399928 | 0.004917 | 0.682687 | 0.689099 | 54.003 | 54.243 | 119.352 | 116.762 | True |
| K11-A | TD3 | Ep4000→Ep5500 | 0.279866 | 0.293120 | 0.013254 | 0.674887 | 0.677462 | 37.950 | 39.752 | 116.687 | 116.722 | True |
- 新 Standard/Dueling DQN 为新算法，无历史旧 C1；其 4 个策略均完成 11候选 Dev-300 与完整 Val-Seen 新评估。

## 17. 12 个关键问题的逐项回答

**Q1. 哪些算法在候选范围从 5000 扩展到 6000 后最优检查点发生变化？**
- K10-A：**PPO**（Ep5000→Ep5500，Dev300 avg=0.665013）；**SAC**（Ep5000→Ep6000，Dev300 avg=0.716338）；**TD3**（Ep3000→Ep6000，Dev300 avg=0.686910）；**DDPG**（Ep1500→Ep6000，Dev300 avg=0.712244）。
- K11-A：**PPO**（Ep5000→Ep6000，Dev300 avg=0.690669）；**TD3**（Ep4000→Ep5500，Dev300 avg=0.691070）。
- 注：新算法 Standard DQN / Dueling DQN 无历史旧 C1，不属于“旧C1改变”；其11候选全部新评估。
**Q2. 新检查点是否提升闭环表现？**
- 变化算法中按主排名 SWSE 新检查点优于旧检查点 4 个，劣于 2 个。
  - K10-A/PPO Ep5000→Ep5500：ΔSWSE=-0.000666，ΔR_avg=+0.003641，ΔSR=-0.240pp，ΔL_succ=-0.927ms → 下降/变差。
  - K10-A/SAC Ep5000→Ep6000：ΔSWSE=+0.002218，ΔR_avg=+0.004106，ΔSR=+0.040pp，ΔL_succ=-2.017ms → 提升。
  - K10-A/TD3 Ep3000→Ep6000：ΔSWSE=-0.008752，ΔR_avg=-0.001184，ΔSR=-1.121pp，ΔL_succ=+0.479ms → 下降/变差。
  - K10-A/DDPG Ep1500→Ep6000：ΔSWSE=+0.022752，ΔR_avg=+0.006136，ΔSR=+2.642pp，ΔL_succ=-2.424ms → 提升。
  - K11-A/PPO Ep5000→Ep6000：ΔSWSE=+0.004917，ΔR_avg=+0.006412，ΔSR=+0.240pp，ΔL_succ=-2.589ms → 提升。
  - K11-A/TD3 Ep4000→Ep5500：ΔSWSE=+0.013254，ΔR_avg=+0.002575，ΔSR=+1.801pp，ΔL_succ=+0.035ms → 提升。
**Q3. Standard DQN / DDQN / Dueling DQN 三者最优双目标权衡？**
- K10-A：SWSE最高=Dueling DQN；三者非支配成员=['DQN', 'Dueling DQN']；关键指标：DQN: SWSE=0.383053, SR=51.72%, L_succ=115.29ms, R_avg=0.6826, Pareto非支配=True；DDQN: SWSE=0.374038, SR=50.96%, L_succ=118.23ms, R_avg=0.6818, Pareto非支配=False；Dueling DQN: SWSE=0.387315, SR=52.44%, L_succ=116.20ms, R_avg=0.6848, Pareto非支配=True。
- K11-A：SWSE最高=DQN；三者非支配成员=['DQN', 'DDQN', 'Dueling DQN']；关键指标：DQN: SWSE=0.397836, SR=53.72%, L_succ=115.32ms, R_avg=0.6898, Pareto非支配=True；DDQN: SWSE=0.384044, SR=51.64%, L_succ=113.92ms, R_avg=0.6902, Pareto非支配=True；Dueling DQN: SWSE=0.397161, SR=53.52%, L_succ=114.65ms, R_avg=0.6860, Pareto非支配=True。
- 权衡解读：以主评价 SWSE 与双目标非支配关系共同判断；若三者分别位于 SR 或 L_succ 两端，则不存在单一支配算法，需以 SWSE/任务目标取舍（不事后加权）。
**Q4. 哪些算法以 SR 换取低时延或更高原始奖励？**
- K10-A（DRL 中位 SR=50.68%，中位 L_succ=115.29ms，中位 R_avg=0.6826）：
  - **SAC**：SR=42.11%（低于中位），L_succ=102.42ms，R_avg=0.7066，SWSE=0.3241；失败奖励贡献=0.3825（占 R_avg 54.13%）；低时延=True，高原始奖励=True。
  - **TD3**：SR=38.75%（低于中位），L_succ=114.47ms，R_avg=0.6802，SWSE=0.2877；失败奖励贡献=0.3925（占 R_avg 57.70%）；低时延=True，高原始奖励=False。
- K11-A（DRL 中位 SR=51.64%，中位 L_succ=114.65ms，中位 R_avg=0.6898）：
  - **SAC**：SR=42.83%（低于中位），L_succ=102.10ms，R_avg=0.7133，SWSE=0.3299；失败奖励贡献=0.3833（占 R_avg 53.74%）；低时延=True，高原始奖励=True。
  - **DDPG**：SR=51.40%（低于中位），L_succ=111.19ms，R_avg=0.7004，SWSE=0.3854；失败奖励贡献=0.3150（占 R_avg 44.97%）；低时延=True，高原始奖励=True。
- 注意：若失败任务仍有有效服务且时延低，原奖励会为正，导致 R_avg 可高于 SWSE 所反映的“质量+时延”综合水平；因此不能仅凭 R_avg 判断算法优。
**Q5. 每组 SWSE 最高的 DRL 算法？**
- K10-A：**Dueling DQN**，SWSE=0.387315（×100=38.7315），R_avg=0.684801，SR=52.44%，L_succ=116.20ms，LCSR@120=33.19%。
- K11-A：**PPO**，SWSE=0.399928（×100=39.9928），R_avg=0.689099，SR=54.24%，L_succ=116.76ms，LCSR@120=33.79%。
**Q6. 哪个算法更能平衡高 SR 与低 L_succ？**
- K10-A：按 DRL 内 SR 降序排名 + L_succ 升序排名等权之和（分析用透明规则，非C1筛选）最小为 **Dueling DQN**（SR排名第1/7，L_succ排名第5/7；SR=52.44%，L_succ=116.20ms，SWSE=0.387315）。
- K11-A：按 DRL 内 SR 降序排名 + L_succ 升序排名等权之和（分析用透明规则，非C1筛选）最小为 **DQN**（SR排名第2/7，L_succ排名第5/7；SR=53.72%，L_succ=115.32ms，SWSE=0.397836）。
- 该指标仅为双目标均衡分析，不改变主排名 SWSE，也不用于 checkpoint 选择。
**Q7. 七种 DRL 中各自有多少个超过每个固定策略？**
- 按指标分别统计（严格大于；L_succ 低者优）：
### K10-A
| 固定策略 | SWSE | R_avg | SR | LCSR@120 | L_succ(低优) |
|---|---|---|---|---|---|
| Min-Latency | 2/7 | 0/7 | 5/7 | 0/7 | 0/7 |
| Max-Quality-SR | 5/7 | 7/7 | 0/7 | 7/7 | 7/7 |
| RAGA-SR | 0/7 | 0/7 | 5/7 | 0/7 | 0/7 |
| RAGA-F1 | 2/7 | 0/7 | 5/7 | 0/7 | 0/7 |

### K11-A
| 固定策略 | SWSE | R_avg | SR | LCSR@120 | L_succ(低优) |
|---|---|---|---|---|---|
| Min-Latency | 5/7 | 0/7 | 5/7 | 0/7 | 0/7 |
| Max-Quality-SR | 5/7 | 7/7 | 0/7 | 7/7 | 7/7 |
| RAGA-SR | 3/7 | 0/7 | 5/7 | 0/7 | 0/7 |
| RAGA-F1 | 4/7 | 0/7 | 5/7 | 0/7 | 0/7 |

- 完整胜者名单见 `data/bootstrap_pairwise_all.csv` 与下方 Bootstrap 显著性；这里计数为点估计严格比较，不代表统计显著。
**Q8. RAGA-F1 与 RAGA-SR 的差异？**
- 指标（F1 − SR）：ΔSWSE=-0.004692（F1=0.385218, SR=0.389910），ΔR_avg=+0.000250，ΔSR=-0.600pp（F1=48.44%, SR=49.04%），ΔL_succ=-0.076ms（F1=90.992, SR=91.068），ΔLCSR@120=-0.520pp（F1=43.92%, SR=44.44%）。
  - Bootstrap swse: diff=-0.004692, 95%CI=[-0.011730,0.000846], p_boot=0.10140, p_holm=0.10140, Holm显著=False。
  - Bootstrap sr: diff=-0.006005, 95%CI=[-0.014692,0.000834], p_boot=0.10280, p_holm=0.10280, Holm显著=False。
  - Bootstrap lcsr_120: diff=-0.005204, 95%CI=[-0.014085,0.001821], p_boot=0.17080, p_holm=0.17080, Holm显著=False。
  - Bootstrap l_succ_ms: diff=-0.075943, 95%CI=[-0.313960,0.135208], p_boot=0.42280, p_holm=0.42280, Holm显著=False。
- 机制：两者公式、分母、可行性、逐步重选与并列规则完全相同，唯一差异是质量向量顺序：Q_F1 为 ts(0.6459) > tm(0.6421) > large(0.6395) > small(0.6132) > medium(0.5995)；Q_SR 为 ts(0.6033) > large(0.5533) > tm(0.5000) > small(0.4633) > medium(0.3167)。因此对同一 expert 的偏好排序在 large/tm 等相对位置不同（Q_F1 将 tm 置于 large 前、small 高于 medium 的差距缩小；Q_SR 中 large/tm 明显高于 small/medium），可能导致选择不同 MEC expert 节点，进而改变时延/成功率。
**Q9. SR 质量（K11-A 状态）与 Macro-F1 质量（K10-A 状态）对 DRL 与启发式策略的影响是否一致？**
- 跨组（K11-A − K10-A）同算法 7 个 DRL 中，ΔSWSE>0 的有 6 个、<0 的有 1 个；明细：
  - DQN: ΔSWSE=+0.014783, ΔR_avg=+0.007213, ΔSR=+2.002pp, ΔL_succ=+0.034ms。
  - DDQN: ΔSWSE=+0.010007, ΔR_avg=+0.008418, ΔSR=+0.681pp, ΔL_succ=-4.313ms。
  - Dueling DQN: ΔSWSE=+0.009846, ΔR_avg=+0.001226, ΔSR=+1.081pp, ΔL_succ=-1.547ms。
  - PPO: ΔSWSE=+0.041802, ΔR_avg=+0.033513, ΔSR=+4.123pp, ΔL_succ=-10.110ms。
  - SAC: ΔSWSE=+0.005850, ΔR_avg=+0.006707, ΔSR=+0.721pp, ΔL_succ=-0.316ms。
  - TD3: ΔSWSE=+0.005415, ΔR_avg=-0.002771, ΔSR=+1.001pp, ΔL_succ=+2.253ms。
  - DDPG: ΔSWSE=-0.000762, ΔR_avg=-0.008588, ΔSR=+0.721pp, ΔL_succ=+5.407ms。
- 启发式侧（共享环境）：RAGA-F1(Q_F1) − RAGA-SR(Q_SR)：ΔSWSE=-0.004692, ΔR_avg=+0.000250, ΔSR=-0.600pp, ΔL_succ=-0.076ms。
- 结论：**不存在一致的单调方向**。两组 DRL 跨组差异方向混合（且大小/显著性见Bootstrap），启发式 Q_SR vs Q_F1 差异方向为 F1更低；不能简单声称 SR 质量在所有算法上一致优于/劣于 Macro-F1，应结合具体算法与显著性判断。
**Q10. DRL 是否在相同 SR 下获得更低时延，或在相同延迟预算下获得更高 SR？**
- K10-A：等SR可行 5/7 个DRL，其中固定混合边界时延节省为正（DRL更低时延）3 个、为负 2 个、out-of-range/不可行 2 个；等时延预算可行 7/7 个，其中 SR 增益为正 3 个、为负 4 个、不可行/超出范围 0 个。
  - DQN: 等SR可省时延=2.137ms (可行=True); 等时延SR增益=0.228pp (可行=True); feasible_fixed_mixture_equal_SR / feasible_fixed_mixture_equal_latency_budget
  - DDQN: 等SR可省时延=-8.004ms (可行=True); 等时延SR增益=-0.848pp (可行=True); feasible_fixed_mixture_equal_SR / feasible_fixed_mixture_equal_latency_budget
  - Dueling DQN: 等SR可省时延=7.847ms (可行=True); 等时延SR增益=0.852pp (可行=True); feasible_fixed_mixture_equal_SR / feasible_fixed_mixture_equal_latency_budget
  - PPO: 等SR可省时延=-24.846ms (可行=True); 等时延SR增益=-2.636pp (可行=True); feasible_fixed_mixture_equal_SR / feasible_fixed_mixture_equal_latency_budget
  - SAC: 等SR可省时延=N/Ams (可行=False); 等时延SR增益=-8.046pp (可行=True); out_of_range: DRL SR outside fixed-mixture achievable [min SR, max SR]; no extrapolation / feasible_fixed_mixture_equal_latency_budget
  - TD3: 等SR可省时延=N/Ams (可行=False); 等时延SR增益=-12.655pp (可行=True); out_of_range: DRL SR outside fixed-mixture achievable [min SR, max SR]; no extrapolation / feasible_fixed_mixture_equal_latency_budget
  - DDPG: 等SR可省时延=1.738ms (可行=True); 等时延SR增益=0.179pp (可行=True); feasible_fixed_mixture_equal_SR / feasible_fixed_mixture_equal_latency_budget
- K11-A：等SR可行 5/7 个DRL，其中固定混合边界时延节省为正（DRL更低时延）5 个、为负 0 个、out-of-range/不可行 2 个；等时延预算可行 7/7 个，其中 SR 增益为正 5 个、为负 2 个、不可行/超出范围 0 个。
  - DQN: 等SR可省时延=20.055ms (可行=True); 等时延SR增益=2.226pp (可行=True); feasible_fixed_mixture_equal_SR / feasible_fixed_mixture_equal_latency_budget
  - DDQN: 等SR可省时延=2.754ms (可行=True); 等时延SR增益=0.293pp (可行=True); feasible_fixed_mixture_equal_SR / feasible_fixed_mixture_equal_latency_budget
  - Dueling DQN: 等SR可省时延=18.991ms (可行=True); 等时延SR增益=2.097pp (可行=True); feasible_fixed_mixture_equal_SR / feasible_fixed_mixture_equal_latency_budget
  - PPO: 等SR可省时延=23.063ms (可行=True); 等时延SR增益=2.593pp (可行=True); feasible_fixed_mixture_equal_SR / feasible_fixed_mixture_equal_latency_budget
  - SAC: 等SR可省时延=N/Ams (可行=False); 等时延SR增益=-7.293pp (可行=True); out_of_range: DRL SR outside fixed-mixture achievable [min SR, max SR]; no extrapolation / feasible_fixed_mixture_equal_latency_budget
  - TD3: 等SR可省时延=N/Ams (可行=False); 等时延SR增益=-11.894pp (可行=True); out_of_range: DRL SR outside fixed-mixture achievable [min SR, max SR]; no extrapolation / feasible_fixed_mixture_equal_latency_budget
  - DDPG: 等SR可省时延=3.225ms (可行=True); 等时延SR增益=0.340pp (可行=True); feasible_fixed_mixture_equal_SR / feasible_fixed_mixture_equal_latency_budget
- 结论以可行范围内实际数值为准：部分DRL在等SR/等时延预算下优于固定混合边界，部分位于范围外/受支配，不能一概而论。
**Q11. 哪些差异统计可靠，哪些只是微小数值领先？**
- 聚焦测试共 88 项（4指标×比较）；Holm 校正且CI不含0的显著项 32 项；CI不含0但Holm不显著 4 项；95%CI 包含0（点估计领先可能为抽样波动）52 项。
- 显著项（按类别）：
  - K10-A_best_SWSE_DRL_vs_fixed: Dueling DQN vs Min-Latency sr Δ=0.04203；Dueling DQN vs Min-Latency lcsr_120 Δ=-0.10528；Dueling DQN vs Min-Latency l_succ_ms Δ=25.16432；Dueling DQN vs Max-Quality-SR swse Δ=0.02976；Dueling DQN vs Max-Quality-SR sr Δ=-0.05885；Dueling DQN vs Max-Quality-SR lcsr_120 Δ=0.25981；Dueling DQN vs Max-Quality-SR l_succ_ms Δ=-55.79408；Dueling DQN vs RAGA-SR sr Δ=0.03403…
  - K11-A_best_SWSE_DRL_vs_fixed: PPO vs Min-Latency sr Δ=0.06005；PPO vs Min-Latency lcsr_120 Δ=-0.09928；PPO vs Min-Latency l_succ_ms Δ=25.73103；PPO vs Max-Quality-SR swse Δ=0.04237；PPO vs Max-Quality-SR sr Δ=-0.04083；PPO vs Max-Quality-SR lcsr_120 Δ=0.26581；PPO vs Max-Quality-SR l_succ_ms Δ=-55.22736；PPO vs RAGA-SR sr Δ=0.05204…
  - same_algo_K10_vs_K11: K10-A/DDQN vs K11-A/DDQN lcsr_120 Δ=-0.05204；K10-A/PPO vs K11-A/PPO swse Δ=-0.04180；K10-A/PPO vs K11-A/PPO sr Δ=-0.04123；K10-A/PPO vs K11-A/PPO lcsr_120 Δ=-0.09287
  - K10-A_top3_DRL_pair: Dueling DQN vs DDPG l_succ_ms Δ=10.40786；DDPG vs DQN l_succ_ms Δ=-9.49744
- 结论：只有同时通过 Holm 多重校正且 95% CI 不含 0 的差异可称为统计可靠；CI 包含 0 或校正后不显著者（即使点估计略高）均应视为微小/不确定领先；且所有推断受单训练种子限制，不代表跨训练 seed 的显著性。完整列表 `data/bootstrap_focus.csv`。
**Q12. 最终推荐的 K10-A vs K11-A 状态空间与 DRL 算法（下一轮改进基线，需选择一个具体组合）？**
- 结论：推荐 **K11-A（Q_SR末5维状态) + PPO** 作为下一轮改进基线组合。
  - 依据：该组合在 14 个（2状态组×7算法）DRL 选中检查点中具备最高 Val-Seen SWSE=0.399928（×100=39.9928）；同时报告 SR=54.24%，L_succ=116.762ms，R_avg=0.689099，LCSR@120=33.79%，训练末1000 ep Reward M100 均值/标准差=0.6729/0.0103。
- 同组/跨组主要竞争者（SWSE前5）：K11-A/PPO SWSE=0.399928, SR=54.24%, L_succ=116.76ms, 训练M100 std=0.0103；K11-A/DQN SWSE=0.397836, SR=53.72%, L_succ=115.32ms, 训练M100 std=0.0122；K11-A/Dueling DQN SWSE=0.397161, SR=53.52%, L_succ=114.65ms, 训练M100 std=0.0100；K10-A/Dueling DQN SWSE=0.387315, SR=52.44%, L_succ=116.20ms, 训练M100 std=0.0112；K10-A/DDPG SWSE=0.386174, SR=50.68%, L_succ=105.79ms, 训练M100 std=0.0091。
- 决策规则透明：主排名 SWSE（第10节），并用 SR/L_succ/LCSR/Pareto/训练稳定性辅助解释；未使用训练组平均来决定组别，未做事后权重微调或固定策略删除；若与固定策略仍有差距/部分差异不显著，如实保留。

## 18. 最终推荐、局限性、可复现文件与验收

- 主要局限：单训练种子（无法区分算法方差与初始化随机性）；Bootstrap 仅任务采样不确定性；Val-Seen 24 maps 地图簇重采样仍可能低估跨地图泛化不确定性；Q_SR 与 Q_F1 质量先验来源均存在训练侧分布接近性（详见质量来源审计）；固定策略随机混合边界是理论上界参考，非实际部署的按任务随机化策略；历史固定策略 Min-Latency 来自早期 K6-B 分片但经 K7-D 等价复验（见审计）。
- 结论诚实性：若 DRL 未超过某些固定策略，报告中已按实际数据保留；若差异统计不显著，未称为显著。SWSE/LCSR/Pareto/Bootstrap 等新指标均只用于分析评价，不回写训练奖励或 checkpoint 选择。
- 复现文件（均在 `data/`、`plots/source/`、`plots/plot_all_figures.py`）：
  - `data/checkpoint_inventory.csv`、`data/dev300_all_candidates.csv`、`data/c1_selected_checkpoints.csv`、`data/historical_*`；
  - `data/all_strategy_val_seen_metrics.csv`、`data/reward_contribution_decomposition.csv`、`data/lcsr_*`（见图3源）、`data/pareto_analysis.csv`、`data/pareto_vs_fixed_mixture.csv`、`data/fixed_mixture_boundary.csv`；
  - `data/bootstrap_*.csv/json`、`data/quality_provenance.json`、`data/task_alignment_audit.csv`；
  - 7 张图：`plots/fig1_four_core_metrics.{png,pdf}` ... `plots/fig7_training_m100_curves.{png,pdf}` 及 `plots/source/*.csv`、`plots/plots_manifest.json`；
  - 每策略完整每任务：`val_seen/{K10-A,K11-A}/{strategy}/journal.jsonl`、`tasks.csv`；`fixed_policies/{strategy}/journal.jsonl`、`tasks.csv`；
  - 历史复用审计：`HISTORICAL_REUSE_AUDIT.md`、`ALGORITHM_MAPPING_AND_C1_RULE.md`、`QUALITY_PROVENANCE.md`、`diagnostics/SMOKE_EQUIVALENCE_REPORT.md`；
  - 完成清单与验收：`K10A_K11A_6000_COMPLETION_MANIFEST.json`、`final_status/ACCEPTANCE_CHECKLIST.md/json`。

## 19. 最终 12 项汇报数据与 GitHub 链接

1. **实际新增 Dev-300 测试数**：64 个候选任务（每候选 300 任务；总任务 19200）；历史复用 90 个候选（90×300）；总候选 154。
2. **实际新增 Val-Seen 测试数**：11 个完整 2498 连续任务策略（DRL 10 个：新 Standard/Dueling 4 + 新C1改变旧算法；固定新 RAGA-F1 1 个），总新增任务数 27478；历史 Val-Seen 复用 DRL 4 个 + 固定 3 个（3×2498）。
3. **历史结果复用数**：Dev-300 90 个候选；DRL Val-Seen 4 个策略；固定策略 3 个；总计复用单位 97（详见 `HISTORICAL_REUSE_AUDIT.md`）。
4. **最终选中检查点（两组×7算法）**：
   K10-A/DQN=Ep5500；K10-A/DDQN=Ep4000；K10-A/Dueling DQN=Ep6000；K10-A/PPO=Ep5500；K10-A/SAC=Ep6000；K10-A/TD3=Ep6000；K10-A/DDPG=Ep6000；K11-A/DQN=Ep5500；K11-A/DDQN=Ep5000；K11-A/Dueling DQN=Ep6000；K11-A/PPO=Ep6000；K11-A/SAC=Ep5000；K11-A/TD3=Ep5500；K11-A/DDPG=Ep5000。
5. **两组全部 11 策略指标**：见第 9 节两张完整表及 `data/all_strategy_val_seen_metrics.csv`（含 R_avg、SR、N_succ/N_fail、L_succ、C_succ、SWSE、SWSE×100、LCSR@120、全部阈值、奖励分解）。
6. **SWSE 排名（每组）**：
   - K10-A：RAGA-SR(38.9910) > Dueling DQN(38.7315) > DDPG(38.6174) > RAGA-F1(38.5218) > Min-Latency(38.3583) > DQN(38.3053) > DDQN(37.4038) > PPO(35.8126) > Max-Quality-SR(35.7556) > SAC(32.4089) > TD3(28.7705)。
   - K11-A：PPO(39.9928) > DQN(39.7836) > Dueling DQN(39.7161) > RAGA-SR(38.9910) > DDPG(38.5412) > RAGA-F1(38.5218) > DDQN(38.4044) > Min-Latency(38.3583) > Max-Quality-SR(35.7556) > SAC(32.9939) > TD3(29.3120)。
7. **RAGA-SR vs RAGA-F1（差值 F1−SR）**：ΔSWSE=-0.004692，ΔR_avg=+0.000250，ΔSR=-0.600pp，ΔL_succ=-0.076ms，ΔLCSR@120=-0.520pp；详见第17节Q8。
8. **最优 DRL 及与固定策略差距**：K10-A 最优 DRL=Dueling DQN（SWSE=0.387315），最佳固定=RAGA-SR（SWSE=0.389910），gap=-0.002595；K11-A 最优 DRL=PPO（SWSE=0.399928），最佳固定=RAGA-SR（SWSE=0.389910），gap=+0.010018。
9. **下一轮推荐状态空间+DRL**：**K11-A + PPO**（依据见第17节Q12）。
10. **实际总耗时**：从本实验任务开始（首次配置创建 2026-12-22 18:57:30）至报告生成约 5.92 小时；正式评估任务首次启动（2026-12-22 19:03:49）起约 5.82 小时（以最终完成时间在完成清单更新）。
11. **最终 GitHub commit hash 与链接**：已推送并远端核验 stage6 结果提交 `17dc431a161c9c840f19c275fe1aba404275b7f0`；metadata 核验提交随后；详见 `K10A_K11A_6000_COMPLETION_MANIFEST.json` / `final_status/FINAL_VERIFICATION.json`（stage6 结果提交 + metadata 核验提交；不使用 force push）。固定链接结构：
    - 报告：`https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/<commit>/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/K10A_K11A_6000_CLOSED_LOOP_FINAL_REPORT.md`
    - 数据目录：`https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/<commit>/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/data`
    - 图表目录：`https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/<commit>/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/plots`
12. **验收清单**：`final_status/ACCEPTANCE_CHECKLIST.md/json` 逐项核验：7 DRL 命名/实现审计；K10-A/K11-A 各7 C1；全部候选≤6000；14 DRL 全量2498；3历史固定+新RAGA-F1各2498；无分片；每策略2498行对齐；奖励一致；基础指标/SWSE/LCSR/分解/Pareto/混合边界/Bootstrap；7图 PNG≥300dpi+PDF+源CSV+脚本；中文报告≥18节；GitHub全部推送并核验；无残留异常自有进程。


### GitHub 结果提交（stage6，已远端核验）

- 结果提交 commit：`17dc431a161c9c840f19c275fe1aba404275b7f0`（远端核验通过）
- 最终报告：`https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/17dc431a161c9c840f19c275fe1aba404275b7f0/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/K10A_K11A_6000_CLOSED_LOOP_FINAL_REPORT.md`
- 数据目录：`https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/17dc431a161c9c840f19c275fe1aba404275b7f0/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/data`
- 图表目录：`https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/17dc431a161c9c840f19c275fe1aba404275b7f0/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/plots`
- metadata 核验提交（含最终链接与远端核验记录）见 `final_status/FINAL_VERIFICATION.json` / 最终汇报。

_本报告由自动流水线生成；最终远端提交与验收结果以完成清单及 GitHub 远端核验为准。_
