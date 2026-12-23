# K11-A SWGA（Success-Weighted Greedy Association）固定启发式 Val-Seen 完整闭环测试最终实验报告

- 生成时间（北京时间）：2026-12-23 12:52:51
- 实验目录：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_swga_evaluation`；历史参考提交：`3684842259cc51de4b4c054333909c3f79333f69`
- 范围：仅新增 SWGA 一个固定启发式策略的完整 Val-Seen 2498 任务连续闭环测试；不新增 DRL 训练、不重新筛选 checkpoint、不修改奖励/状态/动作/评价指标；复用已完成 K11-A 七种 DRL 与三种固定策略（Min-Latency、Max-Quality-SR、RAGA-SR）的逐任务原始结果。
- 评价展示：SLE 与历史 SWSE 为同一指标；CSV 同时保留 `sle` 字段与兼容 `swse` 字段，报告/图统一称 SLE。RAGA-F1 不纳入本次 K11-A 11 策略主对比。

## 1. SWGA 引入动机

原始 RAGA-SR 采用与训练奖励加性结构对应的线性效用 `U_RAGA=0.1*Q_m+0.9*(1-D_m/400)`；而综合评价指标 SLE/SWSE 为 `SR*(1-0.9*L/400)`（成功任务上等价于成功概率质量与单步时延效率的乘积）。本研究考察直接把 SLE 的乘性成功加权效率用于逐步 MEC 关联决策的固定启发式 SWGA 的闭环表现：
- 固定启发式直接采用成功加权服务效率时闭环性能如何；
- 乘性效用相较 RAGA-SR 加性效用是否提高导航成功率；
- 是否过度偏向高 Q 但高时延专家（如 Transformer-S）；
- 与 K11-A PPO/DQN/Dueling DQN 等 DRL 的双目标权衡；
- DRL 长期关联决策相对即时静态成功加权贪心的潜在优势与局限。

## 2. SWGA 数学定义

对决策步 t 的可行 MEC 节点集合 A_t 中每个节点 m（部署专家类型 model_type(m)）：

`U_SWGA(m,t) = Q_m × (1 − 0.9 × D_m(t) / 400)`

等价于 `Q_m × [0.1 + 0.9 × (1 − D_m(t)/400)]`；`m*(t) = argmax_{m∈A_t} U_SWGA(m,t)`。
- `Q_m` 为节点所部署冻结专家的历史闭环导航成功率（0–1，与 K11-A/RAGA-SR 同一冻结表）；`D_m(t)` 为当前决策步候选节点的端边协同服务时延（ms，固定 400ms 分母，0.9 系数）；
- 不使用历史任务成功率 H_i、不做动态 Min-Max 归一化、不设质量/时延阈值、不使用未来信息或当前任务最终成功结果；Q 不基于 Val-Seen 重新估计；
- 并列处理：对可行候选按升序列表取 numpy argmax 的首个可行候选（与原 RAGA-SR 评估框架一致）；不可行节点不参与；全部不可行沿用原始环境/RAGA-SR 的 `step(None)` 终止处理，不新增回退/终止规则；
- 每一步均重新调用环境 `candidate_table()` 更新所有候选时延/可行性并重新选择 MEC，禁止整任务固定 MEC。

## 3. SWGA 与 RAGA-SR 的区别

| 项目 | RAGA-SR | SWGA |
|---|---|---|
| 效用函数 | `0.1*Q_m + 0.9*(1-D_m/400)` | `Q_m*(1-0.9*D_m/400)` |
| 质量/时延交互 | 加性线性（常数权重） | 乘性（高 Q 对低时延带来的收益加权，且时延项受 Q 缩放） |
| Q 来源 | 冻结 K11-A 专家 Q_SR | 相同冻结 Q_SR 表 |
| D 分母/系数 | 固定 400ms / 0.9 | 固定 400ms / 0.9 |
| 环境交互/可行集/逐步重选/奖励/并列/无可行处理 | 原框架 | 完全相同（仅效用计算分支不同） |
| 历史SR/未来成功/min-max | 不使用 | 不使用 |

## 4. 专家质量来源及代码一致性核查

- 质量文件：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k7_reward_mechanism_ablation/k7d_sr/reports/K7D_EXPERT_SR_PRIOR.json`，SHA256 `a6e3f1ec39b6d79d6c11c410dfc07f9c1ba3b3eac8ec6a86f674cc353228f914`；专家池配置 `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/configs/expert_pool_stage14r.json`，SHA256 `13b7055dd03142ae872f9f2e7eba1d2d2287d652023d7039cdcd1a4faac417f7`；冻结 prior=true，no_val_seen_or_val_unseen_used=True。
- 加载接口：复用 `k11_common.load_expert_quality_tables()`（K11-A 与 RAGA-SR 历史评估同一接口）；历史 K11-A/RAGA-SR 实际使用 float32 表，SWGA 严格复用同一表；同时核对原 JSON double 值。
- 原 JSON double 与实际 float32 表最大绝对差 = 2.066e-08；五专家 Q_SR 原值：small=0.463333333333, medium=0.316666666667, ts=0.603333333333, tm=0.500000000000, large=0.553333333333。
- 核查：五专家名称/检查点 SHA 与 prior/pool 完全一致；Q_SR∈[0,1]；10 个 MEC 节点映射（全部 24 张 Val-Seen 地图检查）均为每专家2节点，节点0..9专家类型模式 = `['small', 'medium', 'ts', 'tm', 'large', 'small', 'medium', 'ts', 'tm', 'large']`；每候选 `Q_m` 由 `rows[i]['model_type']` 查询，与 `env.nodes[i]['model_type']` 首步逐节点核对；候选时延使用与 RAGA-SR 相同 `env.candidate_table()[i]['latency']['d_coll_ms']` 接口；动作索引即 `env.step(node)` 节点索引，smoke 中 selected_mec_id 与 env.model_selection 增量推出的 executed_mec_id 全部一致；未重新训练/重算专家 SR。
- 泄露/限制：Q_SR 为固定 Dev-300 训练侧校准先验（与 Stage14 训练池 294/300 重叠 + 内部 dev 6/300，非独立外部验证；沿用历史披露），不含 Val-Seen 结果。
- 详见 `reports/EXPERT_QUALITY_AUDIT.md`、`reports/SMOKE_TEST_REPORT.md`、`data/quality_source_audit.json`。

## 5. SWGA 全部 2498 条闭环测试结果

- 任务集：Val-Seen 2498 条（24 maps），严格 manifest 顺序 0→2497 单进程完整连续执行，无分片；单任务逐条 fsync journal；无缺失/重复；奖励公式逐任务审计通过（最大误差 5.551e-16；历史SR序列/步奖励和/零服务处理一致）。
- SWGA 结果：R_avg = **0.710155**；SR = **55.2042%**（成功 1379 / 失败 1119）；L_succ = **108.2352 ms**；C_succ = **5384.7464 ms**；SLE = **0.417603**（SLE×100=41.7603）；LCSR@120 = **41.4331%**。
- 一致性：`|SLE - SR*(1-0.9*L_succ/400)| = 5.551e-16`；`|R_success+R_failure-R_avg| = 8.882e-16`；`R_success=0.417603` 与 SLE 一致。
- 原始奖励分解：成功贡献 0.417603，失败贡献 0.292551，失败奖励占比 41.20%；失败条件平均奖励 0.6531，失败有服务任务平均单步时延 109.74 ms。

## 6. K11-A 七种 DRL 与四种固定策略统一对比

所有 11 策略从逐任务原始 journal 重新计算（未使用历史四舍五入均值）；K11-A DRL 为最新 6000 Episode 范围内 C1 选中检查点 Val-Seen 结果；固定策略 Min-Latency/Max-Quality-SR/RAGA-SR 复用历史，SWGA 新跑；RAGA-F1 不在本表。

| 策略 | 类型 | R_avg | SR | 成功/失败 | L_succ(ms) | C_succ(ms) | SLE | SLE×100 | LCSR@120 |
|---|---|---|---|---|---|---|---|---|---|
| DQN | DRL | 0.689833 | 53.72% | 1342/1156 | 115.319 | 5875.74 | 0.397836 | 39.7836 | 34.19% |
| DDQN | DRL | 0.690177 | 51.64% | 1290/1208 | 113.921 | 5506.29 | 0.384044 | 38.4044 | 35.71% |
| Dueling DQN | DRL | 0.686028 | 53.52% | 1337/1161 | 114.649 | 5768.60 | 0.397161 | 39.7161 | 35.43% |
| PPO | DRL | 0.689099 | 54.24% | 1355/1143 | 116.762 | 5883.61 | 0.399928 | 39.9928 | 33.79% |
| SAC | DRL | 0.713284 | 42.83% | 1070/1428 | 102.103 | 4160.71 | 0.329939 | 32.9939 | 34.95% |
| TD3 | DRL | 0.677462 | 39.75% | 993/1505 | 116.722 | 4176.51 | 0.293120 | 29.3120 | 23.18% |
| DDPG | DRL | 0.700394 | 51.40% | 1284/1214 | 111.194 | 5339.04 | 0.385412 | 38.5412 | 36.91% |
| Min-Latency | Fixed | 0.745031 | 48.24% | 1205/1293 | 91.031 | 4265.80 | 0.383583 | 38.3583 | 43.71% |
| Max-Quality-SR | Fixed | 0.567215 | 58.33% | 1457/1041 | 171.990 | 8887.21 | 0.357556 | 35.7556 | 7.21% |
| RAGA-SR | Fixed | 0.744879 | 49.04% | 1225/1273 | 91.068 | 4256.59 | 0.389910 | 38.9910 | 44.44% |
| SWGA | Fixed | 0.710155 | 55.20% | 1379/1119 | 108.235 | 5384.75 | 0.417603 | 41.7603 | 41.43% |

- LCSR 指标主定义为 τ=120ms；完整阈值曲线（τ=80–400ms 的成功且累计时延≤τ 任务比例）见 `data/lcsr_threshold_sensitivity.csv`，阈值敏感性全表覆盖 11 策略。

## 7. 原始奖励排名

| 排名 | 策略 | 类型 | R_avg | SR | L_succ(ms) | 失败奖励贡献 | 失败奖励占比 |
|---|---|---|---|---|---|---|---|
| 1 | Min-Latency | Fixed | 0.745031 | 48.24% | 91.031 | 0.361448 | 48.51% |
| 2 | RAGA-SR | Fixed | 0.744879 | 49.04% | 91.068 | 0.354970 | 47.65% |
| 3 | SAC | DRL | 0.713284 | 42.83% | 102.103 | 0.383346 | 53.74% |
| 4 | SWGA | Fixed | 0.710155 | 55.20% | 108.235 | 0.292551 | 41.20% |
| 5 | DDPG | DRL | 0.700394 | 51.40% | 111.194 | 0.314982 | 44.97% |
| 6 | DDQN | DRL | 0.690177 | 51.64% | 113.921 | 0.306132 | 44.36% |
| 7 | DQN | DRL | 0.689833 | 53.72% | 115.319 | 0.291998 | 42.33% |
| 8 | PPO | DRL | 0.689099 | 54.24% | 116.762 | 0.289171 | 41.96% |
| 9 | Dueling DQN | DRL | 0.686028 | 53.52% | 114.649 | 0.288867 | 42.11% |
| 10 | TD3 | DRL | 0.677462 | 39.75% | 116.722 | 0.384342 | 56.73% |
| 11 | Max-Quality-SR | Fixed | 0.567215 | 58.33% | 171.990 | 0.209659 | 36.96% |

注意：R_avg 包含失败任务低时延产生的正奖励；SLE 仅计入成功任务的质量-时延乘积，因此 R_avg 高不代表综合服务效率高。
- 低时延失败造成的 R_avg 抬升分析：失败任务 S_i=0，无成功奖励项，但只要任务中仍有有效服务步，奖励 `R_i=0.1*S_i+0.9*(1-L_i/400)` 仍为 `0.9*(1-L_i/400)` 的正值；失败越早/单步时延越低，其失败奖励越接近 0.9。实际失败奖励占比最高的是 TD3（56.73%）。例如 Min-Latency R_avg=0.745031 中失败贡献 0.361448（48.51%），SLE 仅 0.383583；SAC R_avg=0.713284 中失败贡献 0.383346（53.74%），SLE 仅 0.329939；SWGA R_avg=0.710155 中失败贡献 0.292551（41.20%），SLE=0.417603。因此 R_avg 排名需与失败奖励占比/SLE 联合解读，不能直接等同于综合服务效率。

## 8. SLE 综合评分排名

| 排名 | 策略 | 类型 | SLE | SLE×100 | SR | L_succ(ms) | LCSR@120 |
|---|---|---|---|---|---|---|---|
| 1 | SWGA | Fixed | 0.417603 | 41.7603 | 55.20% | 108.235 | 41.43% |
| 2 | PPO | DRL | 0.399928 | 39.9928 | 54.24% | 116.762 | 33.79% |
| 3 | DQN | DRL | 0.397836 | 39.7836 | 53.72% | 115.319 | 34.19% |
| 4 | Dueling DQN | DRL | 0.397161 | 39.7161 | 53.52% | 114.649 | 35.43% |
| 5 | RAGA-SR | Fixed | 0.389910 | 38.9910 | 49.04% | 91.068 | 44.44% |
| 6 | DDPG | DRL | 0.385412 | 38.5412 | 51.40% | 111.194 | 36.91% |
| 7 | DDQN | DRL | 0.384044 | 38.4044 | 51.64% | 113.921 | 35.71% |
| 8 | Min-Latency | Fixed | 0.383583 | 38.3583 | 48.24% | 91.031 | 43.71% |
| 9 | Max-Quality-SR | Fixed | 0.357556 | 35.7556 | 58.33% | 171.990 | 7.21% |
| 10 | SAC | DRL | 0.329939 | 32.9939 | 42.83% | 102.103 | 34.95% |
| 11 | TD3 | DRL | 0.293120 | 29.3120 | 39.75% | 116.722 | 23.18% |

- 最高 SLE 策略：**SWGA**（SLE=0.417603）；最高 DRL：**PPO**（0.399928）；最高固定启发式：**SWGA**（0.417603）；SWGA 排名第 **1/11**。

## 9. SWGA 专家与 MEC 选择行为

- 每策略专家选择占比（服务步）：
| 策略 | small% | medium% | ts% | tm% | large% | Top1专家 | 专家HHI | 归一化熵 | MEC节点数据可用 |
|---|---|---|---|---|---|---|---|---|---|
| Min-Latency | 19.38% | 15.30% | 19.82% | 25.09% | 20.41% | tm (25.09%) | 0.2049 | 0.9925 | False |
| Max-Quality-SR | 0.00% | 0.00% | 100.00% | 0.00% | 0.00% | ts (100.00%) | 1.0000 | -0.0000 | False |
| RAGA-SR | 19.25% | 11.03% | 24.01% | 23.39% | 22.32% | ts (24.01%) | 0.2114 | 0.9801 | False |
| SWGA | 2.69% | 0.00% | 58.97% | 3.53% | 34.81% | ts (58.97%) | 0.4709 | 0.5556 | True |
| PPO | 34.68% | 0.00% | 27.37% | 37.90% | 0.05% | tm (37.90%) | 0.3388 | 0.6792 | True |
| DQN | 13.65% | 14.12% | 22.25% | 25.73% | 24.25% | tm (25.73%) | 0.2131 | 0.9789 | True |
| Dueling DQN | 18.84% | 17.06% | 22.90% | 24.64% | 16.56% | tm (24.64%) | 0.2052 | 0.9921 | True |

- SWGA 10 个 MEC 节点选择次数/占比：MEC0=1658 (0.86%), MEC1=0 (0.00%), MEC2=44434 (23.08%), MEC3=1010 (0.52%), MEC4=25140 (13.06%), MEC5=3531 (1.83%), MEC6=0 (0.00%), MEC7=69108 (35.89%), MEC8=5783 (3.00%), MEC9=41891 (21.76%)
- SWGA 5 专家选择次数/占比：small=5189 (2.69%), medium=0 (0.00%), ts=113542 (58.97%), tm=6793 (3.53%), large=67031 (34.81%)
- SWGA 成功任务专家分布：small=1.73%, medium=0.00%, ts=61.36%, tm=3.62%, large=33.29%（成功 1379 条，服务步 68241）
- SWGA 失败任务专家分布：small=3.22%, medium=0.00%, ts=57.65%, tm=3.48%, large=35.65%（失败 1119 条，服务步 124314）
- SWGA 决策步数：平均每任务 77.08；成功任务平均 49.49；失败任务平均 111.09；平均有效服务步数 77.08。
- SWGA MEC 切换：总切换 4483 次；每任务平均 1.795 次；相邻服务步切换频率 2.36%；至少切换1次任务占比 75.46%。
- SWGA 无可用 MEC：总出现 0 次；涉及任务 0 条；终止原因分布：`{'premature_stop': 238, 'success': 1379, 'out_of_bounds': 585, 'step_cap': 296}`。
- SWGA 候选可行 MEC 数量：均值 9.968，最小 9，最大 10；分布 {'9': 6116, '10': 186439}。
- SWGA 同专家节点低时延选择：可比步 191955，选择同专家最低时延节点 191955（比例 100.00%）；说明同专家多节点部署时 SWGA 按更低当前服务时延选择。
- 专家偏好差异（总变差距离 TV，0=相同，1=完全不相交）：SWGA vs RAGA-SR=0.4744；vs Max-Quality-SR=0.4103；vs PPO=0.6636；vs DQN=0.4727；vs Dueling DQN=0.5432；vs Min-Latency=0.5356。
- 历史行为数据缺失说明：Min-Latency、Max-Quality-SR、RAGA-SR 历史 journal 无逐任务 MEC 节点计数 `selected_mec_counts`，统一标记 UNAVAILABLE，不伪造、不重跑历史策略；专家选择计数在历史 journal 中存在故完整对比。PPO/DQN/Dueling DQN 先前新跑任务含真实逐节点 MEC 计数。

## 10. 固定策略随机混合参考边界变化（3固定 vs 新4固定）

定义：固定策略权重 w_j≥0, Σw_j=1；`p_mix=Σw_j p_j`，`L_mix=Σ(w_j p_j L_j)/p_mix`（条件成功时延加权，不是普通线性平均）。可实现集合为固定点 `(p_j, p_j L_j)` 的凸包；下凸包给出每个 `p_mix` 的最小 `L_mix`。
- **精确相同 SR**：要求 `p_mix = SR_DRL`；仅当 DRL SR 位于固定可达到 [min p, max p] 内可行，范围外标 out_of_range，不外推。
- **至少满足目标 SR**：要求 `p_mix ≥ SR_DRL`，在该集合中最小化 L_mix；若目标 SR 高于固定最大 SR 则不可行。
- **时延预算约束**：要求 `L_mix ≤ L_DRL`，最大化 p_mix；无可行混合则标不可行，不外推。
- 原 3 固定（Min-Latency/Max-Quality-SR/RAGA-SR）下凸包顶点：[('min_latency', 0.482386, 91.0314), ('raga_sr', 0.490392, 91.0677), ('max_quality_sr', 0.583267, 171.9898)]；SR范围 0.482386–0.583267。
- 新 4 固定（加入 SWGA）下凸包顶点：[('min_latency', 0.482386, 91.0314), ('raga_sr', 0.490392, 91.0677), ('swga', 0.552042, 108.2352), ('max_quality_sr', 0.583267, 171.9898)]；SR范围 0.482386–0.583267。
- 参考边界移动：4-fixed 相比 3-fixed 最大可达 SR 变化 +0.0000pp，最小 SR 变化 +0.0000pp；SWGA 在 (SR=55.2042%, L_succ=108.2352ms) 处成为新的下凸包顶点，原 RAGA-SR→Max-Quality-SR 边界段被拆分为 RAGA-SR→SWGA 与 SWGA→Max-Quality-SR 两段（中等 SR 区间的理论最小 L_mix 下移，即可用更低成功条件时延达到同一混合 SR；可达 SR 范围端点不变）。下凸包顶点/段变化详见 `data/boundary_summary.json` 与 `data/drl_vs_boundary_*.csv`。

### 7 DRL 对 3-fixed vs 4-fixed 参考边界对比
| DRL | old等SR省时延ms | new等SR省时延ms | old≥SR省时延ms | new≥SR省时延ms | old预算maxSR% | new预算maxSR% | old精确突破 | new精确突破 | old≥SR突破 | new≥SR突破 | old预算突破 | new预算突破 | old任一突破 | new任一突破 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DQN | 20.055 | -10.849 | 20.055 | -10.849 | 51.497 | 55.535 | True | False | True | False | True | False | True | False |
| DDQN | 2.754 | -15.108 | 2.754 | -15.108 | 51.348 | 55.469 | True | False | True | False | True | False | True | False |
| Dueling DQN | 18.991 | -10.704 | 18.991 | -10.704 | 51.425 | 55.503 | True | False | True | False | True | False | True | False |
| PPO | 23.063 | -10.946 | 23.063 | -10.946 | 51.651 | 55.602 | True | False | True | False | True | False | True | False |
| SAC | out_of_range | out_of_range | -11.072 | -11.072 | 50.128 | 52.832 | False | False | False | False | False | False | False | False |
| TD3 | out_of_range | out_of_range | -25.690 | -25.690 | 51.646 | 55.600 | False | False | False | False | False | False | False | False |
| DDPG | 3.225 | -13.063 | 3.225 | -13.063 | 51.061 | 55.342 | True | False | True | False | True | False | True | False |

- 表中 `out_of_range` 表示 DRL 的 SR 超出固定策略混合可达 SR 范围而不可精确匹配（不向外推），`infeasible` 表示对应约束下无可行固定混合；所有原始可行性与数值见 `data/boundary_breakthrough_comparison.csv`。

- 突破计数（点估计，7 DRL）：old3 exact/at-least/budget/any/primary = 5/5/5/5/5；new4 = 0/0/0/0/0。
- 新增 SWGA 后仍突破的 DRL（new4，按明确的任一/主判据）：any=[]；primary(at-least或budget)=[]。
- Pareto 非支配关系新4集合见 `data/pareto_analysis_new4.csv`；旧3见 `pareto_analysis_old3.csv`。

## 11. Bootstrap 统计结果（地图簇配对，10000次，seed=20261222）

- 方法：按 `map_id` 聚类（24 个地图，24 maps），有放回均匀重采样地图；11 策略共享完全相同的重采样任务集合；10000 次，seed=20261222；95% percentile CI；所有指标由原始逐任务行重算。多重比较：完整 11 策略 55 对按 (scope,metric) 做 Holm/BH；聚焦 6 对按 (focus_label,metric) 校正；显著性需 Holm 校正 p<0.05 且 95%CI 不含 0。
- 限制：DRL 单训练 seed；Bootstrap 只反映 Val-Seen 任务/地图抽样不确定性，不含训练 seed 方差；SWGA 确定性无训练 seed。

| 聚焦比较(A−B) | 指标 | A | B | diff | 95%CI | p_boot | Holm p | CI不含0 | Holm显著 |
|---|---|---|---|---|---|---|---|---|---|
| SWGA vs RAGA-SR | sr | 0.552042 | 0.490392 | 0.061649 | [0.039016, 0.087927] | 0.00000 | 0.00000 | True | True |
| SWGA vs RAGA-SR | l_succ_ms | 108.235161 | 91.067679 | 17.167482 | [14.832479, 19.553791] | 0.00000 | 0.00000 | True | True |
| SWGA vs RAGA-SR | sle | 0.417603 | 0.389910 | 0.027694 | [0.011366, 0.046531] | 0.00060 | 0.00060 | True | True |
| SWGA vs RAGA-SR | lcsr_120 | 0.414331 | 0.444355 | -0.030024 | [-0.052596, -0.001290] | 0.04320 | 0.04320 | True | True |
| SWGA vs Min-Latency | sr | 0.552042 | 0.482386 | 0.069656 | [0.042482, 0.102453] | 0.00000 | 0.00000 | True | True |
| SWGA vs Min-Latency | l_succ_ms | 108.235161 | 91.031444 | 17.203717 | [14.859285, 19.638331] | 0.00000 | 0.00000 | True | True |
| SWGA vs Min-Latency | sle | 0.417603 | 0.383583 | 0.034020 | [0.013995, 0.058428] | 0.00020 | 0.00020 | True | True |
| SWGA vs Min-Latency | lcsr_120 | 0.414331 | 0.437150 | -0.022818 | [-0.049963, 0.012899] | 0.19260 | 0.19260 | False | False |
| SWGA vs Max-Quality-SR | sr | 0.552042 | 0.583267 | -0.031225 | [-0.046308, -0.013857] | 0.00080 | 0.00080 | True | True |
| SWGA vs Max-Quality-SR | l_succ_ms | 108.235161 | 171.989837 | -63.754676 | [-72.330145, -53.383353] | 0.00000 | 0.00000 | True | True |
| SWGA vs Max-Quality-SR | sle | 0.417603 | 0.357556 | 0.060048 | [0.049313, 0.073253] | 0.00000 | 0.00000 | True | True |
| SWGA vs Max-Quality-SR | lcsr_120 | 0.414331 | 0.072058 | 0.342274 | [0.301979, 0.385306] | 0.00000 | 0.00000 | True | True |
| PPO vs SWGA | sr | 0.542434 | 0.552042 | -0.009608 | [-0.033060, 0.008200] | 0.32980 | 0.32980 | False | False |
| PPO vs SWGA | l_succ_ms | 116.762476 | 108.235161 | 8.527315 | [2.963507, 15.082762] | 0.00080 | 0.00080 | True | True |
| PPO vs SWGA | sle | 0.399928 | 0.417603 | -0.017675 | [-0.038464, -0.002165] | 0.02140 | 0.02140 | True | True |
| PPO vs SWGA | lcsr_120 | 0.337870 | 0.414331 | -0.076461 | [-0.124363, -0.037988] | 0.00000 | 0.00000 | True | True |
| DQN vs SWGA | sr | 0.537230 | 0.552042 | -0.014812 | [-0.039940, 0.006536] | 0.18400 | 0.18400 | False | False |
| DQN vs SWGA | l_succ_ms | 115.319394 | 108.235161 | 7.084233 | [3.358256, 11.153501] | 0.00000 | 0.00000 | True | True |
| DQN vs SWGA | sle | 0.397836 | 0.417603 | -0.019768 | [-0.038840, -0.003530] | 0.01460 | 0.01460 | True | True |
| DQN vs SWGA | lcsr_120 | 0.341873 | 0.414331 | -0.072458 | [-0.123597, -0.032605] | 0.00000 | 0.00000 | True | True |
| Dueling DQN vs SWGA | sr | 0.535228 | 0.552042 | -0.016813 | [-0.040319, 0.003437] | 0.10540 | 0.10540 | False | False |
| Dueling DQN vs SWGA | l_succ_ms | 114.648876 | 108.235161 | 6.413715 | [2.275007, 11.221372] | 0.00100 | 0.00100 | True | True |
| Dueling DQN vs SWGA | sle | 0.397161 | 0.417603 | -0.020443 | [-0.040547, -0.003579] | 0.01660 | 0.01660 | True | True |
| Dueling DQN vs SWGA | lcsr_120 | 0.354283 | 0.414331 | -0.060048 | [-0.091790, -0.027709] | 0.00060 | 0.00060 | True | True |

## 12. 主要实验结论与 10 个问题回答

**（1）SWGA 与 RAGA-SR 相比是否实现 SR 提升？**
- 是：SWGA SR=55.2042%，RAGA-SR=49.0392%，差值（SWGA−RAGA-SR）=**+6.1649pp**。 Bootstrap 95%CI [3.9016, 8.7927]pp，Holm p=0.00000，Holm显著=True。
**（2）相应的成功任务平均单步时延增加了多少？**
- SWGA L_succ=108.2352 ms，RAGA-SR=91.0677 ms，差值=**+17.1675 ms**（+18.851%）。
  - Bootstrap diff 95%CI [14.8325, 19.5538]ms，Holm p=0.00000，Holm显著=True。
**（3）SWGA 的 SLE 是否超过 RAGA-SR？**
- 是：SWGA SLE=0.417603（×100=41.7603），RAGA-SR SLE=0.389910，差值 SWGA−RAGA = **+0.027694**。 Bootstrap 95%CI [0.011366, 0.046531]，Holm p=0.00060，Holm显著=True。
**（4）SWGA 是否出现类似 Max-Quality-SR 的专家集中现象？**
- SWGA Top1 专家=ts，占有率 58.97%，专家 HHI=0.4709，归一化熵=0.5556；Max-Quality-SR Top1=ts（100.00%），HHI=1.0000，熵=-0.0000；RAGA-SR Top1=ts（24.01%），HHI=0.2114，熵=0.9801。
- SWGA vs Max-Quality-SR 专家分布 TV=0.4103；vs RAGA-SR TV=0.4744。
- 判断：SWGA 未呈现类似 Max-Quality-SR 的极端单一专家高集中现象；Max-Quality-SR 呈现极端高集中。SWGA 虽有明显 ts 偏好（58.97%）但并非单一专家锁定（HHI=0.4709 < Max-Quality-SR 的 1.0000），乘性效用仍偏好高 Q 低时延专家，并在同专家两节点间选择更低时延节点；实际分布与 Max-Quality-SR 的 TV 距离为 0.4103，需结合上述占有率客观判断。
**（5）PPO、DQN 和 Dueling DQN 是否仍具有综合优势？**
- PPO vs SWGA：ΔSLE=-0.017675，ΔSR=-0.961pp，ΔL_succ=+8.527ms，ΔR_avg=-0.021056。综合 SLE 低于 SWGA
- DQN vs SWGA：ΔSLE=-0.019768，ΔSR=-1.481pp，ΔL_succ=+7.084ms，ΔR_avg=-0.020322。综合 SLE 低于 SWGA
- Dueling DQN vs SWGA：ΔSLE=-0.020443，ΔSR=-1.681pp，ΔL_succ=+6.414ms，ΔR_avg=-0.024127。综合 SLE 低于 SWGA
- Bootstrap SLE 差值（DRL−SWGA）：PPO 95%CI [-0.038464, -0.002165]，Holm显著=True；DQN 95%CI [-0.038840, -0.003530]，显著=True；Dueling DQN 95%CI [-0.040547, -0.003579]，显著=True。
**（6）七种 DRL 中有多少算法的 SLE 超过 SWGA？**
- **0/7**：[]。完整排名见第8节。
**（7）加入 SWGA 后，有多少 DRL 仍然能够突破固定策略随机混合性能参考边界？**
- 明确区分约束定义后（点估计，7 DRL）：旧3固定 exact-SR/at-least-SR/latency-budget/any/primary 突破数 = 5/5/5/5/5；新4固定（含 SWGA）= 0/0/0/0/0。
- 按较稳健主判据（at-least-SR 时延突破 OR latency-budget SR 突破），加入 SWGA 后仍突破的 DRL 为：[]；超过相同 SR 固定混合最低时延（exact）者：[]；超过相同时延预算固定混合最高 SR 者：[]。
**（8）SWGA 是否适合作为后续论文中的正式启发式基线？**
- 建议：**可以保留作为正式启发式基线（但需与 RAGA-SR/Min-Latency 并列报告并说明定位）**。依据：SWGA SLE 排名第 1/11（0.417603），SR=55.20%、L_succ=108.24ms、LCSR@120=41.43%；相对 RAGA-SR ΔSLE=+0.027694、ΔSR=+6.165pp，提供了不同的 SR-时延权衡参照。
- 论文定位建议：将 SWGA 作为“直接采用 SLE 乘性成功加权效用的静态质量先验贪心基线”与 RAGA-SR/Min-Latency/Max-Quality-SR 一并呈现，明确其 Q_SR 训练侧校准来源、确定性/无历史适应与 MEC-per-task 逐步重选特性。
**（9）当前 PPO 需要进一步改善的是导航成功率、端边协同服务时延，还是两个目标均需要改善？**
- PPO（SR=54.24%，L_succ=116.76ms，SLE=0.399928） vs SWGA（SR=55.20%，L_succ=108.24ms，SLE=0.417603）：ΔSR=-0.961pp，ΔL_succ=+8.527ms。
- vs Min-Latency（SR=48.24%，L_succ=91.03ms）：PPO ΔSR=+6.005pp，ΔL_succ=+25.731ms；vs RAGA-SR：ΔSR=+5.204pp，ΔL_succ=+25.695ms。
- 判断：相对 SWGA 两个目标均处劣势（SR 更低且时延更高）；同时与 Min-Latency/RAGA-SR 相比 PPO 的时延存在明显差距，因此若要提升 SLE，需同时关注时延效率（尤其成功单步时延）与在更高 SR 下保持时延不恶化，而非只看单一目标。
**（10）结合 SWGA 实际行为，分析 DRL 长期决策相对于静态质量先验贪心决策的潜在优势与局限。**
- SWGA 是静态 Q_SR 先验 + 当前步骤 d_coll_ms 的即时贪心；行为统计显示 Top1 专家=ts（58.97%）、HHI=0.4709、MEC 切换频率=2.36%/step、同专家可比步中选最低时延占比 100.00%；不利用历史任务成功率 H_i 适应或任务级长期规划。
- 优势/局限对照：在 K11-A 上，SLE 排名前 7 中 DRL 占 0/7 高于 SWGA（若为 7/7 则所有 DRL 均高于 SWGA）；SWGA 的优势在于透明、无需训练、可解释且计算即时；其局限是只根据静态 Q 与当前时延贪心，可能过度偏好高 Q 专家或无法根据任务进度/导航不确定性/跨步时延-成功率耦合自适应，也难以在全局任务成功率与能耗/时延之间做长期折中。DRL 的潜在优势在于可通过状态中的历史 SR、位置、预测器特征与学习到的价值函数适应任务进程；但当前 DRL 策略库中也存在以低时延失败换高 R_avg、或时延偏高的现象，需结合 Bootstrap 显著性与实际策略选择评估，而非笼统断言 DRL 更优。

## 13. 复现文件、GitHub 链接与最终 12 项汇报

- 实际实验耗时：从正式测试启动 2026-12-23 10:58:52 到最终生成约 **1.90 h**（正式 SWGA 闭环测试 105.16 min）。
- 最终 GitHub commit 与链接：见 `final_status/FINAL_GITHUB_STATE.json` 与 `K11A_SWGA_COMPLETION_MANIFEST.json`（result commit=`9bbca7d14baccd2433ea23c5c4b815334bfaf1ae`（stage/result commit，远端核验通过）；metadata 核验提交见最终汇报）。
- 12 项数据：
  1. SWGA 平均原始奖励：**0.710155**。
  2. SWGA 成功率：**55.2042%**，成功任务数 **1379**，失败 1119。
  3. SWGA 成功任务平均单步时延：**108.2352 ms**。
  4. SWGA 成功任务平均累积时延：**5384.7464 ms**。
  5. SWGA SLE：**0.417603**（×100=41.7603），11 策略排名 **1/11**，固定策略排名 **第 1/4**。
  6. SWGA vs RAGA-SR：ΔR_avg=-0.034725，ΔSR=+6.1649pp，ΔL_succ=+17.1675ms，ΔSLE=+0.027694，ΔLCSR@120=-3.0024pp。
  7. PPO/DQN/Dueling DQN vs SWGA（DRL−SWGA）：
     - PPO：ΔSLE=-0.017675，ΔSR=-0.961pp，ΔL_succ=+8.527ms，ΔR_avg=-0.021056。
     - DQN：ΔSLE=-0.019768，ΔSR=-1.481pp，ΔL_succ=+7.084ms，ΔR_avg=-0.020322。
     - Dueling DQN：ΔSLE=-0.020443，ΔSR=-1.681pp，ΔL_succ=+6.414ms，ΔR_avg=-0.024127。
  8. 加入 SWGA 后仍突破固定策略随机混合参考边界的 DRL 数量：exact-SR=0/7；at-least-SR=0/7；latency-budget=0/7；any=0/7；primary(at-least或budget)=0/7；名单：[]。
  9. 是否建议保留 SWGA 作为论文正式基线：建议保留为正式启发式基线之一（配合 RAGA-SR/Min-Latency 等并列）（详见问题8客观依据）。
  10. 实际实验耗时：约 **1.90 h**（正式 SWGA 闭环 105.16 min）。
  11. 最终 GitHub commit hash 与 12. 报告/CSV/图片固定链接：见以下远端核验块（metadata 提交链接）。

## 14. 局限性与诚实性说明

- 单训练 seed 的 DRL 结果仅作为既有结果复用，不重新训练；Bootstrap 仅评估 Val-Seen 任务/地图采样不确定性，不能代表训练随机性方差。
- 历史 Min-Latency/Max-Quality-SR/RAGA-SR 等策略的逐节点 MEC 计数缺失，未伪造也未重跑；专家选择统计完整。
- 本次未展示 K10-A、未展示 RAGA-F1；所有结论仅针对 K11-A 11 策略。
- 参考边界为固定策略按任务独立随机混合的凸包理论参考，不是部署策略；exact equal SR 与 at-least SR 定义已明确区分，超出可行域均如实标注未外推。
- SWGA 与 DRL 的优劣按实际结果客观报告，未调整 SWGA 公式/Q/环境/奖励/评价方式。

## 15. GitHub 提交与远端核验

- 结果提交（result commit，已推送并远端核验）：`9bbca7d14baccd2433ea23c5c4b815334bfaf1ae`
- 固定链接（result commit）：
  - 报告：`https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/9bbca7d14baccd2433ea23c5c4b815334bfaf1ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_swga_evaluation/K11A_SWGA_FINAL_REPORT.md`
  - 数据/CSV 目录：`https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/9bbca7d14baccd2433ea23c5c4b815334bfaf1ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_swga_evaluation/data`
  - SWGA 逐任务 CSV：`https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/9bbca7d14baccd2433ea23c5c4b815334bfaf1ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_swga_evaluation/val_seen/swga/tasks.csv`
  - 指标 CSV：`https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/9bbca7d14baccd2433ea23c5c4b815334bfaf1ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_swga_evaluation/data/K11A_11POLICY_METRICS.csv`
  - 图表目录：`https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/9bbca7d14baccd2433ea23c5c4b815334bfaf1ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_swga_evaluation/plots`
- metadata 核验提交随后包含本链接块及最终远端核验记录，最终汇报使用 metadata 提交固定链接。
