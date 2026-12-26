# K11-A-PPO-FixedLR 最终实验报告

- 生成时间：2026-12-27 01:07:18
- 最终结果提交（Stage 3，已验证远程）：`27e74251824a16488a8d03a767837820700db204`
- 完成清单：`K11A_PPO_FIXEDLR_COMPLETION_MANIFEST.json`（验收通过 22/22）
- 实验名称：K11-A-PPO-FixedLR；分支：`exp/citynav-mec-fixed50m-topdown`
- 两组新增正式训练：`K11-A-PPO-FixedLR-2`（hidden [256,256]，固定 LR 2e-4，6000 Episode）、`K11-A-PPO-FixedLR-3`（hidden [256,256]，固定 LR 3e-4，6000 Episode），均从 Episode 0 随机初始化、seed=42，共 12000 Episode。
- 历史对照：Original K11-A PPO（hidden [256,256]，LR 3e-4→1e-4 前4000线性衰减后保持1e-4），复用已验证同一条真实训练轨迹前6000 Episode（5001–6000 来自同一续训记录）。
- **范围声明**：仅训练及训练日志分析；未执行 Dev-300、C1、Val-Seen、Val-Unseen、Test、固定策略或任何闭环测试；未新增其他改进/训练任务；未修改奖励/状态/动作/专家/预测器/历史结果；单随机种子（42）训练日志观测，不构成统计显著性，不将训练 SLE 代理描述为 Val-Seen 闭环 SLE。

## 0. 结论摘要（先结论，后数据）

1. **PPO-FixedLR-2（2e-4）**：末500（5501–6000）Reward **0.6389**、SR **50.40%**、成功单步时延 **134.77 ms**；较 Original PPO 末500：Reward **-0.0340**、SR **-2.20 pp**、时延 **+12.27 ms**；首500→末500 Reward提升 **0.0900**（16.40%）。
2. **PPO-FixedLR-3（3e-4）**：末500 Reward **0.6461**、SR **45.80%**、成功单步时延 **134.11 ms**；较 Original PPO 末500：Reward **-0.0269**、SR **-6.80 pp**、时延 **+11.61 ms**；首500→末500 Reward提升 **0.1011**（18.55%）。
3. **Original PPO 对照**：末500 Reward **0.6730**、SR **52.60%**、成功单步时延 **122.50 ms**；末1000（5001–6000）Reward **0.6736**；首500→末500 Reward提升 **0.1235**。
4. **稳定性/动作集中（末1000）**：M100 Reward std：Original **0.0103**、Fixed2 **0.0071**、Fixed3 **0.0081**；动作归一化熵/最大节点份额/高集中比例：Original 0.6736/0.3526/0.3210；Fixed2 0.6501/0.4094/0.3830；Fixed3 0.4736/0.6411/0.6210。标准差较小不等同收敛更好；需结合奖励水平、斜率、SR 与时延综合判断。
5. **更新稳定性（末阶段均值，5001–6000）**：Fixed2 approx_kl=0.00406 / 0.00481，clip=0.0642，entropy=0.7879；Fixed3 approx_kl=0.00581 / 0.00509，clip=0.0649，entropy=0.4192。Original update-level 日志仅覆盖1–5000，5001–6000 缺失不伪造。
6. **学习率一致性**：Fixed2 history min/max=0.000200/0.000200、偏离 Episode=0、update层偏离=0；Fixed3 min/max=0.000300/0.000300、偏离 Episode=0、update层偏离=0。完整审计见 `LR_CONSISTENCY_AUDIT.md` / `lr_consistency_summary.csv`。

## 1. 训练完成度、网络/学习率与历史数据审计

| 任务 | variant | Episodes | 固定LR | 耗时(h) | updates | 开始 | 完成 |
|---|---|---|---|---|---|---|---|
| K11-A-PPO-FixedLR-2 | fixedlr_2 | 6000 | 0.0002 | 4.09 | 213 | None | 2026-12-27 00:44:29 |
| K11-A-PPO-FixedLR-3 | fixedlr_3 | 6000 | 0.0003 | 4.45 | 200 | None | 2026-12-27 01:06:13 |

- 预检审计 `audit/preflight_audit.json`: all_pass=True（10 项）；Original PPO vs 新实现单次更新 identity（历史真实 residual buffer，2e-4/3e-4）：参数/优化器/输出/指标误差均为 0（见 `audit/identity_update_checks.csv`）。
- 网络：严格 ActorCritic17 `Linear(159,256)-ReLU-Linear(256,256)-ReLU; pi=Linear(256,10); v=Linear(256,1)`，109579 参数；共享主干、禁用项均无；优化器 Adam(betas=(0.9,0.999), eps=1e-8, weight_decay=0)。
- 学习率：trainer 在每个 Episode 开始把全部优化器 param_group 设为固定目标值（2e-4 / 3e-4），不调用任何线性/余弦衰减、warmup、OneCycle、ReduceLROnPlateau 或 scheduler；保留原始 target KL 提前停止（1.5×0.02=0.03）。
- 历史 Original PPO 6000 数据：`HISTORICAL_PPO_REFERENCE_AUDIT.md` 核验 5000 行 D_ppo、5000 行 GD 复现、7000 行续训前5000字段完全一致；7000行 Episode 连续 1..7000；5000→7000 续训来源 `D_ppo last.pt` episode 5000（SHA一致）；Original 对照严格取同一轨迹 1..6000；LR 3e-4→1e-4 前4000线性后保持1e-4。

## 2. 三组学习率核心训练结果（统一 1–6000；12 个 500 窗口 + 汇总窗口）

| 配置 | 首500 Reward | 末500 Reward | 末1000 Reward | Reward绝对提升 | 相对提升% | 首500 SR | 末500 SR | SR提升 | 首500时延ms | 末500时延ms | 时延降低ms | 时延降低% | 末1000 M100 std | 末1000 M200 std | 末1000 M100斜率 | 末1000 M200斜率 | M100最大回撤 | 末500 SLE_train |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Original PPO | 0.5494 | 0.6730 | 0.6736 | 0.1235 | 22.48% | 47.20% | 52.60% | 5.40 pp | 175.09 | 122.50 | 52.59 | 30.04% | 0.0103 | 0.0066 | 0.0000083 | 0.0000078 | 0.0471 | 0.3810 |
| PPO-FixedLR-2 | 0.5489 | 0.6389 | 0.6349 | 0.0900 | 16.40% | 47.60% | 50.40% | 2.80 pp | 175.72 | 134.77 | 40.95 | 23.30% | 0.0071 | 0.0050 | 0.0000083 | 0.0000118 | 0.0524 | 0.3512 |
| PPO-FixedLR-3 | 0.5450 | 0.6461 | 0.6493 | 0.1011 | 18.55% | 44.80% | 45.80% | 1.00 pp | 178.04 | 134.11 | 43.93 | 24.68% | 0.0081 | 0.0044 | -0.0000040 | -0.0000037 | 0.0427 | 0.3198 |

- 全窗口完整指标（平均奖励/标准差、SR、成功单步/累积时延、全任务平均单步时延、平均导航步数、成功/失败导航步数、失败类型占比、主要 MEC 节点份额、专家类型选择比例、动作归一化熵、PPO策略熵、LR min/max/mean）见 `data/ppo_window_metrics.csv`；改进/稳定性见 `data/ppo_improvements_stability.csv`。
- 统计口径：平均奖励/SR 统计全部任务；成功时延仅成功任务先任务内平均再等权平均，失败/零服务不填0；无成功窗口记 NaN；SLE_train 仅为训练代理指标，不是闭环 Val-Seen 结果。

## 3. 逐配置分析与动作/专家集中

### Original PPO
- 末500：Reward 0.6730、SR 52.60%、成功单步时延 122.50 ms、成功累积时延 5757.03 ms、全任务平均单步时延 124.29 ms、平均导航步数 72.73。
- 失败类型占比（末500，占失败任务）：out_of_bounds 0.595、step_cap 0.207、premature_stop 0.198、collision 0.000、zero_service 0.000、other 0.000。
- 动作/专家：末1000 归一化动作熵 0.6736、最大节点份额 0.3526、最高频 MEC 节点 5、高集中 Episode 比例 0.3210、near_single=False；专家份额={"large": 0.056031475848982895, "medium": 0.01817953511733683, "small": 0.3541451572397243, "tm": 0.31353070848564335, "ts": 0.25811312330831265}；PPO策略熵末1000均值 0.7161、全期均值 1.1986。
- 稳定性：末1000 M100 Reward std 0.0103、M200 std 0.0066、SR std 6.10%、时延 std 4.24 ms；末1000 M100 首→末变化 0.0213、斜率 0.0000083/ep；最大回撤 0.0471。是否策略坍塌需结合 SR/奖励是否同步恶化判断，不仅依据动作集中。

### PPO-FixedLR-2
- 末500：Reward 0.6389、SR 50.40%、成功单步时延 134.77 ms、成功累积时延 6442.75 ms、全任务平均单步时延 138.43 ms、平均导航步数 72.92。
- 失败类型占比（末500，占失败任务）：out_of_bounds 0.629、step_cap 0.218、premature_stop 0.153、collision 0.000、zero_service 0.000、other 0.000。
- 动作/专家：末1000 归一化动作熵 0.6501、最大节点份额 0.4094、最高频 MEC 节点 3、高集中 Episode 比例 0.3830、near_single=False；专家份额={"large": 0.37878995747016053, "medium": 0.0664563040197558, "small": 0.0937165591987927, "tm": 0.41867197146384966, "ts": 0.04236520784744135}；PPO策略熵末1000均值 0.7730、全期均值 1.2834。
- 稳定性：末1000 M100 Reward std 0.0071、M200 std 0.0050、SR std 4.58%、时延 std 5.62 ms；末1000 M100 首→末变化 0.0220、斜率 0.0000083/ep；最大回撤 0.0524。是否策略坍塌需结合 SR/奖励是否同步恶化判断，不仅依据动作集中。

### PPO-FixedLR-3
- 末500：Reward 0.6461、SR 45.80%、成功单步时延 134.11 ms、成功累积时延 6550.69 ms、全任务平均单步时延 133.22 ms、平均导航步数 69.84。
- 失败类型占比（末500，占失败任务）：out_of_bounds 0.708、step_cap 0.144、premature_stop 0.148、collision 0.000、zero_service 0.000、other 0.000。
- 动作/专家：末1000 归一化动作熵 0.4736、最大节点份额 0.6411、最高频 MEC 节点 5、高集中 Episode 比例 0.6210、near_single=False；专家份额={"large": 0.01802209348140149, "medium": 0.021816218424854438, "small": 0.641265486596524, "tm": 0.2638084258759321, "ts": 0.05508777562128796}；PPO策略熵末1000均值 0.4851、全期均值 1.0442。
- 稳定性：末1000 M100 Reward std 0.0081、M200 std 0.0044、SR std 4.45%、时延 std 5.02 ms；末1000 M100 首→末变化 0.0027、斜率 -0.0000040/ep；最大回撤 0.0427。是否策略坍塌需结合 SR/奖励是否同步恶化判断，不仅依据动作集中。

## 4. 学习率与 PPO 更新稳定性

| 配置 | 阶段 | LR均值 | approx_kl | clip_fraction | policy_entropy | grad_before_clip | grad_after_clip | value_loss | explained_var | actual_ppo_epochs | early_stop_count | 缺失说明 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Original PPO | 1-500 | 0.0002875 | 0.00797 | 0.0852 | 2.2411 | 0.3976 | NaN | 0.00756 | NaN | 4.0 | 0 | Original PPO update-level logs only cove |
| Original PPO | 2001-2500 | 0.0001875 | 0.00444 | 0.0570 | 1.1870 | 0.6567 | NaN | 0.00217 | NaN | 4.0 | 0 | Original PPO update-level logs only cove |
| Original PPO | 3501-4000 | 0.0001125 | 0.00373 | 0.0461 | 0.8586 | 0.7468 | NaN | 0.00217 | NaN | 4.0 | 0 | Original PPO update-level logs only cove |
| Original PPO | 4501-5000 | 0.0001000 | 0.00341 | 0.0451 | 0.7115 | 0.8682 | NaN | 0.00195 | NaN | 4.0 | 0 | Original PPO update-level logs only cove |
| Original PPO | 5001-5500 | 0.0001000 | NaN | NaN | NaN | NaN | NaN | NaN | NaN |  | 0 | missing: Original PPO update-level logs  |
| Original PPO | 5501-6000 | 0.0001000 | NaN | NaN | NaN | NaN | NaN | NaN | NaN |  | 0 | missing: Original PPO update-level logs  |
| PPO-FixedLR-2 | 1-500 | 0.0002000 | 0.00728 | 0.0676 | 2.2260 | 0.4218 | 0.4197 | 0.00751 | 0.4448 | 4.0 | 0 |  |
| PPO-FixedLR-2 | 2001-2500 | 0.0002000 | 0.00535 | 0.0689 | 1.2805 | 0.6523 | 0.6409 | 0.00212 | 0.5894 | 4.0 | 0 |  |
| PPO-FixedLR-2 | 3501-4000 | 0.0002000 | 0.00519 | 0.0704 | 1.0034 | 0.6813 | 0.6623 | 0.00198 | 0.6296 | 4.0 | 0 |  |
| PPO-FixedLR-2 | 4501-5000 | 0.0002000 | 0.00518 | 0.0700 | 0.8630 | 0.7003 | 0.6726 | 0.00206 | 0.6020 | 4.0 | 0 |  |
| PPO-FixedLR-2 | 5001-5500 | 0.0002000 | 0.00406 | 0.0562 | 0.7464 | 0.6623 | 0.6413 | 0.00195 | 0.6213 | 4.0 | 0 |  |
| PPO-FixedLR-2 | 5501-6000 | 0.0002000 | 0.00481 | 0.0642 | 0.7879 | 0.6921 | 0.6720 | 0.00193 | 0.5937 | 4.0 | 0 |  |
| PPO-FixedLR-3 | 1-500 | 0.0003000 | 0.00749 | 0.0780 | 2.2153 | 0.4217 | 0.4202 | 0.00772 | 0.4898 | 4.0 | 0 |  |
| PPO-FixedLR-3 | 2001-2500 | 0.0003000 | 0.00555 | 0.0772 | 1.0988 | 0.6017 | 0.5897 | 0.00263 | 0.6140 | 4.0 | 0 |  |
| PPO-FixedLR-3 | 3501-4000 | 0.0003000 | 0.00473 | 0.0636 | 0.5958 | 0.5840 | 0.5661 | 0.00229 | 0.6017 | 4.0 | 0 |  |
| PPO-FixedLR-3 | 4501-5000 | 0.0003000 | 0.00511 | 0.0658 | 0.5480 | 0.6532 | 0.6240 | 0.00204 | 0.6223 | 4.0 | 0 |  |
| PPO-FixedLR-3 | 5001-5500 | 0.0003000 | 0.00581 | 0.0740 | 0.5336 | 0.6695 | 0.6380 | 0.00209 | 0.5920 | 4.0 | 0 |  |
| PPO-FixedLR-3 | 5501-6000 | 0.0003000 | 0.00509 | 0.0649 | 0.4192 | 0.6533 | 0.6214 | 0.00195 | 0.6311 | 4.0 | 0 |  |

- PPO-FixedLR-2: 总 update 数（分阶段累计）=213，target KL 早停 update 数=0；各阶段 update LR 均值非空范围=0.0002000–0.0002000。逐阶段完整数据见 `data/update_stability_by_phase.csv`，学习率逐阶段见 `data/lr_by_phase.csv`；图3源数据 `plots/source/fig3_source.csv`。
- PPO-FixedLR-3: 总 update 数（分阶段累计）=200，target KL 早停 update 数=0；各阶段 update LR 均值非空范围=0.0003000–0.0003000。逐阶段完整数据见 `data/update_stability_by_phase.csv`，学习率逐阶段见 `data/lr_by_phase.csv`；图3源数据 `plots/source/fig3_source.csv`。
- Original PPO 更新级日志仅来自历史 GD 诊断（覆盖 Episode 1–5000）；5001–6000 更新级指标缺失，图中/表中明确留空，不推算、不伪造。Original 缺失字段（after-clip norm、explained variance、target-KL 早停标志）同样按缺失处理。

## 5. 历史四算法（三层256固定1e-4）与三组 PPO 学习率配置对比（统一前5000）

| 算法 | 前5000末500 Reward | SR | 成功单步时延ms | SLE_train代理 | 网络/学习率说明 |
|---|---|---|---|---|---|
| DDQN-NetDepth-FixedLR | 0.6611 | 50.20% | 125.46 | 0.3603 | 3×256 固定1e-4 |
| DDPG-NetDepth-FixedLR | 0.6947 | 54.60% | 114.04 | 0.4059 | 3×256 固定1e-4 |
| TD3-NetDepth-FixedLR | 0.6070 | 42.80% | 146.02 | 0.2874 | 3×256 固定1e-4 |
| SAC-NetDepth-FixedLR | 0.6761 | 49.00% | 115.69 | 0.3625 | 3×256 固定1e-4 |
| Original PPO | 0.6717 | 55.80% | 123.88 | 0.4025 | 2×256 不同LR配置 |
| PPO-FixedLR-2 | 0.6347 | 53.00% | 136.90 | 0.3667 | 2×256 不同LR配置 |
| PPO-FixedLR-3 | 0.6535 | 50.00% | 130.57 | 0.3531 | 2×256 不同LR配置 |

- 注意：四种非PPO算法为三层256（[256,256,256]）固定 LR 1e-4；三种PPO为两层256（[256,256]）不同学习率配置（Original 衰减、Fixed2/3 固定）；**不是完全相同网络配置的严格单变量对照**，不得据此把差异单独归因于算法或深度。
- 源数据见 `data/seven_algorithms_curves_first5000.csv`、`data/seven_algorithms_last500_first5000.csv`；图6/图6b源数据 `plots/source/fig6_source.csv`。

## 6. 17 个关键问题逐项回答

**Q1 固定2e-4是否优于原始衰减学习率？** 训练日志对照：末500 Reward 0.6389 vs 0.6730（Δ -0.0340），SR 50.40% vs 52.60%（Δ -2.20 pp），时延 134.77 ms vs 122.50 ms（Δ +12.27 ms）；首500→末500 Reward提升 0.0900 vs Original 0.1235；按指标分别判断，未预设。
**Q2 固定3e-4是否优于原始衰减学习率？** 末500 Reward 0.6461 vs 0.6730（Δ -0.0269），SR 45.80% vs 52.60%（Δ -6.80 pp），时延 134.11 ms vs 122.50 ms（Δ +11.61 ms）；首500→末500 Reward提升 0.1011 vs Original 0.1235。
**Q3 哪种学习率的奖励提升幅度最大？** 首500→末500 Reward 绝对提升：Original 0.1235、Fixed2 0.0900、Fixed3 0.1011；相对提升：22.48% / 16.40% / 18.55%。
**Q4 哪种学习率的最终奖励最高？** 末500 Reward：Original 0.6730、Fixed2 0.6389、Fixed3 0.6461；末1000（5001–6000）Reward：0.6736 / 0.6349 / 0.6493。
**Q5 哪种学习率的奖励收敛最稳定？** 末1000 M100 Reward std：Original 0.0103、Fixed2 0.0071、Fixed3 0.0081；M200 std：0.0066 / 0.0050 / 0.0044；M100斜率：0.0000083 / 0.0000083 / -0.0000040；最大回撤：0.0471 / 0.0524 / 0.0427。不能仅以 std 较小认定更好，需结合水平/斜率/SR/时延。
**Q6 哪种学习率的SR最高？** 末500 SR：Original 52.60%、Fixed2 50.40%、Fixed3 45.80%；首500→末500 SR 变化：5.40 pp / 2.80 pp / 1.00 pp。
**Q7 哪种学习率更有效降低成功任务平均单步时延？** 末500 成功单步时延：Original 122.50 ms、Fixed2 134.77 ms、Fixed3 134.11 ms；首500→末500时延降低：52.59 ms / 40.95 ms / 43.93 ms。
**Q8 较高固定学习率是否突破原始PPO在5000轮之后的奖励平台？** 末500（5501–6000）vs Original：Fixed2 -0.0340、Fixed3 -0.0269；末1000（5001–6000）vs Original：Fixed2 -0.0387、Fixed3 -0.0243；Original 自身 4501–5000 → 5501–6000 变化 0.0013。
**Q9 是否存在牺牲SR换取低时延的行为？** 首500→末500：Original Reward 0.1235/SR 5.40 pp、Fixed2 Reward 0.0900/SR 2.80 pp、Fixed3 Reward 0.1011/SR 1.00 pp；末500时延与 Original 差：Fixed2 +12.27 ms、Fixed3 +11.61 ms；若 Reward/SR 与低时延权衡出现不一致，按上述数值分别报告，不预设。
**Q10 是否存在较高固定学习率导致的策略振荡、动作集中或策略坍塌？** 末1000 M100 Reward std：Original 0.0103、Fixed2 0.0071、Fixed3 0.0081；最大回撤：0.0471/0.0524/0.0427；末1000动作归一化熵：0.6736/0.6501/0.4736；最高节点份额：0.3526/0.4094/0.6411；高集中比例：0.3210/0.3830/0.6210；PPO策略熵末1000均值：0.7161/0.7730/0.4851。动作集中不等同策略坍塌，需结合SR/奖励是否同步恶化判断。
**Q11 固定学习率对KL、Entropy、Gradient Norm、Clip Fraction和提前停止频率有什么影响？** 5001–5500/5501–6000 阶段均值：Fixed2 approx_kl 0.00406/0.00481、clip 0.0562/0.0642、grad_before 0.6623/0.6921、early_stop累计 0；Fixed3 approx_kl 0.00581/0.00509、clip 0.0740/0.0649、grad_before 0.6695/0.6533、early_stop累计 0；entropy 末段 Fixed2 0.7879、Fixed3 0.4192；Original更新级日志只到5000，5001–6000缺失不可比（缺失不伪造），1–5000对比见 `data/update_stability_by_phase.csv` 与图3。
**Q12 固定2e-4与3e-4哪一个更适合作为后续PPO改进实验的基础配置？** 基于本次单种子训练日志：末500 Reward Fixed2 0.6389 vs Fixed3 0.6461；SR 50.40% vs 45.80%；时延 134.77 ms vs 134.11 ms；末1000 M100 std 0.0071 vs 0.0081；early_stop 0 vs 0；KL/clip见Q11。若某配置在奖励/SR/时延/稳定性综合更优且更新更稳定，可作为后续基础；本报告不预设单一答案。
**Q13 与历史三层256固定1e-4的四种DRL相比，PPO的训练效果是否得到改善？** 前5000末500 Reward：DDQN 0.6611、DDPG 0.6947、TD3 0.6070、SAC 0.6761 vs PPO Original 0.6717、Fixed2 0.6347、Fixed3 0.6535；注意网络/学习率配置不同（非PPO为3×256固定1e-4，PPO为2×256不同LR），不是严格同配置对照，若差异存在需按真实数值解读，不单独归因算法。
**Q14 与此前Original PPO及PPO-D1、PPO-D3已有有效结果相比，哪种配置更值得继续研究？** 同为前5000（4501–5000）窗口：Original 0.6717/55.80%/123.88 ms；PPO-D1 0.6572/51.60%/130.41 ms；PPO-D3 0.6382/53.20%/135.50 ms（来自 PPO-D 已推送结果，只读复用）；本次 FixedLR-2 0.6347/53.00%/136.90 ms、FixedLR-3 0.6535/50.00%/130.57 ms。按同窗口多指标真实数值决定更值得继续研究的方向，不预设；PPO-D1/D3为不同算法改动，与固定LR单变量实验不同。
**Q15 4000、5000、6000 Episode三个训练预算对PPO训练效果有什么区别？** 各配置区间 Reward/SR/成功时延：Original 3001–4000=0.6474/50.80%/132.42，4001–5000=0.6631/52.70%/127.23，5001–6000=0.6736/53.00%/122.67；Fixed2=0.6137/0.6239/0.6349（Reward）；Fixed3=0.6337/0.6463/0.6493。累积预算 1–4000 / 1–5000 / 1–6000 Reward：Original 0.6097/0.6204/0.6292；Fixed2 0.5965/0.6020/0.6075；Fixed3 0.6069/0.6148/0.6205。完整统计见 `data/ppo_window_metrics.csv`（含所有18窗口）。
**Q16 后续是否建议继续开展信用分配和MEC物理支配机制的联合改进？** 本次实验仅检验固定学习率单变量，不包含信用分配/物理支配机制改动；建议依据本次固定LR结果先选出更合适的PPO基础学习率配置，再在独立单变量实验中验证信用分配或物理支配机制，最后才考虑联合改进；在本次单种子训练证据与缺失闭环验证的前提下，不建议直接跳过基础配置选择进行多因素联合；不预设联合改进有效。
**Q17 从当前训练证据来看，哪一组最值得优先进入后续独立闭环测试？** 训练末500指标：Original 0.6730/52.60%/122.50 ms；Fixed2 0.6389/50.40%/134.77 ms；Fixed3 0.6461/45.80%/134.11 ms；结合训练稳定性/更新稳定性（Q5/Q10/Q11）按多指标综合排序选择候选；本训练排名不等同闭环结果，后续独立闭环需预注册评估协议与checkpoint规则，不得将训练SLE代理当作Val-Seen闭环SLE。

## 7. 局限性

- 单随机种子 seed=42，所有比较为训练日志观测，不提供跨种子统计显著性；不得将结果宣称为统计显著。
- 仅训练日志分析；无 Dev-300/C1/Val-Seen/Val-Unseen/Test/固定策略闭环测试；训练SLE代理不是闭环SLE。
- Original PPO 为历史真实日志复用；其更新级诊断日志仅覆盖 Episode 1–5000，5001–6000 及部分字段缺失，已明确标注、未伪造/推算。
- 与四层/三层非PPO历史算法的图6对比并非完全相同网络/学习率配置的严格对照，不能把差异单独归因于某一因素。
- 平均成功单步时延按成功任务先任务内平均再等权平均；失败/零服务不填0；无成功窗口为NaN。
- 固定LR高于原始早期LR（3e-4在FixedLR-3保持全程而原衰减到1e-4；FixedLR-2保持2e-4）为单变量LR设置；不预设固定LR一定优于衰减LR。

## 8. 产物与链接

- 最终报告：`K11A_PPO_FIXEDLR_FINAL_REPORT.md`；完成清单：`K11A_PPO_FIXEDLR_COMPLETION_MANIFEST.json`
- 学习率一致审计：`LR_CONSISTENCY_AUDIT.md`、`lr_consistency_summary.csv`
- 预检/历史/审计：`audit/preflight_audit.json`、`audit/K11A_PPO_FIXEDLR_IMPLEMENTATION_AUDIT.md`、`audit/NETWORK_LR_AUDIT.md`、`audit/HISTORICAL_PPO_REFERENCE_AUDIT.md`、`audit/identity_update_checks.json`、`reports/SMOKE_TEST_REPORT.md`、`reports/FORMAL_LAUNCH_REPORT.md`
- 训练导出：`ppo_fixedlr_2/`、`ppo_fixedlr_3/`（`history.jsonl.gz`、`effective_config.json`、`training_audit.json`、`checkpoint_manifest.csv`、`minibatches.csv.gz`、`updates_summary.csv.gz`）
- 数据：`data/ppo_window_metrics.csv`、`data/ppo_improvements_stability.csv`、`data/ppo_curves_m100_m150_m200.csv`、`data/action_concentration.csv`、`data/action_heatmap_mec_nodes.csv`、`data/action_heatmap_experts.csv`、`data/update_stability_by_phase.csv`、`data/lr_by_phase.csv`、`data/seven_algorithms_curves_first5000.csv`、`data/seven_algorithms_last500_first5000.csv`、`data/analysis_summary.json`
- 图表（PNG 320dpi + PDF + 源CSV）：`plots/`、`plots/source/`、`plots/plots_manifest.json`：
  - `fig1_three_lr_core_m100_m200_zoom`：`fig1_three_lr_core_m100_m200_zoom.png` / `fig1_three_lr_core_m100_m200_zoom.pdf`
  - `fig1b_three_lr_core_m100_m200_reward_0p5_1p0`：`fig1b_three_lr_core_m100_m200_reward_0p5_1p0.png` / `fig1b_three_lr_core_m100_m200_reward_0p5_1p0.pdf`
  - `fig2_three_lr_reward_raw_m150_m200_fixed_0p5_1p0`：`fig2_three_lr_reward_raw_m150_m200_fixed_0p5_1p0.png` / `fig2_three_lr_reward_raw_m150_m200_fixed_0p5_1p0.pdf`
  - `fig2b_three_lr_reward_raw_full_m150_m200_zoom`：`fig2b_three_lr_reward_raw_full_m150_m200_zoom.png` / `fig2b_three_lr_reward_raw_full_m150_m200_zoom.pdf`
  - `fig3_lr_and_update_stability_2x3`：`fig3_lr_and_update_stability_2x3.png` / `fig3_lr_and_update_stability_2x3.pdf`
  - `fig4_three_ppos_action_heatmaps`：`fig4_three_ppos_action_heatmaps.png` / `fig4_three_ppos_action_heatmaps.pdf`
  - `fig5_last500_stage_bars`：`fig5_last500_stage_bars.png` / `fig5_last500_stage_bars.pdf`
  - `fig5b_last1000_stage_bars`：`fig5b_last1000_stage_bars.png` / `fig5b_last1000_stage_bars.pdf`
  - `fig6_seven_algorithms_first5000_m100_m200_zoom`：`fig6_seven_algorithms_first5000_m100_m200_zoom.png` / `fig6_seven_algorithms_first5000_m100_m200_zoom.pdf`
  - `fig6b_seven_algorithms_first5000_m100_m200_fixed_0p5_1p0`：`fig6b_seven_algorithms_first5000_m100_m200_fixed_0p5_1p0.png` / `fig6b_seven_algorithms_first5000_m100_m200_fixed_0p5_1p0.pdf`
- 服务器大型 checkpoint/replay（保留服务器供后续 Dev-300/闭环测试）：K11-A-PPO-FixedLR-2=/data/citynav_mec/runs/p9_k/k11a_ppo_fixedlr/runs/K11-A-PPO-FixedLR-2；K11-A-PPO-FixedLR-3=/data/citynav_mec/runs/p9_k/k11a_ppo_fixedlr/runs/K11-A-PPO-FixedLR-3
- 服务器运行/恢复日志：`/data/citynav_mec/logs/p9_k/k11a_ppo_fixedlr/`、`/data/citynav_mec/runs/p9_k/k11a_ppo_fixedlr/ops/RECOVERY_LOG.md`
- GitHub 仓库：`JLU-MCNS-MEC/Citynav-mec-rl`，分支 `exp/citynav-mec-fixed50m-topdown`；结果提交与 pin 提交在 finalize 后写入本报告与完成清单。

