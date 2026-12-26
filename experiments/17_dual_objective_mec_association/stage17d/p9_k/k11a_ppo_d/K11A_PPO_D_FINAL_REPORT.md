# K11-A-PPO-D 最终实验报告

- 生成时间：2026-12-26 20:25:46
- 最终结果提交（Stage 3，已验证远程）：`128bf725b2bc2ad5e58f2d58f2efb8c7c46139be`
- 完成清单：`K11A_PPO_D_COMPLETION_MANIFEST.json`（验收通过 23/23）
- 实验名称：K11-A-PPO-D；分支：`exp/citynav-mec-fixed50m-topdown`
- 三组正式训练任务：K11-A-PPO-NetDepth-FixedLR、K11-A-PPO-D1、K11-A-PPO-D3，均 Episode 0 随机初始化、seed=42、各 5000 Episode（合计 15000 Episode）。
- 对照：Original PPO 复用 K11-A-PPO-Gradient-Diagnostic 已验证与历史原始 PPO 完全一致的 5000 Episode 真实训练日志；DDQN/DDPG/TD3/SAC 复用 K11-A-NetDepth-FixedLR 的 5000 Episode 真实日志（未重训）。
- **范围声明**：仅训练及训练日志分析；未执行 Dev-300、C1、Val-Seen、Val-Unseen、Test、固定策略测试或任何闭环测试；未修改奖励/状态/动作空间/专家/预测器/历史结果；单随机种子（42）观测，不宣称统计显著性，不将训练表现描述为闭环性能。

## 0. 结论摘要（先结论，后数据）

1. **PPO-NetDepth-FixedLR（三层256 + 固定LR 1e-4）**：末500（4501–5000）Reward **0.6215**、SR **46.00%**、成功单步时延 **139.61 ms**；相对 Original PPO 末500差值：Reward **-0.0502**、SR **-9.80 pp**、时延 **15.73 ms**。首500→末500 Reward 提升 **0.0766**（相对 14.06%），末1000 M100 Reward std **0.0109**；与 Original 同项对比：提升 0.1222、std 0.0113。是否改善须按上述真实数值判定，不预设为正。
2. **PPO-D1（真实非对称成功保护梯度投影）**：训练日志 minibatch 冲突比例（M1，有效MB）**0.4635** vs Original **0.4324**；强冲突 **0.1166** vs **0.1131**；投影触发/实际应用 **4685/4685**（触发比例 0.4635）；Type III 比例 **0.1067** vs Original **0.1546**，Type IV **0.0324** vs **0.0303**；末500 Reward/SR/时延相对 Original 差值 **-0.0144 / -4.20 pp / 6.54 ms**。
3. **PPO-D3（差异化 actor-only 双目标 GAE：lambda_S=1.00, lambda_L=0.99）**：末500 Reward/SR/时延相对 Original 差值 **-0.0335 / -2.60 pp / 11.62 ms**；成功优势 100+ 剩余步均值 |A_S|（联合尺度 used）：Original **4.0122** → D3 **6.3558**；1–10 步 Original **8.0885** → D3 **7.4451**；联合原始优势方差（完整 transitions）Original **0.005125** → D3 **0.005753**。是否改善须结合奖励/SR/时延与方差综合判定。
4. **五种三层256固定LR算法对照**：末500（4501–5000）Reward 最高 **DDPG-NetDepth-FixedLR**（0.6947），最低 **TD3-NetDepth-FixedLR**（0.6070）；全部五算法末500指标见第4节与 `five_algorithms_netdepth_window_metrics.csv`。
5. **策略坍塌/动作集中**：末1000 高集中 Episode 比例与最大节点份额：Original PPO 高集中 0.3300/最大份额 0.4391；PPO-NetDepth 0.7720/0.8437；PPO-D1 0.2180/0.4037；PPO-D3 0.2270/0.4638。是否构成策略坍塌需结合 SR/奖励是否同步恶化判断；报告不预设坍塌。
6. **总体训练阶段结论**：Original PPO 末500三指标为 Reward 0.6717、SR 55.80%、时延 123.88 ms；三组新 PPO 数值见第2节；单种子训练结果不等同闭环收益，也不支持对统计显著性的宣称。

## 1. 训练完成度、网络/学习率与审计

- 三组正式训练均从 Episode 0 随机初始化（`fresh_origin.json`），未加载历史权重/优化器/rollout；无闭环测试。
| 任务 | variant | Episodes | 开始 | 完成 | 耗时(h) | updates | hidden_dims | LR 模式 |
|---|---|---|---|---|---|---|---|---|
| K11-A-PPO-NetDepth-FixedLR | netdepth_fixedlr | 5000 | None | 2026-12-26 18:51:45 | 2.78 | 160 | [256, 256, 256] | fixed_1e-4_all_optimizers_all_episodes |
| K11-A-PPO-D1 | d1 | 5000 | None | 2026-12-26 19:37:12 | 3.54 | 158 | [256, 256] | original_linear_decay_3e-4_to_1e-4_over_4000_then_1e-4 |
| K11-A-PPO-D3 | d3 | 5000 | None | 2026-12-26 20:21:32 | 4.28 | 178 | [256, 256] | original_linear_decay_3e-4_to_1e-4_over_4000_then_1e-4 |

- 预检审计：`audit/preflight_audit.json` all_pass=True（20 项）；D1 关闭投影原梯度恢复 param/opt err=0、打开投影真实更新触发/应用=1/1、独立手工参考参数误差=NaN（wait manual key → 见 JSON）；D3 lambda=.99 恢复全缓冲参数误差=0.000、截断前缀误差=0.000；D3 lambda_S=1.0 相对原始联合优势变化=0.0682，critic returns 差=0.000。
- 网络：PPO-NetDepth-FixedLR 使用独立 `ActorCriticPPONetDepth`（3×256 ReLU，共享 body + pi(256,10)+v(256,1)，175371 参数）；PPO-D1/D3 使用原始 `nets17.ActorCritic17`（2×256，109579 参数）。
- 学习率：PPO-NetDepth-FixedLR 全部优化器 param_group 全程固定 1e-4（无 scheduler）；PPO-D1/D3 保持原始线性 3e-4→1e-4（4000 Episode）后保持 1e-4 至 5000；逐 Episode 审计 `lr_deviation_episodes=0`。
- 奖励/环境/动作：K10-A 奖励实现未改动，状态 159、动作 10、动作掩码、专家/预测器/任务顺序全部继承原始 K11-A PPO。

## 2. 四组 PPO 训练结果（统一 Episode 1–5000 训练日志口径）

| 组 | 首500 Reward | 末500 Reward | 末1000 Reward | Reward绝对提升 | 相对提升% | 首500 SR | 末500 SR | SR提升 | 首500时延ms | 末500时延ms | 时延降低ms | 末1000 M100 Reward std | 末1000 M200 Reward std | 末1000 M100斜率 | 末500 SLE_train代理 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Original PPO | 0.5494 | 0.6717 | 0.6631 | 0.1222 | 22.24% | 47.20% | 55.80% | 8.60 pp | 175.09 | 123.88 | 51.22 | 0.0113 | 0.0089 | 0.0000234 | 0.3509 |
| PPO-NetDepth-FixedLR | 0.5449 | 0.6215 | 0.6138 | 0.0766 | 14.06% | 47.60% | 46.00% | -1.60 pp | 177.86 | 139.61 | 38.26 | 0.0109 | 0.0087 | 0.0000183 | 0.3062 |
| PPO-D1 | 0.5480 | 0.6572 | 0.6464 | 0.1092 | 19.92% | 44.60% | 51.60% | 7.00 pp | 174.18 | 130.41 | 43.76 | 0.0148 | 0.0128 | 0.0000349 | 0.3224 |
| PPO-D3 | 0.5531 | 0.6382 | 0.6327 | 0.0850 | 15.37% | 47.20% | 53.20% | 6.00 pp | 172.23 | 135.50 | 36.73 | 0.0103 | 0.0072 | 0.0000162 | 0.3434 |

- 严格 12 个窗口（1–500 … 4501–5000、4001–5000、1–5000）的全指标 CSV 见 `data/ppo_window_metrics.csv`、`data/ppo_four_group_window_comparison.csv`；成功时延仅对成功 Episode 按任务等权平均，失败/零服务不填 0 参与；无成功窗口记 NaN。
- `SLE_train = SR*(1 - 0.9*L_success/400)` 仅为训练轨迹统计代理，不是 Val-Seen 闭环结果，也未改变训练奖励。
- 稳定性/动作集中/策略熵汇总见 `data/ppo_improvements_stability.csv` 与 `data/action_concentration.csv`；末1000主节点份额及高集中比例见第0节第5条与第3节逐组分析。

## 3. 逐组 PPO 分析（含动作集中/策略熵/稳定性）

### Original PPO
- 末500（4501–5000）：Reward 0.6717、SR 55.80%、成功单步时延 123.88 ms、成功累积时延 5902.29 ms、零服务 Episode 0。
- 收敛/稳定性：首500→末500 Reward 变化 0.1222（22.24%），SR 变化 8.60 pp；末1000 M100 Reward std 0.0113、SR std 6.39%、时延 std 6.22 ms；末1000 M100 Reward 斜率 0.0000234/ep；最大回撤 0.0471。
- 动作集中/策略熵：末1000 归一化动作熵 0.6323、最大节点份额 0.4391、最高频节点 8、高集中 Episode 比例 0.3300；`near_single_node` 指标=False；训练日志策略熵（末1000均值）0.7509、全期均值 1.2924。
- 是否奖励升而 SR 降：False（仅作诊断观察；动作集中不等同策略坍塌）。

### PPO-NetDepth-FixedLR
- 末500（4501–5000）：Reward 0.6215、SR 46.00%、成功单步时延 139.61 ms、成功累积时延 6242.61 ms、零服务 Episode 0。
- 收敛/稳定性：首500→末500 Reward 变化 0.0766（14.06%），SR 变化 -1.60 pp；末1000 M100 Reward std 0.0109、SR std 5.27%、时延 std 6.57 ms；末1000 M100 Reward 斜率 0.0000183/ep；最大回撤 0.0381。
- 动作集中/策略熵：末1000 归一化动作熵 0.3099、最大节点份额 0.8437、最高频节点 5、高集中 Episode 比例 0.7720；`near_single_node` 指标=True；训练日志策略熵（末1000均值）0.5101、全期均值 1.2826。
- 是否奖励升而 SR 降：True（仅作诊断观察；动作集中不等同策略坍塌）。

### PPO-D1
- 末500（4501–5000）：Reward 0.6572、SR 51.60%、成功单步时延 130.41 ms、成功累积时延 5691.54 ms、零服务 Episode 0。
- 收敛/稳定性：首500→末500 Reward 变化 0.1092（19.92%），SR 变化 7.00 pp；末1000 M100 Reward std 0.0148、SR std 7.00%、时延 std 6.35 ms；末1000 M100 Reward 斜率 0.0000349/ep；最大回撤 0.0506。
- 动作集中/策略熵：末1000 归一化动作熵 0.6496、最大节点份额 0.4037、最高频节点 6、高集中 Episode 比例 0.2180；`near_single_node` 指标=False；训练日志策略熵（末1000均值）0.9133、全期均值 1.5938。
- 是否奖励升而 SR 降：False（仅作诊断观察；动作集中不等同策略坍塌）。

### PPO-D3
- 末500（4501–5000）：Reward 0.6382、SR 53.20%、成功单步时延 135.50 ms、成功累积时延 6360.22 ms、零服务 Episode 0。
- 收敛/稳定性：首500→末500 Reward 变化 0.0850（15.37%），SR 变化 6.00 pp；末1000 M100 Reward std 0.0103、SR std 6.36%、时延 std 5.51 ms；末1000 M100 Reward 斜率 0.0000162/ep；最大回撤 0.0433。
- 动作集中/策略熵：末1000 归一化动作熵 0.6269、最大节点份额 0.4638、最高频节点 8、高集中 Episode 比例 0.2270；`near_single_node` 指标=False；训练日志策略熵（末1000均值）0.8696、全期均值 1.4712。
- 是否奖励升而 SR 降：False（仅作诊断观察；动作集中不等同策略坍塌）。

## 4. 三层256固定LR 五算法对照（DDQN/DDPG/TD3/SAC/PPO-NetDepth-FixedLR）

| 算法 | 末500 Reward | 末500 SR | 末500时延ms | 首500→末500 Reward提升 | 末1000 M100 std | 末1000动作熵 | 末1000最大节点份额 | 末1000高集中比例 |
|---|---|---|---|---|---|---|---|---|
| DDQN-NetDepth-FixedLR | 0.6611 | 50.20% | 125.46 | 0.1155 | 0.0091 | 0.9775 | 0.1544 | 0.1150 |
| DDPG-NetDepth-FixedLR | 0.6947 | 54.60% | 114.04 | 0.1464 | 0.0207 | 0.8094 | 0.2055 | 0.3060 |
| TD3-NetDepth-FixedLR | 0.6070 | 42.80% | 146.02 | 0.0579 | 0.0102 | 0.1262 | 0.9534 | 0.9960 |
| SAC-NetDepth-FixedLR | 0.6761 | 49.00% | 115.69 | 0.1204 | 0.0080 | 0.9214 | 0.1843 | 0.1340 |
| PPO-NetDepth-FixedLR | 0.6215 | 46.00% | 139.61 | 0.0766 | 0.0109 | 0.3099 | 0.8437 | 0.7720 |

- TD3 的真实训练结果原样保留，不因动作集中删除；五算法全部 12 窗口与 M100/M200 曲线源数据见 `data/five_algorithms_netdepth_window_metrics.csv`、`data/five_algorithms_netdepth_curves.csv` 与图3/图3b。

## 5. PPO-D1 双目标梯度冲突与真实投影诊断

| 算法 | minibatches | valid | 冲突比例 | 强冲突 | 投影触发 | 投影实际应用 | R_grad中位 | cancellation中位 | 实际更新cos(g_joint,Δθ)均值 | Type I | Type II | Type III | Type IV | clip_fraction均值 | approx_kl均值 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Original_PPO | 11208 | 11208.0000 | 0.4324 | 0.1131 | 0.4324 | 0.0000 | 1.0655 | 0.7600 | 0.2046 | 0.6825 | 0.1326 | 0.1546 | 0.0303 | 0.05756 | 0.00494 |
| PPO_D1 | 10108 | 10108.0000 | 0.4635 | 0.1166 | 0.4635 | 0.4635 | 1.0423 | 0.7416 | 0.2226 | 0.6939 | 0.1669 | 0.1067 | 0.0324 | 0.06440 | 0.00572 |

- 实际训练投影应用核验：全部更新中 `projection_triggered` 与 `projection_applied` 计数一致（overall trigger=4685，applied=4685）；触发 minibatch 实际 `actual_backward_source=projected_policy_grad_plus_original_entropy_value`，非触发走原始 `loss.backward()`；最大已应用梯度重构误差 0.000；梯度恒等最大相对误差 0.000；优势归一化恒等最大误差 0.000。
- 投影规则：`dot(g_S,g_L)<0` 且子梯度有效（范数>1e-8，有限）时 `g_L_proj=g_L - [dot(g_L,g_S)/(||g_S||^2+1e-12)]g_S`，`g_final=0.1*g_S+0.9*g_L_proj`；否则保持原始联合策略梯度；只替换策略梯度分量，entropy/value 梯度、global grad clip(1.0)、Adam 状态与更新顺序保持原始。
- 是否减少有害更新/损害时延：以 Type III/IV 与末500 Reward/SR/时延实测为准（见上表与第2节）；投影后 cosine 趋近 0 本身不作为有效证明。
- 逐500 Episode 阶段表见 `data/d1_gradient_stats_by_phase.csv`，图5源数据见 `plots/source/fig5_source.csv`。

## 6. PPO-D3 差异化时序信用分配诊断

| 算法 | 剩余1-10步 mean|A_S| used | 剩余100+步 mean|A_S| used | 成功任务 mean|A_S| | 失败任务 mean|A_S| | 全complete mean|A_S| | 全complete mean|A_L| | 原始联合优势方差 | 归一化联合优势方差 |
|---|---|---|---|---|---|---|---|---|
| Original_PPO | 8.0885 | 4.0122 | 8.3966 | 4.2341 | 5.6181 | 0.6110 | 0.005125 | 1.012789 |
| PPO_D3 | 7.4451 | 6.3558 | 10.3035 | 5.1097 | 6.7931 | 0.4951 | 0.005753 | 1.014879 |

- 信用分配验证：M1 value proxy 与残差分配保持；lambda_S=1.00, lambda_L=0.99 时原始联合优势最大变化 0.0649；lambda_S=lambda_L=0.99 恢复测试（历史真实 residual buffer）参数最大误差 0.000，截断前缀 0.000。
- Critic 目标保持原始联合奖励 GAE lambda=0.99（`returns=A_total_raw+V`），未随 actor lambda_S 改变；D3 无 D1 投影、无额外网络层、无奖励/环境修改。
- PPO KL/clip 均值：Original approx_kl=0.00499、clip=0.05792；PPO-D3 approx_kl=0.00555、clip=0.06251；逐阶段见 `data/d3_kl_clip_by_phase.csv` 与图6源数据 `plots/source/fig6_source.csv`。
- 是否改善长时序成功信用/是否保持时延与 SR：以剩余步数成功优势、成功/失败任务优势、联合优势方差与末500真实训练指标综合判定；不能仅凭 lambda_S=1.0 宣称已解决长期信用分配。

## 7. 15 个关键问题逐项回答

**Q1 三层256固定学习率是否改善PPO训练效果？** 训练日志对照：PPO-NetDepth-FixedLR 末500 Reward 0.6215 vs Orig 0.6717（Δ -0.0502），SR 46.00% vs 55.80%（Δ -9.80 pp），时延 139.61 ms vs 123.88 ms（Δ +15.73 ms）；首500→末500 Reward提升 0.0766 vs Original 0.1222。是否“改善”按指标分别判断，未混同。
**Q2 相比原始PPO，奖励提升幅度是否增加？** PPO-NetDepth-FixedLR 首500→末500 Reward 绝对提升 0.0766 vs Original 0.1222；相对提升 14.06% vs 22.24%。
**Q3 相比原始PPO，奖励是否更加稳定收敛？** 末1000 M100 Reward std：PPO-NetDepth 0.0109 vs Original 0.0113；M200 std 0.0087 vs 0.0089；末1000斜率 0.0000183 vs 0.0000234/ep。
**Q4 PPO-NetDepth-FixedLR能否在相同网络配置下超过DDPG、SAC、TD3和DDQN？** 同三层256固定LR 五算法末500 Reward：DDQN 0.6611、DDPG 0.6947、TD3 0.6070、SAC 0.6761、PPO-NetDepth 0.6215；排序第一为 DDPG-NetDepth-FixedLR，末位为 TD3-NetDepth-FixedLR。按真实数值回答“能否超过”。
**Q5 PPO-D1是否真实减少梯度冲突造成的有害更新？** 实际更新类型：Original Type III 0.1546、Type IV 0.0303；D1 Type III 0.1067、Type IV 0.0324；冲突/强冲突 0.4635/0.1166 vs 0.4324/0.1131；实际应用投影 0.4635。Type III/IV 变化给出直接证据，但不以投影后 cosine≈0 作为有效性证明。
**Q6 PPO-D1是否出现保护SR但损害时延的现象？** 末500 D1 SR 51.60%（vs Orig 55.80%），时延 130.41 ms（vs Orig 123.88 ms）；Reward 0.6572 vs 0.6717。按这三项是否出现“SR提高且时延延长/奖励退化”判断。
**Q7 PPO-D3是否增强长时序导航成功信用信号？** 剩余100+步 mean|A_S| used：Original 4.0122 → D3 6.3558；剩余1-10步 8.0885 → 7.4451；成功任务 mean|A_S| 8.3966 → 10.3035；失败任务 4.2341 → 5.1097。
**Q8 PPO-D3是否提高成功率，同时保持时延优化能力？** 末500 D3 SR 53.20% vs Orig 55.80%（Δ -2.60 pp）；时延 135.50 ms vs 123.88 ms；Reward 0.6382 vs 0.6717。
**Q9 两种改进是否引入新的梯度振荡或策略坍塌？** D1/D3 与 Original 的末1000 M100 Reward std：0.0148/0.0103/0.0113；末1000动作熵：0.6496/0.6269/0.6323；末1000高集中比例：0.2180/0.2270/0.3300；approx_kl/clip 阶段变化见 `data/d3_kl_clip_by_phase.csv` 与图5/图6。
**Q10 各组是否存在通过牺牲SR提高奖励的现象？** 首500→末500：Original Reward 0.1222/SR 8.60 pp；PPO-NetDepth 0.0766/-1.60 pp；PPO-D1 0.1092/7.00 pp；PPO-D3 0.0850/6.00 pp。以 Reward 上升同时 SR 下降为观察标准，不预设。
**Q11 哪种PPO在训练阶段同时具有较好的奖励、SR、成功单步时延和稳定性？** 综合末500 Reward/SR/时延与末1000 M100 std：Original (0.6717, 55.80%, 123.88 ms, std 0.0113)；PPO-NetDepth (0.6215, 46.00%, 139.61 ms, std 0.0109)；PPO-D1 (0.6572, 51.60%, 130.41 ms, std 0.0148)；PPO-D3 (0.6382, 53.20%, 135.50 ms, std 0.0103)。多指标无单一全优时按各项真实数值并列，不预设结论。
**Q12 下一阶段是否值得开展PPO-E物理支配机制？** 基于本次单种子训练日志：需先看 D1/D3 是否带来可复现收益及五算法对照；在未获得跨种子与闭环证据前，不建议把 PPO-E 作为无条件主线。若本阶段显示 D1 降低 Type III 且不损时延、D3 增强长程成功信号且保持时延，可将 PPO-E 作为下一阶段候选单变量消融；否则优先修复/复验 D1/D3 假设。
**Q13 D1和D3是否值得进行联合改进？** D1 末500 Reward/SR/时延 0.6572/51.60%/130.41 ms；D3 0.6382/53.20%/135.50 ms；Original 0.6717/55.80%/123.88 ms。仅当两者各自相对 Original 有值得保留的正向证据且互补时，才建议后续联合消融；本实验未训练联合组，不作既成结论。
**Q14 后续正式闭环测试应优先选择哪些算法？** 本实验未做闭环；若仅按训练日志筛选候选：需优先纳入五算法中末500 Reward/SR/时延/稳定性综合排名靠前者以及有明确机制证据的改进 PPO（Original/PPO-NetDepth/PPO-D1/PPO-D3 中按本次真实数值选择），并在正式闭环前预先固定 checkpoint 选择规则与评估协议；不得将本训练排名当作闭环结果。
**Q15 当前证据是否足以支持继续以PPO作为主要改进基础，还是应该进一步考察DDPG？** 同三层256固定LR 末500 Reward：PPO-NetDepth 0.6215 vs DDPG 0.6947；SR：46.00% vs 54.60%；时延：139.61 vs 114.04 ms。在单种子训练日志下只能作探索性权衡；若 PPO 系列未显示稳定优势，应同步把 DDPG 纳入下一阶段候选而非预先排除。

## 8. 局限性

- 单随机种子 seed=42，所有比较为训练日志观测，不提供跨种子统计显著性。
- 仅训练日志分析；无 Dev-300/C1/Val-Seen/Val-Unseen/Test/固定策略或其他闭环验证，不能推断部署收益。
- 原始 PPO 与四个 NetDepth baseline 均为历史真实日志复用；未重新训练对照。历史/当前均按相同 K11-A 协议，但训练时长/硬件已由历史记录与本轮实际时间分别给出。
- D1 的 M1 成功价值代理是因果交叉拟合 ridge 近似，非真实 V_S；M2 敏感性在本训练组未实时计算梯度（预检/诊断审计保留 M1 结构）；投影只基于一阶 minibatch 梯度，不保证长期回报。
- D3 改变 actor 优势时间信用分配但未改变 critic target；A_S/A_L 仍受 V_S 代理误差影响；优势方差/奖励/SR 变化需结合真实训练日志审慎解读。
- 动作集中指标不等同策略坍塌；训练曲线不能替代闭环测试。

## 9. 产物与链接

- 最终报告：`K11A_PPO_D_FINAL_REPORT.md`（本文件）
- 完成清单：`K11A_PPO_D_COMPLETION_MANIFEST.json`
- 预检/审计：`audit/preflight_audit.json`、`audit/PPO_D_IMPLEMENTATION_AUDIT.md`、`audit/NETWORK_ARCHITECTURE_AUDIT.md`、`audit/CONFIG_CONSISTENCY_AUDIT.md`、`audit/D1_GRADIENT_RECOVERY_AUDIT.md`、`audit/D3_ADVANTAGE_RECOVERY_AUDIT.md`、`audit/HISTORICAL_REFERENCE_AUDIT.md`
- 冒烟/启动报告：`reports/SMOKE_TEST_REPORT.md`、`reports/FORMAL_LAUNCH_REPORT.md`
- 训练导出：`ppo_netdepth_fixedlr/`、`ppo_d1/`、`ppo_d3/`（`history.jsonl.gz`、`effective_config.json`、`training_audit.json`、`checkpoint_manifest.csv`、专项 minibatch/transition 摘要 CSV.GZ）
- 数据：`data/ppo_window_metrics.csv`、`data/ppo_improvements_stability.csv`、`data/ppo_four_group_window_comparison.csv`、`data/five_algorithms_netdepth_window_metrics.csv`、`data/d1_gradient_stats_by_phase.csv`、`data/d3_credit_by_remaining.csv`、`data/d3_credit_by_progress.csv`、`data/d3_credit_by_success_failure.csv`、`data/d3_credit_summary.csv`、`data/d3_advantage_variance_by_phase.csv`、`data/d3_kl_clip_by_phase.csv`、`data/d3_advantage_histograms.csv`、`data/action_concentration.csv`、`data/action_heatmap_mec_nodes.csv`、`data/action_heatmap_experts.csv`、`data/analysis_summary.json`
- 图表：`plots/` PNG(320dpi)+PDF；源数据 `plots/source/fig*_source.csv`；清单 `plots/plots_manifest.json`；图列表：
  - `fig1_four_ppos_m100_1x3`：`fig1_four_ppos_m100_1x3.png` / `fig1_four_ppos_m100_1x3.pdf`
  - `fig1b_four_ppos_m100_reward_zoom`：`fig1b_four_ppos_m100_reward_zoom.png` / `fig1b_four_ppos_m100_reward_zoom.pdf`
  - `fig2_four_ppos_m200_1x3`：`fig2_four_ppos_m200_1x3.png` / `fig2_four_ppos_m200_1x3.pdf`
  - `fig2b_four_ppos_m200_reward_zoom_1x3`：`fig2b_four_ppos_m200_reward_zoom_1x3.png` / `fig2b_four_ppos_m200_reward_zoom_1x3.pdf`
  - `fig3_five_algorithms_netdepth_m100_1x3`：`fig3_five_algorithms_netdepth_m100_1x3.png` / `fig3_five_algorithms_netdepth_m100_1x3.pdf`
  - `fig3b_five_algorithms_netdepth_m200_1x3`：`fig3b_five_algorithms_netdepth_m200_1x3.png` / `fig3b_five_algorithms_netdepth_m200_1x3.pdf`
  - `fig4_eight_policies_reward_raw_m150_m200`：`fig4_eight_policies_reward_raw_m150_m200.png` / `fig4_eight_policies_reward_raw_m150_m200.pdf`
  - `fig4b_eight_policies_reward_raw_full_m150_m200_zoom`：`fig4b_eight_policies_reward_raw_full_m150_m200_zoom.png` / `fig4b_eight_policies_reward_raw_full_m150_m200_zoom.pdf`
  - `fig5_gradient_conflict_actual_update`：`fig5_gradient_conflict_actual_update.png` / `fig5_gradient_conflict_actual_update.pdf`
  - `fig6_credit_assignment_original_vs_d3`：`fig6_credit_assignment_original_vs_d3.png` / `fig6_credit_assignment_original_vs_d3.pdf`
  - `fig7_four_ppos_mec_node_action_heatmap`：`fig7_four_ppos_mec_node_action_heatmap.png` / `fig7_four_ppos_mec_node_action_heatmap.pdf`
  - `fig7b_four_ppos_expert_selection_heatmap`：`fig7b_four_ppos_expert_selection_heatmap.png` / `fig7b_four_ppos_expert_selection_heatmap.pdf`
- 服务器 checkpoint/replay（大文件保留服务器）：K11-A-PPO-NetDepth-FixedLR=/data/citynav_mec/runs/p9_k/k11a_ppo_d/runs/K11-A-PPO-NetDepth-FixedLR；K11-A-PPO-D1=/data/citynav_mec/runs/p9_k/k11a_ppo_d/runs/K11-A-PPO-D1；K11-A-PPO-D3=/data/citynav_mec/runs/p9_k/k11a_ppo_d/runs/K11-A-PPO-D3
- 服务器运行/恢复日志：`/data/citynav_mec/logs/p9_k/k11a_ppo_d/`、`/data/citynav_mec/runs/p9_k/k11a_ppo_d/ops/RECOVERY_LOG.md`
- GitHub 仓库：`JLU-MCNS-MEC/Citynav-mec-rl`，分支 `exp/citynav-mec-fixed50m-topdown`；结果提交与 pin 提交在 finalize 后写入本报告与完成清单。

