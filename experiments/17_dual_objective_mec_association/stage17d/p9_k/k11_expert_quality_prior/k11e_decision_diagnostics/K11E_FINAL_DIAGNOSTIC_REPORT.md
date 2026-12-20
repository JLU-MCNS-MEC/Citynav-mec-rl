# K11-E 最终诊断报告 — K11-A 五种 DRL 算法决策行为与状态空间有效性诊断

**阶段**：Stage17D-P9-K11-E（诊断分析实验；不重新训练任何 DRL/专家/预测器，不改变奖励函数与状态构造代码）  
**模型**：K11-A C1 五个已完成 checkpoint（DQN ep5000、DDPG ep5000、TD3 ep4000、SAC ep5000、PPO ep5000）；全部在 Dev-300 300 条任务上完成。  
**两卡模式**：仅使用 GPU0 与 GPU2，GPU1 全程空闲留给其他用户；未触碰其他用户进程/文件/GPU任务。  
**数据**：原始决策诊断 5×300=1500 条闭环 + SEML 修正闭环 5×300=1500 条闭环 = 3000 条完整闭环任务；原始模型逐步日志保存在服务器 `baseline/<algo>/step_log.jsonl.gz`（约 48–67MB/算法，未入 Git，SHA256 记录在完成清单）。

**一致性**：五个基线闭环与历史 Dev-300 逐任务完全复现（任务顺序/成功标志/终止原因/T/专家计数完全一致，Reward/D/平均单步时延最大误差 0.0）；K10-A 奖励恒等式、零服务边界与冻结模型/预测器 SHA 校验全部通过。

## 一、实验总耗时与各任务完成时间

- **任务起点**：2026-12-20 12:58:21；**本报告生成**：2026-12-20 14:48:22；**总耗时**：1 小时 50 分钟。

| 任务 | 完成时间 (CST) | 状态 |
|---|---|---|
| DQN 原始诊断 | 2026-12-20 13:14:41 | 300/300 audit PASS |
| DDPG 原始诊断 | 2026-12-20 13:13:23 | 300/300 audit PASS |
| TD3 原始诊断 | 2026-12-20 13:11:03 | 300/300 audit PASS |
| SAC 原始诊断 | 2026-12-20 13:11:42 | 300/300 audit PASS |
| PPO 原始诊断 | 2026-12-20 13:14:55 | 300/300 audit PASS |
| DQN-SEML 修正闭环 | 2026-12-20 13:23:29 | 300/300 audit PASS |
| DDPG-SEML 修正闭环 | 2026-12-20 13:24:37 | 300/300 audit PASS |
| TD3-SEML 修正闭环 | 2026-12-20 13:10:33 | 300/300 audit PASS |
| SAC-SEML 修正闭环 | 2026-12-20 13:19:11 | 300/300 audit PASS |
| PPO-SEML 修正闭环 | 2026-12-20 13:21:25 | 300/300 audit PASS |
| 离线分析/敏感性/绘图/报告 | 2026-12-20 14:48:22 | 同专家/动作集中/双时延/敏感性/9图/10报告 |

- **GPU 使用**：两卡模式：GPU0（TD3/SAC/DDPG 原始诊断及后续 SEML）与 GPU2（PPO/DQN 原始诊断及 TD3-SEML 等）并发调度，每卡最多 3 个独立评估 worker（2 线程/worker，显存感知预留）；GPU1 未启动任何本实验进程，始终留给其他用户；实验结束后 GPU0/GPU2 已释放。离线敏感性在 CPU 冻结前向完成，未使用 GPU。

## 二、核心诊断结果汇总

### 1. 原始闭环与 SEML 修正闭环（Dev-300，N=300）

| 算法 | Orig Reward | Orig SR | Orig 单步ms | Orig 累积ms | Orig LCSR@120 | SEML Reward | SEML SR | SEML 单步ms | SEML 累积ms | SEML LCSR@120 | 修正次数 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DQN | 0.694525 | 53.0000% | 113.76 | 5411.7 | 33.3333% | 0.710700 | 53.3333% | 106.26 | 4994.9 | 40.6667% | 2721 |
| DDPG | 0.705688 | 52.0000% | 107.90 | 4675.5 | 36.3333% | 0.713536 | 52.0000% | 104.51 | 4537.1 | 39.0000% | 1736 |
| TD3 | 0.687844 | 40.6667% | 109.68 | 3534.6 | 28.6667% | 0.692722 | 40.6667% | 107.72 | 3482.6 | 29.6667% | 996 |
| SAC | 0.716208 | 42.6667% | 98.27 | 3470.6 | 37.3333% | 0.719061 | 42.6667% | 97.33 | 3440.7 | 37.3333% | 744 |
| PPO | 0.681548 | 53.3333% | 115.93 | 5270.4 | 34.3333% | 0.698687 | 54.0000% | 109.66 | 5049.9 | 38.6667% | 2880 |

### 2. 同专家节点选择与时延损失

| 算法 | 可比较步 | 选最低率 | 选更慢率 | 均值Regret ms | P95 Regret ms | 仅更慢均值ms | 成功任务步均值ms | 失败任务步均值ms | 冻结反事实Δ成功单步ms | 冻结反事实ΔReward |
|---|---|---|---|---|---|---|---|---|---|---|
| DQN | 19392 | 85.2465% | 14.7535% | 7.98 | 71.01 | 54.09 | 6.48 | 8.87 | -5.61 | 0.01405 |
| DDPG | 19401 | 91.2994% | 8.7006% | 4.07 | 30.48 | 46.73 | 3.29 | 4.44 | -3.25 | 0.00799 |
| TD3 | 13837 | 92.7875% | 7.2125% | 1.96 | 12.20 | 27.21 | 1.66 | 2.08 | -2.03 | 0.00490 |
| SAC | 14465 | 94.7736% | 5.2264% | 1.24 | 1.27 | 23.78 | 0.81 | 1.43 | -0.88 | 0.00268 |
| PPO | 19956 | 85.2726% | 14.7274% | 6.62 | 60.65 | 44.98 | 5.58 | 7.14 | -5.93 | 0.01515 |

### 3. 动作集中与专家分布

| 算法 | 使用节点 | 使用专家 | Top1 | Top2 | Top4 | H_norm | N_eff | HHI | 专家选择比例 |
|---|---|---|---|---|---|---|---|---|---|
| DQN | 10 | 5 | 19.8097% | 35.1401% | 60.2057% | 0.940 | 8.71 | 0.126 | Smal:19.2%, Medi:17.2%, Tran:21.5%, Tran:27.0%, Larg:15.2% |
| DDPG | 8 | 5 | 20.8393% | 37.5231% | 70.0544% | 0.844 | 6.98 | 0.154 | Smal:27.1%, Medi:22.5%, Tran:16.7%, Tran:30.9%, Larg:2.8% |
| TD3 | 4 | 3 | 34.0662% | 61.8756% | 100.0000% | 0.585 | 3.85 | 0.269 | Smal:34.1%, Medi:38.1%, Tran:27.8%, Tran:0.0%, Larg:0.0% |
| SAC | 8 | 5 | 18.2445% | 34.0257% | 63.7110% | 0.874 | 7.48 | 0.140 | Smal:21.0%, Medi:30.2%, Tran:14.7%, Tran:18.2%, Larg:15.9% |
| PPO | 5 | 4 | 39.5481% | 78.3580% | 99.8853% | 0.512 | 3.25 | 0.339 | Smal:38.8%, Medi:0.0%, Tran:21.5%, Tran:39.5%, Larg:0.1% |

### 4. 双时延一致性

| 算法 | 旧E2E均值ms | 新Coll均值ms | MAE ms | RMSE ms | 平均相对误差 | Spearman均值 | 最低时延节点一致率 | Top3重合 | 排序反转比例 |
|---|---|---|---|---|---|---|---|---|---|
| DQN | 64.9 | 177.0 | 112.14 | 120.16 | 62.846% | 0.9232 | 63.4559% | 2.511 | 8.3703% |
| DDPG | 65.0 | 177.3 | 112.33 | 120.29 | 62.865% | 0.9225 | 62.1281% | 2.505 | 8.4232% |
| TD3 | 63.1 | 172.2 | 109.08 | 116.88 | 62.783% | 0.9177 | 60.9746% | 2.485 | 8.8290% |
| SAC | 62.9 | 171.5 | 108.66 | 116.47 | 62.759% | 0.9143 | 60.3781% | 2.483 | 9.0247% |
| PPO | 64.5 | 176.0 | 111.52 | 119.57 | 62.835% | 0.9205 | 62.5667% | 2.513 | 8.5098% |

### 5. 状态敏感性摘要（Type-1 冻结前向；约 360 状态/算法）

| 算法 | D1动作变化 | D2动作变化 | D3动作变化 | Q4/Q5均值动作变化 | P1动作变化 | P2a一致 | P2b分歧 | P4置换 | 同专家交换映射一致率 |
|---|---|---|---|---|---|---|---|---|---|
| DQN | 77.5000% | 79.4444% | 8.3333% | 3.42% | 33.3333% | 6.9444% | 3.6111% | 36.6667% | 56.3889% |
| DDPG | 21.3889% | 33.0556% | 0.2778% | 0.00% | 19.1667% | 0.5556% | 1.1111% | 26.3889% | 58.6111% |
| TD3 | 27.2222% | 36.3889% | 0.5556% | 0.28% | 17.7778% | 4.1667% | 3.0556% | 27.5000% | 53.6111% |
| SAC | 28.6111% | 40.5556% | 0.2778% | 0.31% | 23.3333% | 1.6667% | 3.8889% | 33.3333% | 69.7222% |
| PPO | 24.7222% | 39.7222% | 0.5556% | 0.53% | 15.0000% | 0.2778% | 0.2778% | 17.2222% | 56.6667% |
## 三、16 个重点问题的回答（全部基于实测数据）

1. **当前159维状态是否正确表达了每个候选MEC的属性？** 部分正确：base 4:74 以固定 10×7 位置编码每节点 dx/dy/distance/旧comm/旧inf/旧e2e/可用性，[77:127] 提供当前候选服务时延/能耗与覆盖/时延/可用掩码，固定位置结构是显式的；但 (a) base 旧通信/E2E 时延与真实服务时延严重不一致（旧 E2E 平均 63–65ms vs 实际 172–177ms，MAE 109–112ms，最低节点仅 60–64% 一致），(b) 五维专家闭环 SR 为全局常数、未逐候选显式绑定，(c) 基础 available 仅覆盖距离，不等于最终 feasible。网络敏感性证明策略更依赖旧 base 时延字段（D1/D2 改变 21–79% 动作）而非实际候选时延字段（D3 +10ms 仅 0.3–8.3% 动作），因此状态表达存在实质性缺陷。
2. **相同专家部署在不同节点时，DRL是否能够识别低时延节点？** 部分能够：五种算法同专家最低时延选择率 85.25%–94.77%（SAC 94.77% 最高，DQN 85.25% 最低），但仍有 5.2–14.7% 可比较步骤选中显著更慢节点，说明能够识别但不可靠。
3. **五种DRL分别存在多少可以避免的同专家时延损失？** 可比较决策步约 99.5% 以上：DQN 19,392 步，选最低率 85.25%，均值 Regret 7.98ms/P95 71.01ms/最大 271.5ms（仅选更慢时条件均值 54.09ms）；DDPG 19,401 步，91.30%，均值 4.07ms/P95 30.48ms；TD3 13,837 步，92.79%，均值 1.96ms/P95 12.20ms；SAC 14,465 步，94.77%，均值 1.24ms/P95 1.27ms；PPO 19,956 步，85.27%，均值 6.62ms/P95 60.65ms。冻结轨迹反事实估计成功任务单步时延可降 DQN 5.61ms、DDPG 3.25ms、TD3 2.03ms、SAC 0.88ms、PPO 5.93ms，Reward 可升 0.0027–0.0152（非闭环）。
4. **SEML实际闭环能够降低多少单步时延？** Dev-300 实际闭环成功任务平均单步时延降低：DQN −7.49ms（113.76→106.26）、DDPG −3.39ms（107.90→104.51）、TD3 −1.97ms（109.68→107.72）、SAC −0.93ms（98.27→97.33）、PPO −6.27ms（115.93→109.66）；对应的共同成功任务配对 bootstrap task-level 95%CI 上限全部 <0（显著降低）；Reward 全部显著提高（+0.00285~+0.01714，task-level CI 全部 >0）；LCSR@120 提高 DQN +7.33pp、DDPG +2.67pp、TD3 +1.00pp、SAC 0、PPO +4.33pp。修正次数 DQN 2721（213任务）、DDPG 1736（157）、TD3 996（116）、SAC 744（106）、PPO 2880（155）。
5. **SEML是否会损害导航成功率？** 未观察到损害：SR 保持（DDPG/TD3/SAC）或小幅提高（DQN +0.33pp、PPO +0.67pp）；成功/失败转移为 DQN 150/9/10/131（双向小变动，净+1成功）、DDPG 155/1/1/143、TD3 122/0/0/178、SAC 128/0/0/172、PPO 159/1/3/137；SR 差异 task-bootstrap 95%CI 均包含 0（无统计显著损害或提升），主要收益是时延/奖励而非 SR。
6. **同专家节点选择问题能解释多少 DRL 与 Weighted/RAGA 差距？** 只能解释一小部分。SEML 后仍明显落后 Dev-300 强基线（Weighted03: Reward 0.7422/SR 57.67%/L 93.15ms；Weighted05: 0.7177/56.33%/104.71ms；RAGA: 0.7441/48.33%/89.34ms；Weighted01: 0.7460/50.67%/89.35ms；Min-Latency: 0.7451/47.67%/88.57ms）：SEML 后最佳 Reward 仍为 SAC 0.7191、最高 SR 为 PPO 54.00%、最低单步时延 SAC 97.33ms，均未超过上述启发式最佳值；Reward 差距大约只闭合 9–33%（如 DQN 相对 RAGA 差距由 0.0496 降至 0.0334；PPO 相对 RAGA 由 0.0626 降至 0.0455）。因此同专家节点选择失误是真实但非唯一的性能差距来源，专家类型选择（TD3/PPO 压制 TM/Large/Medium 等）、双时延误导与静态专家质量特征共同限制 DRL。
7. **TD3的动作集中是否真实存在？哪些节点长期被网络压制？** 真实存在且非常严重：TD3 Dev-300 13,873 决策步只使用 G2/G6/G7/G8 四个节点（Top1 G6 34.1%，Top4=100%），使用 3 个专家（Small 34.1%, Medium 38.1%, TS 27.8%），TM 与 Large 0%；G1/G3/G4/G5/G9/G10 选中 0 次且 Actor 从未将其排入 Top-3，G6 长期 Top-1，Avg 原始 actor logits Top1-Top2 差 7.99；训练最后500 Episode Top4 97%，全部10节点可行子集里 G1/G3/G4/G5/G9/G10 每节点约 0.5%（≈epsilon/10=0.005，epsilon=0.05），基本只靠探索底噪被选中；证据为统计性（日志未存随机探索标志），但代码+网络输出+训练日志共同支持真实动作压制。
8. **PPO、DDPG是否存在类似问题？** PPO 同样严重：Top1 G9 39.5%，Top4 G3/G6/G9/G10=99.9%，使用5节点/4专家，Medium 专家 0、Large 0.1%，G1/G4/G7 从未 Top-3。DDPG 中等集中：Top4 70.1%，使用8节点（G3/G10 选中0且从未Top-3），专家 Large 仅2.8%；Actor-Critic argmax 一致率仅14.5%（TD3 16.8%、SAC 42.4%）。SAC/DQN 较分散（Top4 63.7%/60.2%，使用8/10节点），但仍有明显非均匀偏好。
9. **原始Stage16与Stage17的时延信息差异有多大？** 旧 E2E 均值约 62.9–65.0ms，Stage17 实际服务时延均值约 171.5–177.3ms，旧字段系统性偏低 108.7–112.3ms；MAE 108.66–112.33ms，RMSE 116.47–120.29ms，P90 164.5–171.0ms，P95 180.1–185.2ms，max 254.8–257.5ms，平均相对误差 62.8%；旧 comm（50.3–52.4ms）vs 新 comm（156.8–162.5ms）MAE 106.4–110.1ms。差异源于 Stage12 旧载荷/80-10m 几何/旧 enc+comm+inf 与 Stage17 新载荷/50-10m 几何/实际服务时延（含 UAV 计算）。
10. **两套时延是否造成候选排序冲突？** 是。逐 step Spearman 均值 0.914–0.923（趋势高度相关但存在偏差），但旧/新最低时延节点一致率仅 60.4–63.5%，Top3 重合 2.48–2.51/3，两两相对排序反转比例 8.4–9.0%，说明约 37–40% 状态下最低时延候选不同、约 1/11 的两两比较顺序反转，属于实质性排序冲突而非纯尺度偏差。
11. **当前冻结模型对两套时延分别有多敏感？** 对旧 base 时延字段高度敏感：将 base comm 替换为 new comm（D1）动作变化 DQN 77.5%、DDPG 21.4%、TD3 27.2%、SAC 28.6%、PPO 24.7%；替换 base comm+e2e（D2）变化 79.4%/33.1%/36.4%/40.6%/39.7%。对实际候选服务时延特征仅 +10ms（D3）动作变化 8.3%/0.3%/0.6%/0.3%/0.6%（DQN 最大但仍远小于 D1/D2）；±5/10/20ms 候选时延扰动 direct 模式动作变化多数 <1–4%，synced 模式 <7%，方向一致率 0.69–0.96。故策略过度依赖与奖励不一致的旧字段，而对真正奖励使用的实际候选时延敏感性弱。
12. **专家闭环SR特征是否能够影响当前网络决策？** 影响很弱：Q4/Q5 单专家 ±0.05 动作变化率大多 0–0.6%（仅 DQN Q5_medium 3.3%），提高某专家 SR 后其对应两节点平均分数变化极小且非系统同步提高（DQN Q4_ts +0.0008、DDPG -0.0019、TD3 -0.0259、SAC -0.0142、PPO +0.0024），目标专家选择率变化 -1.4pp~+0.6pp；强全局扰动 Q1/Q2/Q6 使 DQN 动作变化 13–44%，其他算法约 0.6–3.9%，说明冻结网络数值上能读取该 5 维但影响弱且集中在 DQN；该向量训练中固定常数，不能证明学会了质量泛化，也不能仅凭动作变化少断言完全无效。
13. **两个状态预测器是否真正改变了专家选择？** 是，尤其 J1A_M 动作概率：P1 均值替换使动作变化 DQN 33.3%、SAC 23.3%、DDPG 19.2%、TD3 17.8%、PPO 15.0%，专家类型变化 14.2–30.0%（与动作变化接近）；P2a 仅一致性 0.3–6.9%、P2b 仅分歧 0.3–3.9%；P3 合计 0.3–33.9%；P4 任务间置换 17.2–36.7%。预测器主要改变专家类型选择而非仅同专家节点内选择，但作为冻结特征其对收益方向影响不稳定（SR/时延变化有正有负）。
14. **当前五种DRL的动作映射是否存在确定的实现错误？** 未发现确定的实现错误（CONFIRMED BUG = 0）：36 项代码/模型审计全部 PASS 或 DESIGN LIMITATION/NEEDS FURTHER VERIFICATION；动作索引 0–9 与 G1–G10 一致，policy argmax 与执行动作逐步一致（基线全部步骤校验），可行性掩码与 env 拒绝非法动作逻辑一致，五个 checkpoint 与历史 Dev-300 精确复现。
15. **DDPG、TD3的离散动作适配方式是否存在明显风险？** 是（设计风险，非代码错误）：二者把连续 Actor 改造为 10 类离散 logits，DDPG 用 epsilon-greedy 均匀可行探索 + 目标 Actor 硬 argmax，TD3 用 epsilon-greedy + 目标策略对 softmax 做 multinomial 随机采样平滑；评估均为确定性 masked argmax。风险包括：训练目标分布与评估 argmax 不一致、softmax 期望更新下易饱和/少数动作支配、Actor 与 Critic 排序一致率低（DDPG 14.5%、TD3 16.8%），且 TD3 实测 Top4=100%、6 个节点从未进入 Top-3、非主选节点几乎只剩 epsilon/10 随机底噪；TD3/PPO 的严重动作压制是该适配方式与优化共同作用的明显风险。
16. **下一阶段最应该优先改进什么？** 见下一节 A–H 排序；最高优先级是先统一 base 与候选/奖励时延（A，实测严重不一致且冻结策略对此最敏感），其次是显式逐候选 MEC 质量/时延绑定（B）与同专家最低时延后处理（D，已验证有效），同时对 TD3/DDPG 离散学习机制（E）和共享候选评分网络（C）重新设计并重训验证；专家动态质量预测（F）需在新数据上重训验证；当前没有证据支持为本问题直接调整奖励（G）；启发式先验（H）可作为强基线与蒸馏/后处理先验，已验证有效。

## 四、下一阶段改进方向排序与分类

| 优先级 | 方向 | 分类 | 依据 |
|---|---|---|---|
| 1 | A. 统一历史时延和实际服务时延 | 存在问题且已验证（修复后需重新训练验证收益） | 旧 E2E 均值 63–65ms vs 实际 172–177ms，MAE ~109–112ms，最低节点一致率仅60–64%，排序反转 8–9%；D1/D2 动作变化 21–79% 远高于 D3 0.3–8.3% |
| 2 | D. 引入同专家最低时延后处理（SEML） | 已验证有效（推理后处理即可，不重训） | 五算法 Reward +0.0029~+0.0171、成功单步时延 -0.93~-7.49ms（CI 全显著），SR 无损害并小幅提高 DQN/PPO；但仍不足以超越强启发式 |
| 3 | E. 改进TD3、DDPG离散动作学习机制 | 存在问题且行为已验证，需重新训练验证 | TD3 仅用4节点/Top4=100%/6节点从未Top3/近全为零的随机底噪；DDPG actor-critic 一致率14.5%；评估argmax与训练softmax目标不一致 |
| 4 | B. 显式建立逐MEC专家质量与服务时延映射 | 结构问题已验证，需重新训练验证收益 | 5维专家SR全局常数、Q4/Q5扰动动作变化仅0-3%，静态常数可被首层bias吸收；缺少逐候选显式质量绑定 |
| 5 | C. 引入候选MEC共享评分网络 | 需要重新训练验证 | 节点位置偏置明显（同专家节点交换映射一致率仅53.6-69.7%），共享评分网络预期降低固定编号偏好，但本阶段未测试 |
| 6 | F. 改进动态专家质量预测 | 需要重新训练验证 | 静态专家闭环 SR 对冻结策略影响弱且不携带任务动态信息；需动态可用质量预测及新训练 |
| 7 | H. 引入启发式决策先验 | 已验证有效（作为强基线/先验） | Weighted01/03/05、RAGA、Min-Latency 在 Dev-300 均优于所有 DRL/SEML；可作先验/蒸馏/兜底策略 |
| 8 | G. 调整奖励函数 | 目前没有必要修改（先修复状态与实现后复核） | 奖励用实际 d_coll、恒等式与零服务边界正确，且复现一致；主要问题在状态旧时延冲突/节点压制/动作机制，无直接证据表明需改奖励 |

## 五、最终建议（按优先级）

1. 首先统一状态中 base 4-73 的通信/E2E 时延与 Stage17 实际服务时延口径（保留字段归一化尺度），并在统一后重训对比；同时保留 [77:87] 实际候选时延用于一致性验证。
2. 在不改模型的前提下，可先把 SEML 作为确定性推理后处理（仅同专家内选最低时延、并列保留原节点）——已实测奖励与时延获益且不损 SR；若部署需保持专家类型不变，该后处理低风险。
3. 重设计/重训 TD3 与 DDPG 离散动作学习（如更稳定的离散策略梯度/目标策略一致性、避免 argmax 与随机目标错配、缓解动作饱和），并引入候选共享评分网络/显式逐候选质量与时延特征，减少固定节点编号偏置与位置依赖。
4. 动态、任务条件的专家质量预测比固定5维SR更有前景，但需重新训练并在独立数据验证；启发式（Weighted/RAGA）继续作为强基线或先验；不建议在没有重训验证前调整奖励函数。

## 六、交付与 GitHub 链接

- 本报告（中文最终诊断报告）、全部专项报告、CSV/JSON数据、9 张图（PNG 300dpi + PDF + 源 CSV）及绘图脚本见 `k11e_decision_diagnostics/`。
- 大型逐步日志保存在服务器 `baseline/<algo>/step_log.jsonl.gz` 与 `same_expert_correction/<algo>_seml/step_log.jsonl.gz`，Git 仅保存路径/SHA256/必要汇总。
- 最终 GitHub 结果交付 commit：`a003c14ab04c5a24dfe1f7d95e1d064a3a667a98`；远端验证记录见 `K11E_COMPLETION_MANIFEST.json`；链接：repo: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl; branch: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/exp/citynav-mec-fixed50m-topdown; final_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_FINAL_DIAGNOSTIC_REPORT.md; manifest: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_COMPLETION_MANIFEST.json; all_metrics_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_ALL_METRICS.csv; all_metrics_json: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_ALL_METRICS.json; node_selection_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_NODE_SELECTION.csv; same_expert_regret_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_SAME_EXPERT_REGRET.csv; action_concentration_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_ACTION_CONCENTRATION.csv; dual_latency_errors_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_DUAL_LATENCY_ERRORS.csv; seml_comparison_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_SEML_COMPARISON.csv; feature_sensitivity_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_FEATURE_SENSITIVITY.csv; algorithm_audit_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_ALGORITHM_AUDIT.csv; code_model_audit: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_CODE_AND_MODEL_AUDIT.md; drl_implementation_audit: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_DRL_IMPLEMENTATION_AUDIT.md; baseline_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_BASELINE_REPRODUCTION_REPORT.md; same_expert_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_SAME_EXPERT_LATENCY_REPORT.md; action_concentration_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_ACTION_CONCENTRATION_REPORT.md; dual_latency_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_DUAL_LATENCY_CONSISTENCY_REPORT.md; seml_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_SEML_CLOSED_LOOP_REPORT.md; state_sensitivity_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_STATE_SENSITIVITY_REPORT.md; predictor_sensitivity_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/K11E_PREDICTOR_SENSITIVITY_REPORT.md; plots_dir: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/plots; fig1: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/plots/fig1_mec_node_selection_heatmaps.png; fig2: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/plots/fig2_same_expert_node_selection_behavior.png; fig3: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/plots/fig3_same_expert_node_preference.png; fig4: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/plots/fig4_action_concentration.png; fig5: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/plots/fig5_dual_latency_consistency.png; fig6: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/plots/fig6_seml_before_after_performance.png; fig7: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/plots/fig7_seml_pareto_position.png; fig8: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/plots/fig8_state_feature_sensitivity_heatmaps.png; fig9: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/a003c14ab04c5a24dfe1f7d95e1d064a3a667a98/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/plots/fig9_same_expert_regret_cdf.png。
