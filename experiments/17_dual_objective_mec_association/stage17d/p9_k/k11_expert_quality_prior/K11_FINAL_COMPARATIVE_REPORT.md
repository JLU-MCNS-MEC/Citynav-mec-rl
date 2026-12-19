# K11 最终对比分析报告

**阶段**：Stage17D-P9-K11 — Expert Quality Prior Enhancement and Multi-Objective Decision Analysis  
**实验内容**：K11-A（Macro-F1 → 冻结专家闭环 SR，159 维）、K11-B（保留 159 维并追加 5 维闭环 SR，164 维）、K11-C（K10-A 45 checkpoint 四标准重筛与 Val-Seen 验证）、K11-D（Weighted 权重 11 组 alpha 敏感性）。  
**一致性**：所有 DRL 训练/评估均使用完全未修改的 K10-A 奖励 `K10Reward("K10-A")`（alpha=0.1,beta=0.9,lambda_hist=0,D_ref=400ms,gamma=1）；K11-A/B 与 K10-A 在同一轨迹奖励差为 0；零服务边界严格 G=0；预测器 J1A_M/J1BC_M 与专家池 stage14r 冻结、SHA 校验通过；K11-A/B 从 Episode 0 随机初始化，未加载 K10-A 或历史 DRL 权重。详见 `K11_PRETRAIN_STATE_AND_REWARD_AUDIT.md`。

## 1. 最终 Val-Seen 2498 指标（4 核心指标 + LCSR）

### 1.1 K10-A vs K11-A vs K11-B 正式（C1）与三种启发式

| 策略 | Ep | Avg Reward | SR | 成功单步 L(ms) | 成功累积 L(ms) | 成功累积 L(s) | LCSR@120 |
|---|---|---|---|---|---|---|---|
| K10-A DQN | 4000 | 0.681759 | 50.96% | 118.23 | 5531.3 | 5.531 | 30.50% |
| K10-A DDPG | 1500 | 0.702846 | 48.04% | 108.21 | 5051.5 | 5.051 | 35.19% |
| K10-A TD3 | 3000 | 0.681417 | 39.87% | 113.99 | 4175.5 | 4.175 | 24.98% |
| K10-A SAC | 5000 | 0.702471 | 42.07% | 104.44 | 4304.9 | 4.305 | 32.79% |
| K10-A PPO | 5000 | 0.651945 | 50.36% | 127.80 | 6185.5 | 6.185 | 23.74% |
| K11-A DQN | 5000 | 0.690177 | 51.64% | 113.92 | 5506.3 | 5.506 | 35.71% |
| K11-A DDPG | 5000 | 0.700394 | 51.40% | 111.19 | 5339.0 | 5.339 | 36.91% |
| K11-A PPO | 5000 | 0.682687 | 54.00% | 119.35 | 6054.0 | 6.054 | 31.31% |
| K11-B DQN | 5000 | 0.686321 | 50.00% | 113.95 | 5481.5 | 5.482 | 33.23% |
| K11-B DDPG | 1000 | 0.517409 | 35.43% | 186.17 | 6006.2 | 6.006 | 4.92% |
| K11-B PPO | 5000 | 0.672234 | 47.68% | 122.68 | 5694.4 | 5.694 | 25.34% |
| Min-Latency |  | 0.745031 | 48.24% | 91.03 | 4265.8 | 4.266 | 43.71% |
| Max-Quality-SR |  | 0.567215 | 58.33% | 171.99 | 8887.2 | 8.887 | 7.21% |
| Weighted05-SR |  | 0.711138 | 55.76% | 107.90 | 5454.9 | 5.455 | 41.55% |

### 1.2 相对 K10-A 的变化（Val-Seen，同算法）

| 对比 | ΔReward | ΔSR | Δ单步时延 | Δ累积时延 | ΔLCSR@120 |
|---|---|---|---|---|---|
| dqn:K11-A_vs_K10-A | +0.008418 | +0.68pp | -4.31ms | -0.025s | +5.20pp |
| dqn:K11-B_vs_K10-A | +0.004562 | -0.96pp | -4.28ms | -0.050s | +2.72pp |
| dqn:K11-B_vs_K11-A | -0.003856 | -1.64pp | +0.03ms | -0.025s | -2.48pp |
| ddpg:K11-A_vs_K10-A | -0.002452 | +3.36pp | +2.98ms | +0.288s | +1.72pp |
| ddpg:K11-B_vs_K10-A | -0.185437 | -12.61pp | +77.96ms | +0.955s | -30.26pp |
| ddpg:K11-B_vs_K11-A | -0.182985 | -15.97pp | +74.98ms | +0.667s | -31.99pp |
| ppo:K11-A_vs_K10-A | +0.030741 | +3.64pp | -8.45ms | -0.131s | +7.57pp |
| ppo:K11-B_vs_K10-A | +0.020289 | -2.68pp | -5.12ms | -0.491s | +1.60pp |
| ppo:K11-B_vs_K11-A | -0.010453 | -6.33pp | +3.33ms | -0.360s | -5.96pp |

### 1.3 DRL 与 Weighted05-SR 对比及 Pareto

- Weighted05-SR（历史复用，Val-Seen 2498）：Avg Reward=0.711138，SR=55.76%，成功单步时延=107.90ms，累积=5.455s，LCSR@120=41.55%。
- 同时严格超过 Weighted05-SR 的 SR 与单步时延的 DRL 策略：无。
- 仅 SR 高于 Weighted05-SR（时延不低于）：无；仅单步时延低于 Weighted05-SR（SR 不高于）：K10-A:SAC。
- 22 个正式点（11 Weighted alpha + 5 K10-A + 3 K11-A + 3 K11-B）的 SR-Latency 真实非支配集合：Weighted alpha=0.0, Weighted alpha=0.1, Weighted alpha=0.2, Weighted alpha=0.3, Weighted alpha=0.4, Weighted alpha=0.5, Weighted alpha=0.6, Weighted alpha=0.7, Weighted alpha=0.8, Weighted alpha=0.9。
- Pareto 集合中的 DRL：无。
- 按 SR 优先、时延次优的最佳 DRL：K11-A PPO (ep5000)。
- K11-D Dev-300 预先固定规则选择：D1 最高奖励 alpha=0.1（reward 0.7460, SR 50.67%, L 89.35ms）；D2 最高 SR alpha=0.9（SR 60.33%）；D3 最高 LCSR@120 alpha=0.3；D4 SR≥50% 最低单步时延 alpha=0.1。

## 2. 训练统计与收敛（首/末窗口）

| Run | Episodes | F500 Reward | L500 Reward | L1000 Reward | ΔReward(L5-F5) | L500 Reward Std | F500 SR | L500 SR | L500 SR episode std | F500 L(ms) | L500 L(ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| K10-A:dqn | 5000 | 0.5477 | 0.6868 | 0.6796 | 0.1392 | 0.0801 | 46.20% | 56.20% | 0.4961 | 176.35 | 116.54 |
| K10-A:ddpg | 5000 | 0.5498 | 0.6899 | 0.6831 | 0.1401 | 0.0795 | 47.80% | 52.00% | 0.4996 | 175.11 | 114.92 |
| K10-A:ppo | 5000 | 0.5381 | 0.6465 | 0.6367 | 0.1084 | 0.0917 | 44.80% | 57.40% | 0.4945 | 179.24 | 132.10 |
| K11-A:dqn | 5000 | 0.5454 | 0.6822 | 0.6732 | 0.1368 | 0.0857 | 44.80% | 53.60% | 0.4987 | 176.31 | 116.95 |
| K11-A:ddpg | 5000 | 0.5485 | 0.6929 | 0.6820 | 0.1445 | 0.0813 | 46.80% | 51.80% | 0.4997 | 176.87 | 113.21 |
| K11-A:ppo | 5000 | 0.5494 | 0.6717 | 0.6631 | 0.1222 | 0.0848 | 47.20% | 55.80% | 0.4966 | 175.09 | 123.88 |
| K11-B:dqn | 5000 | 0.5474 | 0.6816 | 0.6700 | 0.1342 | 0.0849 | 48.60% | 54.20% | 0.4982 | 177.18 | 116.94 |
| K11-B:ddpg | 5000 | 0.5447 | 0.5214 | 0.5148 | -0.0233 | 0.1260 | 47.20% | 33.40% | 0.4716 | 176.75 | 185.92 |
| K11-B:ppo | 5000 | 0.5492 | 0.6603 | 0.6526 | 0.1111 | 0.0843 | 49.20% | 52.00% | 0.4996 | 176.79 | 127.47 |

不得仅以最后 M100 判断收敛；上表同时给出 first500/last500/last1000 均值、变化幅度、最后阶段标准差与 SR 波动；训练曲线见 `plots/fig1_*` 与 `plots/fig2_*`。

## 3. 研究问题逐项回答（Q1–Q15）

1. **K11-A 将 Macro-F1 替换为闭环 SR 是否有效？** 三算法 Val-Seen 平均：K10-A (reward 0.6841, SR 46.26%, L 114.53ms) → K11-A (reward 0.6911, SR 52.35%, L 114.82ms)；平均变化 reward +0.0070，SR +6.09pp，单步时延 +0.29ms，累积 +0.583s，LCSR@120 +5.20pp。逐算法变化见表 1.2；是否提高取决于这些实测方向与幅度，当前结果显示 K11-A 相对 K10-A 在平均奖励/SR 上有提升；单 seed 结果不作普遍算法优势结论。

2. **同时提供 Macro-F1 与闭环 SR（K11-B）是否比单独一种更好？** K11-B 三算法均值：reward 0.6253, SR 44.37%, L 140.93ms；相对 K10-A 变化 reward -0.0588、SR -1.89pp、单步时延 +26.40ms；相对 K11-A 变化 reward -0.0658、SR -7.98pp、单步时延 +26.11ms。本实验未证明联合提供两种固定质量特征优于单一使用（K11-B 未在主要指标上同时优于 K10-A 与 K11-A）；其理论意义是两条相关固定信号（r≈0.919）可被网络分别加权，但均不携带动态任务级信息。注意 K11-B DDPG 训练出现明显退化（first500→last500 reward 0.5447→0.5214，SR 47.2%→33.4%），是 K11-B 均值偏低的主要来源，已如实保留并在训练报告中标注。

3. **专家质量表为静态常数时，是否真正增强了网络可辨识信息？** 数学与代码审计（`K11_PRETRAIN_STATE_AND_REWARD_AUDIT.md`、`data/k11_pretrain_audit.json`）：5 个质量维对所有任务/步完全相同，第一层线性变换对常数维的贡献 `W_const @ q` 是固定偏置，可被 bias 吸收，梯度等价于固定偏置更新，不能编码任务特定信息；网络仅能借此表达固定专家优先级偏好。归一化未破坏这些维（真实状态切片差 0.0）。因此 K11-A/K11-B 的性能变化应解释为固定先验取值/维度参数化与训练随机性的效应，不应宣称增加了动态可辨识的专家能力信息。

4. **K11-A/K11-B 相较 K10-A 在奖励、收敛稳定性、SR、单步时延、累积时延、LCSR 上的变化**：见 1.2 表与 2 表。逐项实测方向：
   - K11-A DQN: ValSeen ΔReward=+0.0084, ΔSR=+0.68pp, Δ单步=-4.31ms, Δ累积=-0.025s, ΔLCSR120=+5.20pp；训练 L500 Reward Std=0.0857 vs K10-A 0.0801。
   - K11-A DDPG: ValSeen ΔReward=-0.0025, ΔSR=+3.36pp, Δ单步=+2.98ms, Δ累积=+0.288s, ΔLCSR120=+1.72pp；训练 L500 Reward Std=0.0813 vs K10-A 0.0795。
   - K11-A PPO: ValSeen ΔReward=+0.0307, ΔSR=+3.64pp, Δ单步=-8.45ms, Δ累积=-0.131s, ΔLCSR120=+7.57pp；训练 L500 Reward Std=0.0848 vs K10-A 0.0917。
   - K11-B DQN: ValSeen ΔReward=+0.0046, ΔSR=-0.96pp, Δ单步=-4.28ms, Δ累积=-0.050s, ΔLCSR120=+2.72pp；训练 L500 Reward Std=0.0849 vs K10-A 0.0801。
   - K11-B DDPG: ValSeen ΔReward=-0.1854, ΔSR=-12.61pp, Δ单步=+77.96ms, Δ累积=+0.955s, ΔLCSR120=-30.26pp；训练 L500 Reward Std=0.1260 vs K10-A 0.0795。
   - K11-B PPO: ValSeen ΔReward=+0.0203, ΔSR=-2.68pp, Δ单步=-5.12ms, Δ累积=-0.491s, ΔLCSR120=+1.60pp；训练 L500 Reward Std=0.0843 vs K10-A 0.0917。

5. **不同 DRL 算法的奖励收敛曲线是否具有明显区分度？** 有区分但有限：第 2 节表与图 1/2 显示 DQN/DDPG/PPO 的 first500→last500 奖励提升分别约为 DQN +0.13~0.14、DDPG +0.14（K11-B DDPG 例外为 -0.023 的退化）、PPO +0.11~0.12；同算法下 K10-A/K11-A/K11-B 的 M100 曲线（图 1/2）走势接近，K11-B DDPG 明显下探。各 run 末段 reward 标准差约 0.08~0.09（K11-B DDPG 0.126），SR 随 episode 波动 std≈0.47~0.50。因此算法间存在可区分的收敛水平，但同一算法不同状态设计间差异小于训练波动，不能仅凭最后 M100 断言收敛优劣。

6. **DQN、DDPG、PPO 分别学习到怎样的双目标权衡策略？** 以 Val-Seen 正式结果（表 1.1）观察：DQN 历史 K10-A 为 SR=50.96%/118.23ms；DDPG 为 SR=48.04%/108.21ms；PPO 为 SR=50.36%/127.80ms；K11-A/K11-B 各算法数值见上表。这些位置体现不同算法在 SR 与成功单步时延之间的取舍；单个 seed 下只能描述本次观测到的权衡位置，不能推断算法的普遍偏好。

7. **原始 K10-A checkpoint 筛选是否过度偏向低时延？** 是。45 个候选 Dev-300 Avg Reward 与成功单步时延强负相关（Pearson≈-0.972），与 SR 无正相关（≈-0.111）；C1 全候选选中 SAC ep5000（SR 仅 43.33%，单步 99.06ms），而最高 SR 为 DDPG ep3500（58.33%，113.64ms）；每算法 C1 多数选择相对低 SR/低时延 checkpoint。Val-Seen 上 C1 SAC5000 SR=42.07% 进一步说明原始奖励单目标筛选未最大化成功率。

8. **哪一种 checkpoint 选择标准在 Dev-300 到 Val-Seen 迁移更稳定？** 四个标准选中 checkpoint 的 Dev→Val 变化：C1 sac ep5000: ΔReward -0.0095, ΔSR -1.26pp, ΔL +5.38ms (Val SR 42.07%, L 104.44ms)；C2 ddpg ep3500: ΔReward -0.0080, ΔSR -3.05pp, ΔL +4.35ms (Val SR 55.28%, L 117.99ms)；C3 dqn ep4000: ΔReward -0.0188, ΔSR -5.71pp, ΔL +8.46ms (Val SR 50.96%, L 118.23ms)；C4 dqn ep4000: ΔReward -0.0188, ΔSR -5.71pp, ΔL +8.46ms (Val SR 50.96%, L 118.23ms)。按 SR/时延/奖励绝对迁移偏差综合看，本次较小偏差的是 C1；但仅 4 个选中点（含 C3/C4 同点）且单 seed，不能过度推广。

9. **Weighted05-SR 是否是加权启发式的最佳折中点？** Dev-300 四个预先固定标准分别选中 alpha=[0.1, 0.9, 0.3, 0.1]；alpha=0.5 未被任一 Dev-300 预先固定标准选中，说明在本轮 Dev-300 指标下它并非唯一最佳折中点。 Val-Seen 11 个 alpha 的非支配集合见 `K11_PARETO_AND_LCSR_ANALYSIS.md`（仅敏感性观察，不能作为无偏独立选择）。

10. **是否存在其他 alpha 同时获得更高 SR 和更低服务时延？** 相对 Weighted05-SR（SR=55.76%, L=107.90ms），Val-Seen 上同时获得更高 SR 且更低单步时延的加权 alpha：无（事后敏感性观察）。

11. **DRL 是否进入实际 Pareto 前沿？** 22 个正式点的 SR-Latency 非支配集合中 DRL 点：无。判定基于严格优势定义，不将加权连线称为前沿。

12. **是否存在 DRL 同时超过 Weighted05-SR 的 SR 与成功任务平均单步时延？** 否；所有 DRL 均未同时在 SR 与单步时延上严格优于 Weighted05-SR。

13. **在共同成功任务上，DRL 是否具有真实的时延优势？** 与 Weighted05-SR 配对（按 task ID，共同成功任务）结果：K10-A:DQN: common n=1105, L_A=117.43ms, L_B=107.17ms, ΔL=10.26ms [task CI 9.07, 11.45], A更低比例=0.262；K10-A:DDPG: common n=1018, L_A=107.33ms, L_B=107.78ms, ΔL=-0.45ms [task CI -1.86, 0.90], A更低比例=0.498；K10-A:TD3: common n=872, L_A=112.53ms, L_B=105.88ms, ΔL=6.65ms [task CI 4.90, 8.41], A更低比例=0.335；K10-A:SAC: common n=911, L_A=103.80ms, L_B=105.87ms, ΔL=-2.07ms [task CI -3.47, -0.72], A更低比例=0.499；K10-A:PPO: common n=1071, L_A=127.51ms, L_B=107.39ms, ΔL=20.12ms [task CI 18.07, 22.29], A更低比例=0.272；K11-A:DQN: common n=1088, L_A=112.73ms, L_B=106.39ms, ΔL=6.34ms [task CI 4.95, 7.71], A更低比例=0.358；K11-B:DQN: common n=1029, L_A=113.11ms, L_B=105.93ms, ΔL=7.18ms [task CI 5.67, 8.70], A更低比例=0.346；K11-A:DDPG: common n=1067, L_A=110.58ms, L_B=107.17ms, ΔL=3.41ms [task CI 1.85, 5.02], A更低比例=0.432；K11-B:DDPG: common n=729, L_A=183.55ms, L_B=106.50ms, ΔL=77.04ms [task CI 73.36, 80.67], A更低比例=0.081；K11-A:PPO: common n=1121, L_A=118.15ms, L_B=106.59ms, ΔL=11.56ms [task CI 9.79, 13.23], A更低比例=0.326；K11-B:PPO: common n=1012, L_A=121.70ms, L_B=107.79ms, ΔL=13.91ms [task CI 12.36, 15.55], A更低比例=0.232；K11-C:K10-A DDPG ep3500: common n=1170, L_A=116.66ms, L_B=106.88ms, ΔL=9.77ms [task CI 8.18, 11.34], A更低比例=0.324。 其中 task-level CI 上限<0（显著更低）的策略：K10-A:SAC。 详细 map-cluster CI 见 `K11_PAIRED_SUCCESS_ANALYSIS.csv`。

14. **是否出现通过降低成功率获取时延收益的情况？** 是。Val-Seen 上 Min-Latency/alpha=0.0（SR=48.24%, L=91.03ms）和 K10-A SAC（SR=42.07%, L=104.44ms）均以低于 Weighted05-SR（SR=55.76%, L=107.90ms）的 SR 换取更低单步时延；K11-C 的 C1 SAC ep5000 同样 SR=42.07%、L=104.44ms。这是 SR-Latency 双目标的权衡现象描述，不推断因果策略选择；完整逐策略数值见 1.1 与 `K11_PARETO_AND_LCSR_ANALYSIS.md`。

15. **若 DRL 仍不如 Weighted 启发式策略，限制因素与下一阶段建议**：实测表 1.1/1.3 显示 DRL 未在 SR 与成功单步时延上同时超过 Weighted05-SR（SR=55.76%, L=107.90ms）；最佳 DRL（按 SR）K11-A PPO 为 SR=54.00%/L=119.35ms，其余 DRL 的 SR 或时延至少一项落后。限制因素包括：(i) 专家质量表为静态常数并被第一层 bias 吸收，不能提供任务/状态相关的专家可靠性；(ii) 当前状态仅提供冻结预测器输出与有限 5 专家先验，闭环决策所需的关联-导航耦合信息受限；(iii) 单一 seed 训练 5000 episodes 与有限网络容量（hidden 256）存在优化方差，K11-B DDPG 已出现训练退化；(iv) 评估为确定性动作，探索/熵已关闭；(v) 奖励权重固定且仅衡量单步平均时延与成功，不直接优化 SR-Lagrange 或 LCSR 约束。下一阶段建议：引入随状态/任务条件变化的专家质量或不确定性特征；多 seed 重复验证；在 Dev-300 预先固定多目标 checkpoint 选择规则（如 C3/C4；本轮 Dev-300 选出的加权权重 alpha=0.1 按 D1/D4 可作为强基线配置）并验证 Val-Unseen/Test-Unseen；在最终配置固定后再进行独立测试；不要使用 Val-Seen 反选或修改奖励以保证 DRL 获胜。

## 4. 最终建议

- **推荐状态空间设计**：K11-A (159-d with Q_SR replacing Macro-F1)（依据 3 项均值：K10-A reward 0.6841, SR 46.26%, L 114.53ms；K11-A reward 0.6911, SR 52.35%, L 114.82ms；K11-B reward 0.6253, SR 44.37%, L 140.93ms）。注意 K11-B DDPG 训练退化（末段 reward/SR 明显下降）拉低 K11-B 均值，K11-B 的劣势不能完全归因于状态设计本身；K11-A 相对 K10-A 的平均增益主要来自 SR（+6.09pp），单 seed 下仍应多 seed 与独立测试验证。
- **推荐 checkpoint 筛选方式**：原始 K10-A 单目标奖励 C1 系统性偏好低时延，建议后续在 Dev-300 预先固定多目标/约束标准（例如 C3 LCSR@120 或 C4 SR≥50% 下最低单步时延，同时保留每算法 C1 结果作对照）；不得在 Val-Seen/Test 上反复调标准或预算。
- **推荐启发式/权重选择**：正式推荐只能由 Dev-300 选出；Val-Seen 的 11 alpha 敏感性和非支配集合仅作观察。若 DRL 仍未超过 Weighted05-SR，可把 Weighted 类策略作为强基线，下一阶段重点在动态任务条件化专家质量先验与多 seed/独立泛化验证。
- **下一阶段研究建议**：动态/上下文相关专家质量预测（融合 Macro-F1 与闭环 SR 及预测器动态输出）；多 seed 与更大规模训练；Val-Unseen/Test-Unseen 最终独立评估；预注册多目标 checkpoint 标准；分析 DRL 专家分布与共同成功任务时延行为。

## 5. 完成时间、资源与交付

- **任务起点**：2026-12-19 22:17:53（训练启动 2026-12-19 22:31:17）；**本报告生成时间**：2026-12-20 06:21:08；**总耗时**：8 小时 3 分钟（任务起点至本报告生成，含审计/训练/评估/分析/报告/提交全程）。

| 阶段/实验 | 完成时间 (CST) | 说明 |
|---|---|---|
| K11-A DQN 训练 5000 ep | 2026-12-20 02:02:27 | GPU0 |
| K11-A DDPG 训练 5000 ep | 2026-12-20 02:13:35 | GPU1 |
| K11-A PPO 训练 5000 ep | 2026-12-20 02:02:44 | GPU2 |
| K11-B DQN 训练 5000 ep | 2026-12-20 01:56:50 | GPU0 |
| K11-B DDPG 训练 5000 ep | 2026-12-20 01:19:19 | GPU1（退化，如实保留） |
| K11-B PPO 训练 5000 ep | 2026-12-20 01:44:36 | GPU2 |
| K11-C 45 候选 Dev-300 重算 + 新 Val-Seen DDPG3500 | 2026-12-20 01:23:35 | 唯一选中 3 个 checkpoint（2 历史复用 + 1 新增） |
| K11-D Dev-300 11 alpha + Val-Seen 11 alpha | 2026-12-20 03:51:39 | 2 历史精确等价复用 + 9 新增 Val-Seen |
| K11-A/B Dev-300 54 候选评估 | 2026-12-20 05:01:17 | 6 run × 9 checkpoint × 300 任务 |
| K11-A/B Val-Seen 6 选中评估 | 2026-12-20 06:14:01 | 6 run × 2498 任务 |
| 全部闭环评估完成 | 2026-12-20 06:14:01 | 含 K11-C/K11-D/K11-A/K11-B |

- 三张 GPU 使用：GPU0/1/2 NVIDIA RTX 5090（32GB），K11-A/B 6 个训练进程按 GPU0 DQN、GPU1 DDPG、GPU2 PPO 映射运行，评估 worker 在显存安全阈值下自动插入（CPU 暂存加载专家池降低显存峰值）；GPU1 与另一用户任务共享时按实时空闲显存调度并把 OOM worker 重排队到其他 GPU，未终止或修改任何其他用户进程/文件；全程无强制推送、无大 checkpoint/Replay Buffer 入库。
- 交付文件：`K11_A` 等 9 个 Markdown 报告、`K11_ALL_METRICS.csv/json`、`K11_WEIGHT_SENSITIVITY.csv`、`K11_CHECKPOINT_SELECTION.csv`、`K11_PAIRED_SUCCESS_ANALYSIS.csv`、`K11_LCSR_CURVES.csv`、7 张图 PNG/PDF/源 CSV/脚本、训练日志与 checkpoint 元数据清单。
- 最终 GitHub 结果交付 commit：`b6f89b419a309e319e1fbaffc5d54e02e6d0a8e9`；远端验证记录见 `K11_COMPLETION_MANIFEST.json`；文件链接：repo: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl; branch: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/exp/citynav-mec-fixed50m-topdown; final_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b6f89b419a309e319e1fbaffc5d54e02e6d0a8e9/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/K11_FINAL_COMPARATIVE_REPORT.md; audit: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b6f89b419a309e319e1fbaffc5d54e02e6d0a8e9/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/K11_PRETRAIN_STATE_AND_REWARD_AUDIT.md; manifest: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b6f89b419a309e319e1fbaffc5d54e02e6d0a8e9/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/K11_COMPLETION_MANIFEST.json; all_metrics: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b6f89b419a309e319e1fbaffc5d54e02e6d0a8e9/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/K11_ALL_METRICS.csv; weight_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b6f89b419a309e319e1fbaffc5d54e02e6d0a8e9/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/K11_WEIGHT_SENSITIVITY.csv; paired_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b6f89b419a309e319e1fbaffc5d54e02e6d0a8e9/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/K11_PAIRED_SUCCESS_ANALYSIS.csv; lcsr_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b6f89b419a309e319e1fbaffc5d54e02e6d0a8e9/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/K11_LCSR_CURVES.csv; plots_dir: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/b6f89b419a309e319e1fbaffc5d54e02e6d0a8e9/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/plots; fig1: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b6f89b419a309e319e1fbaffc5d54e02e6d0a8e9/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/plots/fig1_k10a_k11a_k11b_training_curves_3x3.png; fig2: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b6f89b419a309e319e1fbaffc5d54e02e6d0a8e9/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/plots/fig2_per_algorithm_k10a_k11a_k11b_3x3.png; fig3: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b6f89b419a309e319e1fbaffc5d54e02e6d0a8e9/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/plots/fig3_k10a_checkpoint_selection_sensitivity.png; fig4: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b6f89b419a309e319e1fbaffc5d54e02e6d0a8e9/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/plots/fig4_weight_sensitivity_2x2.png; fig5: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b6f89b419a309e319e1fbaffc5d54e02e6d0a8e9/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/plots/fig5_sr_latency_pareto_scatter.png; fig6: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b6f89b419a309e319e1fbaffc5d54e02e6d0a8e9/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/plots/fig6_lcsr_curves.png; fig7: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b6f89b419a309e319e1fbaffc5d54e02e6d0a8e9/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/plots/fig7_val_seen_final_4metric_comparison.png。
