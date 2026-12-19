# K11 Dev-300 Checkpoint 选择报告（K11-A / K11-B）

**规范**：与 K10-A 可比的正式主结果使用 C1（Dev-300 原始 K10-A 平均奖励最大化）；每个变体每个算法 9 个候选 checkpoint（1000..5000）全部在完整 300 条 Dev-300 任务上连续闭环评估。selection 不查看 Val-Seen。

## 1. 正式 C1 选中 checkpoint

| 变体 | 算法 | 选中 Episode | Checkpoint | SHA256(前12) | Dev Avg Reward | Dev SR | 成功单步 L(ms) | 成功累积 L(ms) | LCSR@120 | 成功/失败 |
|---|---|---|---|---|---|---|---|---|---|---|
| K11-A | DQN | 5000 | stage_5000.pt | 420a8e5df036 | 0.694525 | 53.00% | 113.76 | 5411.7 | 33.33% | 159/141 |
| K11-A | DDPG | 5000 | stage_5000.pt | 9db4920142ba | 0.705688 | 52.00% | 107.90 | 4675.5 | 36.33% | 156/144 |
| K11-A | PPO | 5000 | stage_5000.pt | e06f4e95fcf2 | 0.681548 | 53.33% | 115.93 | 5270.4 | 34.33% | 160/140 |
| K11-B | DQN | 5000 | stage_5000.pt | fec706b03ea4 | 0.696067 | 52.67% | 113.60 | 5157.1 | 34.33% | 158/142 |
| K11-B | DDPG | 1000 | stage_1000.pt | 348db8a478fd | 0.539841 | 31.67% | 175.95 | 4969.5 | 6.00% | 95/205 |
| K11-B | PPO | 5000 | stage_5000.pt | 825571151c8e | 0.666074 | 52.33% | 123.79 | 5116.8 | 27.67% | 157/143 |

C1 tie rule：max Dev-300 avg reward（全精度）→ higher SR → lower successful single-step latency → lower episode；本次无完全平局。

## 2. K11-C 四类标准在 K11-A/B Dev-300 54 个候选上的计算结果

| 标准 | 范围 | 选中候选 | Dev Reward | Dev SR | 成功单步 L(ms) | Dev LCSR@120 |
|---|---|---|---|---|---|---|
| C1 | global | K11-A DDPG ep5000 | 0.705688 | 52.00% | 107.90 | 36.33% |
| C2 | global | K11-B PPO ep1500 | 0.605397 | 60.33% | 159.70 | 16.67% |
| C3 | global | K11-A DDPG ep4500 | 0.702684 | 53.00% | 108.84 | 37.00% |
| C4 | global | K11-A DDPG ep5000 | 0.705688 | 52.00% | 107.90 | 36.33% |

**C4 按变体+算法（SR≥50%）结果**：

| 变体:算法 | 选中 | Dev Reward | Dev SR | 成功单步 L(ms) | Dev LCSR@120 |
|---|---|---|---|---|---|
| K11-A:dqn | ep4500 | 0.687468 | 51.33% | 113.24 | 32.67% |
| K11-A:ddpg | ep5000 | 0.705688 | 52.00% | 107.90 | 36.33% |
| K11-A:ppo | ep5000 | 0.681548 | 53.33% | 115.93 | 34.33% |
| K11-B:dqn | ep5000 | 0.696067 | 52.67% | 113.60 | 34.33% |
| K11-B:ddpg | infeasible (SR<0.50) | - | - | - | - |
| K11-B:ppo | ep3500 | 0.665535 | 53.00% | 123.67 | 27.67% |

完整 54 候选逐行指标见 `K11_AB_DEV300_CHECKPOINT_SELECTION.csv` 与 `data/k11_ab_dev300_criteria_results.json`；主正式 Val-Seen 结果仍只使用 C1，不额外运行替代标准 Val-Seen，避免扩大实验规模。

## 3. 数据完整性与约束

- 54 个候选 = 2 变体 × 3 算法 × 9 episodes，每个 300 Dev-300 任务，全部连续非分片；任务顺序/历史 SR/K10-A 奖励恒等式通过逐任务审计。
- K11-A/K11-B 状态维度、专家质量向量、预测器 SHA 与预训练审计一致；K11-B 164 维输入层/Replay/PPO buffer 正确适配；没有使用历史 K5 suitability 状态。
- 未根据 Val-Seen 结果更改任何 checkpoint 选择；Val-Seen 仅评估上述 C1 选中 checkpoint（每个变体每算法 1 个，共 6 个，见 `K11_VAL_SEEN_CLOSED_LOOP_REPORT.md`）。
