# P9-K7 结果报告：三种奖励机制对比

日期：2026-12-14。六个新训练（K7-A/B/C × DQN/SAC）均随机初始化、5000
Episode、159 维状态、0.10/0.90、D_ref=80000 ms、无 SR 约束、mu=0；
K6-B（历史 SR 加权、159 维、0.10/0.90）为不重训对照。

## 1. 训练最终指标

统一 Fixed Ref = `0.1S+0.9(1−D/80000)`（跨机制可比）；Actual Reward 是
各 Run 真实训练奖励（机制不同，绝对值不可直接比较）。

### 最近 500 Episode

| 实验 | 算法 | Actual | Ref | SR | E2E | E2E_succ | Regret |
|---|---|---:|---:|---:|---:|---:|---:|
| K6-B | DQN | 0.7594 | 0.8628 | 44.0% | 7216 | 4703 | 48.5 |
| K6-B | SAC | 0.7803 | 0.8765 | 37.2% | 5392 | 3728 | 21.1 |
| K7-A | DQN | 0.8579 | 0.8579 | 48.6% | 8066 | 5933 | 54.9 |
| K7-A | SAC | 0.8702 | 0.8702 | 39.2% | 6137 | 4048 | 29.9 |
| K7-B | DQN | 0.4303 | 0.8227 | 56.4% | 11886 | 7706 | 75.4 |
| K7-B | SAC | 0.4057 | 0.8539 | 50.2% | 8563 | 5722 | 55.7 |
| K7-C | DQN | 0.5198 | 0.8080 | 57.2% | 13265 | 8115 | 83.9 |
| K7-C | SAC | 0.4662 | 0.8540 | 50.0% | 8534 | 6012 | 62.0 |

最近 100 Episode 普遍回落（DQN A 39.0/B 41.0/C 53.0%；SAC A 34.0/B 43.0/
C 39.0%），与 K6 一样存在末段策略波动；最近 1000 Episode 结论一致
（见 `k7_final_metrics.csv`）。

## 2. 冻结策略 Dev-300 结果（ep5000）

| Run | SR | Fixed Ref | E2E | E2E_succ | Regret | StepCap | OOB |
|---|---:|---:|---:|---:|---:|---:|---:|
| K6-B DQN | 40.0% | 0.8662 | 6562 | 4473 | 39.8 | 0.0% | 54.0% |
| K6-B SAC | 37.7% | 0.8789 | 5222 | 3327 | 20.6 | 0.0% | 57.7% |
| K7-A DQN | 46.3% | 0.8603 | 7644 | 5094 | 48.7 | 0.3% | 48.0% |
| K7-A SAC | 43.7% | 0.8808 | 5589 | 3943 | 22.8 | 0.3% | 50.7% |
| K7-B DQN | 53.0% | 0.8292 | 11007 | 7010 | 68.2 | 7.3% | 31.7% |
| K7-B SAC | 47.3% | 0.8571 | 8017 | 5591 | 56.6 | 0.0% | 46.3% |
| K7-C DQN | 55.0% | 0.8245 | 11604 | 7807 | 77.4 | 9.3% | 30.0% |
| K7-C SAC | 47.7% | 0.8529 | 8423 | 5924 | 64.0 | 0.7% | 49.3% |

完整表（ep4500 与 ep5000）见 `K7_DEV300_EVAL.csv` 与
`K7_CLOSED_LOOP_EVALUATION.md`。按最新指示未开展 Val-Seen 评测。

## 3. 失败模式与专家选择

- 训练最近 500 局：K7-B/C-DQN 的 step_cap 为 7.0%/11.6%，K7-A-DQN
  0.6%；失败步数 B/C 约 99–112 步，A 约 69 步；失败任务 E2E（B/C-DQN
  17–20 s）远高于成功任务（7.7–8.1 s），**不是快速失败**，而是更长路径
  与超时未停止。OOB 占比从 A 的 43% 降到 B/C 的 24%–28%。
- SAC 上 B/C 的 E2E_succ（5.7–6.0 s）高于 A（4.0 s），失败 E2E 与步数也
  更高，但 step_cap 很低（≤0.8%）。
- 低开销专家（small/medium/ts）占比：K7-B/C-DQN 约 54%–63%，K7-A-DQN
  约 56%，差异有限，未见“转向低开销专家”是唯一驱动；专家分布整体比
  K6 更分散。详见 `K7_FAILURE_MODE_ANALYSIS.md`。

## 4. 关键问题回答

1. **取消历史 SR 分母是否有益**：K7-A 相对 K6-B，冻结 SR DQN 46.3% vs
   40.0%、SAC 43.7% vs 37.7%，但 E2E 更长（7644 vs 6562；5589 vs 5222 ms）、
   Ref 略低（0.860 vs 0.866；0.881 vs 0.879）。消除了 SR 漂移对惩罚的
   动态放大，SR 有改善，但不是无代价。
2. **成功门控是否改善 SR**：是。B/C 冻结 SR 比 A 高 6.7–8.7pp（DQN）和
   3.6–4.0pp（SAC），比 K6-B 高约 10–15pp。
3. **保留逐步时延反馈是否更利于时延**：K7-B 相对纯终端 K7-C，SR 接近
   （53.0 vs 55.0 DQN；47.3 vs 47.7 SAC），E2E/Regret 更低（DQN 11.0 vs
   11.6 s、68 vs 77 ms；SAC 8.0 vs 8.4 s、57 vs 64 ms），逐步反馈对时延
   优化更有利。
4. **纯终端奖励是否导致学习困难**：没有。K7-C 训练与冻结 SR 均达到或
   接近最高（57.2% 训练 SR、55.0% Dev SR），但时延与 Regret 最高、
   step_cap 最多。
5. **较合理的 SR/时延权衡**：K7-B 最均衡（成功门控 + 逐步时延）；若优先
   最低时延与参考奖励则 K7-A；若只看 SR 则 K7-C 略高但代价最大。
6. **是否 SR 增加但 E2E 严重恶化**：有明确权衡——B/C-DQN 的 SR 提高
   7–10pp，同时 E2E 增加约 3.4–4.0 s（冻结）/3.8–5.2 s（训练最后 500），
   StepCap 上升，但未出现时延崩溃。
7. **是否继续调整 0.10/0.90**：不是当前首要方向；机制差异（门控/反馈）
   大于权重微调，且目前仅单 Seed，应先在选定机制上做多 Seed 复现。
8. **是否重新研究 164 维**：K5(164) 相对 K6-A(159) 没有稳定收益，本次
   结果也不支持优先回退到 164 维。
9. **是否扩展五算法**：建议先固定 K7-B 机制完成多 Seed（≥3）复现，再扩展
   PPO/DDPG/TD3；本次不宣称其他算法已有改善。

## 5. 历史对比要点（前 5000 Episode 同区间）

最近 500 Episode：K5(164) DQN/SAC SR 39.0%/39.4%，Ref 0.864/0.875；
K6-A 40.2%/40.0%，Ref 0.868/0.875；K6-B 44.0%/37.2%，Ref 0.863/0.877；
K7-A 48.6%/39.2%，Ref 0.858/0.870；K7-B 56.4%/50.2%，Ref 0.823/0.854；
K7-C 57.2%/50.0%，Ref 0.808/0.854。K7-B/C 显著提高 SR，同时降低了统一
参考奖励（主要来自时延代价）。完整表见 `K7_HISTORICAL_COMPARISON.md`。

## 6. 交付文件

- 指标：`k7_final_metrics.csv`、`k6b_k7_comparison.csv`、
  `K7_DEV300_EVAL.csv`、`K7_CHECKPOINT_MANIFEST.json`
- 图：`plots/k7_ma100_9panel.png/pdf`、`k6b_k7_ma100_12panel.png/pdf`、
  `k6b_k7_dqn_comparison.png`、`k6b_k7_sac_comparison.png`、
  `k7_reward_ma100.png`、`k7_sr_ma100.png`、`k7_e2e_ma100.png`、
  `k7_regret_ma100.png`、`k7_reference_reward_ma100.png`、
  `k7_success_failure_analysis.png`、`k7_expert_selection_distribution.png`
- 报告：`K7_TREND_ANALYSIS.md`、`K7_HISTORICAL_COMPARISON.md`、
  `K7_FAILURE_MODE_ANALYSIS.md`、`K7_CLOSED_LOOP_EVALUATION.md`、
  `K7_REWARD_METRIC_AUDIT.md`、`K7_NEXT_STAGE_RECOMMENDATION.md`
- 绘图数据：`reports/k7_plot_data.csv`
