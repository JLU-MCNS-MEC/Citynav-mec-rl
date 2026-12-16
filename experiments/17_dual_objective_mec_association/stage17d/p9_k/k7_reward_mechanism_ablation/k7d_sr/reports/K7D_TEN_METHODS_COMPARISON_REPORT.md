# K7-D 十策略综合对比报告（5 DRL + 5 固定策略）

日期：2026-12-16 18:34:26。五种DRL：DQN/SAC/TD3/DDPG/PPO；五种规则策略：Min-Latency、Max-Quality-F1、Max-Quality-SR、Weighted05-F1、Weighted05-SR。所有方法使用相同任务、部署、专家池、环境、K7-D奖励公式（0.3S+0.7(1-D/80000)；无历史SR分母）与动态历史SR状态协议。

## val_seen

| 方法 | 类型 | 平均奖励 | SR | 平均累积E2E ms | SR加权E2E ms | 平均步数 | 单步时延 ms | Regret ms | 主要失败类型 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| DQN | DRL | 0.7509 | 52.40% | 12151 | 23188 | 73.6 | 165.1 | 66.5 | out_of_bounds 31.7% |
| SAC | DRL | 0.7609 | 40.03% | 6764 | 16897 | 54.5 | 124.1 | 35.0 | out_of_bounds 54.3% |
| TD3 | DRL | 0.7564 | 37.23% | 6324 | 16988 | 53.6 | 118.0 | 27.5 | out_of_bounds 57.7% |
| DDPG | DRL | 0.7618 | 43.07% | 7703 | 17882 | 63.4 | 121.4 | 28.3 | out_of_bounds 50.6% |
| PPO | DRL | 0.7512 | 50.08% | 11321 | 22606 | 73.8 | 153.4 | 60.9 | out_of_bounds 36.2% |
| Min-Latency | Fixed | 0.7885 | 48.24% | 6429 | 13327 | 69.6 | 92.3 | 0.0 | out_of_bounds 39.2% |
| Max-Quality-F1 | Fixed | 0.7541 | 58.33% | 13814 | 23683 | 77.0 | 179.3 | 83.4 | out_of_bounds 21.1% |
| Max-Quality-SR | Fixed | 0.7541 | 58.33% | 13814 | 23683 | 77.0 | 179.3 | 83.4 | out_of_bounds 21.1% |
| Weighted05-F1 | Fixed | 0.7979 | 57.25% | 8441 | 14746 | 79.4 | 106.4 | 13.3 | out_of_bounds 21.4% |
| Weighted05-SR | Fixed | 0.7922 | 55.76% | 8587 | 15398 | 77.4 | 110.9 | 18.2 | out_of_bounds 23.1% |

- 最优：平均奖励 Weighted05-F1（0.7979）；SR Max-Quality-F1（58.33%）；平均累积E2E TD3（6324 ms）；SR加权E2E Min-Latency（13327 ms）。

- DRL最优奖励 DDPG 0.7618 vs 固定策略最优奖励 Weighted05-F1 0.7979；各DRL奖励超过固定策略的数量：Max-Quality-SR 3/5，Weighted05-SR 0/5，Min-Latency 0/5。

## val_unseen

| 方法 | 类型 | 平均奖励 | SR | 平均累积E2E ms | SR加权E2E ms | 平均步数 | 单步时延 ms | Regret ms | 主要失败类型 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| DQN | DRL | 0.7260 | 46.74% | 13051 | 27919 | 80.1 | 162.9 | 71.0 | out_of_bounds 38.5% |
| SAC | DRL | 0.7354 | 34.54% | 7798 | 22578 | 58.2 | 134.0 | 48.6 | out_of_bounds 61.0% |
| TD3 | DRL | 0.7440 | 36.34% | 7429 | 20442 | 58.7 | 126.5 | 39.8 | out_of_bounds 59.8% |
| DDPG | DRL | 0.7441 | 41.30% | 9122 | 22090 | 69.3 | 131.6 | 43.2 | out_of_bounds 52.8% |
| PPO | DRL | 0.7153 | 41.30% | 12406 | 30042 | 78.8 | 157.5 | 70.3 | out_of_bounds 47.6% |
| Min-Latency | Fixed | 0.7709 | 41.37% | 6076 | 14689 | 69.9 | 87.0 | 0.0 | out_of_bounds 49.5% |
| Max-Quality-F1 | Fixed | 0.7095 | 51.59% | 16606 | 32188 | 89.8 | 184.9 | 94.6 | out_of_bounds 24.6% |
| Max-Quality-SR | Fixed | 0.7095 | 51.59% | 16606 | 32188 | 89.8 | 184.9 | 94.6 | out_of_bounds 24.6% |
| Weighted05-F1 | Fixed | 0.7661 | 50.28% | 9685 | 19261 | 90.4 | 107.1 | 17.3 | out_of_bounds 25.8% |
| Weighted05-SR | Fixed | 0.7640 | 50.74% | 10081 | 19867 | 87.8 | 114.9 | 24.4 | out_of_bounds 26.7% |

- 最优：平均奖励 Min-Latency（0.7709）；SR Max-Quality-F1（51.59%）；平均累积E2E Min-Latency（6076 ms）；SR加权E2E Min-Latency（14689 ms）。

- DRL最优奖励 DDPG 0.7441 vs 固定策略最优奖励 Min-Latency 0.7709；各DRL奖励超过固定策略的数量：Max-Quality-SR 5/5，Weighted05-SR 0/5，Min-Latency 0/5。

## 专家与节点选择/失败分析

- 详见 `K7D_SR_SELECTION_FAILURE_ANALYSIS.csv` 与各split的 `K7D_SR_{split}_EXPERT_SELECTION_10METHODS.png/.pdf`、`K7D_SR_{split}_NODE_SELECTION_10METHODS.png/.pdf`、`K7D_SR_{split}_FAILURE_DISTRIBUTION_10METHODS.png/.pdf`。
- 使用SR作为质量先验后，Max-Quality与Weighted05的专家选择类型/节点分布变化直接反映在相应表中：Max-Quality-SR/Max-Quality-F1只选其质量先验最高的可行专家类型（如最高专家相同，则专家类型选择相同，但Weighted05因全体专家SR分布改变可能改变选择与节点分布）。

## 复用与验证

- 五DRL、Min-Latency、Max-Quality-F1、Weighted05-F1复用K7-D正式闭环结果并通过重算核验；新增四组Run通过逐任务奖励与恒等式核验。历史K7-D的八策略结果图/报告保持不变，未被覆盖。

