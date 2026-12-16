# K7-D-SR Val-Seen 结果（十策略）

日期：2026-12-16 18:27:43。任务集：Val-Seen 2498 条，manifest SHA `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`；部署：official mec_positions_k10.json；K7-D奖励 `G=0.3*S+0.7*(1-D/80000)`，无历史SR分母；动态历史SR状态（空窗口、任务内固定、任务后更新）；单进程连续全量非分片；新增SR策略使用冻结专家闭环SR先验（`K7D_EXPERT_SR_PRIOR.json`），禁止Val-Seen/Val-Unseen真实SR作先验。

## 1. 十策略四指标总表

| 方法 | 类型 | Ckpt | 平均奖励↑ | SR↑ | 成功数/N | 平均累积E2E ms↓ | SR加权E2E ms↓ | 平均步数 | Regret ms | 恒等式误差 | 校验 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DQN | DRL | ep2000 | 0.7509 | 52.40% | 1309/2498 | 12151 | 23188 | 73.6 | 66.5 | 1.11e-16 | PASS |
| SAC | DRL | ep5000 | 0.7609 | 40.03% | 1000/2498 | 6764 | 16897 | 54.5 | 35.0 | 2.22e-16 | PASS |
| TD3 | DRL | ep4500 | 0.7564 | 37.23% | 930/2498 | 6324 | 16988 | 53.6 | 27.5 | 0.00e+00 | PASS |
| DDPG | DRL | ep1000 | 0.7618 | 43.07% | 1076/2498 | 7703 | 17882 | 63.4 | 28.3 | 0.00e+00 | PASS |
| PPO | DRL | ep3000 | 0.7512 | 50.08% | 1251/2498 | 11321 | 22606 | 73.8 | 60.9 | 0.00e+00 | PASS |
| Min-Latency | Fixed | 固定 | 0.7885 | 48.24% | 1205/2498 | 6429 | 13327 | 69.6 | 0.0 | 0.00e+00 | PASS |
| Max-Quality-F1 | Fixed | 固定 | 0.7541 | 58.33% | 1457/2498 | 13814 | 23683 | 77.0 | 83.4 | 1.11e-16 | PASS |
| Max-Quality-SR | Fixed | 固定 | 0.7541 | 58.33% | 1457/2498 | 13814 | 23683 | 77.0 | 83.4 | 1.11e-16 | PASS |
| Weighted05-F1 | Fixed | 固定 | 0.7979 | 57.25% | 1430/2498 | 8441 | 14746 | 79.4 | 13.3 | 0.00e+00 | PASS |
| Weighted05-SR | Fixed | 固定 | 0.7922 | 55.76% | 1393/2498 | 8587 | 15398 | 77.4 | 18.2 | 0.00e+00 | PASS |

## 2. 最优值与关键对比

- 平均奖励最高：Weighted05-F1（0.7979）；SR最高：Max-Quality-F1（58.33%）；平均累积E2E最低：TD3（6324 ms）；SR加权E2E最低：Min-Latency（13327 ms）。
- Max-Quality-SR vs Max-Quality-F1: ΔReward +0.0000, ΔSR +0.00 pp, ΔE2E +0 ms, ΔSR加权E2E +0 ms。
- Weighted05-SR vs Weighted05-F1: ΔReward -0.0057, ΔSR -1.48 pp, ΔE2E +145 ms, ΔSR加权E2E +653 ms。

## 3. 专家选择比例与失败类型分布

| 方法 | small | medium | ts | tm | large | premature | step_cap | OOB | collision | 单步时延 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DQN | 18.2% | 12.5% | 42.8% | 6.4% | 20.0% | 8.41% | 7.49% | 31.71% | 0.00% | 165.1 |
| SAC | 28.1% | 26.7% | 16.7% | 0.0% | 28.5% | 5.64% | 0.04% | 54.28% | 0.00% | 124.1 |
| TD3 | 25.0% | 37.6% | 19.8% | 17.6% | 0.0% | 5.00% | 0.04% | 57.73% | 0.00% | 118.0 |
| DDPG | 12.4% | 37.9% | 0.0% | 38.6% | 11.1% | 4.00% | 2.32% | 50.60% | 0.00% | 121.4 |
| PPO | 47.4% | 0.0% | 3.9% | 48.7% | 0.0% | 7.53% | 6.16% | 36.23% | 0.00% | 153.4 |
| Min-Latency | 19.4% | 15.3% | 19.8% | 25.1% | 20.4% | 6.65% | 5.88% | 39.19% | 0.04% | 92.3 |
| Max-Quality-F1 | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 8.93% | 11.65% | 21.10% | 0.00% | 179.3 |
| Max-Quality-SR | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 8.93% | 11.65% | 21.10% | 0.00% | 179.3 |
| Weighted05-F1 | 0.0% | 0.0% | 42.3% | 28.4% | 29.2% | 8.41% | 12.97% | 21.38% | 0.00% | 106.4 |
| Weighted05-SR | 3.6% | 0.0% | 59.5% | 2.8% | 34.1% | 9.21% | 11.89% | 23.14% | 0.00% | 110.9 |

## 4. 复用与校验

- 五DRL、Min-Latency、Max-Quality-F1、Weighted05-F1复用K7-D正式闭环结果；复用前已从原始journal逐方法重算核对（见 `K7D_SR_REUSE_VERIFICATION.md`），全部通过。
- 新增四组Run逐任务在线/离线奖励、线性恒等式、任务顺序/唯一性/步时延和等全部通过（见 `K7D_SR_REWARD_CORRECTNESS_AUDIT.md`）。
- 重要局限：专家闭环SR先验来自固定Dev-300训练侧校准集（其中294/300属专家Stage14训练子集、6/300属专家内部Dev；与Val-Seen/Val-Unseen无重叠）；该先验不是完全独立泛化能力，解读绝对数值时需注意。

## 5. 产出

- CSV：`K7D_SR_VAL_SEEN_TEN_METHODS_METRICS.csv`；逐任务精简日志：`K7D_SR_val_seen_per_task_compact.csv`（manifest `K7D_SR_val_seen_per_task_manifest.json`）；汇总JSON：`K7D_SR_val_seen_SUMMARY.json`。
- 图：`../plots/K7D_SR_val_seen_TEN_METHODS_4METRICS.png/.pdf`、`K7D_SR_val_seen_EXPERT_SELECTION_10METHODS.png/.pdf`、`K7D_SR_val_seen_NODE_SELECTION_10METHODS.png/.pdf`、`K7D_SR_val_seen_FAILURE_DISTRIBUTION_10METHODS.png/.pdf`。

