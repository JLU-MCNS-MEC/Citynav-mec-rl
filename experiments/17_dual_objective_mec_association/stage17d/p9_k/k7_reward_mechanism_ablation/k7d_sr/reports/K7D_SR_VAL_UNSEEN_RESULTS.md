# K7-D-SR Val-Unseen 结果（十策略）

日期：2026-12-16 18:34:24。任务集：Val-Unseen 2826 条，manifest SHA `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`；部署：mec_positions_k10_all_tasks.json；K7-D奖励 `G=0.3*S+0.7*(1-D/80000)`，无历史SR分母；动态历史SR状态（空窗口、任务内固定、任务后更新）；单进程连续全量非分片；新增SR策略使用冻结专家闭环SR先验（`K7D_EXPERT_SR_PRIOR.json`），禁止Val-Seen/Val-Unseen真实SR作先验。

## 1. 十策略四指标总表

| 方法 | 类型 | Ckpt | 平均奖励↑ | SR↑ | 成功数/N | 平均累积E2E ms↓ | SR加权E2E ms↓ | 平均步数 | Regret ms | 恒等式误差 | 校验 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DQN | DRL | ep2000 | 0.7260 | 46.74% | 1321/2826 | 13051 | 27919 | 80.1 | 71.0 | 1.11e-16 | PASS |
| SAC | DRL | ep5000 | 0.7354 | 34.54% | 976/2826 | 7798 | 22578 | 58.2 | 48.6 | 0.00e+00 | PASS |
| TD3 | DRL | ep4500 | 0.7440 | 36.34% | 1027/2826 | 7429 | 20442 | 58.7 | 39.8 | 0.00e+00 | PASS |
| DDPG | DRL | ep1000 | 0.7441 | 41.30% | 1167/2826 | 9122 | 22090 | 69.3 | 43.2 | 0.00e+00 | PASS |
| PPO | DRL | ep3000 | 0.7153 | 41.30% | 1167/2826 | 12406 | 30042 | 78.8 | 70.3 | 1.11e-16 | PASS |
| Min-Latency | Fixed | 固定 | 0.7709 | 41.37% | 1169/2826 | 6076 | 14689 | 69.9 | 0.0 | 0.00e+00 | PASS |
| Max-Quality-F1 | Fixed | 固定 | 0.7095 | 51.59% | 1458/2826 | 16606 | 32188 | 89.8 | 94.6 | 1.11e-16 | PASS |
| Max-Quality-SR | Fixed | 固定 | 0.7095 | 51.59% | 1458/2826 | 16606 | 32188 | 89.8 | 94.6 | 1.11e-16 | PASS |
| Weighted05-F1 | Fixed | 固定 | 0.7661 | 50.28% | 1421/2826 | 9685 | 19261 | 90.4 | 17.3 | 1.11e-16 | PASS |
| Weighted05-SR | Fixed | 固定 | 0.7640 | 50.74% | 1434/2826 | 10081 | 19867 | 87.8 | 24.4 | 2.22e-16 | PASS |

## 2. 最优值与关键对比

- 平均奖励最高：Min-Latency（0.7709）；SR最高：Max-Quality-F1（51.59%）；平均累积E2E最低：Min-Latency（6076 ms）；SR加权E2E最低：Min-Latency（14689 ms）。
- Max-Quality-SR vs Max-Quality-F1: ΔReward +0.0000, ΔSR +0.00 pp, ΔE2E +0 ms, ΔSR加权E2E +0 ms。
- Weighted05-SR vs Weighted05-F1: ΔReward -0.0021, ΔSR +0.46 pp, ΔE2E +396 ms, ΔSR加权E2E +606 ms。

## 3. 专家选择比例与失败类型分布

| 方法 | small | medium | ts | tm | large | premature | step_cap | OOB | collision | 单步时延 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DQN | 33.3% | 5.5% | 40.9% | 7.5% | 12.9% | 7.08% | 7.68% | 38.50% | 0.00% | 162.9 |
| SAC | 27.3% | 39.3% | 18.4% | 0.0% | 14.9% | 4.39% | 0.00% | 61.04% | 0.04% | 134.0 |
| TD3 | 23.6% | 47.7% | 17.0% | 11.7% | 0.0% | 3.82% | 0.07% | 59.77% | 0.00% | 126.5 |
| DDPG | 8.5% | 58.2% | 0.0% | 31.3% | 2.1% | 3.22% | 2.65% | 52.83% | 0.00% | 131.6 |
| PPO | 34.0% | 0.0% | 0.6% | 65.4% | 0.0% | 5.59% | 5.52% | 47.59% | 0.00% | 157.5 |
| Min-Latency | 19.3% | 24.4% | 26.0% | 17.7% | 12.7% | 5.73% | 3.33% | 49.54% | 0.04% | 87.0 |
| Max-Quality-F1 | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 7.25% | 16.56% | 24.59% | 0.00% | 184.9 |
| Max-Quality-SR | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 7.25% | 16.56% | 24.59% | 0.00% | 184.9 |
| Weighted05-F1 | 0.0% | 0.0% | 56.1% | 28.9% | 15.0% | 7.11% | 16.81% | 25.80% | 0.00% | 107.1 |
| Weighted05-SR | 0.2% | 0.0% | 76.3% | 3.9% | 19.6% | 7.25% | 15.32% | 26.68% | 0.00% | 114.9 |

## 4. 复用与校验

- 五DRL、Min-Latency、Max-Quality-F1、Weighted05-F1复用K7-D正式闭环结果；复用前已从原始journal逐方法重算核对（见 `K7D_SR_REUSE_VERIFICATION.md`），全部通过。
- 新增四组Run逐任务在线/离线奖励、线性恒等式、任务顺序/唯一性/步时延和等全部通过（见 `K7D_SR_REWARD_CORRECTNESS_AUDIT.md`）。
- 重要局限：专家闭环SR先验来自固定Dev-300训练侧校准集（其中294/300属专家Stage14训练子集、6/300属专家内部Dev；与Val-Seen/Val-Unseen无重叠）；该先验不是完全独立泛化能力，解读绝对数值时需注意。

## 5. 产出

- CSV：`K7D_SR_VAL_UNSEEN_TEN_METHODS_METRICS.csv`；逐任务精简日志：`K7D_SR_val_unseen_per_task_compact.csv`（manifest `K7D_SR_val_unseen_per_task_manifest.json`）；汇总JSON：`K7D_SR_val_unseen_SUMMARY.json`。
- 图：`../plots/K7D_SR_val_unseen_TEN_METHODS_4METRICS.png/.pdf`、`K7D_SR_val_unseen_EXPERT_SELECTION_10METHODS.png/.pdf`、`K7D_SR_val_unseen_NODE_SELECTION_10METHODS.png/.pdf`、`K7D_SR_val_unseen_FAILURE_DISTRIBUTION_10METHODS.png/.pdf`。

