# K7-D-SR F1与闭环SR质量先验专项消融报告

日期：2026-12-16 18:27:45。对比 Max-Quality-F1 vs Max-Quality-SR 与 Weighted05-F1 vs Weighted05-SR（Val-Seen/Val-Unseen），K7-D统一奖励与四指标。

| 任务集 | 对 | 指标 | F1 | SR | 变化(SR−F1) |
|---|---|---|---:|---:|---:|
| val_seen | Max-Quality | Average Reward | 0.7541 | 0.7541 | +0.0000 |
| val_seen | Max-Quality | SR | 58.33% | 58.33% | +0.00 pp |
| val_seen | Max-Quality | Avg Cumulative E2E ms | 13814 | 13814 | +0 ms |
| val_seen | Max-Quality | SR-weighted E2E ms | 23683 | 23683 | +0 ms |
| val_seen | Weighted05 | Average Reward | 0.7979 | 0.7922 | -0.0057 |
| val_seen | Weighted05 | SR | 57.25% | 55.76% | -1.48 pp |
| val_seen | Weighted05 | Avg Cumulative E2E ms | 8441 | 8587 | +145 ms |
| val_seen | Weighted05 | SR-weighted E2E ms | 14746 | 15398 | +653 ms |
| val_unseen | Max-Quality | Average Reward | 0.7095 | 0.7095 | +0.0000 |
| val_unseen | Max-Quality | SR | 51.59% | 51.59% | +0.00 pp |
| val_unseen | Max-Quality | Avg Cumulative E2E ms | 16606 | 16606 | +0 ms |
| val_unseen | Max-Quality | SR-weighted E2E ms | 32188 | 32188 | +0 ms |
| val_unseen | Weighted05 | Average Reward | 0.7661 | 0.7640 | -0.0021 |
| val_unseen | Weighted05 | SR | 50.28% | 50.74% | +0.46 pp |
| val_unseen | Weighted05 | Avg Cumulative E2E ms | 9685 | 10081 | +396 ms |
| val_unseen | Weighted05 | SR-weighted E2E ms | 19261 | 19867 | +606 ms |

## 分析

- 专家质量先验：Macro-F1最高为 **ts**（0.6459），闭环SR最高为 **ts**（60.33%）；两者最高专家是否相同：**True**；Macro-F1排名 ['ts', 'tm', 'large', 'small', 'medium'] vs SR排名 ['ts', 'large', 'tm', 'small', 'medium']。
- val_seen Max-Quality: Max-Quality-SR/Weighted05-SR相对F1 的ΔSR=+0.00 pp，Δ平均奖励=+0.0000，Δ平均累积E2E=+0 ms，ΔSR加权E2E=+0 ms。
- val_seen Weighted05: Max-Quality-SR/Weighted05-SR相对F1 的ΔSR=-1.48 pp，Δ平均奖励=-0.0057，Δ平均累积E2E=+145 ms，ΔSR加权E2E=+653 ms。
- val_unseen Max-Quality: Max-Quality-SR/Weighted05-SR相对F1 的ΔSR=+0.00 pp，Δ平均奖励=+0.0000，Δ平均累积E2E=+0 ms，ΔSR加权E2E=+0 ms。
- val_unseen Weighted05: Max-Quality-SR/Weighted05-SR相对F1 的ΔSR=+0.46 pp，Δ平均奖励=-0.0021，Δ平均累积E2E=+396 ms，ΔSR加权E2E=+606 ms。
- 若Macro-F1与SR最高专家相同，Max-Quality-F1与Max-Quality-SR在可行集合和同一平局随机机制下会产生相同或近似轨迹；本报告如实报告该情况并进一步比较排名变化、Weighted05选择变化与动作序列，而不人为修改先验/种子/系统参数制造差异。
- 质量先验仅在关联决策时使用，不访问当前任务未来轨迹/真实成功标志；SR先验为冻结的Dev-300训练侧闭环校准值，存在校准集与专家训练重叠局限（见审计报告）。

图：`../plots/K7D_SR_F1_VS_SR_ABLATION_4METRICS.png/.pdf`；CSV：`K7D_SR_F1_VS_SR_ABLATION.csv`。

