# K7-D-SR 奖励与指标正确性审计

日期：2026-12-16 18:27:43。新增四组完整闭环Run逐任务独立核验 + 复用K7-D结果核验。

## 1. 新增SR策略四组Run（每组N=2498/2826）

- 任务数/唯一ID/无重复/无缺失/无额外/原始顺序一致：全部通过。
- 逐任务 `reward_online` 对独立公式 `0.3S+0.7(1-D/80000)` 最大绝对差：**4.441e-16**（阈值≤1e-5）；对日志 `reward_offline` 最大差：**4.441e-16**。
- 四组总体线性恒等式最大误差：**2.220e-16**；全部10方法（含复用）最大恒等式误差：**2.220e-16**（阈值≤1e-12）。
- 检查项：任务数、唯一ID、顺序、失败/成功一致、无energy_budget_exhausted/invalid_mec_action、步时延和一致性、reward_a=0.3/b=0.7/d_upper=80000、manifest SHA、部署文件Val-Unseen=all_tasks、protocol=k7d_sr_fixed_v1、prior_sha256与冻结先验一致且prior_frozen=true、quality_source与policy一致。

| 任务集 | 方法 | N | 成功数 | SR | 平均累积E2E ms | K7-D平均奖励 | 恒等式误差 | 在线−公式最大差 | 在线−离线最大差 | 步时延和最大差 | 通过 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| val_seen | Max-Quality-SR | 2498 | 1457 | 58.33% | 13814 | 0.754111 | 1.110e-16 | 3.886e-16 | 3.886e-16 | 3.638e-12 | PASS |
| val_seen | Weighted05-SR | 2498 | 1393 | 55.76% | 8587 | 0.792158 | 0.000e+00 | 2.776e-16 | 2.776e-16 | 3.638e-12 | PASS |
| val_unseen | Max-Quality-SR | 2826 | 1458 | 51.59% | 16606 | 0.709472 | 1.110e-16 | 4.441e-16 | 4.441e-16 | 3.638e-12 | PASS |
| val_unseen | Weighted05-SR | 2826 | 1434 | 50.74% | 10081 | 0.764018 | 2.220e-16 | 3.331e-16 | 3.331e-16 | 3.638e-12 | PASS |

## 2. 复用K7-D八方法复核

- 复用八方法（5 DRL + Min-Latency + Max-Quality-F1 + Weighted05-F1）逐方法从journal重算并与K7-D summary核对全部通过=True；K7-D自身奖励正确性审计 `all_formal_runs_pass=True`。
- 四指标定义：AverageReward=mean(G_i)；SR=sum(S_i)/N；AverageCumulativeE2E=sum(D_i)/N（含失败）；SR-weighted E2E=AverageCumulativeE2E/SR（SR为0–1；SR=0记N/A）。

