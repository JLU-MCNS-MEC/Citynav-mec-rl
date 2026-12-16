# K7-D 三种固定策略闭环对比（Val-Seen/Val-Unseen）

日期：2026-12-16。Min-Latency与Weighted05复用经完整性/等价审计的旧Val逐任务轨迹并按K7-D奖励重算；Max-Quality-Pure为本次重新执行完整非分片闭环结果（旧版Max-Quality仅作历史对照）。统一评价奖励：`G=0.3*S+0.7*(1-D/80000)`。

| 任务集 | 策略 | 版本 | N | 平均奖励 | SR | 成功数 | 平均累积E2E ms | SR加权E2E ms | 平均步数 | 恒等式误差 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| val_seen | min_latency | old_min_latency | 2498 | 0.7885 | 48.24% | 1205 | 6429 | 13327 | 69.6 | 0.00e+00 |
| val_seen | weighted05 | old_weighted05 | 2498 | 0.7979 | 57.25% | 1430 | 8441 | 14746 | 79.4 | 0.00e+00 |
| val_seen | max_quality | old_max_quality | 2498 | 0.7777 | 58.33% | 1457 | 11115 | 19056 | 77.0 | 1.11e-16 |
| val_seen | max_quality_pure | new_max_quality_pure | 2498 | 0.7541 | 58.33% | 1457 | 13814 | 23683 | 77.0 | 1.11e-16 |
| val_unseen | min_latency | old_min_latency | 2826 | 0.7709 | 41.37% | 1169 | 6076 | 14689 | 69.9 | 0.00e+00 |
| val_unseen | weighted05 | old_weighted05 | 2826 | 0.7661 | 50.28% | 1421 | 9685 | 19261 | 90.4 | 1.11e-16 |
| val_unseen | max_quality | old_max_quality | 2826 | 0.7515 | 51.59% | 1458 | 11798 | 22867 | 89.8 | 0.00e+00 |
| val_unseen | max_quality_pure | new_max_quality_pure | 2826 | 0.7095 | 51.59% | 1458 | 16606 | 32188 | 89.8 | 1.11e-16 |

专家选择比例：

| 任务集 | 策略/版本 | small | medium | ts | tm | large |
|---|---|---:|---:|---:|---:|---:|
| val_seen | old_min_latency | 19.4% | 15.3% | 19.8% | 25.1% | 20.4% |
| val_seen | old_weighted05 | 0.0% | 0.0% | 42.3% | 28.4% | 29.2% |
| val_seen | old_max_quality | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% |
| val_seen | new_max_quality_pure | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% |
| val_unseen | old_min_latency | 19.3% | 24.4% | 26.0% | 17.7% | 12.7% |
| val_unseen | old_weighted05 | 0.0% | 0.0% | 56.1% | 28.9% | 15.0% |
| val_unseen | old_max_quality | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% |
| val_unseen | new_max_quality_pure | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% |

失败类型分布：

| 任务集 | 策略/版本 | success | premature_stop | step_cap | out_of_bounds | collision |
|---|---|---:|---:|---:|---:|---:|
| val_seen | old_min_latency | 48.24% | 6.65% | 5.88% | 39.19% | 0.04% |
| val_seen | old_weighted05 | 57.25% | 8.41% | 12.97% | 21.38% | 0.00% |
| val_seen | old_max_quality | 58.33% | 8.93% | 11.65% | 21.10% | 0.00% |
| val_seen | new_max_quality_pure | 58.33% | 8.93% | 11.65% | 21.10% | 0.00% |
| val_unseen | old_min_latency | 41.37% | 5.73% | 3.33% | 49.54% | 0.04% |
| val_unseen | old_weighted05 | 50.28% | 7.11% | 16.81% | 25.80% | 0.00% |
| val_unseen | old_max_quality | 51.59% | 7.25% | 16.56% | 24.59% | 0.00% |
| val_unseen | new_max_quality_pure | 51.59% | 7.25% | 16.56% | 24.59% | 0.00% |

CSV：`k7d_fixed_strategies_comparison.csv`；旧vs新Max-Quality：`k7d_max_quality_old_vs_new.csv`、`K7D_MAX_QUALITY_OLD_VS_NEW.md`、`../plots/k7d_max_quality_old_vs_new_4metrics.png/.pdf`。

