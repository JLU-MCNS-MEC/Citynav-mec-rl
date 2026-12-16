# K7-D Min-Latency / Weighted05 旧逐任务结果复用审计与奖励重算

日期：2026-12-16。

## 1. 等价性与完整性

- 旧固定策略日志来源：`/data/citynav_mec/runs/p9_k/k6b_eval/{val_seen,val_unseen}/fixed_{policy}/shard{0,1}/journal.jsonl`。
- 合并后按原始Val manifest顺序校验：Val-Seen 2498条、Val-Unseen 2826条，唯一ID数等于任务数，重复0、缺失0、额外0；逐任务字段（success,d_sum_ms,steps,failure,expert_selection,model_selection）完整。
- Min-Latency与Weighted05为确定性固定规则，不读取159维状态、历史SR、奖励权重或未来信息；K2Env.start(task)每任务重置缓存与导航状态；环境/专家池/部署/成功判定与K7-D一致。旧fixed日志为K6协议分片采集，但分片与顺序不改变单任务轨迹；K6阶段已对6/6任务集×策略跨分片样本复跑逐任务完全一致。本次再次核验日志完整性与配置后复用。
- Max-Quality旧版采用旧字典序规则，本次不复用为新版结果（仅作历史对照）；新版Max-Quality-Pure重新执行完整Val-Seen/Val-Unseen。

## 2. 按K7-D固定分母奖励重算指标

K7-D奖励：`G_i = 0.3*S_i + 0.7*(1 - D_i/80000)`（不含历史SR分母）。逐策略线性恒等式 `Avg = 0.3*SR + 0.7*(1-E2E/80000)` 误差均≤1e-12。

| 任务集 | 策略 | N | 成功数 | SR | 平均累积E2E ms | SR加权E2E ms | K7-D平均奖励 | 平均步数 | 单步时延ms | 恒等式误差 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val_seen | min_latency | 2498 | 1205 | 48.24% | 6429 | 13327 | 0.7885 | 69.6 | 92.3 | 0.00e+00 |
| val_seen | weighted05 | 2498 | 1430 | 57.25% | 8441 | 14746 | 0.7979 | 79.4 | 106.4 | 0.00e+00 |
| val_seen | max_quality | 2498 | 1457 | 58.33% | 11115 | 19056 | 0.7777 | 77.0 | 144.3 | 1.11e-16 |
| val_unseen | min_latency | 2826 | 1169 | 41.37% | 6076 | 14689 | 0.7709 | 69.9 | 87.0 | 0.00e+00 |
| val_unseen | weighted05 | 2826 | 1421 | 50.28% | 9685 | 19261 | 0.7661 | 90.4 | 107.1 | 1.11e-16 |
| val_unseen | max_quality | 2826 | 1458 | 51.59% | 11798 | 22867 | 0.7515 | 89.8 | 131.4 | 0.00e+00 |

注：旧日志未被覆盖；Max-Quality旧版指标见 `k7d_fixed_reuse_metrics.csv` 中 label=old_max_quality，仅作历史对照。逐任务来源与SHA见 `k7d_analysis.old_fixed_rows`及后续固定策略报告。

