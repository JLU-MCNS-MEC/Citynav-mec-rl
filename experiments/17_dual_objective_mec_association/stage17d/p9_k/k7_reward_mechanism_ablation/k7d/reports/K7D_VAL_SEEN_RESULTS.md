# K7-D Val-Seen 结果

日期：2026-12-16。协议：`k7d_dynamic_sr_v1`；确定性冻结策略、单次非分片全量顺序执行；状态为159维动态历史SR通道（历史窗口最多100、Beta先验(10,10)，任务开始时计算、任务内不变、任务后更新）；K7-D奖励 `G=0.3*S+0.7*(1-D/80000)`，无历史SR分母；每个split独立空SR窗口。

- 任务集：Val-Seen 2498 条，manifest SHA `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`。
- MEC部署：official `mec_positions_k10.json`。
- DRL选中的checkpoint（来自Dev-300规则）：DQN ep2000 (f406a83581b6...)；SAC ep5000 (3a27263f29cc...)；TD3 ep4500 (fcaa21e55cb7...)；DDPG ep1000 (d957b803658e...)；PPO ep3000 (fd89414afbcd...)。
- 固定策略：Min-Latency/Weighted05复用经完整性核验的旧逐任务完整轨迹（确定性策略不读取状态，K7-D奖励重新离线计算）；Max-Quality-Pure为本次纠正后的新规则（最高质量可行MEC内均匀随机平局），完整重新执行。
- 所有方法同任务顺序、同部署、同专家池、同可行性约束与环境；平均累积E2E包含失败任务；SR加权E2E = 平均累积E2E / SR（SR为0–1小数）。

## 四指标总表（五DRL + 三固定策略）

| 方法 | 类型 | 选中Ckpt | 平均K7-D奖励↑ | SR↑ | 成功数 | 平均累积E2E ms↓ | SR加权E2E ms↓ | 平均步数 | Regret ms | 恒等式误差 | 在线/离线最大差 | 校验 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DQN | DRL | ep2000 | 0.7509 | 52.40% | 1309/2498 | 12151 | 23188 | 73.6 | 66.5 | 1.11e-16 | 4.44e-16 | PASS |
| SAC | DRL | ep5000 | 0.7609 | 40.03% | 1000/2498 | 6764 | 16897 | 54.5 | 35.0 | 2.22e-16 | 2.22e-16 | PASS |
| TD3 | DRL | ep4500 | 0.7564 | 37.23% | 930/2498 | 6324 | 16988 | 53.6 | 27.5 | 0.00e+00 | 2.22e-16 | PASS |
| DDPG | DRL | ep1000 | 0.7618 | 43.07% | 1076/2498 | 7703 | 17882 | 63.4 | 28.3 | 0.00e+00 | 2.78e-16 | PASS |
| PPO | DRL | ep3000 | 0.7512 | 50.08% | 1251/2498 | 11321 | 22606 | 73.8 | 60.9 | 0.00e+00 | 3.89e-16 | PASS |
| Min-Latency | Fixed | 固定 | 0.7885 | 48.24% | 1205/2498 | 6429 | 13327 | 69.6 | 0.0 | 0.00e+00 | 离线重算 | PASS |
| Max-Quality-Pure | Fixed | 固定 | 0.7541 | 58.33% | 1457/2498 | 13814 | 23683 | 77.0 | 83.4 | 1.11e-16 | 3.89e-16 | PASS |
| Weighted05 | Fixed | 固定 | 0.7979 | 57.25% | 1430/2498 | 8441 | 14746 | 79.4 | 13.3 | 0.00e+00 | 离线重算 | PASS |

## 校验要点

- 8方法任务数均为 2498（唯一、无重复、无缺失、无额外、原始顺序一致），失败与成功判定一致；无energy_budget_exhausted/invalid_mec_action。
- 每个新执行run逐任务 `reward_online` 与离线公式 `0.3S+0.7(1-D/80000)` 最大绝对差≤1e-5；总体线性恒等式 `AvgReward = 0.3*SR + 0.7*(1-E2E/80000)` 各方法最大误差见上表（均<1e-12）。
- 动态历史SR状态重建（`sr_base_start`/`sr_est_start`）逐任务一致（最大差≤1e-9）；DRL `state_dim=159`、checkpoint SHA与选中manifest一致、评估前后模型参数校验未变化。
- 固定Min-Latency/Weighted05旧日志经完整性检查后按K7-D固定公式离线重算，恒定恒等式成立；详情见 `K7D_FIXED_REUSE_AUDIT.md`。

## 最优值

- 平均奖励最高：Weighted05（0.7979）
- SR最高：Max-Quality-Pure（58.33%）
- 平均累积E2E最低：TD3（6324 ms）
- SR加权E2E最低：Min-Latency（13327 ms）

## 专家选择比例与失败类型分布

| 方法 | small | medium | ts | tm | large | premature_stop | step_cap | out_of_bounds | collision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DQN | 18.2% | 12.5% | 42.8% | 6.4% | 20.0% | 8.41% | 7.49% | 31.71% | 0.00% |
| SAC | 28.1% | 26.7% | 16.7% | 0.0% | 28.5% | 5.64% | 0.04% | 54.28% | 0.00% |
| TD3 | 25.0% | 37.6% | 19.8% | 17.6% | 0.0% | 5.00% | 0.04% | 57.73% | 0.00% |
| DDPG | 12.4% | 37.9% | 0.0% | 38.6% | 11.1% | 4.00% | 2.32% | 50.60% | 0.00% |
| PPO | 47.4% | 0.0% | 3.9% | 48.7% | 0.0% | 7.53% | 6.16% | 36.23% | 0.00% |
| Min-Latency | 19.4% | 15.3% | 19.8% | 25.1% | 20.4% | 6.65% | 5.88% | 39.19% | 0.04% |
| Max-Quality-Pure | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 8.93% | 11.65% | 21.10% | 0.00% |
| Weighted05 | 0.0% | 0.0% | 42.3% | 28.4% | 29.2% | 8.41% | 12.97% | 21.38% | 0.00% |

## 产出

- CSV：`k7d_val_seen_8methods_metrics.csv`；逐任务compact：`k7d_val_seen_per_task_compact.csv`（manifest `k7d_val_seen_per_task_manifest.json`）；汇总JSON：`val_seen_summary.json`。
- 图：`../plots/k7d_val_seen_8methods_4metrics.png/.pdf`、`k7d_val_seen_five_algorithms_4metrics.png/.pdf`、`k7d_val_seen_expert_selection_5drl_vs_3fixed.png/.pdf`、`k7d_val_seen_failure_type_distribution_8methods.png/.pdf`。

