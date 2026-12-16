# K7-D Val-Unseen 结果

日期：2026-12-16。协议：`k7d_dynamic_sr_v1`；确定性冻结策略、单次非分片全量顺序执行；状态为159维动态历史SR通道（历史窗口最多100、Beta先验(10,10)，任务开始时计算、任务内不变、任务后更新）；K7-D奖励 `G=0.3*S+0.7*(1-D/80000)`，无历史SR分母；每个split独立空SR窗口。

- 任务集：Val-Unseen 2826 条，manifest SHA `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`。
- MEC部署：`mec_positions_k10_all_tasks.json`（含Val-Unseen 4张地图）。
- DRL选中的checkpoint（来自Dev-300规则）：DQN ep2000 (f406a83581b6...)；SAC ep5000 (3a27263f29cc...)；TD3 ep4500 (fcaa21e55cb7...)；DDPG ep1000 (d957b803658e...)；PPO ep3000 (fd89414afbcd...)。
- 固定策略：Min-Latency/Weighted05复用经完整性核验的旧逐任务完整轨迹（确定性策略不读取状态，K7-D奖励重新离线计算）；Max-Quality-Pure为本次纠正后的新规则（最高质量可行MEC内均匀随机平局），完整重新执行。
- 所有方法同任务顺序、同部署、同专家池、同可行性约束与环境；平均累积E2E包含失败任务；SR加权E2E = 平均累积E2E / SR（SR为0–1小数）。

## 四指标总表（五DRL + 三固定策略）

| 方法 | 类型 | 选中Ckpt | 平均K7-D奖励↑ | SR↑ | 成功数 | 平均累积E2E ms↓ | SR加权E2E ms↓ | 平均步数 | Regret ms | 恒等式误差 | 在线/离线最大差 | 校验 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DQN | DRL | ep2000 | 0.7260 | 46.74% | 1321/2826 | 13051 | 27919 | 80.1 | 71.0 | 1.11e-16 | 3.33e-16 | PASS |
| SAC | DRL | ep5000 | 0.7354 | 34.54% | 976/2826 | 7798 | 22578 | 58.2 | 48.6 | 0.00e+00 | 2.22e-16 | PASS |
| TD3 | DRL | ep4500 | 0.7440 | 36.34% | 1027/2826 | 7429 | 20442 | 58.7 | 39.8 | 0.00e+00 | 2.22e-16 | PASS |
| DDPG | DRL | ep1000 | 0.7441 | 41.30% | 1167/2826 | 9122 | 22090 | 69.3 | 43.2 | 0.00e+00 | 2.78e-16 | PASS |
| PPO | DRL | ep3000 | 0.7153 | 41.30% | 1167/2826 | 12406 | 30042 | 78.8 | 70.3 | 1.11e-16 | 3.89e-16 | PASS |
| Min-Latency | Fixed | 固定 | 0.7709 | 41.37% | 1169/2826 | 6076 | 14689 | 69.9 | 0.0 | 0.00e+00 | 离线重算 | PASS |
| Max-Quality-Pure | Fixed | 固定 | 0.7095 | 51.59% | 1458/2826 | 16606 | 32188 | 89.8 | 94.6 | 1.11e-16 | 4.44e-16 | PASS |
| Weighted05 | Fixed | 固定 | 0.7661 | 50.28% | 1421/2826 | 9685 | 19261 | 90.4 | 17.3 | 1.11e-16 | 离线重算 | PASS |

## 校验要点

- 8方法任务数均为 2826（唯一、无重复、无缺失、无额外、原始顺序一致），失败与成功判定一致；无energy_budget_exhausted/invalid_mec_action。
- 每个新执行run逐任务 `reward_online` 与离线公式 `0.3S+0.7(1-D/80000)` 最大绝对差≤1e-5；总体线性恒等式 `AvgReward = 0.3*SR + 0.7*(1-E2E/80000)` 各方法最大误差见上表（均<1e-12）。
- 动态历史SR状态重建（`sr_base_start`/`sr_est_start`）逐任务一致（最大差≤1e-9）；DRL `state_dim=159`、checkpoint SHA与选中manifest一致、评估前后模型参数校验未变化。
- 固定Min-Latency/Weighted05旧日志经完整性检查后按K7-D固定公式离线重算，恒定恒等式成立；详情见 `K7D_FIXED_REUSE_AUDIT.md`。

## 最优值

- 平均奖励最高：Min-Latency（0.7709）
- SR最高：Max-Quality-Pure（51.59%）
- 平均累积E2E最低：Min-Latency（6076 ms）
- SR加权E2E最低：Min-Latency（14689 ms）

## 专家选择比例与失败类型分布

| 方法 | small | medium | ts | tm | large | premature_stop | step_cap | out_of_bounds | collision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DQN | 33.3% | 5.5% | 40.9% | 7.5% | 12.9% | 7.08% | 7.68% | 38.50% | 0.00% |
| SAC | 27.3% | 39.3% | 18.4% | 0.0% | 14.9% | 4.39% | 0.00% | 61.04% | 0.04% |
| TD3 | 23.6% | 47.7% | 17.0% | 11.7% | 0.0% | 3.82% | 0.07% | 59.77% | 0.00% |
| DDPG | 8.5% | 58.2% | 0.0% | 31.3% | 2.1% | 3.22% | 2.65% | 52.83% | 0.00% |
| PPO | 34.0% | 0.0% | 0.6% | 65.4% | 0.0% | 5.59% | 5.52% | 47.59% | 0.00% |
| Min-Latency | 19.3% | 24.4% | 26.0% | 17.7% | 12.7% | 5.73% | 3.33% | 49.54% | 0.04% |
| Max-Quality-Pure | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 7.25% | 16.56% | 24.59% | 0.00% |
| Weighted05 | 0.0% | 0.0% | 56.1% | 28.9% | 15.0% | 7.11% | 16.81% | 25.80% | 0.00% |

## 产出

- CSV：`k7d_val_unseen_8methods_metrics.csv`；逐任务compact：`k7d_val_unseen_per_task_compact.csv`（manifest `k7d_val_unseen_per_task_manifest.json`）；汇总JSON：`val_unseen_summary.json`。
- 图：`../plots/k7d_val_unseen_8methods_4metrics.png/.pdf`、`k7d_val_unseen_five_algorithms_4metrics.png/.pdf`、`k7d_val_unseen_expert_selection_5drl_vs_3fixed.png/.pdf`、`k7d_val_unseen_failure_type_distribution_8methods.png/.pdf`。

