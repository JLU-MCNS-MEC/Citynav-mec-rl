# K7-D 奖励正确性审计

日期：2026-12-16。审计对象：K7-D五算法训练日志、Dev-300 30个候选Run、正式Val-Seen/Val-Unseen全部8方法Run。

## 1. 奖励公式与逐步恒等式

- 规定：`G_i = 0.3*S_i + 0.7*(1 - D_i/80000)`；每非终止步 `r_t=-0.7*d_t/80000`；终止额外 `+0.7+0.3*S_i`；`gamma=1`；无历史SR分母/门控/拉格朗日/裁剪。
- 独立逐任务重算公式：`G_recalc = 0.3*S + 0.7*(1-D/80000)`，其中 `S∈{0,1}`、`D` 为评测器记录的累积服务时延 `d_sum_ms`。

## 2. 正式闭环全部Run审计（逐任务独立重算+线性恒等式）

- 正式闭环Run数：16（Val-Seen 8 + Val-Unseen 8）。全部通过：True。
- 新执行Run（10个DRL + 2个Max-Quality-Pure）逐任务 `reward_online` 对独立公式最大绝对差：**4.441e-16**（阈值≤1e-5）；`reward_online` 对日志 `reward_offline` 字段最大绝对差：**4.441e-16**。
- 所有新执行Run逐任务 `reward_offline` 字段对独立公式最大绝对差：**0.000e+00**；动态历史SR状态重建最大差：**0.000e+00**。
- 所有16个Run总体线性恒等式 `AverageReward = 0.3*SR + 0.7*(1-AverageE2E/80000)` 最大误差：**2.220e-16**（阈值≤1e-12）。
- 复用旧日志的Min-Latency/Weighted05（4个Run）不含在线奖励字段，按K7-D固定公式逐任务离线重算并与完整轨迹历史字段核验；确定性固定策略不依赖状态/奖励，旧日志完整性见 `K7D_FIXED_REUSE_AUDIT.md`。

| 任务集 | 方法 | 类型 | N | 成功数 | SR | 平均累积E2E ms | 使用平均奖励 | 恒等式误差 | 在线−公式最大差 | 在线−离线字段最大差 | 步时延和最大差 | 参数未变 | 全部通过 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| val_seen | DQN | DRL | 2498 | 1309 | 52.40% | 12151 | 0.750883 | 1.110e-16 | 4.441e-16 | 4.441e-16 | 7.276e-12 | 是 | PASS |
| val_seen | SAC | DRL | 2498 | 1000 | 40.03% | 6764 | 0.760909 | 2.220e-16 | 2.220e-16 | 2.220e-16 | 3.638e-12 | 是 | PASS |
| val_seen | TD3 | DRL | 2498 | 930 | 37.23% | 6324 | 0.756351 | 0.000e+00 | 2.220e-16 | 2.220e-16 | 1.819e-12 | 是 | PASS |
| val_seen | DDPG | DRL | 2498 | 1076 | 43.07% | 7703 | 0.761826 | 0.000e+00 | 2.776e-16 | 2.776e-16 | 3.638e-12 | 是 | PASS |
| val_seen | PPO | DRL | 2498 | 1251 | 50.08% | 11321 | 0.751181 | 0.000e+00 | 3.886e-16 | 3.886e-16 | 3.638e-12 | 是 | PASS |
| val_seen | Min-Latency | Fixed | 2498 | 1205 | 48.24% | 6429 | 0.788463 | 0.000e+00 | N/A(旧日志离线重算) | N/A(旧日志离线重算) | 3.638e-12 | 是 | PASS |
| val_seen | Max-Quality-Pure | Fixed | 2498 | 1457 | 58.33% | 13814 | 0.754111 | 1.110e-16 | 3.886e-16 | 3.886e-16 | 3.638e-12 | 是 | PASS |
| val_seen | Weighted05 | Fixed | 2498 | 1430 | 57.25% | 8441 | 0.797875 | 0.000e+00 | N/A(旧日志离线重算) | N/A(旧日志离线重算) | 3.638e-12 | 是 | PASS |
| val_unseen | DQN | DRL | 2826 | 1321 | 46.74% | 13051 | 0.726039 | 1.110e-16 | 3.331e-16 | 3.331e-16 | 3.638e-12 | 是 | PASS |
| val_unseen | SAC | DRL | 2826 | 976 | 34.54% | 7798 | 0.735378 | 0.000e+00 | 2.220e-16 | 2.220e-16 | 3.638e-12 | 是 | PASS |
| val_unseen | TD3 | DRL | 2826 | 1027 | 36.34% | 7429 | 0.744020 | 0.000e+00 | 2.220e-16 | 2.220e-16 | 3.638e-12 | 是 | PASS |
| val_unseen | DDPG | DRL | 2826 | 1167 | 41.30% | 9122 | 0.744065 | 0.000e+00 | 2.776e-16 | 2.776e-16 | 3.638e-12 | 是 | PASS |
| val_unseen | PPO | DRL | 2826 | 1167 | 41.30% | 12406 | 0.715333 | 1.110e-16 | 3.886e-16 | 3.886e-16 | 3.638e-12 | 是 | PASS |
| val_unseen | Min-Latency | Fixed | 2826 | 1169 | 41.37% | 6076 | 0.770930 | 0.000e+00 | N/A(旧日志离线重算) | N/A(旧日志离线重算) | 1.819e-12 | 是 | PASS |
| val_unseen | Max-Quality-Pure | Fixed | 2826 | 1458 | 51.59% | 16606 | 0.709472 | 1.110e-16 | 4.441e-16 | 4.441e-16 | 3.638e-12 | 是 | PASS |
| val_unseen | Weighted05 | Fixed | 2826 | 1421 | 50.28% | 9685 | 0.766104 | 1.110e-16 | N/A(旧日志离线重算) | N/A(旧日志离线重算) | 3.638e-12 | 是 | PASS |

通用检查（每个Run均验证）：任务数=2498/2826、唯一ID数=N、重复0、缺失0、额外0、order_idx与manifest原始顺序一致；success与failure一致、失败类型之和=失败数；无energy_budget_exhausted/invalid_mec_action；步时延一致性 `d_sum_ms = mean_step_latency_ms * service_count`（误差≤1e-5 ms）；`reward_a=0.3,reward_b=0.7,d_upper=80000`；DRL `state_dim=159`、checkpoint SHA与选中manifest一致、`complete.json params_unchanged=true`；manifest SHA与部署文件匹配（Val-Unseen=`mec_positions_k10_all_tasks.json`）。

## 3. Dev-300 候选Run审计

- 完成并审计的Dev-300候选Run：30/30；全部通过：True。
- max |reward_online - reward_offline| = 4.441e-16；max 恒等式误差 = 1.110e-16。
- 明细CSV：`k7d_dev300_reward_correctness_audit.csv`。

## 4. K7-D五算法训练日志与缓冲区审计

逐Episode检查：`actual_reward` 对 `0.3S+0.7(1-D/80000)` 误差、`actual_reward` 对子奖励之和误差、`buffered_reward_sum` 对 `actual_reward` 误差、`terminal_reward` 对 `0.7+0.3S` 误差、`r_lat_sum+terminal_reward` 对 `actual_reward`、`reward_identity_diff`、`buffer_reward_matches_log`、无可行MEC计数。

| 算法 | Episodes | 顺序完整 | DONE | 500倍数ckpt | max|Actual−公式| | max|Buffer−Actual| | max|Terminal−(0.7+0.3S)| | max|r_lat+term−Actual| | buffer匹配全True | no_feasible事件 | invalid_mec | energy_exhausted |
|---|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| DQN | 5000 | True | True | True | 4.996e-16 | 0.000e+00 | 0.000e+00 | 1.110e-16 | True | 0 | 0 | 0 |
| SAC | 5000 | True | True | True | 3.331e-16 | 0.000e+00 | 0.000e+00 | 1.110e-16 | True | 0 | 0 | 0 |
| TD3 | 5000 | True | True | True | 4.996e-16 | 0.000e+00 | 0.000e+00 | 1.110e-16 | True | 0 | 0 | 0 |
| DDPG | 5000 | True | True | True | 3.886e-16 | 0.000e+00 | 0.000e+00 | 1.110e-16 | True | 0 | 0 | 0 |
| PPO | 5000 | True | True | True | 4.441e-16 | 0.000e+00 | 0.000e+00 | 1.110e-16 | True | 0 | 0 | 0 |

## 5. 奖励日志字段区分（历史日志未修改）

`delay_budget_reward` 表示按该机制奖励预算（含历史SR分母时随SR估计变化）得到的时延项；`delay_sub_reward` 表示固定80000分母的时延项 `b*(1-D/80000)`。K7-D无历史SR分母，二者数学上相等；历史K6-B/K6-D日志中二者不同（K6-B/K6-D被保留未覆盖）。K7-D日志额外区分 `actual_reward`、`actual_learning_reward`、`success_sub_reward=0.3S`、`delay_sub_reward`、`terminal_reward`、`reference_reward`（K7-D公式）、`reference_reward_b=0.1S+0.9(1-D/80000)`（K6-B固定公式参考）、`sr_hist_base`（历史SR状态）。

| Run | reward/actual | delay_budget_reward | delay_sub_reward | success_sub_reward | terminal_reward | sr_hist_base | reward_a/b |
|---|---:|---:|---:|---:|---:|---:|---|
| K6-B DQN ep1 | 0.399054 | 0.399054 | 0.649527 | 0.000000 | 0.900000 | 0.5000 | 0.1/0.9 |
| K6-D DQN ep1 | 0.310375 | 0.310375 | 0.505188 | 0.000000 | 0.700000 | 0.5000 | 0.3/0.7 |
| K7-A DQN ep1 | 0.649527 | 0.649527 | 0.649527 | 0.000000 | 0.900000 | 0.5000 | 0.1/0.9 |
| K7-D DQN ep1 | 0.505188 | 0.505188 | 0.505188 | 0.000000 | 0.700000 | 0.5000 | 0.3/0.7 |

注：K6-B/K6-D为历史日志原值，未修改；K7-A/K7-D为固定分母机制，delay_budget_reward与delay_sub_reward相等。历史K6/K7-A日志缺少的字段不补写；K7-D每Episode完整记录上述全部字段。

## 6. 结论

- 正式闭环全部16个Run：逐任务在线/离线/独立公式与总体线性恒等式全部通过（最大在线偏差 4.441e-16，最大恒等式误差 2.220e-16）。
- K7-D五算法训练记录全部25000 Episodes：奖励公式、分量分解、缓冲区奖励与日志一致。
- 无造假动作/无遗漏终止奖励：训练无可行MEC事件计数见上表；无可行状态逻辑已由单元测试与smoke覆盖。

