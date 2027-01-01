# K12-Joint-E-DDPG-A-Eval 七算法统一对比报告

- 生成时间：2027-01-01 13:00:47（北京时间）
- 运行状态：七算法原始记录核验与统一对比完成；可用算法=['PPO-2×256', 'DDPG-2×256', 'TD3-2×256', 'SAC-Hybrid', 'DDQN-Branch', 'DQN-Branch', 'DDPG-A']；缺失=无；当前阶段：七算法对比完成；ETA：图/最终报告/推送待执行。
- 数据来源：PPO/DDPG/TD3(K12-Joint-D)、SAC-Hybrid(K12-Joint-E-SAC6000)、DDQN-Branch/DQN-Branch(K12-Joint-E-Branch-6000)、DDPG-A(本实验) 的原始逐任务journal、Dev-300原始journal和6000轮训练history；所有指标全精度重算，未使用四舍五入参考值作为正式数据源。

## 数据一致性核验

- Val-Seen manifest SHA256 `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`；7个算法均2498唯一任务且顺序与manifest完全一致；奖励K10-A恒等式、时延D/T恒等式、能量恒等式(360000J预算)、service+motion=totals、约束0违反均核验通过。
- 七算法均：环境配置一致、MEC专家一致、P∈[0.05,0.20]W、B∈[2,10]MHz、K10-A奖励一致、SLE公式一致、UAV能量预算360000J一致、统计口径一致。

## Val-Seen 核心指标（原始记录全精度重算）

| 算法 | Ckpt Ep | Avg Reward | SR% | 成功单步L(ms) | 成功累积L(ms) | SLE | 平均任务总能耗(J) | 平均TX能耗(J) | Mean P(W) | Mean B(MHz) | JointSat95 | Mean上行时延(ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-2×256 | 6000 | 0.7683827998 | 53.522818 | 81.710507 | 3988.402674 | 0.4368272082 | 19646.2067 | 0.98691496 | 0.182926 | 9.112499 | 7.3178% | 71.639510 |
| DDPG-2×256 | 5000 | 0.8105321431 | 53.642914 | 63.648918 | 3233.138918 | 0.4596070904 | 20524.2112 | 0.81445017 | 0.199512 | 10.000000 | 99.3548% | 51.997315 |
| TD3-2×256 | 5500 | 0.7986653461 | 42.033627 | 62.697571 | 2400.976712 | 0.3610396270 | 15365.8057 | 0.53626277 | 0.180061 | 9.999853 | 79.0172% | 51.918515 |
| SAC-Hybrid | 3500 | 0.7852050146 | 45.596477 | 69.060073 | 3113.284606 | 0.3851146110 | 17313.3384 | 0.59340590 | 0.152986 | 8.545063 | 0.5329% | 58.146314 |
| DDQN-Branch | 4000 | 0.7325142559 | 51.441153 | 93.445395 | 4633.032894 | 0.4062554056 | 20056.9436 | 1.04655743 | 0.167727 | 7.747508 | 19.2334% | 83.852122 |
| DQN-Branch | 5500 | 0.7144708980 | 53.122498 | 99.351799 | 5198.222702 | 0.4124741260 | 20936.6192 | 1.01997011 | 0.138328 | 7.527648 | 11.0948% | 90.821564 |
| DDPG-A | 5000 | 0.7985423353 | 51.561249 | 67.856127 | 3260.756243 | 0.4368906904 | 20223.9630 | 0.83054565 | 0.194058 | 9.598040 | 77.8455% | 55.745735 |

## 14项独立排名（无加权综合分）

| 指标 | 方向 | 排名（值） |
|---|---|---|
| 最后500轮训练平均奖励 | 越高越好 | DDPG-2×256 (0.790536) > TD3-2×256 (0.783970) > DDPG-A (0.781090) > SAC-Hybrid (0.755168) > PPO-2×256 (0.753205) > DDQN-Branch (0.718274) > DQN-Branch (0.705082) |
| 最后500轮训练SR | 越高越好 | DQN-Branch (53.800000) > DDPG-2×256 (51.800000) > SAC-Hybrid (51.800000) > DDQN-Branch (50.600000) > PPO-2×256 (50.200000) > DDPG-A (46.400000) > TD3-2×256 (40.000000) |
| 最后500轮训练成功单步时延 | 越低越好 | TD3-2×256 (67.272039) > DDPG-2×256 (70.794845) > DDPG-A (72.510065) > SAC-Hybrid (83.471167) > PPO-2×256 (86.137803) > DDQN-Branch (101.429625) > DQN-Branch (107.010891) |
| 最后500轮训练SLE_train | 越高越好 | DDPG-2×256 (0.435489) > SAC-Hybrid (0.420714) > DQN-Branch (0.408463) > PPO-2×256 (0.404707) > DDQN-Branch (0.390522) > DDPG-A (0.388299) > TD3-2×256 (0.339455) |
| Dev-300 C1平均奖励 | 越高越好 | DDPG-2×256 (0.813591) > DDPG-A (0.806703) > TD3-2×256 (0.799746) > SAC-Hybrid (0.784182) > PPO-2×256 (0.769348) > DDQN-Branch (0.743642) > DQN-Branch (0.735541) |
| Val-Seen平均奖励 | 越高越好 | DDPG-2×256 (0.810532) > TD3-2×256 (0.798665) > DDPG-A (0.798542) > SAC-Hybrid (0.785205) > PPO-2×256 (0.768383) > DDQN-Branch (0.732514) > DQN-Branch (0.714471) |
| Val-Seen SR | 越高越好 | DDPG-2×256 (0.536429) > PPO-2×256 (0.535228) > DQN-Branch (0.531225) > DDPG-A (0.515612) > DDQN-Branch (0.514412) > SAC-Hybrid (0.455965) > TD3-2×256 (0.420336) |
| Val-Seen成功单步时延 | 越低越好 | TD3-2×256 (62.697571) > DDPG-2×256 (63.648918) > DDPG-A (67.856127) > SAC-Hybrid (69.060073) > PPO-2×256 (81.710507) > DDQN-Branch (93.445395) > DQN-Branch (99.351799) |
| Val-Seen成功累积时延 | 越低越好 | TD3-2×256 (2400.976712) > SAC-Hybrid (3113.284606) > DDPG-2×256 (3233.138918) > DDPG-A (3260.756243) > PPO-2×256 (3988.402674) > DDQN-Branch (4633.032894) > DQN-Branch (5198.222702) |
| Val-Seen SLE | 越高越好 | DDPG-2×256 (0.459607) > DDPG-A (0.436891) > PPO-2×256 (0.436827) > DQN-Branch (0.412474) > DDQN-Branch (0.406255) > SAC-Hybrid (0.385115) > TD3-2×256 (0.361040) |
| 平均发射功率 | 越低越好 | DQN-Branch (0.138328) > SAC-Hybrid (0.152986) > DDQN-Branch (0.167727) > TD3-2×256 (0.180061) > PPO-2×256 (0.182926) > DDPG-A (0.194058) > DDPG-2×256 (0.199512) |
| 平均带宽 | 越低越好 | DQN-Branch (7.527648) > DDQN-Branch (7.747508) > SAC-Hybrid (8.545063) > PPO-2×256 (9.112499) > DDPG-A (9.598040) > TD3-2×256 (9.999853) > DDPG-2×256 (10.000000) |
| 平均任务总能耗 | 越低越好 | TD3-2×256 (15365.805697) > SAC-Hybrid (17313.338427) > PPO-2×256 (19646.206652) > DDQN-Branch (20056.943582) > DDPG-A (20223.962965) > DDPG-2×256 (20524.211204) > DQN-Branch (20936.619203) |
| 平均通信发射能耗 | 越低越好 | TD3-2×256 (0.536263) > SAC-Hybrid (0.593406) > DDPG-2×256 (0.814450) > DDPG-A (0.830546) > PPO-2×256 (0.986915) > DQN-Branch (1.019970) > DDQN-Branch (1.046557) |

## Pareto 非支配分析（SR最大化 × 成功单步时延最小化）

- 非支配点：DDPG-2×256, TD3-2×256
- 规则：若存在B使 SR_B ≥ SR_A 且 Latency_B ≤ Latency_A 且至少一项严格，则A被B支配；未人为设计综合权重。

| 算法 | SR% | 单步时延(ms) | SLE | Pareto非支配 | 被谁支配 | 支配谁 |
|---|---:|---:|---:|---|---|---|
| PPO-2×256 | 53.5228 | 81.7105 | 0.436827 | False | ddpg | ddqn_branch,dqn_branch |
| DDPG-2×256 | 53.6429 | 63.6489 | 0.459607 | True | — | ppo,sac_hybrid,ddqn_branch,dqn_branch,ddpg_a |
| TD3-2×256 | 42.0336 | 62.6976 | 0.361040 | True | — | — |
| SAC-Hybrid | 45.5965 | 69.0601 | 0.385115 | False | ddpg,ddpg_a | — |
| DDQN-Branch | 51.4412 | 93.4454 | 0.406255 | False | ppo,ddpg,ddpg_a | — |
| DQN-Branch | 53.1225 | 99.3518 | 0.412474 | False | ppo,ddpg | — |
| DDPG-A | 51.5612 | 67.8561 | 0.436891 | False | ddpg | sac_hybrid,ddqn_branch |

- DDPG-A 是否被原始 DDPG 支配：True；DDPG-A 被支配集合：['ddpg']。

## DDPG-A vs 原始 DDPG 专项对比与配对统计

- 双目标差值（DDPG-A − DDPG）：Reward -0.01198981（-1.4793%）；SR -2.0817pp；成功单步时延 +4.2072 ms（+6.6100%）；累积时延 +27.6173 ms；SLE -0.02271640（-4.9426%）。
- 配对任务：共同成功 1116，共同失败 986，仅DDPG-A成功 172，仅原始DDPG成功 224；McNemar精确双侧 p=0.010292。
- 配对Bootstrap：seed=20270101，重复=10000，差值=DDPG-A−DDPG；单训练种子任务级95% CI不能替代多seed训练实验。

| 配对指标 | N | DDPG-A均值 | DDPG均值 | 差值均值 | 95% CI | P(diff>0) |
|---|---:|---:|---:|---:|---|---:|
| common_success_single_step_latency_ms_ddpg_a_minus_ddpg | 1116 | 68.117013 | 63.457865 | +4.659147 | [+3.824145, +5.520573] | 1.0000 |
| common_success_cumulative_latency_ms_ddpg_a_minus_ddpg | 1116 | 3221.062493 | 3029.154730 | +191.907763 | [+131.288257, +249.859058] | 1.0000 |
| common_success_mean_power_w_ddpg_a_minus_ddpg | 1116 | 0.193707 | 0.199664 | -0.005957 | [-0.007141, -0.004828] | 0.0000 |
| common_success_mean_bandwidth_mhz_ddpg_a_minus_ddpg | 1116 | 9.557722 | 10.000000 | -0.442278 | [-0.495981, -0.389886] | 0.0000 |
| common_success_total_task_energy_j_ddpg_a_minus_ddpg | 1116 | 12333.812279 | 12417.006995 | -83.194716 | [-262.126768, +73.799718] | 0.1615 |
| common_success_transmission_energy_j_ddpg_a_minus_ddpg | 1116 | 0.505899 | 0.491754 | +0.014145 | [+0.002722, +0.025092] | 0.9927 |
| per_task_reward_ddpg_a_minus_ddpg | 2498 | 0.798542 | 0.810532 | -0.011990 | [-0.013945, -0.009982] | 0.0000 |
| per_task_success_indicator_ddpg_a_minus_ddpg | 2498 | 0.515612 | 0.536429 | -0.020817 | [-0.036429, -0.004804] | 0.0043 |
| per_task_sle_ddpg_a_minus_ddpg | 2498 | 0.436891 | 0.459607 | -0.022716 | [-0.036034, -0.009348] | 0.0004 |
| per_task_total_energy_j_ddpg_a_minus_ddpg | 2498 | 20223.962965 | 20524.211204 | -300.248239 | [-727.301408, +123.835939] | 0.0805 |
| per_task_transmission_energy_j_ddpg_a_minus_ddpg | 2498 | 0.830546 | 0.814450 | +0.016095 | [-0.003158, +0.035666] | 0.9506 |

## DDPG-A 候选MEC条件资源机制分析摘要

- 候选资源随MEC变化步比例：1.0; 候选功率std/range均值 0.031086464410275738 / 0.08298819714262495 W；带宽 std/range均值 448193.9726160299 / 1331390.9358150864 Hz。
- 选中最大功率节点比例 0.37239005533638697；最大带宽节点比例 0.40237231592046385；候选非法步 0；执行/所选节点不一致步 0。
- 饱和率变化（DDPG-A − DDPG）：JointSat95 -0.215092，PowerSat95 -0.071324，BandwidthSat95 -0.145924；详见 `candidate_resource_mechanism_analysis.json`。

## 输出文件

- `data/seven_algo_val_seen_metrics.csv`, `seven_algo_rankings.csv`, `seven_algo_resource_stats.csv`, `seven_algo_energy_stats.csv`, `seven_algo_pareto.csv`, `seven_algo_pareto_analysis.json`, `seven_algo_verification.json`, `seven_algo_comparison.json`
- `data/paired_ddpg_a_vs_ddpg_bootstrap.csv`, `paired_ddpg_a_vs_ddpg_tasks.csv`, `ddpg_a_vs_ddpg_special_comparison.json`, `behavior_ddpg_vs_ddpg_a.json/.csv`, `candidate_resource_mechanism_analysis.json`, `training_curves_7algos_M100_M150_M200.csv.gz`, `training_last500_7algos.csv`, `ddpg_vs_ddpg_a_dev300_six_checkpoints.csv`
