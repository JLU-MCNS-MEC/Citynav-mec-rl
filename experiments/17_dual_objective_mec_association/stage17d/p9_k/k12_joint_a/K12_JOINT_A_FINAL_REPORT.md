# K12-Joint-A 最终实验报告

- 实验：**K12-Joint-A — Joint Optimization of MEC Association, UAV Transmit Power and Communication Bandwidth**
- 目录：`k12_joint_a`；分支：`exp/citynav-mec-fixed50m-topdown`；生成时间：2026-12-30 17:20:50
- 运行状态：全部六算法训练已完成目标4000 episodes（24000/24000，100%）；剩余训练/交付ETA：0
- 训练开始时间（北京时间）：2026-12-30 12:19:14；全部六算法训练完成时间：2026-12-30 16:58:15；训练总耗时：279.0分钟；本报告生成时间：2026-12-30 17:20:50（自训练开始已用301.6分钟）
- 范围：**目标已按用户2026-12-30 13:23指令由6000调整为4000 episode/算法**（原1000×6官方映射前4000条=1000任务×4完整轮，共24000 episode；保留原6000计划配置副本`configs/config_original_6000_plan.json`与`TARGET_CHANGE_4000.md`）。六算法各 fresh Ep0 seed42→4000。**仅训练与训练行为诊断**；未开展Dev-300、C1、Val-Seen、Val-Unseen、Test或任何额外闭环评测；未重训专家/预测器。
- 奖励：K10-A `R_i=0.1*S_i+0.9*(1-L_i/400)` 保持不变；状态：K11-A 159维保持；联合动作：MEC关联(10) + 发射功率[0.05,0.2]W + 带宽[2,10]MHz。

## 一、结论先行（重点问题回答）

1. **六算法是否全部完成目标4000 episode（用户指令：先训练到4000，不到6000）？** 是。各算法记录数：PPO-Joint-A=4000, SAC-Joint-A=4000, DDQN-Joint-A=4000, DDPG-Joint-A=4000, DQN-Joint-A=4000, TD3-Joint-A=4000；总计24000/24000；完整性/顺序/无重复审计 all_pass=True；K10-A奖励复算max_abs_error=8.881784197001252e-16。
2. **与固定0.1W/5MHz相比，各算法奖励收敛是否更明显？** 需逐算法看（不得只看六算法均值，且新实验上限为2倍功率/2倍带宽，不能全部归因算法优化）：PPO-Joint-A ΔReward=0.0763，收敛ep(新/旧)=2465/3048；SAC-Joint-A ΔReward=-0.0243，收敛ep(新/旧)=200/2184；DDQN-Joint-A ΔReward=-0.0594，收敛ep(新/旧)=200/3550；DDPG-Joint-A ΔReward=0.1311，收敛ep(新/旧)=3611/3890；DQN-Joint-A ΔReward=-0.1328，收敛ep(新/旧)=200/2127；TD3-Joint-A ΔReward=0.1561，收敛ep(新/旧)=3786/2267（旧固定资源基线按相同任务序列匹配窗口Ep3501–4000计算；旧基线全6000最后500仅作参考列写入fixed_vs_joint_comparison.csv；新实验上限为2倍功率/2倍带宽，不能全部归因算法优化）.
3. **哪种算法训练奖励最高（Ep3501–4000原始奖励均值）？** **DDPG-Joint-A = 0.7606**。排序：DDPG-Joint-A(0.7606) > TD3-Joint-A(0.7519) > PPO-Joint-A(0.7343) > SAC-Joint-A(0.6508) > DDQN-Joint-A(0.5576) > DQN-Joint-A(0.4557)。
4. **哪种算法SR最高（最后500轮）？** **SAC-Joint-A = 55.40%**。排序：SAC-Joint-A(55.40) > DDPG-Joint-A(54.00) > PPO-Joint-A(52.00) > DQN-Joint-A(48.60) > DDQN-Joint-A(46.00) > TD3-Joint-A(39.80)。
5. **哪种算法成功任务平均单步时延最低？** **TD3-Joint-A = 83.85 ms**。从低到高：TD3-Joint-A(83.85) < DDPG-Joint-A(86.13) < PPO-Joint-A(95.87) < SAC-Joint-A(132.94) < DDQN-Joint-A(168.93) < DQN-Joint-A(216.95)。
6. **哪种算法训练SLE最高？** **DDPG-Joint-A = 0.4354**。排序：DDPG-Joint-A(0.4354) > PPO-Joint-A(0.4078) > SAC-Joint-A(0.3883) > TD3-Joint-A(0.3229) > DDQN-Joint-A(0.2852) > DQN-Joint-A(0.2488)。
7. **PPO是否保持较高SR并进一步降低服务时延？** PPO固定资源旧：SR=52.40%, L=129.06ms, Reward=0.6580；联合新：SR=52.00%, L=95.87ms, Reward=0.7343；ΔSR=-0.40pp, ΔL=-33.19ms。在六算法中PPO的SR排名第3、L排名(低优)第3。
8. **SAC是否仍然通过牺牲SR获得较低时延及较高奖励？** SAC旧SR=40.20%, L=117.57ms, Reward=0.6751; 新SR=55.40%, L=132.94ms, Reward=0.6508；在新六算法中SAC Reward排名第4、SR排名第1、L排名第4。
9. **DDPG/TD3是否仍存在策略集中及后期退化？** DDPG max_node_share=0.660, entropy=0.397, Reward排名1, L排名2；TD3 max_node_share=0.717, entropy=0.341, Reward排名2, L排名1；同时对比旧固定资源指标见逐算法表（结合动作熵与节点集中度判断，不以资源饱和误判坍塌）。
10. **DQN/DDQN在240维动作空间下能否有效学习？** DDQN: Reward=0.5576, SR=46.00%, L=168.93ms, 240动作覆盖率=1.0000（从未选择0个）；DQN: Reward=0.4557, SR=48.60%, L=216.95ms, 覆盖率=1.0000（从未选择0个）。
11. **六算法的功率是否始终趋于0.2W？** PPO-Joint-A: meanP=0.1596W, PowerSat95=21.28%；SAC-Joint-A: meanP=0.1266W, PowerSat95=14.06%；DDQN-Joint-A: meanP=0.1219W, PowerSat95=22.63%；DDPG-Joint-A: meanP=0.1729W, PowerSat95=72.45%；DQN-Joint-A: meanP=0.1222W, PowerSat95=22.41%；TD3-Joint-A: meanP=0.1720W, PowerSat95=69.72%。
12. **六算法的带宽是否始终趋于10MHz？** PPO-Joint-A: meanB=8.951MHz, BandwidthSat95=25.68%；SAC-Joint-A: meanB=7.473MHz, BandwidthSat95=26.37%；DDQN-Joint-A: meanB=5.915MHz, BandwidthSat95=14.11%；DDPG-Joint-A: meanB=9.209MHz, BandwidthSat95=78.66%；DQN-Joint-A: meanB=4.683MHz, BandwidthSat95=8.25%；TD3-Joint-A: meanB=9.483MHz, BandwidthSat95=87.19%。
13. **哪些算法出现最大功率和最大带宽同时饱和？** 按最后500轮JointSat95降序：TD3-Joint-A=68.10%(PowerSat95=69.72%, BandwidthSat95=87.19%, constraint_active=0.2027, projection=0.1147)；DDPG-Joint-A=63.27%(PowerSat95=72.45%, BandwidthSat95=78.66%, constraint_active=0.2216, projection=0.1641)；PPO-Joint-A=6.24%(PowerSat95=21.28%, BandwidthSat95=25.68%, constraint_active=0.3524, projection=0.3524)；SAC-Joint-A=4.53%(PowerSat95=14.06%, BandwidthSat95=26.37%, constraint_active=0.3675, projection=0.3675)；DDQN-Joint-A=3.16%(PowerSat95=22.63%, BandwidthSat95=14.11%, constraint_active=0.4555, projection=0.0000)；DQN-Joint-A=2.06%(PowerSat95=22.41%, BandwidthSat95=8.25%, constraint_active=0.4929, projection=0.0000)；高JointSat95与resource_constraint_active_ratio/projection_flag_ratio需联合判读，部分饱和由可行下界被动压缩所致。
14. **哪些算法确实学习到随信道、距离和导航状态变化的差异化资源配置？** 依据训练步Spearman相关与距离分组结果（不宣称为因果）：PPO-Joint-A: rho(P,dist)=-0.013, rho(B,dist)=0.062, rho(P,gain)=0.013, rho(B,gain)=-0.062；SAC-Joint-A: rho(P,dist)=-0.018, rho(B,dist)=0.033, rho(P,gain)=0.018, rho(B,gain)=-0.033；DDQN-Joint-A: rho(P,dist)=0.071, rho(B,dist)=0.099, rho(P,gain)=-0.071, rho(B,gain)=-0.099；DDPG-Joint-A: rho(P,dist)=-0.260, rho(B,dist)=-0.191, rho(P,gain)=0.260, rho(B,gain)=0.191；DQN-Joint-A: rho(P,dist)=0.059, rho(B,dist)=0.101, rho(P,gain)=-0.059, rho(B,gain)=-0.101；TD3-Joint-A: rho(P,dist)=-0.081, rho(B,dist)=-0.151, rho(P,gain)=0.081, rho(B,gain)=0.151；详细距离分组见distance_resource_diagnostics.csv，节点/专家差异见resource_by_mec_expert.csv。
15. **资源使用变化来自主动决策、探索机制，还是物理可行区间限制？** 实际执行 vs 确定性策略饱和：PPO-Joint-A: 实际JointSat95=5.40%, 确定性=0.69%, Δ=-4.71pp, constraint_active=0.3524, projection=0.3524, NoFeasible事件比=0.0000；SAC-Joint-A: 实际JointSat95=4.39%, 确定性=10.74%, Δ=6.34pp, constraint_active=0.3675, projection=0.3675, NoFeasible事件比=0.0000；DDQN-Joint-A: 实际JointSat95=3.22%, 确定性=0.00%, Δ=-3.22pp, constraint_active=0.4555, projection=0.0000, NoFeasible事件比=0.0000；DDPG-Joint-A: 实际JointSat95=66.97%, 确定性=48.99%, Δ=-17.97pp, constraint_active=0.2216, projection=0.1641, NoFeasible事件比=0.0000；DQN-Joint-A: 实际JointSat95=2.54%, 确定性=0.00%, Δ=-2.54pp, constraint_active=0.4929, projection=0.0000, NoFeasible事件比=0.0000；TD3-Joint-A: 实际JointSat95=59.85%, 确定性=69.18%, Δ=9.33pp, constraint_active=0.2027, projection=0.1147, NoFeasible事件比=0.0000；资源约束active/projection比例见resource_saturation_summary.csv。注意：探索影响(PPO/SAC随机采样；DDPG/TD3 epsilon均匀探索)与可行区间压缩均已量化记录。
16. **提高发射功率是否同时降低了由于悬停等待产生的总能耗？** 同状态离线反事实（不是闭环）：PPO-Joint-A: hover(B_ref)=28.303J → hover(C_max)=15.304J，total service E 28.433→15.435J；SAC-Joint-A: hover(B_ref)=26.221J → hover(C_max)=14.395J，total service E 26.350→14.524J；DDQN-Joint-A: hover(B_ref)=30.161J → hover(C_max)=16.326J，total service E 30.293→16.457J；DDPG-Joint-A: hover(B_ref)=26.980J → hover(C_max)=14.531J，total service E 27.110→14.661J；DQN-Joint-A: hover(B_ref)=30.223J → hover(C_max)=16.362J，total service E 30.354→16.493J；TD3-Joint-A: hover(B_ref)=27.299J → hover(C_max)=14.749J，total service E 27.429→14.879J。
17. **动态资源分配相较历史固定资源的收益有多大？** 新旧训练最后500轮逐算法ΔReward/ΔSR/ΔL/ΔSLE见下表；同状态离线反事实LatencyGain_ref（参考0.1W/5MHz时延−实际时延）均值： PPO-Joint-A=50.248ms(p95=107.976ms)；SAC-Joint-A=36.961ms(p95=97.236ms)；DDQN-Joint-A=4.251ms(p95=93.891ms)；DDPG-Joint-A=38.011ms(p95=103.456ms)；DQN-Joint-A=-7.399ms(p95=88.400ms)；TD3-Joint-A=34.608ms(p95=102.292ms)。注意该反事实不是闭环性能，且新实验资源上限更大。
18. **与相同训练状态下的最大固定资源相比，学习策略还存在多少时延差距？** LatencyRegret_max=T_actual−T_envelope(0.2W,10MHz)： PPO-Joint-A: mean=26.900ms, p95=98.833ms, C_max deadline violation=0.0000；SAC-Joint-A: mean=33.228ms, p95=126.782ms, C_max deadline violation=0.0000；DDQN-Joint-A: mean=77.864ms, p95=226.540ms, C_max deadline violation=0.0000；DDPG-Joint-A: mean=35.875ms, p95=142.708ms, C_max deadline violation=0.0000；DQN-Joint-A: mean=89.666ms, p95=242.688ms, C_max deadline violation=0.0000；TD3-Joint-A: mean=39.879ms, p95=147.812ms, C_max deadline violation=0.0000。
19. **当前优化问题是否存在最大资源边界解现象？** 是/程度取决于逐算法饱和：高PowerSat95/BandwidthSat95/JointSat95与可行性下界压缩（resource_constraint_active_ratio/projection_flag_ratio）共同表明存在明显边界解倾向；其中远程节点/高负载条件下部分饱和是400ms/能量可行性被迫压缩，不全部是主动策略偏好。具体数值见第3节与resource_saturation_summary.csv。
20. **下一阶段是否有必要引入平均功率约束、平均带宽预算或其他实际资源竞争机制？** 建议：若当前高资源饱和以主动选择为主（确定性策略与实际执行饱和均高、且约束压缩比例低），则**有必要**在下一阶段引入平均功率/带宽预算、资源价格或竞争机制以检验真实资源受限下的联合优化；若饱和主要来自可行下界压缩，则应先放宽/校准物理约束或检查评估场景距离分布。**本阶段不自动开展下一阶段实验**；以上仅为基于实测数据的建议。

## 二、六算法最终训练结果（Ep3501–4000，原始奖励均值排名口径）

| Algorithm | Reward | SR% | L_success(ms) | SLE_train | RewardStd | MeanP(W) | MeanBw(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | MaxNodeShare | ActionEntropy | RankReward | RankSR | RankL(low) | RankSLE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-Joint-A | 0.7343 | 52.00 | 95.87 | 0.4078 | 0.0679 | 0.1596 | 8.951 | 21.28% | 25.68% | 6.24% | 0.566 | 0.531 | 3 | 3 | 3 | 2 |
| SAC-Joint-A | 0.6508 | 55.40 | 132.94 | 0.3883 | 0.1006 | 0.1266 | 7.473 | 14.06% | 26.37% | 4.53% | 0.542 | 0.484 | 4 | 1 | 4 | 3 |
| DDQN-Joint-A | 0.5576 | 46.00 | 168.93 | 0.2852 | 0.1312 | 0.1219 | 5.915 | 22.63% | 14.11% | 3.16% | 0.628 | 0.446 | 5 | 5 | 5 | 5 |
| DDPG-Joint-A | 0.7606 | 54.00 | 86.13 | 0.4354 | 0.0701 | 0.1729 | 9.209 | 72.45% | 78.66% | 63.27% | 0.660 | 0.397 | 1 | 2 | 2 | 1 |
| DQN-Joint-A | 0.4557 | 48.60 | 216.95 | 0.2488 | 0.1310 | 0.1222 | 4.683 | 22.41% | 8.25% | 2.06% | 0.530 | 0.541 | 6 | 4 | 6 | 6 |
| TD3-Joint-A | 0.7519 | 39.80 | 83.85 | 0.3229 | 0.0666 | 0.1720 | 9.483 | 69.72% | 87.19% | 68.10% | 0.717 | 0.341 | 2 | 6 | 1 | 4 |

## 三、与历史固定资源实验逐算法对比（新Ep3501–4000 vs 历史固定资源同前缀Ep3501–4000；历史原训练6000）

| Algorithm | OldReward | NewReward | ΔReward | OldSR% | NewSR% | ΔSRpp | OldL(ms) | NewL(ms) | ΔL(ms) | OldSLE | NewSLE | ΔSLE | OldConvEp | NewConvEp | NewMeanP(W) | NewMeanBw(MHz) | NewJointSat95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-Joint-A | 0.6580 | 0.7343 | 0.0763 | 52.40 | 52.00 | -0.40 | 129.06 | 95.87 | -33.19 | 0.3718 | 0.4078 | 0.0360 | 3048 | 2465 | 0.1596 | 8.951 | 6.24% |
| SAC-Joint-A | 0.6751 | 0.6508 | -0.0243 | 40.20 | 55.40 | 15.20 | 117.57 | 132.94 | 15.37 | 0.2957 | 0.3883 | 0.0926 | 2184 | 200 | 0.1266 | 7.473 | 4.53% |
| DDQN-Joint-A | 0.6170 | 0.5576 | -0.0594 | 50.40 | 46.00 | -4.40 | 145.47 | 168.93 | 23.45 | 0.3390 | 0.2852 | -0.0539 | 3550 | 200 | 0.1219 | 5.915 | 3.16% |
| DDPG-Joint-A | 0.6294 | 0.7606 | 0.1311 | 42.80 | 54.00 | 11.20 | 140.49 | 86.13 | -54.36 | 0.2927 | 0.4354 | 0.1426 | 3890 | 3611 | 0.1729 | 9.209 | 63.27% |
| DQN-Joint-A | 0.5885 | 0.4557 | -0.1328 | 52.40 | 48.60 | -3.80 | 157.71 | 216.95 | 59.24 | 0.3381 | 0.2488 | -0.0893 | 2127 | 200 | 0.1222 | 4.683 | 2.06% |
| TD3-Joint-A | 0.5958 | 0.7519 | 0.1561 | 40.00 | 39.80 | -0.20 | 152.51 | 83.85 | -68.66 | 0.2627 | 0.3229 | 0.0602 | 2267 | 3786 | 0.1720 | 9.483 | 68.10% |

- 注意：新实验允许P上限0.2W (2×旧0.1W)、B上限10MHz (2×旧5MHz)；不能把所有性能差异直接归因算法优化能力；单seed不做统计显著性。

## 四、资源饱和、可行界压缩与探索影响

| Algorithm | Last500 MeanP | PowerSat95 | BandwidthSat95 | JointSat95 | ConstraintActiveRatio | ProjectionFlagRatio | StepWeightedLast1000 JointSat95 | Deterministic JointSat95 | ΔDet−Actual JointSat95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-Joint-A | 0.1596 | 21.28% | 25.68% | 6.24% | 0.3524 | 0.3524 | 5.40% | 0.69% | -4.71pp |
| SAC-Joint-A | 0.1266 | 14.06% | 26.37% | 4.53% | 0.3675 | 0.3675 | 4.39% | 10.74% | 6.34pp |
| DDQN-Joint-A | 0.1219 | 22.63% | 14.11% | 3.16% | 0.4555 | 0.0000 | 3.22% | 0.00% | -3.22pp |
| DDPG-Joint-A | 0.1729 | 72.45% | 78.66% | 63.27% | 0.2216 | 0.1641 | 66.97% | 48.99% | -17.97pp |
| DQN-Joint-A | 0.1222 | 22.41% | 8.25% | 2.06% | 0.4929 | 0.0000 | 2.54% | 0.00% | -2.54pp |
| TD3-Joint-A | 0.1720 | 69.72% | 87.19% | 68.10% | 0.2027 | 0.1147 | 59.85% | 69.18% | 9.33pp |

## 五、同状态离线反事实分析（Actual / Historical Fixed / Max Fixed / Min Fixed；非闭环）

| Algorithm | LatencyRegret_max mean(ms) | p95 | LatencyGain_ref mean(ms) | p95 | Ref deadline viol | Ref energy infeas | Min deadline viol | Min energy infeas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-Joint-A | 26.900 | 98.833 | 50.248 | 107.976 | 0.0000 | 0.0000 | 0.4245 | 0.0000 |
| SAC-Joint-A | 33.228 | 126.782 | 36.961 | 97.236 | 0.0000 | 0.0000 | 0.3249 | 0.0000 |
| DDQN-Joint-A | 77.864 | 226.540 | 4.251 | 93.891 | 0.0000 | 0.0000 | 0.4927 | 0.0000 |
| DDPG-Joint-A | 35.875 | 142.708 | 38.011 | 103.456 | 0.0000 | 0.0000 | 0.3723 | 0.0000 |
| DQN-Joint-A | 89.666 | 242.688 | -7.399 | 88.400 | 0.0000 | 0.0000 | 0.4933 | 0.0000 |
| TD3-Joint-A | 39.879 | 147.812 | 34.608 | 102.292 | 0.0000 | 0.0000 | 0.3800 | 0.0000 |

## 六、DQN/DDQN 240维联合动作覆盖

| Algorithm | Steps | UniqueUsed | Coverage | NeverSelected | MostFrequent action | MEC | Power(W) | Bandwidth(MHz) | Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DQN-Joint-A | 269483 | 240 | 1.0000 | 0 | 228 | 9 | 0.15 | 2.00 | 0.0068 |
| DDQN-Joint-A | 266476 | 240 | 1.0000 | 0 | 46 | 1 | 0.20 | 8.00 | 0.0094 |

## 七、8个500-episode窗口训练与资源诊断

- 完整8个500-episode窗口（Ep1–4000）指标见`reports/window_metrics_8.csv`；最后500/1000见`reports/window_metrics_last500_last1000.csv`。
- 任务等权/步加权/成功/失败资源统计见`reports/resource_stats_by_scope.csv`；距离分组见`reports/distance_resource_diagnostics.csv`；节点/专家差异见`reports/resource_by_mec_expert.csv`；Spearman相关见`reports/resource_correlation_spearman.csv`。
- 资源统计均区分：全部有效服务步、逐episode先平均再任务等权、成功任务、失败任务；并记录可行下界压缩/投影标志，避免把物理约束被迫资源增加误读为主动最大化。

## 八、图表与源数据（Figures1–10）

- Figure1: `plots/fig1_training_reward_old_vs_new_m100_m150_m200.png` / `plots/fig1_training_reward_old_vs_new_m100_m150_m200.pdf`；源数据/脚本见`plots/source/`（fig1_training_reward_old_vs_new_source.csv）。
- Figure1_fullrange: `plots/fig1_training_reward_old_vs_new_m100_m150_m200_fullrange.png` / `plots/fig1_training_reward_old_vs_new_m100_m150_m200_fullrange.pdf`；源数据/脚本见`plots/source/`（fig1_training_reward_old_vs_new_source.csv）。
- Figure2: `plots/fig2_dual_objective_training_old_vs_new.png` / `plots/fig2_dual_objective_training_old_vs_new.pdf`；源数据/脚本见`plots/source/`（fig2_dual_objective_old_vs_new_source.csv）。
- Figure2_fullrange: `plots/fig2_dual_objective_training_old_vs_new_fullrange.png` / `plots/fig2_dual_objective_training_old_vs_new_fullrange.pdf`；源数据/脚本见`plots/source/`（fig2_dual_objective_old_vs_new_source.csv）。
- Figure3: `plots/fig3_resource_learning_curves_m100_m150_m200.png` / `plots/fig3_resource_learning_curves_m100_m150_m200.pdf`；源数据/脚本见`plots/source/`（fig3_resource_learning_curves_source.csv）。
- Figure4: `plots/fig4_resource_saturation_curves.png` / `plots/fig4_resource_saturation_curves.pdf`；源数据/脚本见`plots/source/`（fig4_resource_saturation_m200_source.csv）。
- Figure5: `plots/fig5_resource_distribution_last1000.png` / `plots/fig5_resource_distribution_last1000.pdf`；源数据/脚本见`plots/source/`（fig5_resource_distribution_last1000_source.csv）。
- Figure6: `plots/fig6_resource_vs_distance.png` / `plots/fig6_resource_vs_distance.pdf`；源数据/脚本见`plots/source/`（fig6_resource_vs_distance_source.csv）。
- Figure7: `plots/fig7_mec_selection_concentration.png` / `plots/fig7_mec_selection_concentration.pdf`；源数据/脚本见`plots/source/`（fig7_mec_node_concentration_source.csv）。
- Figure8: `plots/fig8_last500_fixed_vs_joint_bars.png` / `plots/fig8_last500_fixed_vs_joint_bars.pdf`；源数据/脚本见`plots/source/`（fig8_last500_fixed_vs_joint_source.csv）。
- Figure9: `plots/fig9_counterfactual_latency_energy.png` / `plots/fig9_counterfactual_latency_energy.pdf`；源数据/脚本见`plots/source/`（fig9_counterfactual_resource_settings_source.csv）。
- Figure10: `plots/fig10_actual_vs_deterministic_saturation.png` / `plots/fig10_actual_vs_deterministic_saturation.pdf`；源数据/脚本见`plots/source/`（fig10_actual_vs_deterministic_saturation_source.csv）。

## 九、验收清单与审计

- 预训练验证：**PASS**（22/22 tests；audit/PRETRAIN_VALIDATION_REPORT.md）。
- 最终验收：**FAILED**；checks pass=26, pending=0, failed=1（final_status/acceptance_checklist.json）。
- 完整性：all_pass=True；奖励一致性max_abs_error=8.881784197001252e-16；步级可行性all_pass=True。
- 原始逐步日志保留服务器`/data/citynav_mec/runs/p9_k/k12_joint_a/runs/<run>/steps.jsonl.gz`，路径/大小/SHA256见`reports/raw_step_log_manifest.csv`（并复制至`data/`）。
- 最终报告与验收/审计/清单/复现：`K12_JOINT_A_FINAL_REPORT.md`、`final_status/`、`REPRODUCE.md`、`audit/`、`reports/`、`plots/`、`training/`。
- GitHub链接（分支最新文件；固定commit见`final_status/GITHUB_VERIFY.json`与下方远端验证记录）：最终报告 [https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/exp/citynav-mec-fixed50m-topdown/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_a/K12_JOINT_A_FINAL_REPORT.md](https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/exp/citynav-mec-fixed50m-topdown/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_a/K12_JOINT_A_FINAL_REPORT.md)；图表目录 [https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/exp/citynav-mec-fixed50m-topdown/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_a/plots](https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/exp/citynav-mec-fixed50m-topdown/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_a/plots)；验收/审计/清单 [https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/exp/citynav-mec-fixed50m-topdown/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_a/final_status](https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/exp/citynav-mec-fixed50m-topdown/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_a/final_status)；复现指南 [https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/exp/citynav-mec-fixed50m-topdown/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_a/REPRODUCE.md](https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/exp/citynav-mec-fixed50m-topdown/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_a/REPRODUCE.md)。

## 十、限制与声明

- 单seed(42)训练结果；不宣称统计显著性；不修改奖励/状态/专家/预测器/物理协议。
- 本阶段仅做训练与训练行为诊断：**未开展Dev-300、C1、Val-Seen、Val-Unseen、Test或任何闭环评测**；报告中的SR/SLE均为训练指标，不代表Val-Seen泛化。
- DDPG保持Batch64；DDQN/DQN使用Batch128；PPO-LR5-Decay/SAC-S3/TD3-T0/DDPG-D2-B64与指定正式超参数一致；SAC alpha_max=0.003为自动温度上限clamp，非固定/初始alpha。
- 新实验允许更大的最大通信资源(0.2W,10MHz)相对固定基线(0.1W,5MHz)，且固定资源反事实为同状态离线重算，不是闭环结果。

---

## 十一、GitHub远端验证记录（2026-12-30 17:20:50）

- GITHUB_VERIFY: `{"time": "2026-12-30 17:20:12", "stage": "Stage5_final_figures_report_acceptance", "commit": "5045419a93173f19440e4236c522a529e368c32a", "remote_verified": true, "stage5_commit": "5045419a93173f19440e4236c522a529e368c32a", "stage5b_commit": "2c87dd5a550567e98fc64ccd9a515dd11ee26a69", "stage5_remote_verified": true, "stage5b_remote_verified": true, "stages_verified": ["Stage0", "Stage1", "Stage2", "Stage2b", "Stage3_1500", "Stage3_3000", "Stage4_training_results_export", "Stage4_diagnostics", "Stage5", "Stage5b", "Stage6_service_cleanup_record"], "stage6_commit": "c6ed5227aabf660f0a784068ff2bb162acd67e63", "stage6_remote_verified": true}`
- push_status 各阶段：
  - Stage0_historical_config_audit_and_joint_design: commit=02a7ef646d904c10eb84cd502d90ac090b46c96e (https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/commit/02a7ef646d904c10eb84cd502d90ac090b46c96e), remote_verified=True, time=2026-12-30 12:20:17
  - Stage1_code_validation_and_smoke: commit=96f1f0ee22abe934d78c463e579d739a04ba716c (https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/commit/96f1f0ee22abe934d78c463e579d739a04ba716c), remote_verified=True, time=2026-12-30 12:21:06
  - Stage2_training_start_configs_and_manifest: commit=1d8f2cbfad1f1b60f15e70fd443347167af8ffee (https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/commit/1d8f2cbfad1f1b60f15e70fd443347167af8ffee), remote_verified=True, time=2026-12-30 12:23:10
  - Stage2b_all_six_launch_records: commit=b5c7a2ba8dc889532221d6af774d701c7a825348 (https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/commit/b5c7a2ba8dc889532221d6af774d701c7a825348), remote_verified=True, time=2026-12-30 12:25:52
  - Stage3_stage_ep1500: commit=245d50c3e744b47e60bde76b313155caca183c8f (https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/commit/245d50c3e744b47e60bde76b313155caca183c8f), remote_verified=True, time=2026-12-30 14:00:57
  - Stage3_stage_ep3000: commit=374a14f9fc1089035d89f1847e881f95fb3413c4 (https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/commit/374a14f9fc1089035d89f1847e881f95fb3413c4), remote_verified=True, time=2026-12-30 15:41:16
  - Stage4_final_training_diagnostics_and_counterfactual: commit=1a94467f8807bc3eab09ff3be2fe06a3539b9248 (https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/commit/1a94467f8807bc3eab09ff3be2fe06a3539b9248), remote_verified=True, time=2026-12-30 17:16:51
  - Stage4_training_complete_results_export: commit=bef20c2e999ced9dfa53328c4b68988af76a4bfa (https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/commit/bef20c2e999ced9dfa53328c4b68988af76a4bfa), remote_verified=True, time=2026-12-30 17:00:55
  - Stage5_final_figures_report_acceptance: commit=5045419a93173f19440e4236c522a529e368c32a (https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/commit/5045419a93173f19440e4236c522a529e368c32a), remote_verified=True, time=2026-12-30 17:17:43
  - Stage5b_remote_verification_record: commit=2c87dd5a550567e98fc64ccd9a515dd11ee26a69 (https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/commit/2c87dd5a550567e98fc64ccd9a515dd11ee26a69), remote_verified=True, time=2026-12-30 17:18:53
  - Stage6_remote_verification_and_service_cleanup_record: commit=c6ed5227aabf660f0a784068ff2bb162acd67e63 (https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/commit/c6ed5227aabf660f0a784068ff2bb162acd67e63), remote_verified=True, time=2026-12-30 17:20:04

## 十二、Stage6 服务清理记录

- Cleanup time: 2026-12-30 17:01:43；own services terminated: 6；tmux killed: False；remaining own processes: 0；remaining own GPU processes: 0；cron report removed: True。
- 仅停止/清理本实验专属服务与定时任务；日志与checkpoint全部保留；未影响其他用户或实验；未启动下一阶段或额外闭环测试。

