# K12-Joint-C 最终实验报告 — 网络深度消融（Joint MEC Association, Transmit Power and Bandwidth Optimization）

- **运行状态**：三个新增训练任务均已完成 6000/6000（PPO-3x256、DDPG-2x256、TD3-2x256；新增记录 18000/18000，100%），无活跃训练进程；本实验专属 ops 调度进程已停止，无活跃本实验服务；无下一阶段自动任务。
- **进度**：训练 18000/18000（100%）；六组分析、8 组图、最终报告、验收 100%；GitHub 远端验证：True（当前记录阶段 `Stage5c_final_verification_refresh`，commit `311606d6ac772bca76ad33941460b3851e05edb7`）。
- **ETA**：已全部交付，无后续自动任务。
- **生成时间**：2026-12-31 09:33:56（北京时间）
- **实验性质**：单随机种子（42）网络深度消融；训练记录基础统计，**不是闭环测试结果**；未做完整反事实/确定性离线策略诊断；不得作为统计显著性结论。
- **GitHub**：仓库 `JLU-MCNS-MEC/Citynav-mec-rl`，分支 `exp/citynav-mec-fixed50m-topdown`；[最终报告](https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/311606d6ac772bca76ad33941460b3851e05edb7/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/K12_JOINT_C_FINAL_REPORT.md)，[图片目录](https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/311606d6ac772bca76ad33941460b3851e05edb7/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/plots)，[源数据目录](https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/311606d6ac772bca76ad33941460b3851e05edb7/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/data)，[绘图源CSV/脚本](https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/311606d6ac772bca76ad33941460b3851e05edb7/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/plots/source)，[验收与清单](https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/311606d6ac772bca76ad33941460b3851e05edb7/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/final_status)。
- **最终提交 SHA（本次交付记录）**：`311606d6ac772bca76ad33941460b3851e05edb7`（阶段 `Stage5c_final_verification_refresh`；各阶段 SHA 见 `final_status/GITHUB_VERIFY.json` 与下文）。
- **服务器 checkpoint/日志路径**：`/data/citynav_mec/runs/p9_k/k12_joint_c/`；`/data/citynav_mec/logs/p9_k/k12_joint_c/`；大文件 `.pt` 保留服务器，路径/大小/SHA256 见 `final_status/checkpoint_manifest.csv/json`。

## 一、先总结论（19 个问题逐项回答）

**Q1. PPO 改为 3×256 后训练效果是否改善？** 总体未改善，最后 500 轮略差：Reward 0.7524 vs 历史 2×256 0.7532（Δ -0.0008），Reward std 0.0656 vs 0.0681，SR 45.6% vs 50.2%（Δ -4.6 pp），成功任务单步时延 84.98 vs 86.14 ms（Δ -1.16 ms，略有改善），SLE_train 0.3688 vs 0.4047（Δ -0.0359）；Ep5001–6000（1000任务）Reward 0.7541 vs 0.7530、SR 47.3% vs 51.0%、SLE 0.3832 vs 0.4093。故仅时延略降，Reward/SR/SLE 均未超过历史 2×256。

**Q2. PPO 最终奖励能否超过历史 DDPG 和 TD3？** 不能。Ep5501–6000 原始 episode_reward 均值：PPO-3×256 0.7524，低于历史 DDPG-3×256 0.7866、历史 TD3-3×256 0.7750，也低于 PPO-2×256 0.7532；六组中排第 6（PPO-3×256）, Ep5001–6000 亦为 0.7541 vs DDPG-3×256 0.7883、TD3-3×256 0.7715。

**Q3. PPO 是否保持较高 SR 并降低成功任务时延？** 未保持 SR：45.6% vs 50.2%（-4.6 pp；Ep5001–6000 47.3% vs 51.0%）；成功任务单步时延略降：84.98 vs 86.14 ms（-1.16 ms，-1.35%；Ep5001–6000 84.42 vs 87.76 ms，-3.34 ms）。相对 DDPG/TD3，PPO 时延仍明显偏高。

**Q4. PPO 训练 SLE 是否提高？** 未提高，下降：0.4047→0.3688（最后 500 轮）；Ep5001–6000 0.4093→0.3832。SR 下降的影响大于时延小幅改善。PPO-3×256 六组中 SLE 仅高于 TD3 两组。

**Q5. 网络加深是否使 PPO 更依赖最大通信资源？** 否，反而降低：JointSat95 11.05%→1.15%，PowerSat95 36.41%→10.60%，BandwidthSat95 23.50%→32.24%（略升），Mean Power 0.1742→0.1520 W，Mean Bandwidth 9.043→9.091 MHz（基本持平）；功率/带宽/联合“恰达上限”频率（power_exact_max / bandwidth_exact_max / joint_exact_max）两组均约 0（PPO-2×256 功率 0%、带宽 0.01%、联合 0%；PPO-3×256 功率 0.01%、带宽 0%、联合 0%）。

**Q6. DDPG 减少至 2×256 后是否出现明显退化？** 无明显退化，最后 500 轮略优：Reward 0.7905 vs 0.7866（+0.0040），SR 51.8% vs 51.2%（+0.6 pp），成功任务单步时延 70.79 vs 71.38 ms（-0.59 ms），SLE 0.4355 vs 0.4298（+0.0057）；Ep5001–6000 Reward 0.7947 vs 0.7883、SLE 0.4437 vs 0.4160。非有限值记录 0、无 NaN/Inf、梯度正常；未出现策略坍塌。但 5000 轮后回落仍存在：best500−last500 差 0.0084 vs 0.0078，last500−prev500 -0.0084 vs -0.0034，最后 1000 轮 M200 趋势斜率 -1.6e-5 vs -1.3e-5（略更下行），回落未改善。

**Q7. DDPG 资源饱和率是否降低？** 否，反而升高：JointSat95 70.38%→83.48%（+13.10 pp），PowerSat95 73.79%→83.78%（+9.99 pp），BandwidthSat95 89.90%→95.19%（+5.29 pp），联合恰达上限频率 42.17%→74.80%，Mean Power 0.1728→0.1822 W，Mean Bandwidth 9.647→9.812 MHz。浅层 DDPG 更强依赖通信资源上限。

**Q8. TD3 减少网络深度是否改善 SR 偏低问题？** 未改善：最后 500 轮 SR 42.4%→40.0%（-2.4 pp）；Ep5001–6000 SR 40.4%→40.9%（+0.5 pp，基本持平）。虽然 Reward 0.7750→0.7840（+0.0089）、时延 73.87→67.27 ms（-6.60 ms）改善，但 SLE 0.3535→0.3395（-0.0141，因 SR 下降）。SR 偏低问题仍在。

**Q9. TD3 是否减少 MEC 节点集中？** 是。最后 500 轮 mean_max_node_share 0.734→0.653（-0.081）；全程最大节点份额 0.257→0.208，节点选择熵（归一化）0.874→0.900；动作熵 0.284→0.358，专家分布熵 0.308→0.451（专家分布更均衡：medium 0.390→0.248、ts 0.313→0.249、small 0.084→0.240 等）。无策略坍塌：非有限记录 0，grad_q max 0.582→0.380，Reward 上升且最后窗口 gap 仅 0.0028。

**Q10. 哪种网络深度更有利于 PPO？** 在本单种子训练结果下 **2×256 更有利**：Reward 0.7532>0.7524、SR 50.2%>45.6%、SLE 0.4047>0.3688、末段更稳（best500−last500 gap 0.0000 vs 0.0083；M200 std 0.0032 vs 0.0042）；3×256 仅在时延（84.98 vs 86.14 ms）和更低的资源饱和（JointSat95 1.15% vs 11.05%）上占优，但代价是 +59.5% 在线参数与 +59.7% 前向 MACs/FLOPs。建议保留 2×256。

**Q11. 哪种网络深度更有利于 DDPG？** 两者接近；**2×256 综合更优**：最后 500 轮 Reward 0.7905>0.7866、SR 51.8%>51.2%、时延 70.79<71.38 ms、SLE 0.4355>0.4298，且参数/前向计算降低约 37.4–37.5%；但资源联合饱和率升至 83.48%（3×256 为 70.38%）且末段回落未改善，后续需关注资源约束。若以效率+最终奖励/SLE 为准则选 2×256。

**Q12. 哪种网络深度更有利于 TD3？** **2×256 更有利（除 SR 外）**：Reward 0.7840>0.7750（+0.0089），成功任务时延 67.27<73.87 ms（-6.60 ms），节点/动作/专家集中度更低，JointSat95 75.39%<82.13%，参数/计算减少约 37.4–37.5%，末段 gap 0.0028 vs 0.0000 且 M200 std 0.0032<0.0053；但 SR 最后 500 轮 -2.4 pp（Ep5001–6000 +0.5 pp）且 SLE -0.0141。SR 问题未被网络深度解决；建议采用 2×256 并在后续单独针对 SR 改进。

**Q13. 统一 2×256 下三种算法综合表现如何？** 组成为 PPO-2×256（历史）、DDPG-2×256（新增）、TD3-2×256（新增）。最后 500 轮：Reward 排名 DDPG-2×256 0.7905 > TD3-2×256 0.7840 > PPO-2×256 0.7532；SR DDPG 51.8% > PPO 50.2% > TD3 40.0%；成功任务时延 TD3 67.27 < DDPG 70.79 < PPO 86.14 ms；SLE DDPG 0.4355 > PPO 0.4047 > TD3 0.3395；JointSat95 DDPG 83.48% > TD3 75.39% > PPO 11.05%。综合看 DDPG-2×256 训练奖励/SLE/SR 最好但资源最饱和；TD3-2×256 时延最好、Reward 次高但 SR 最低；PPO-2×256 奖励/SLE 最低但资源最温和（11.05%）、动作熵最高（0.476）、SR 居中。

**Q14. 统一 3×256 下三种算法综合表现如何？** 组成为 PPO-3×256（新增）、DDPG-3×256（历史）、TD3-3×256（历史）。最后 500 轮：Reward DDPG-3×256 0.7866 > TD3-3×256 0.7750 > PPO-3×256 0.7524；SR DDPG 51.2% > PPO 45.6% > TD3 42.4%；成功任务时延 DDPG 71.38 < TD3 73.87 < PPO 84.98 ms；SLE DDPG 0.4298 > PPO 0.3688 > TD3 0.3535；JointSat95 TD3 82.13% > DDPG 70.38% > PPO 1.15%。综合 DDPG-3×256 最强且较均衡；TD3-3×256 居中但资源饱和最高、SLE 最低；PPO-3×256 奖励/SR/SLE 最低但资源使用最保守。

**Q15. 哪种配置具有最高的训练奖励及训练 SLE？** **DDPG-2×256**：最后 500 轮 Reward 0.7905 为六组最高，SLE_train 0.4355 为六组最高，SR 51.8% 亦为六组最高；Ep5001–6000 Reward 0.7947、SLE 0.4437 同样六组最高（第二名 DDPG-3×256：0.7866 / 0.4298）。

**Q16. 哪种配置具有最稳定的奖励收敛表现？** 综合末段无回落与低波动，**PPO-2×256 最稳，TD3-2×256 紧随**：PPO-2×256 best500 正是最后 500 轮（gap 0.0000，last500−prev500 +0.0004），最后 1000 轮 M200 std 0.0032、趋势斜率 -6e-6；TD3-2×256 gap 0.0028、std 0.0032、斜率 -3e-6、最后 1000 轮 M200 仍略升/基本平台；PPO-3×256 gap 0.0083/std 0.0042、DDPG-2×256 gap 0.0084/std 0.0052、DDPG-3×256 gap 0.0078/std 0.0070、TD3-3×256 gap 0.0000 但 std 0.0053 且最后仍在上升（斜率 +7e-6）。若同时要求较高最终奖励与稳定，TD3-2×256 是更实用的选择。

**Q17. 网络深度增加带来的参数量和计算复杂度是否值得？** PPO 加深：在线/训练总参数 110,607→176,399（+65,792，+59.48%）；部署决策参数 110,350→176,142（+59.62%）；部署前向 MACs 109,824→175,360（+59.67%）、FLOPs 219,648→350,720；但最后 500 轮 Reward -0.0008、SR -4.6 pp、SLE -0.0359，仅时延 -1.16 ms 与资源饱和降低，**本实验目标下不值得**。反向 DDPG/TD3 减至 2×256：训练总参数分别 703,002→439,834、1,054,748→659,996（均 -37.43%）；部署参数 175,628→109,836（-37.46%）；部署 MACs 174,848→109,312（-37.48%）、FLOPs 349,696→218,624；性能不降甚至略升（DDPG Reward +0.0040/SLE +0.0057；TD3 Reward +0.0089/时延 -6.60 ms、集中度下降），**减深值得**（TD3 SR 例外需另行改进）。

**Q18. 后续三个算法分别应采用什么网络结构？** PPO：**2×256**；DDPG：**2×256**（配合资源饱和治理）；TD3：**2×256**（并单独针对 SR 改进；若 SR 是唯一硬指标且可接受更高资源饱和/更慢时延，才考虑 3×256 的 +2.4 pp 末500 SR，但 Ep5001–6000 SR 两者仅差 0.5 pp）。

**Q19. 后续更建议选择 PPO 还是 DDPG 作为改进基础？** 若只能二选一，更建议以 **PPO-2×256** 作为后续改进基础：其最后 500 轮 Reward 0.7532 仅比 DDPG-2×256 的 0.7905 低约 4.7%，SR 50.2% 接近 DDPG 的 51.8%，但 JointSat95 仅 11.05%（DDPG-2×256 为 83.48%）、Power/Bandwidth 饱和显著更低，动作熵 0.476（六组第二、统一 2×256 最高）、专家熵 0.598（六组第二、统一 2×256 最高）、末段最稳定，面向资源受限/泛化改进空间更大、风险更可控。若任务明确允许功率/带宽长期贴近上限且只追求训练 Reward/SLE，则 DDPG-2×256 是数值最强基线（0.7905/0.4355），但其高奖励伴随 PowerSat95 83.78%、BandwidthSat95 95.19%、联合恰达上限频率 74.80%，资源依赖与单一资源上限风险明显。

---

## 二、六组最终结果与排名（完整 6000 episode）

正式最终排名统一采用 **Ep5501–6000 原始 episode_reward 算术平均**；SR 统计全部任务，时延仅统计成功任务；SLE_train = SR(0–1) × (1 − 0.9 × L_success/400)。历史组为 K12-A Ep1–4000 + K12-B 完整状态续训 Ep4001–6000 合并 6000；新增组为 K12-C 从 0 连续 6000。

### 2.1 Ep5501–6000 最后 500 轮（正式最终排名表）

| 组别 | 深度 | 来源 | Reward mean | Reward std | SR% | L_success(ms) | L_cum_success(ms) | SLE_train | Mean P(W) | Mean B(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | MaxNodeShare | ActionEntropy |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DDPG-2x256 | 2×256 | K12-C 新增 | 0.7905 | 0.0647 | 51.80 | 70.79 | 3487.97 | 0.4355 | 0.1822 | 9.812 | 83.78% | 95.19% | 83.48% | 0.664 | 0.363 |
| DDPG-3x256 | 3×256 | 历史 K12-A+B 合并 | 0.7866 | 0.0655 | 51.20 | 71.38 | 3322.81 | 0.4298 | 0.1728 | 9.647 | 73.79% | 89.90% | 70.38% | 0.652 | 0.376 |
| TD3-2x256 | 2×256 | K12-C 新增 | 0.7840 | 0.0623 | 40.00 | 67.27 | 2410.38 | 0.3395 | 0.1765 | 9.824 | 75.71% | 95.52% | 75.39% | 0.653 | 0.358 |
| TD3-3x256 | 3×256 | 历史 K12-A+B 合并 | 0.7750 | 0.0647 | 42.40 | 73.87 | 2741.05 | 0.3535 | 0.1830 | 9.773 | 82.75% | 94.68% | 82.13% | 0.734 | 0.284 |
| PPO-2x256 | 2×256 | 历史 K12-A+B 合并 | 0.7532 | 0.0681 | 50.20 | 86.14 | 3951.80 | 0.4047 | 0.1742 | 9.043 | 36.41% | 23.50% | 11.05% | 0.603 | 0.476 |
| PPO-3x256 | 3×256 | K12-C 新增 | 0.7524 | 0.0656 | 45.60 | 84.98 | 3831.72 | 0.3688 | 0.1520 | 9.091 | 10.60% | 32.24% | 1.15% | 0.577 | 0.490 |

**排名（Ep5501–6000）**
- Reward: DDPG-2x256 0.7905 > DDPG-3x256 0.7866 > TD3-2x256 0.7840 > TD3-3x256 0.7750 > PPO-2x256 0.7532 > PPO-3x256 0.7524
- SR%: DDPG-2x256 51.80 > DDPG-3x256 51.20 > PPO-2x256 50.20 > PPO-3x256 45.60 > TD3-3x256 42.40 > TD3-2x256 40.00
- 成功任务单步时延 L(ms): TD3-2x256 67.27 < DDPG-2x256 70.79 < DDPG-3x256 71.38 < TD3-3x256 73.87 < PPO-3x256 84.98 < PPO-2x256 86.14（越小越优）
- 训练 SLE: DDPG-2x256 0.4355 > DDPG-3x256 0.4298 > PPO-2x256 0.4047 > PPO-3x256 0.3688 > TD3-3x256 0.3535 > TD3-2x256 0.3395

### 2.2 Ep5001–6000 完整 1000 任务统计（额外统计）

| 组别 | Reward mean | Reward std | SR% | L_success(ms) | SLE_train | Mean P(W) | Mean B(MHz) | JointSat95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DDPG-2x256 | 0.7947 | 0.0615 | 52.70 | 70.25 | 0.4437 | 0.1888 | 9.816 | 88.71% |
| DDPG-3x256 | 0.7883 | 0.0634 | 49.50 | 70.93 | 0.4160 | 0.1777 | 9.732 | 76.68% |
| TD3-2x256 | 0.7851 | 0.0605 | 40.90 | 68.02 | 0.3464 | 0.1765 | 9.808 | 74.81% |
| TD3-3x256 | 0.7715 | 0.0628 | 40.40 | 75.28 | 0.3356 | 0.1827 | 9.757 | 81.41% |
| PPO-2x256 | 0.7530 | 0.0660 | 51.00 | 87.76 | 0.4093 | 0.1711 | 9.046 | 9.71% |
| PPO-3x256 | 0.7541 | 0.0667 | 47.30 | 84.42 | 0.3832 | 0.1522 | 9.041 | 1.27% |

### 2.3 12 个 500-episode 窗口（Reward mean / SR% / L_success ms / JointSat95%）

| 组别 | 1-500 | 501-1000 | 1001-1500 | 1501-2000 | 2001-2500 | 2501-3000 | 3001-3500 | 3501-4000 | 4001-4500 | 4501-5000 | 5001-5500 | 5501-6000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-2x256 | 0.602 / 48.2 / 151.8 / 1.5% | 0.661 / 55.8 / 129.2 / 2.4% | 0.686 / 54.0 / 117.5 / 3.7% | 0.703 / 52.4 / 106.8 / 6.7% | 0.724 / 56.2 / 101.9 / 8.0% | 0.724 / 51.6 / 100.5 / 6.7% | 0.732 / 50.4 / 95.2 / 5.2% | 0.734 / 52.0 / 95.9 / 6.2% | 0.741 / 49.4 / 92.2 / 7.0% | 0.750 / 53.8 / 88.0 / 6.5% | 0.753 / 51.8 / 89.3 / 8.4% | 0.753 / 50.2 / 86.1 / 11.1% |
| PPO-3x256 | 0.599 / 45.8 / 151.9 / 1.1% | 0.662 / 51.0 / 125.8 / 1.9% | 0.678 / 51.2 / 119.3 / 2.9% | 0.695 / 53.2 / 110.8 / 4.0% | 0.701 / 52.6 / 109.6 / 4.9% | 0.703 / 49.8 / 108.0 / 4.6% | 0.717 / 48.2 / 99.8 / 4.8% | 0.733 / 48.2 / 94.3 / 3.5% | 0.743 / 45.8 / 89.3 / 3.4% | 0.761 / 54.0 / 84.5 / 1.9% | 0.756 / 49.0 / 83.9 / 1.4% | 0.752 / 45.6 / 85.0 / 1.2% |
| DDPG-3x256 | 0.594 / 50.0 / 156.1 / 2.6% | 0.619 / 51.4 / 145.1 / 12.8% | 0.652 / 53.4 / 131.4 / 28.8% | 0.676 / 50.0 / 117.9 / 42.2% | 0.705 / 56.6 / 110.0 / 53.5% | 0.720 / 51.6 / 102.3 / 64.7% | 0.741 / 52.0 / 91.6 / 69.2% | 0.761 / 54.0 / 86.1 / 63.3% | 0.770 / 50.0 / 80.2 / 79.1% | 0.794 / 53.6 / 70.7 / 77.6% | 0.790 / 47.8 / 70.4 / 83.0% | 0.787 / 51.2 / 71.4 / 70.4% |
| DDPG-2x256 | 0.592 / 46.2 / 156.1 / 3.9% | 0.623 / 50.4 / 144.4 / 15.4% | 0.648 / 52.6 / 133.7 / 21.6% | 0.662 / 51.8 / 126.4 / 31.3% | 0.686 / 50.6 / 114.1 / 44.6% | 0.724 / 50.2 / 99.8 / 63.3% | 0.751 / 53.2 / 89.2 / 76.6% | 0.771 / 54.0 / 81.8 / 87.6% | 0.781 / 49.2 / 74.8 / 93.3% | 0.791 / 54.4 / 72.4 / 86.6% | 0.799 / 53.6 / 69.7 / 93.9% | 0.791 / 51.8 / 70.8 / 83.5% |
| TD3-3x256 | 0.595 / 48.6 / 156.3 / 3.4% | 0.607 / 50.0 / 149.1 / 5.9% | 0.631 / 48.8 / 139.0 / 14.8% | 0.656 / 47.0 / 127.3 / 22.5% | 0.683 / 44.6 / 115.2 / 32.2% | 0.699 / 41.8 / 105.8 / 44.4% | 0.730 / 39.6 / 92.1 / 51.9% | 0.752 / 39.8 / 83.8 / 68.1% | 0.758 / 35.4 / 75.9 / 75.0% | 0.772 / 39.6 / 73.2 / 80.3% | 0.768 / 38.4 / 76.8 / 80.7% | 0.775 / 42.4 / 73.9 / 82.1% |
| TD3-2x256 | 0.589 / 47.8 / 159.7 / 0.6% | 0.611 / 49.6 / 148.7 / 2.0% | 0.627 / 47.4 / 142.8 / 6.1% | 0.644 / 43.8 / 134.2 / 14.7% | 0.676 / 46.0 / 119.4 / 20.2% | 0.703 / 42.2 / 107.5 / 33.9% | 0.737 / 45.4 / 92.2 / 39.8% | 0.755 / 37.4 / 80.7 / 55.3% | 0.772 / 38.4 / 72.8 / 66.8% | 0.787 / 41.6 / 66.1 / 77.9% | 0.786 / 41.8 / 68.7 / 74.2% | 0.784 / 40.0 / 67.3 / 75.4% |

注：窗口明细完整 CSV 见 `data/all_six_windows_500.csv`；M100/M150/M200 由原始 episode 直接滑动计算，无二次平滑。

## 三、三组逐算法深度对照（历史 vs 新增，Ep5501–6000）

| 算法 | 历史→新增 | Reward 历史 | Reward 新增 | ΔReward | SR 历史 | SR 新增 | ΔSR(pp) | L 历史(ms) | L 新增(ms) | ΔL(ms) | SLE 历史 | SLE 新增 | ΔSLE | JointSat 历史 | JointSat 新增 | ΔJointSat(pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO | PPO-2x256 → PPO-3x256 | 0.7532 | 0.7524 | -0.0008 | 50.20 | 45.60 | -4.60 | 86.14 | 84.98 | -1.16 | 0.4047 | 0.3688 | -0.0359 | 11.05% | 1.15% | -9.90 |
| DDPG | DDPG-3x256 → DDPG-2x256 | 0.7866 | 0.7905 | +0.0040 | 51.20 | 51.80 | +0.60 | 71.38 | 70.79 | -0.59 | 0.4298 | 0.4355 | +0.0057 | 70.38% | 83.48% | +13.10 |
| TD3 | TD3-3x256 → TD3-2x256 | 0.7750 | 0.7840 | +0.0089 | 42.40 | 40.00 | -2.40 | 73.87 | 67.27 | -6.60 | 0.3535 | 0.3395 | -0.0141 | 82.13% | 75.39% | -6.74 |

完整 12 项指标及 Ep5001–6000 对照见 `data/depth_pair_last500_comparison.csv`。

## 四、统一网络深度比较

### 统一全部 2×256

| 排名(Reward) | 组别 | Reward | SR% | L_success(ms) | SLE_train | Mean P(W) | Mean B(MHz) | JointSat95 | MaxNodeShare | ActionEntropy |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | DDPG-2x256 | 0.7905 | 51.80 | 70.79 | 0.4355 | 0.1822 | 9.812 | 83.48% | 0.664 | 0.363 |
| 2 | TD3-2x256 | 0.7840 | 40.00 | 67.27 | 0.3395 | 0.1765 | 9.824 | 75.39% | 0.653 | 0.358 |
| 3 | PPO-2x256 | 0.7532 | 50.20 | 86.14 | 0.4047 | 0.1742 | 9.043 | 11.05% | 0.603 | 0.476 |

### 统一全部 3×256

| 排名(Reward) | 组别 | Reward | SR% | L_success(ms) | SLE_train | Mean P(W) | Mean B(MHz) | JointSat95 | MaxNodeShare | ActionEntropy |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | DDPG-3x256 | 0.7866 | 51.20 | 71.38 | 0.4298 | 0.1728 | 9.647 | 70.38% | 0.652 | 0.376 |
| 2 | TD3-3x256 | 0.7750 | 42.40 | 73.87 | 0.3535 | 0.1830 | 9.773 | 82.13% | 0.734 | 0.284 |
| 3 | PPO-3x256 | 0.7524 | 45.60 | 84.98 | 0.3688 | 0.1520 | 9.091 | 1.15% | 0.577 | 0.490 |

## 五、通信资源使用变化

| 组别 | Mean P(W) | Mean B(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | Power exactly max | Bandwidth exactly max | Joint exactly max | Resource constraint active ratio | Projection flag ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-2x256 | 0.1742 | 9.043 | 36.41% | 23.50% | 11.05% | 0.00% | 0.01% | 0.00% | 0.2826 | 0.2826 |
| PPO-3x256 | 0.1520 | 9.091 | 10.60% | 32.24% | 1.15% | 0.01% | 0.00% | 0.00% | 0.2297 | 0.2297 |
| DDPG-3x256 | 0.1728 | 9.647 | 73.79% | 89.90% | 70.38% | 47.52% | 72.87% | 42.17% | 0.1231 | 0.0454 |
| DDPG-2x256 | 0.1822 | 9.812 | 83.78% | 95.19% | 83.48% | 74.80% | 94.87% | 74.80% | 0.1123 | 0.0357 |
| TD3-3x256 | 0.1830 | 9.773 | 82.75% | 94.68% | 82.13% | 66.16% | 92.93% | 65.69% | 0.1668 | 0.0285 |
| TD3-2x256 | 0.1765 | 9.824 | 75.71% | 95.52% | 75.39% | 44.98% | 90.11% | 43.61% | 0.1086 | 0.0270 |

要点：PPO 加深后资源使用更保守（功率饱和由 36.41% 降至 10.60%，JointSat95 11.05%→1.15%）；DDPG 减至 2×256 后资源饱和反而上升（JointSat95 +13.10 pp，联合恰达上限 42.17%→74.80%）；TD3 减至 2×256 后资源饱和下降（JointSat95 82.13%→75.39%，功率恰达上限 66.16%→44.98%），但带宽饱和仍约 95%，整体仍偏高。PPO 两组资源依赖显著低于 DDPG/TD3。

## 六、训练稳定性及策略退化诊断

| 组别 | Best500 窗口 | Best500 Reward | Best−Last500 Reward gap | Last500−Prev500 Reward | Last1000 M200 std | Last1000 M200 走势斜率/ep | 全程最大节点份额 | 节点熵(归一化) | 最后500 MaxNodeShare | 最后500 ActionEntropy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-2x256 | 5501-6000 | 0.7532 | 0.0000 | +0.0004 | 0.0032 | -6.46e-06 | 0.280 | 0.847 | 0.603 | 0.476 |
| PPO-3x256 | 4501-5000 | 0.7607 | 0.0083 | -0.0034 | 0.0042 | -9.68e-06 | 0.245 | 0.873 | 0.577 | 0.490 |
| DDPG-3x256 | 4501-5000 | 0.7944 | 0.0078 | -0.0034 | 0.0070 | -1.30e-05 | 0.251 | 0.896 | 0.652 | 0.376 |
| DDPG-2x256 | 5001-5500 | 0.7989 | 0.0084 | -0.0084 | 0.0052 | -1.60e-05 | 0.203 | 0.919 | 0.664 | 0.363 |
| TD3-3x256 | 5501-6000 | 0.7750 | 0.0000 | +0.0070 | 0.0053 | 6.63e-06 | 0.257 | 0.874 | 0.734 | 0.284 |
| TD3-2x256 | 4501-5000 | 0.7868 | 0.0028 | -0.0022 | 0.0032 | -2.66e-06 | 0.208 | 0.900 | 0.653 | 0.358 |

### 6.1 专家选择分布（全程均值份额）与动作/节点集中度

| 组别 | small | medium | ts | tm | large | 最后500 专家熵 | 最后500 节点熵 | 最后500 MaxNodeShare | 最后500 ActionEntropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-2x256 | 0.113 | 0.305 | 0.327 | 0.153 | 0.103 | 0.598 | 0.476 | 0.603 | 0.476 |
| PPO-3x256 | 0.259 | 0.207 | 0.254 | 0.194 | 0.086 | 0.637 | 0.490 | 0.577 | 0.490 |
| DDPG-3x256 | 0.233 | 0.256 | 0.287 | 0.128 | 0.096 | 0.477 | 0.376 | 0.652 | 0.376 |
| DDPG-2x256 | 0.239 | 0.219 | 0.266 | 0.205 | 0.072 | 0.456 | 0.363 | 0.664 | 0.363 |
| TD3-3x256 | 0.084 | 0.390 | 0.313 | 0.134 | 0.079 | 0.308 | 0.284 | 0.734 | 0.284 |
| TD3-2x256 | 0.240 | 0.248 | 0.249 | 0.184 | 0.079 | 0.451 | 0.358 | 0.653 | 0.358 |

### 6.2 Loss / 梯度 / 非有限值检查

| 组别 | loss_pi mean/maxabs | loss_q mean/maxabs | loss_v mean/maxabs | grad_pi maxabs | grad_q maxabs | 非有限记录数 |
|---|---:|---:|---:|---:|---:|---:|
| PPO-2x256 | -0.0176/0.414 | — | 0.0025/0.042 | 5.852 | — | 0 |
| PPO-3x256 | -0.0074/0.275 | — | 0.0028/0.050 | 7.623 | — | 0 |
| DDPG-3x256 | -0.9155/1.059 | 0.0002/0.019 | — | 0.035 | 0.238 | 0 |
| DDPG-2x256 | -0.9224/1.081 | 0.0002/0.020 | — | 0.048 | 0.252 | 0 |
| TD3-3x256 | -0.7260/0.878 | 0.0013/0.048 | — | 0.066 | 0.582 | 0 |
| TD3-2x256 | -0.7363/0.876 | 0.0012/0.041 | — | 0.036 | 0.380 | 0 |

解读：六组均无 NaN/Inf 或非有限记录；PPO 因共享 trunk 的 loss/梯度定义与 DDPG/TD3 不同，grad_pi max 5.85/7.62 但训练按 grad_clip=1.0 裁剪且 loss 有限；DDPG/TD3 loss 与梯度均在正常小量级。不能仅凭某窗口 Reward 回落判定策略坍塌：DDPG 两组末段有约 0.008 的峰后回落但仍保持高 Reward/SR/SLE，且无训练异常；TD3 SR 偏低是长期结构性现象（3×256 与 2×256 均约 40–42%），伴随 Reward 上升、时延下降与集中度改善，未见坍塌特征；PPO-3×256 末段轻微回落（gap 0.0083）且 SR/SLE 下滑，属于性能未提升/轻度退化信号，而非数值坍塌。

## 七、参数量与计算复杂度对比（审计实测）

| 算法 | 历史→新增隐藏层 | 在线/训练总参数 历史→新增（Δ%） | 部署决策参数 历史→新增（Δ%） | 部署 MACs 历史→新增（Δ%） | 部署 FLOPs 历史→新增 | 目标网络参数 历史→新增 |
|---|---|---|---|---|---|---|
| PPO | 256x256 → 256x256x256 | 110,607 → 176,399 (+59.48%) | 110,350 → 176,142 (+59.62%) | 109,824 → 175,360 (+59.67%) | 219,648 → 350,720 | 0 → 0 |
| DDPG | 256x256x256 → 256x256 | 703,002 → 439,834 (-37.43%) | 175,628 → 109,836 (-37.46%) | 174,848 → 109,312 (-37.48%) | 349,696 → 218,624 | 351,501 → 219,917 |
| TD3 | 256x256x256 → 256x256 | 1,054,748 → 659,996 (-37.43%) | 175,628 → 109,836 (-37.46%) | 174,848 → 109,312 (-37.48%) | 349,696 → 218,624 | 527,374 → 329,998 |

说明：PPO Actor/Critic 共享同一 trunk，在线/训练参数按共享 trunk 计一次，部署决策参数不含 value head；DDPG/TD3 的 Actor、Critic(s)、Target 网络全部同步采用新 hidden_dims；DDPG critic 输入保持 159+12=171，无新增 critic/损失函数/归一化/残差/注意力结构。

## 八、逐算法深入分析

### 8.1 PPO（2×256 历史 vs 3×256 新增）
- 训练轨迹：M100/M200 均从约 0.60 上升；最后 500 轮 Reward 0.7524 vs 0.7532，最高 500 轮窗口 PPO-3×256 为 4501–5000 的 0.7607（较末 500 轮回落 0.0083），PPO-2×256 末 500 轮即最高（0.7532，无回落）。Ep5001–6000 Reward/SN/SLE 同样未改善（0.7541 vs0.7530；47.3% vs51.0%；0.3832 vs0.4093）。
- 多指标：SR 45.60% vs 50.20%；成功任务单步时延 84.98 vs 86.14 ms；SLE 0.3688 vs 0.4047；动作熵 0.490 vs 0.476；专家熵 0.637 vs 0.598。
- 稳定性：PPO-3×256 M200 std 0.0042（2×256 为 0.0032）、末段趋势 -1.0e-5/ep（2×256 -6e-6/ep）、末500较前500 -0.0034（2×256 +0.0004）；非有限记录 0，无坍塌，但末段轻微退化。
- 资源：Mean P 0.1520 vs 0.1742 W，Mean B 9.091 vs 9.043 MHz，JointSat95 1.15% vs 11.05%；加深后功率/联合饱和更低，带宽饱和略高（32.24% vs23.50%），未表现出更强资源上限依赖。
- 参数/计算：在线/训练总参数 +65,792（+59.48%），部署 MACs +59.67%；未换来 Reward/SR/SLE 改善，需 ~60% 额外前向计算，不具性价比。

### 8.2 DDPG（3×256 历史 vs 2×256 新增）
- 训练轨迹：最后 500 轮 Reward 0.7905 vs 0.7866（+0.0040），Ep5001–6000 0.7947 vs 0.7883（+0.0064）；最后 500 轮为六组最高。最高 500 窗口：2×256 为 5001–5500 的 0.7989（best−last gap 0.0084），3×256 为 4501–5000 的 0.7944（gap 0.0078）；5000 轮后回落仍存在，2×256 未改善回落（最后1000 M200 斜率 -1.6e-5 vs -1.3e-5、std 0.0052 vs0.0070）。
- 多指标：SR 51.80% vs 51.20%；L_success 70.79 vs 71.38 ms；SLE 0.4355 vs 0.4298；动作熵 0.363 vs 0.376；专家熵 0.456 vs 0.477；全程最大节点份额 0.203 vs0.251、节点熵 0.919 vs0.896、最后500 MaxNodeShare 0.664 vs0.652；策略集中度整体略降、末500节点份额略升，动作熵略降，整体无坍塌。
- 资源：Mean P 0.1822 vs 0.1728 W，Mean B 9.812 vs 9.647 MHz，PowerSat95 83.78% vs 73.79%，BandwidthSat95 95.19% vs 89.90%，JointSat95 83.48% vs 70.38%；2×256 资源饱和反而全面升高（联合恰达上限 74.80% vs42.17%），高奖励更依赖资源上限。
- 参数/计算：训练总参数 703,002→439,834（-37.43%），部署 MACs 174,848→109,312（-37.48%）；性能略升、效率显著提升，但资源饱和升高是风险。

### 8.3 TD3（3×256 历史 vs 2×256 新增）
- 训练轨迹：最后 500 轮 Reward 0.7840 vs 0.7750（+0.0089），Ep5001–6000 0.7851 vs 0.7715；最高 500 窗口 2×256 为 4501–5000 的 0.7868（gap 0.0028），3×256 为末 500 轮的 0.7750（gap 0.0000，仍在上升）；2×256 末段更接近平台且波动更低（std 0.0032 vs0.0053）。
- 多指标：SR 40.00% vs 42.40%（末500 -2.4 pp；Ep5001–6000 40.9% vs40.4%）；L_success 67.27 vs 73.87 ms（-6.60 ms）；SLE 0.3395 vs 0.3535；动作熵 0.358 vs 0.284；专家熵 0.451 vs 0.308；节点熵 0.900 vs0.874，最后500 MaxNodeShare 0.653 vs0.734，全程最大节点份额 0.208 vs0.257；MEC 节点集中与专家集中均明显缓解。
- 资源：Mean P 0.1765 vs 0.1830 W，Mean B 9.824 vs 9.773 MHz，PowerSat95 75.71% vs 82.75%，BandwidthSat95 95.52% vs 94.68%，JointSat95 75.39% vs 82.13%；功率与联合饱和下降，带宽饱和仍 95.52% 高位。
- 稳定性与坍塌：非有限记录 0，grad_q max 0.380 vs0.582 更低，Reward/时延/集中度改善，无策略坍塌；但 SR 低位（40% 左右）是两种深度共有的结构性问题，SLE 因 SR 下降而降低。
- 参数/计算：训练总参数 1,054,748→659,996（-37.43%），部署 MACs 174,848→109,312（-37.48%）；奖励/时延/集中度/资源依赖/效率均改善，但 SR 未解决。

## 九、历史对照来源、配置核查与差异说明

- 历史组 PPO-2×256、DDPG-3×256、TD3-3×256 均来自 **K12-Joint-A Ep1–4000 + K12-Joint-B 完整状态续训 Ep4001–6000** 合并的 6000 条记录（B 的 PPO/DDPG/TD3 Continue6000 runs）。本次开始前审计确认：B 历史 Ep1–4000 前缀与 K12-A 源记录字节一致，续训有效配置 hidden_dims 与 K12-A 一致（PPO 2×256、DDPG/TD3 3×256），PPO LR 在 4000 轮后保持 1e-4 下限，DDPG/TD3 LR 固定、epsilon 在 4000 后固定 0.05，无重置；B post-train integrity audit 全通过。
- 本次新增组（PPO-3×256、DDPG-2×256、TD3-2×256）均为**从 Episode 0 独立随机初始化**连续训练 6000 轮，未加载任何历史权重、optimizer 或 replay；`fresh_origin.json` 与 `effective_config.json`（Route C、start_episode=0、fresh_episode0_seed42=true）记录在案。
- **差异 caveat**：历史组为“前 4000 轮 + 完整状态续训 2000 轮”，新增组为“从 0 连续 6000 轮”。历史续训是同一算法、同一隐藏层/超参数、同一任务序列、完整状态（模型/优化器/replay/RNG/episode 计数）续训，未发现配置变化；但严格意义上训练轨迹来源不同，报告所有比较均在此 caveat 下解释；三组历史结果全部保留，未按预期排名筛除。
- 配置一致性审计：除隐藏层数量（及相应参数形状/参数量）外，所有配置键与历史 K12-A 官方配置一致；`CONFIG_CONSISTENCY_AUDIT.md`、`ORIGINAL_VS_NEW_CONFIG.json`、`CONTROLLED_VARIABLES.csv`、`NETWORK_PARAMETER_COMPARISON.csv`、`NETWORK_ARCHITECTURE_AUDIT.md`、`GRADIENT_FLOW_AUDIT.json` 可追溯。
- 冻结项未变：159 维 K11-A 状态、10 MEC、5 冻结专家+2 预测器+视觉编码器+专家 SR 先验、部署/信道/路径损耗/400 ms 截止期/能量/可行性；联合动作 (m,P,B) 且 P∈[0.05,0.20]W、B∈[2,10]MHz（连续，无离散化、无平均预算/惩罚/额外启发式）；K10-A 奖励 G=0.1*S+0.9*(1-L/400)，gamma=1；共享 `train1000_tasks.json` 与 `episode_task_mapping_6000.csv`（SHA `651d9eab...` / `b514e4ed...`，1000 任务 × 6 轮，与 K12-A/B 完全一致）。

## 十、验证、审计与验收

- 训练前正确性验证：**16/16 PASS**（模块一致性、PPO/DDPG/TD3 实际层形状与输出、参数量、梯度流、PPO log-prob/ratio 恒等与真实更新、LR/epsilon 曲线、配置一致性、状态/动作/奖励不变、独立 smoke test 真实更新、smoke 奖励恒等、无 NaN/Inf、fresh origin 且正式目录未污染）。
- 训练后完整性/LR/奖励/历史追溯审计：**all_pass=True**；三算法各 6000 条连续无重复；PPO LR 5e-4→1e-4（4000 轮线性）后 1e-4、DDPG 固定 5e-5、TD3 固定 1e-4 全记录最大误差 0；DDPG/TD3 epsilon 1→0.05（4000 轮）后 0.05 逐条校验误差 0；K10-A 奖励恒等式最大绝对误差 6.66e-16；历史 B 三组历史文件 SHA256 与 B 最终审计一致（未被改写）。
- 最终验收清单：**21/21 通过**，status=`final_passed_remote_verified`（21 项对应用户验收清单：三算法各 6000、共新增 18000、从 0 初始化、新旧隐藏层配置、Actor/Critic/Target 实际深度、其他超参数不变、1000×6 映射、159 维状态、三变量联合动作、K10-A 奖励、无缺失重复、历史来源可追溯、资源统计完整、八组图片、CSV 及绘图代码、最终报告、未额外闭环测试、其他实验未受影响、GitHub 远端验证通过）。逐项明细见 `final_status/acceptance_checklist.json`。
- 范围限制：仅新增 PPO-3×256、DDPG-2×256、TD3-2×256 三个训练任务，各 6000 episode，共 18000 新增；未开展 SAC/DQN/DDQN 新训练、Dev-300、C1 checkpoint 筛选、Val-Seen/Val-Unseen/Test 闭环、固定最大资源训练、平均功率带宽约束/惩罚、新奖励函数、其他 PPO 改进结构、额外超参数搜索、完整反事实诊断、额外随机种子。所有结论为**单随机种子训练记录统计**，非闭环测试结果。

## 十一、交付物、图片与源数据链接

- 最终报告：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/311606d6ac772bca76ad33941460b3851e05edb7/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/K12_JOINT_C_FINAL_REPORT.md
- 图片目录：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/311606d6ac772bca76ad33941460b3851e05edb7/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/plots
  - Figure 1: `plots/fig1_depth_reward_m100_m200.png` / `.pdf`；源数据 `plots/source/fig1_depth_reward_m100_m200_source.csv`；脚本 `plots/source/fig1_depth_reward_m100_m200_source.py`；另含 full-range 自适应纵轴版本
  - Figure 2: `plots/fig2_depth_m200_reward_sr_latency.png` / `.pdf`；源数据 `plots/source/fig2_depth_m200_reward_sr_latency_source.csv`；脚本 `plots/source/fig2_depth_m200_reward_sr_latency_source.py`；另含 full-range 自适应纵轴版本
  - Figure 3: `plots/fig3_unified_depth_m200_reward_sr_latency.png` / `.pdf`；源数据 `plots/source/fig3_unified_depth_m200_reward_sr_latency_source.csv`；脚本 `plots/source/fig3_unified_depth_m200_reward_sr_latency_source.py`；另含 full-range 自适应纵轴版本
  - Figure 4: `plots/fig4_six_groups_reward_m100_m150_m200.png` / `.pdf`；源数据 `plots/source/fig4_six_groups_reward_m100_m150_m200_source.csv`；脚本 `plots/source/fig4_six_groups_reward_m100_m150_m200_source.py`；另含 full-range 自适应纵轴版本
  - Figure 5: `plots/fig5_depth_m200_resource_curves.png` / `.pdf`；源数据 `plots/source/fig5_depth_m200_resource_curves_source.csv`；脚本 `plots/source/fig5_depth_m200_resource_curves_source.py`
  - Figure 6: `plots/fig6_depth_last500_bars.png` / `.pdf`；源数据 `plots/source/fig6_depth_last500_bars_source.csv`；脚本 `plots/source/fig6_depth_last500_bars_source.py`
  - Figure 7: `plots/fig7_depth_last500_resource_bars.png` / `.pdf`；源数据 `plots/source/fig7_depth_last500_resource_bars_source.csv`；脚本 `plots/source/fig7_depth_last500_resource_bars_source.py`
  - Figure 8: `plots/fig8_node_selection_heatmaps.png` / `.pdf`；源数据 `plots/source/fig8_node_selection_heatmaps_source.csv`；脚本 `plots/source/fig8_node_selection_heatmaps_source.py`
- 源数据 CSV：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/311606d6ac772bca76ad33941460b3851e05edb7/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/data（12×500 windows `all_six_windows_500.csv`、`all_six_last500_ep5501_6000.csv`、`all_six_last1000_ep5001_6000.csv`、`depth_pair_last500_comparison.csv`、`unified_2x256_last500.csv`、`unified_3x256_last500.csv`、`resource_saturation_last500.csv`、`stability_degradation_diagnostics.csv/.json`）
- 训练/阶段导出：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/311606d6ac772bca76ad33941460b3851e05edb7/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/training、https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/311606d6ac772bca76ad33941460b3851e05edb7/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/stages、https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/311606d6ac772bca76ad33941460b3851e05edb7/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/reports；完整 Ep1–6000 历史 `training/<algo>/history.csv.gz`（及 gz 滚动窗口），阶段 1500/3000/4500/6000 报告与指标在 `stages/`、`reports/`、`data/`。
- 审计与验证：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/311606d6ac772bca76ad33941460b3851e05edb7/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/audit；脚本：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/311606d6ac772bca76ad33941460b3851e05edb7/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/scripts；复现说明：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/311606d6ac772bca76ad33941460b3851e05edb7/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/REPRODUCE.md；验收与清单：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/311606d6ac772bca76ad33941460b3851e05edb7/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/final_status
- 服务器 checkpoint/日志：`/data/citynav_mec/runs/p9_k/k12_joint_c/runs/`（新增三组 run 目录 + 历史 B 对照 run 目录只读）；`/data/citynav_mec/logs/p9_k/k12_joint_c/`。大文件 `.pt` 不进入 Git；`final_status/checkpoint_manifest.csv/json` 列出 54 个 checkpoint 的路径、文件大小与 SHA256（新增 39 个 + 历史对照 15 个）。

### Git 提交与远端验证记录

| 阶段 | commit SHA | remote_verified | 时间 |
|---|---|---|---|
| Stage0_network_depth_design_and_historical_audit | `0a34916522a501e73a651492e7ae196cc16fa1de` | True | 2026-12-31 09:19:13 |
| Stage1_code_validation_and_smoke | `ed6f8bbb9c888dceec28cd27c0dce99e339f2af3` | True | 2026-12-31 09:20:31 |
| Stage2_formal_training_launch_and_configs | `8944b325f37af47d6754448f88b6160471d26d48` | True | 2026-12-31 09:21:11 |
| Stage3_ep1500_3000_4500_stage_exports | `0b0500fcf7caa46025078d17cf6e67e2a9aabd52` | True | 2026-12-31 09:24:35 |
| Stage4_full6000_training_records_and_analysis | `9ea03af962522aa7b4b9b6245c45ef5ed360d1f9` | True | 2026-12-31 09:27:20 |
| Stage5_final_report_figures_acceptance | `3b3e4e0d7629c0db53cb2f19f39cae73e8ecf1c6` | True | 2026-12-31 09:31:39 |
| Stage5b_remote_verification_refresh | `1616c25514952c8a4a9ea1c25d7b29e12c701f92` | True | 2026-12-31 09:32:32 |
| Stage5c_final_verification_refresh | `311606d6ac772bca76ad33941460b3851e05edb7` | True | 2026-12-31 09:33:21 |

- 最终记录阶段：`Stage5c_final_verification_refresh`；最终 commit：`311606d6ac772bca76ad33941460b3851e05edb7`；branch `exp/citynav-mec-fixed50m-topdown`；remote_verified=True；仅选择性推送 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/`，未使用 force push，未覆盖其他实验，未提交密钥/大 checkpoint。
- 最终状态文件：`final_status/acceptance_checklist.json`、`final_audit.json`、`completion_manifest.json`、`checkpoint_manifest.csv`、`checkpoint_manifest.json`、`GITHUB_VERIFY.json`、`REPRODUCE.md`。

## 十二、建议与局限

- 后续结构建议：PPO 保留 **2×256**；DDPG 采用 **2×256**（同时针对 PowerSat95 83.78%/BandwidthSat95 95.19%/联合恰达上限 74.80% 的资源饱和做约束或正则化研究——该研究不在本次范围）；TD3 采用 **2×256**（改善奖励、时延、节点/动作/专家集中度与资源依赖，但 SR 偏低与 SLE 未改善，需单独针对 SR 研究）。
- 改进基础建议：在资源受限联合优化目标下更建议以 **PPO-2×256** 为改进基础（低资源饱和、较高动作/专家熵、末段最稳、SR 接近最高），其短板是时延与奖励；DDPG-2×256 是训练奖励/SLE/SR 数值最强基线但高度依赖资源上限。若后续资源约束收紧，DDPG 高饱和策略风险需优先评估。
- 局限：单随机种子（42），未做多次重复/置信区间/显著性检验；历史组为 A 4000 + B 续训 2000 合并，新增组为连续 0→6000，训练轨迹来源存在 caveat；全部为训练记录统计，**不是闭环测试结果**，不能直接外推到 Dev-300/C1/Val-Seen/Val-Unseen/在线部署；未做完整反事实或确定性离线策略诊断。
