# K12-Joint-DDPG-Improve Stage1 阶段报告 — DDPG-C Expert-Shared Critic @ Episode 2000

- 生成时间（北京时间）：2027-01-01 20:29:32
- 实验组：DDPG-C Expert-Shared Critic（ddpg_c）；导出截至 Episode 2000/6000；历史记录 2006 条；训练状态 running（pid 3870443，GPU 1）
- 阶段说明：Intermediate stage snapshot at 2000 episodes; formal training still ongoing toward 6000; metrics here are last-500 of the examined endpoint, not final training results.
- 继承配置：H2 统一配置（hidden[256,256]、Actor/Critic固定LR 1e-4、batch64、replay50000、warmup2000、update_every4、gamma1.0、tau0.005、grad_clip1.0、epsilon 1→0.05/4000ep、seed42、6000ep、同一1000任务×6映射）；独立fresh Ep0；未加载H2/DDPG-A/B历史权重；未重训H2。

## 1. 阶段末窗口核心指标

- 当前Stage最后500轮（Ep1501-2000）：Reward 0.666083；SR 52.20%；成功任务单步时延 124.03 ms；SLE_train 0.3763
- H2同窗口对比（Ep1501-2000）：Reward 0.671708；SR 53.80%；时延 123.29 ms；SLE 0.3888
- 当前最后1000轮：Reward 0.656105；SR 52.20%；时延 129.04 ms；SLE 0.3704
- 资源/能耗（Stage最后500轮）：功率 0.141223 W；带宽 7.5123 MHz；JointSat95 0.1560；平均任务能耗 19307.32 J
- 训练步数/更新次数/累计训练耗时：global_step=136614；updates=33654；累计耗时=8351.12 s
- 奖励分解误差：窗口最大expected identity误差=5.551115123125783e-16；步骤decomposition_error_max=1.1920928955078125e-07；数值异常计数=0

## 2. 机制专项诊断（每500轮窗口）

| 窗口 | 同专家最低时延选择率 all | n_eff>=2 | 时延遗憾 all(ms) | n_eff>=2(ms) | Q_nav同专家差 | Q_lat同专家差 | JointQ-时延Spearman |
|---|---|---|---|---|---|---|---|
| 1-500 | 0.5046 | 0.4713 | 32.730 | 35.152 | 0.00000000 | 0.007314 | -0.1088 |
| 501-1000 | 0.5541 | 0.5298 | 28.395 | 30.153 | 0.00000000 | 0.004596 | -0.1297 |
| 1001-1500 | 0.5972 | 0.5774 | 25.120 | 26.526 | 0.00000000 | 0.003569 | -0.4955 |
| 1501-2000 | 0.6402 | 0.6252 | 21.481 | 22.518 | 0.00000000 | 0.002877 | -0.4431 |

- 说明：同专家最低时延选择率随机二选一参考0.5；H2步骤日志缺全节点条件下界/距离，不能精确复算同专家指标，H2通过专家分布/节点集中度对比。Q_nav同专家差的结构性共享导致同专家Q_nav差异为0（近似非严格Bellman恒等，已记录）。

## 3. H2与DDPG-C Expert-Shared Critic每500轮对比

| 组 | 窗口 | Reward | SR(%) | 时延(ms) | SLE | 功率(W) | 带宽(MHz) | JointSat95 | 能耗(J) |
|---|---|---|---|---|---|---|---|---|---|
| h2 | 1-500 | 0.5879 | 47.60 | 158.49 | 0.3063 | 0.1212 | 6.486 | 0.0047 | 18916.34 |
| ddpg_c | 1-500 | 0.5899 | 46.80 | 159.10 | 0.3005 | 0.1257 | 6.427 | 0.0060 | 18933.53 |
| h2 | 501-1000 | 0.6126 | 56.00 | 152.65 | 0.3677 | 0.1221 | 6.761 | 0.0680 | 18391.83 |
| ddpg_c | 501-1000 | 0.6244 | 54.00 | 145.32 | 0.3634 | 0.1305 | 6.739 | 0.0399 | 18840.64 |
| h2 | 1001-1500 | 0.6425 | 51.80 | 136.51 | 0.3589 | 0.1467 | 7.307 | 0.2757 | 18856.32 |
| ddpg_c | 1001-1500 | 0.6461 | 52.20 | 134.05 | 0.3646 | 0.1368 | 7.213 | 0.1156 | 18950.51 |
| h2 | 1501-2000 | 0.6717 | 53.80 | 123.29 | 0.3888 | 0.1562 | 7.839 | 0.4143 | 18952.38 |
| ddpg_c | 1501-2000 | 0.6661 | 52.20 | 124.03 | 0.3763 | 0.1412 | 7.512 | 0.1560 | 19307.32 |

## 4. 收敛/稳定性与Checkpoint

- 稳定性：M200_last1000_std=0.012797；slope/ ep=0.00004133；maxDD=0.0132；best500=0.6661；best500起始ep=1501
- 收敛阈值（M200）：0.7: first=None, stable200_start=None; 0.75: first=None, stable200_start=None; 0.78: first=None, stable200_start=None; 0.79: first=None, stable200_start=None; 0.8: first=None, stable200_start=None
- Checkpoint：已存在 5/13；all_12_exist=False；last_exists=True（大文件保留服务器侧，repo记录路径/大小/SHA256）
- 阶段图：`stages/stage1_ep2000_ddpg_c/stage_figures/stage1_reward_rolling_ddpg_c.png`; `stages/stage1_ep2000_ddpg_c/stage_figures/stage1_three_metrics_ddpg_c.png`; `stages/stage1_ep2000_ddpg_c/stage_figures/stage1_diagnostics_ddpg_c.png`
- Stage快照：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_improve/stages/stage1_ep2000_ddpg_c`；所有文件仅本实验目录内；未影响其他实验/H2只读数据。
