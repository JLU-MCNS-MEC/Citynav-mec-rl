# K12-Joint-DDPG-Improve Stage1 阶段报告 — DDPG-D Gradient Coordination @ Episode 2000

- 生成时间（北京时间）：2027-01-01 21:02:25
- 实验组：DDPG-D Gradient Coordination（ddpg_d）；导出截至 Episode 2000/6000；历史记录 2005 条；训练状态 running（pid 3935260，GPU 2）
- 阶段说明：Intermediate stage snapshot at 2000 episodes; formal training still ongoing toward 6000; metrics here are last-500 of the examined endpoint, not final training results.
- 继承配置：H2 统一配置（hidden[256,256]、Actor/Critic固定LR 1e-4、batch64、replay50000、warmup2000、update_every4、gamma1.0、tau0.005、grad_clip1.0、epsilon 1→0.05/4000ep、seed42、6000ep、同一1000任务×6映射）；独立fresh Ep0；未加载H2/DDPG-A/B历史权重；未重训H2。

## 1. 阶段末窗口核心指标

- 当前Stage最后500轮（Ep1501-2000）：Reward 0.414820；SR 51.60%；成功任务单步时延 235.45 ms；SLE_train 0.2426
- H2同窗口对比（Ep1501-2000）：Reward 0.671708；SR 53.80%；时延 123.29 ms；SLE 0.3888
- 当前最后1000轮：Reward 0.438898；SR 51.40%；时延 226.80 ms；SLE 0.2517
- 资源/能耗（Stage最后500轮）：功率 0.093687 W；带宽 4.8974 MHz；JointSat95 0.0025；平均任务能耗 21589.39 J
- 训练步数/更新次数/累计训练耗时：global_step=141281；updates=34821；累计耗时=9244.34 s
- 奖励分解误差：窗口最大expected identity误差=1.2212453270876722e-15；步骤decomposition_error_max=1.1920928955078125e-07；数值异常计数=0

## 2. 机制专项诊断（每500轮窗口）

| 窗口 | 更新数 | 冲突率 shared | MEC | whole | base harm shared | MEC | 投影率 shared | MEC | any | 修正相对幅度 shared | MEC | Adam方向·导航cos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1-500 | 15.9 | 0.5335 | 0.4795 | 0.5286 | 0.5268 | 0.4657 | 0.5268 | 0.4657 | 0.5620 | 0.073738 | 0.103898 | -0.0228 |
| 501-1000 | 17.3 | 0.6987 | 0.6998 | 0.6994 | 0.6951 | 0.6967 | 0.6951 | 0.6967 | 0.6987 | 0.003253 | 0.012473 | 0.0140 |
| 1001-1500 | 18.2 | 0.6810 | 0.6810 | 0.6808 | 0.6732 | 0.6700 | 0.6732 | 0.6700 | 0.6839 | 0.000000 | 0.000005 | 0.0008 |
| 1501-2000 | 18.3 | 0.5958 | 0.6260 | 0.6287 | 0.6267 | 0.6264 | 0.5863 | 0.6170 | 0.6215 | 0.000147 | 0.002718 | -0.0169 |

- 说明：DDPG-D在H2 12维Actor上使用DDPG-B式DualCritic并对shared/MEC输出组执行保护规则投影；D vs H2同时包含双目标Critic与梯度协调，不能全部归因于投影；历史DDPG-B为LR5e-5而H2为LR1e-4，严格单变量归因不可能（详见最终报告）。

## 3. H2与DDPG-D Gradient Coordination每500轮对比

| 组 | 窗口 | Reward | SR(%) | 时延(ms) | SLE | 功率(W) | 带宽(MHz) | JointSat95 | 能耗(J) |
|---|---|---|---|---|---|---|---|---|---|
| h2 | 1-500 | 0.5879 | 47.60 | 158.49 | 0.3063 | 0.1212 | 6.486 | 0.0047 | 18916.34 |
| ddpg_d | 1-500 | 0.5610 | 46.80 | 171.03 | 0.2879 | 0.1225 | 6.128 | 0.0049 | 19153.33 |
| h2 | 501-1000 | 0.6126 | 56.00 | 152.65 | 0.3677 | 0.1221 | 6.761 | 0.0680 | 18391.83 |
| ddpg_d | 501-1000 | 0.5195 | 53.80 | 190.70 | 0.3072 | 0.1119 | 5.662 | 0.0039 | 19825.91 |
| h2 | 1001-1500 | 0.6425 | 51.80 | 136.51 | 0.3589 | 0.1467 | 7.307 | 0.2757 | 18856.32 |
| ddpg_d | 1001-1500 | 0.4630 | 51.20 | 218.09 | 0.2608 | 0.1022 | 5.251 | 0.0039 | 21171.20 |
| h2 | 1501-2000 | 0.6717 | 53.80 | 123.29 | 0.3888 | 0.1562 | 7.839 | 0.4143 | 18952.38 |
| ddpg_d | 1501-2000 | 0.4148 | 51.60 | 235.45 | 0.2426 | 0.0937 | 4.897 | 0.0025 | 21589.39 |

## 4. 收敛/稳定性与Checkpoint

- 稳定性：M200_last1000_std=0.031706；slope/ ep=-0.00010836；maxDD=0.1829；best500=0.5610；best500起始ep=1
- 收敛阈值（M200）：0.7: first=None, stable200_start=None; 0.75: first=None, stable200_start=None; 0.78: first=None, stable200_start=None; 0.79: first=None, stable200_start=None; 0.8: first=None, stable200_start=None
- Checkpoint：已存在 5/13；all_12_exist=False；last_exists=True（大文件保留服务器侧，repo记录路径/大小/SHA256）
- 阶段图：`stages/stage1_ep2000_ddpg_d/stage_figures/stage1_reward_rolling_ddpg_d.png`; `stages/stage1_ep2000_ddpg_d/stage_figures/stage1_three_metrics_ddpg_d.png`; `stages/stage1_ep2000_ddpg_d/stage_figures/stage1_diagnostics_ddpg_d.png`
- Stage快照：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_improve/stages/stage1_ep2000_ddpg_d`；所有文件仅本实验目录内；未影响其他实验/H2只读数据。
