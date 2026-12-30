【K12-Joint-B 进展汇报】北京时间：2026-12-30 21:27:17；触发：autopilot_loop；实验：Original Hyperparameter Restoration and Extended Joint Optimization Training

一、总体新增进度：18000/18000 episodes（100.00%）；合并历史后记录总数=30000/30000；活跃本实验worker=0/6；待资源/待启动：无；全部训练ETA≈0.0min（按真实近期吞吐动态计算；pending时保守估计并标注）；含基础统计/9组图/报告/GitHub推送整体ETA≈60.0min。

二、路线A（恢复原始超参数，fresh Ep0→4000）

| 算法 | Episode/4000 | 新增完成 | 状态 | 速度(ep/min) | M100 Reward | M200 Reward | SR(M100%) | 成功单步时延(ms) | SL_Etrain | 当前LR | alpha | 预计完成 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SAC-Original | 4000/4000 | 4000/4000 | COMPLETED | 16.08 | 0.6514 | 0.6439 | 58.00% | 131.58 | 0.4083 | 0.000100 | 0.001000 | done |
| DDQN-Original | 4000/4000 | 4000/4000 | COMPLETED | 0.00 | 0.5440 | 0.5519 | 54.00% | 172.74 | 0.3301 | 0.000030 | — | done |
| DQN-Original | 4000/4000 | 4000/4000 | COMPLETED | 11.43 | 0.4323 | 0.4462 | 45.00% | 221.74 | 0.2255 | 0.000030 | — | done |

三、路线B（K12-Joint-A Ep4000完整续训→6000；新增2000）

| 算法 | Episode/6000 | 本次新增/2000 | 状态 | 速度(ep/min) | M100 Reward | M200 Reward | SR(M100%) | 成功单步时延(ms) | SL_Etrain | 当前LR | 预计完成 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-Continue6000 | 6000/6000 | 2000/2000 | COMPLETED | 0.00 | 0.7576 | 0.7511 | 54.00% | 87.22 | 0.4340 | 0.000100 | done |
| DDPG-Continue6000 | 6000/6000 | 2000/2000 | COMPLETED | 0.00 | 0.7891 | 0.7804 | 51.00% | 70.17 | 0.4295 | 0.000050 | done |
| TD3-Continue6000 | 6000/6000 | 2000/2000 | COMPLETED | 0.00 | 0.7802 | 0.7701 | 47.00% | 74.48 | 0.3912 | 0.000100 | done |

四、资源使用、退化与GPU

- PPO-Continue6000: M200 Reward=0.7511, SR=50.50%, L=88.80ms, SLE=0.4041, MeanP=0.1758W, MeanB=9.016MHz, PowerSat95=37.09%, BandwidthSat95=21.60%, JointSat95=11.04%, MaxNodeShare=0.617, ActionEntropy=0.459, 饱和趋势=stable, 退化告警=False, 坍塌告警=False
- SAC-Original: M200 Reward=0.6439, SR=56.00%, L=138.29ms, SLE=0.3858, MeanP=0.1363W, MeanB=6.703MHz, PowerSat95=18.53%, BandwidthSat95=24.82%, JointSat95=4.53%, MaxNodeShare=0.534, ActionEntropy=0.491, 饱和趋势=stable, 退化告警=False, 坍塌告警=False
- DDQN-Original: M200 Reward=0.5519, SR=53.50%, L=171.78ms, SLE=0.3282, MeanP=0.1282W, MeanB=5.647MHz, PowerSat95=28.19%, BandwidthSat95=10.73%, JointSat95=1.92%, MaxNodeShare=0.513, ActionEntropy=0.562, 饱和趋势=stable, 退化告警=False, 坍塌告警=False
- DDPG-Continue6000: M200 Reward=0.7804, SR=50.00%, L=73.68ms, SLE=0.4171, MeanP=0.1763W, MeanB=9.691MHz, PowerSat95=75.74%, BandwidthSat95=91.15%, JointSat95=74.26%, MaxNodeShare=0.639, ActionEntropy=0.386, 饱和趋势=increasing, 退化告警=False, 坍塌告警=False
- DQN-Original: M200 Reward=0.4462, SR=48.00%, L=212.84ms, SLE=0.2501, MeanP=0.1347W, MeanB=4.298MHz, PowerSat95=33.28%, BandwidthSat95=4.71%, JointSat95=0.48%, MaxNodeShare=0.666, ActionEntropy=0.379, 饱和趋势=stable, 退化告警=False, 坍塌告警=False
- TD3-Continue6000: M200 Reward=0.7701, SR=40.00%, L=75.89ms, SLE=0.3317, MeanP=0.1823W, MeanB=9.803MHz, PowerSat95=82.66%, BandwidthSat95=95.20%, JointSat95=82.19%, MaxNodeShare=0.738, ActionEntropy=0.282, 饱和趋势=stable, 退化告警=False, 坍塌告警=True
- GPU0: util=0.0% mem_used=10.0/32607.0MiB free=32102.0MiB temp=35.0°C power=34.28W；本实验进程: 无；其他用户进程数=0（未触碰）
- GPU1: util=86.0% mem_used=24634.0/32607.0MiB free=7478.0MiB temp=51.0°C power=229.91W；本实验进程: 无；其他用户进程数=0（未触碰）
- GPU2: util=76.0% mem_used=8727.0/32607.0MiB free=23385.0MiB temp=44.0°C power=162.03W；本实验进程: 无；其他用户进程数=3（未触碰）

五、异常、恢复、watchdog与GitHub

- 当前异常/告警：无；watchdog time=2026-12-30 21:26:07, n_failed=0, repairs=[]；ops updated=2026-12-30 21:27:10
- 已完成算法：PPO-Continue6000, SAC-Original, DDQN-Original, DDPG-Continue6000, DQN-Original, TD3-Continue6000
- 最新GitHub提交：{'stage': 'Stage2_RouteA_ep3000', 'commit': '284045efe77054276b8e43187541495db6ce716c', 'remote_verified': True, 'time': '2026-12-30 20:33:00'}
- 最近恢复记录：
  - 
  - - 2026-12-30 17:49-17:52: Built K12-B export/analysis/plots/final-report/pipeline/cleanup scripts; fixed route-aware checkpoint origin metadata in j_train.py for future restarts (running processes untouched); verified formal Route B Ep1–4000 prefix byte-identical to K12-A source and Route A DDQN Ep1 actual LR=1e-4, epsilon=1.0.
  - - 2026-12-30 17:51-17:52: Per user mid-turn directive, relaxed scheduler per-GPU own process cap to memory-aware admission (max6 total retained); restarted scheduler only (training untouched); SAC-Original launched GPU1 pid436440 17:51:00 and DQN-Original GPU0 pid436818 17:51:10; all six algorithms running; see docs/RESOURCE_POLICY_CHANGE.md.
