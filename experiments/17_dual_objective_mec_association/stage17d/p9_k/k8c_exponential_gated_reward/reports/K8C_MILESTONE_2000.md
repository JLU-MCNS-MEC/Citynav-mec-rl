# K8-C 阶段进展报告：2000 Episodes（初始6组均超过2000局阶段检查）

生成时间：2026-12-17 23:44:58（北京时间 UTC+8）。

## 1. 运行状态与队列

- 状态：completed=0/10，running=6，waiting=4，blocked=0。
- 队列顺序：K8-C1-DQN, K8-C2-DQN, K8-C1-SAC, K8-C2-SAC, K8-C1-TD3, K8-C2-TD3, K8-C1-DDPG, K8-C2-DDPG, K8-C1-PPO, K8-C2-PPO。
- 训练调度/监控/看门狗/GPU 采样/最终化 daemon 均独立 tmux 运行；watchdog 最近检查正常，未触碰其他用户进程/GPU。

## 2. 各任务当前统计（截至本报告时已落盘 Episode）

| 配置 | 算法 | 状态 | 已跑 Ep | 实际奖励 | Ref-C1 | Ref-C2 | Ref-K8B | SR | 成功D ms | 成功单步ms | 失败平均步数 | 失败D ms | M100奖励 | M100 SR | M100成功D ms | M100失败步数 | 最大恒等误差 | Buffer一致 | 失败奖励max|r| | GPU | 最近100局 Ep/min | 剩余 ETA |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---|
| K8-C1 | DQN | running | 2018/5000 | 0.3420 | 0.3420 | 0.3170 | 0.4648 | 51.7% | 8062.5 | 177.1 | 92.49 | 17095.9 | 0.3659 | 54.0% | 7850.2 | 92.11 | 1.110e-15 | True | 1.110e-15 | GPU0 | 29.76 | 约100分 |
| K8-C1 | SAC | running | 1995/5000 | 0.3348 | 0.3348 | 0.3154 | 0.4339 | 47.1% | 6253.3 | 149.5 | 83.89 | 13457.7 | 0.4682 | 64.0% | 5735.2 | 95.25 | 7.772e-16 | True | 7.772e-16 | GPU1 | 30.50 | 约99分 |
| K8-C1 | TD3 | running | 2103/5000 | 0.3295 | 0.3295 | 0.3079 | 0.4378 | 48.1% | 7138.1 | 168.8 | 83.30 | 14551.3 | 0.2728 | 38.0% | 5938.0 | 72.44 | 1.110e-15 | True | 1.110e-15 | GPU2 | 31.59 | 约92分 |
| K8-C1 | DDPG | pending | 0/5000 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | GPU0 | NA | — |
| K8-C1 | PPO | pending | 0/5000 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | GPU1 | NA | — |
| K8-C2 | DQN | running | 2010/5000 | 0.3166 | 0.3405 | 0.3166 | 0.4590 | 50.8% | 7707.7 | 175.3 | 94.37 | 17377.5 | 0.3197 | 49.0% | 6882.6 | 107.67 | 1.110e-15 | True | 1.110e-15 | GPU0 | 26.03 | 约115分 |
| K8-C2 | SAC | running | 2052/5000 | 0.2953 | 0.3141 | 0.2953 | 0.4089 | 44.5% | 6566.7 | 152.9 | 76.34 | 12132.3 | 0.3193 | 46.0% | 5706.1 | 76.76 | 1.110e-15 | True | 1.110e-15 | GPU1 | 30.00 | 约98分 |
| K8-C2 | TD3 | running | 2113/5000 | 0.2964 | 0.3172 | 0.2964 | 0.4214 | 46.2% | 7081.2 | 169.2 | 83.23 | 14447.5 | 0.2561 | 39.0% | 6684.4 | 85.84 | 1.221e-15 | True | 1.221e-15 | GPU2 | 28.03 | 约103分 |
| K8-C2 | DDPG | pending | 0/5000 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | GPU2 | NA | — |
| K8-C2 | PPO | pending | 0/5000 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | GPU2 | NA | — |

## 3. Checkpoint 与日志落盘

- K8-C1-DQN：history 2019 行；last.pt=True；stage checkpoints=['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_500.pt']；DONE=False。
- K8-C1-SAC：history 1995 行；last.pt=True；stage checkpoints=['stage_1000.pt', 'stage_1500.pt', 'stage_500.pt']；DONE=False。
- K8-C1-TD3：history 2103 行；last.pt=True；stage checkpoints=['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_500.pt']；DONE=False。
- K8-C2-DQN：history 2010 行；last.pt=True；stage checkpoints=['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_500.pt']；DONE=False。
- K8-C2-SAC：history 2052 行；last.pt=True；stage checkpoints=['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_500.pt']；DONE=False。
- K8-C2-TD3：history 2113 行；last.pt=True；stage checkpoints=['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_500.pt']；DONE=False。

## 4. GPU、磁盘与 GitHub

- 只读 nvidia-smi：`0, 27486, 4626, 71
1, 27495, 4617, 75
2, 28125, 3987, 67`
- /data 磁盘：`/dev/sda        7.3T  2.3T  4.7T  33% /data`
- GitHub 最近成功提交：`d714bf6f2b876738a222e180fd21ab863d25c961`（2026-12-17 23:18:26）。

## 5. 阶段结论与 ETA

- 当前阶段各运行奖励恒等误差与 Buffer 一致性均为 PASS（上表）；所有失败局奖励严格为 0；无 OOM/NaN/NUMERIC_FAILURE。
- 阶段指标为训练日志原始统计（M100=末尾连续100局，成功时延仅在窗口内成功任务上计算，不补零/不平滑），最终结论以全部 5000 局后的分析报告为准。
- ETA：以 monitor 实时估算为准（当前整体约 约4.6小时）；后续任务按队列动态拉起，期间不开展任何范围外实验。
