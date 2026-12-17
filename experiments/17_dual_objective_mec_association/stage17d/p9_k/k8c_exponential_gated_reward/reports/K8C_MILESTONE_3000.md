# K8-C 阶段进展报告：3000 Episodes（初始6组均超过3000局阶段检查）

生成时间：2026-12-18 00:44:57（北京时间 UTC+8）。

## 1. 运行状态与队列

- 状态：completed=0/10，running=6，waiting=4，blocked=0。
- 队列顺序：K8-C1-DQN, K8-C2-DQN, K8-C1-SAC, K8-C2-SAC, K8-C1-TD3, K8-C2-TD3, K8-C1-DDPG, K8-C2-DDPG, K8-C1-PPO, K8-C2-PPO。
- 训练调度/监控/看门狗/GPU 采样/最终化 daemon 均独立 tmux 运行；watchdog 最近检查正常，未触碰其他用户进程/GPU。

## 2. 各任务当前统计（截至本报告时已落盘 Episode）

| 配置 | 算法 | 状态 | 已跑 Ep | 实际奖励 | Ref-C1 | Ref-C2 | Ref-K8B | SR | 成功D ms | 成功单步ms | 失败平均步数 | 失败D ms | M100奖励 | M100 SR | M100成功D ms | M100失败步数 | 最大恒等误差 | Buffer一致 | 失败奖励max|r| | GPU | 最近100局 Ep/min | 剩余 ETA |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---|
| K8-C1 | DQN | running | 3643/5000 | 0.3488 | 0.3488 | 0.3234 | 0.4735 | 52.6% | 8011.8 | 176.2 | 94.98 | 17459.4 | 0.3840 | 58.0% | 7872.4 | 125.55 | 1.110e-15 | True | 1.110e-15 | GPU0 | 24.32 | 约56分 |
| K8-C1 | SAC | running | 3675/5000 | 0.3407 | 0.3407 | 0.3219 | 0.4377 | 47.3% | 5916.7 | 143.3 | 83.24 | 13019.9 | 0.3847 | 53.0% | 5429.7 | 77.04 | 8.882e-16 | True | 8.882e-16 | GPU1 | 30.68 | 约43分 |
| K8-C1 | TD3 | running | 4036/5000 | 0.3360 | 0.3360 | 0.3160 | 0.4377 | 47.6% | 6430.2 | 155.3 | 78.58 | 12655.5 | 0.2807 | 37.0% | 4620.1 | 63.57 | 1.221e-15 | True | 1.221e-15 | GPU2 | 35.47 | 约27分 |
| K8-C1 | DDPG | pending | 0/5000 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | GPU0 | NA | — |
| K8-C1 | PPO | pending | 0/5000 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | GPU1 | NA | — |
| K8-C2 | DQN | running | 3578/5000 | 0.3197 | 0.3438 | 0.3197 | 0.4633 | 51.3% | 7722.6 | 173.7 | 96.86 | 17696.3 | 0.3410 | 53.0% | 7456.3 | 112.38 | 1.110e-15 | True | 1.110e-15 | GPU0 | 25.17 | 约56分 |
| K8-C2 | SAC | running | 3879/5000 | 0.3133 | 0.3309 | 0.3133 | 0.4214 | 45.4% | 5781.7 | 139.4 | 74.45 | 10972.4 | 0.3021 | 40.0% | 4165.7 | 65.62 | 1.110e-15 | True | 1.110e-15 | GPU1 | 33.35 | 约34分 |
| K8-C2 | TD3 | running | 4153/5000 | 0.2926 | 0.3104 | 0.2926 | 0.4014 | 43.5% | 6198.7 | 155.1 | 75.31 | 11931.4 | 0.2737 | 36.0% | 3886.9 | 62.30 | 1.221e-15 | True | 1.221e-15 | GPU2 | 38.01 | 约22分 |
| K8-C2 | DDPG | pending | 0/5000 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | GPU2 | NA | — |
| K8-C2 | PPO | pending | 0/5000 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | GPU2 | NA | — |

## 3. Checkpoint 与日志落盘

- K8-C1-DQN：history 3644 行；last.pt=True；stage checkpoints=['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_2500.pt', 'stage_3000.pt', 'stage_3500.pt', 'stage_500.pt']；DONE=False。
- K8-C1-SAC：history 3675 行；last.pt=True；stage checkpoints=['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_2500.pt', 'stage_3000.pt', 'stage_3500.pt', 'stage_500.pt']；DONE=False。
- K8-C1-TD3：history 4037 行；last.pt=True；stage checkpoints=['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_2500.pt', 'stage_3000.pt', 'stage_3500.pt', 'stage_4000.pt', 'stage_500.pt']；DONE=False。
- K8-C2-DQN：history 3578 行；last.pt=True；stage checkpoints=['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_2500.pt', 'stage_3000.pt', 'stage_3500.pt', 'stage_500.pt']；DONE=False。
- K8-C2-SAC：history 3880 行；last.pt=True；stage checkpoints=['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_2500.pt', 'stage_3000.pt', 'stage_3500.pt', 'stage_500.pt']；DONE=False。
- K8-C2-TD3：history 4153 行；last.pt=True；stage checkpoints=['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_2500.pt', 'stage_3000.pt', 'stage_3500.pt', 'stage_4000.pt', 'stage_500.pt']；DONE=False。

## 4. GPU、磁盘与 GitHub

- 只读 nvidia-smi：`0, 27486, 4626, 73
1, 27495, 4617, 74
2, 28125, 3987, 71`
- /data 磁盘：`/dev/sda        7.3T  2.3T  4.6T  33% /data`
- GitHub 最近成功提交：`acc861dac6aca1b35269bc98a940bc60a5d7836b`（2026-12-17 23:45:02）。

## 5. 阶段结论与 ETA

- 当前阶段各运行奖励恒等误差与 Buffer 一致性均为 PASS（上表）；所有失败局奖励严格为 0；无 OOM/NaN/NUMERIC_FAILURE。
- 阶段指标为训练日志原始统计（M100=末尾连续100局，成功时延仅在窗口内成功任务上计算，不补零/不平滑），最终结论以全部 5000 局后的分析报告为准。
- ETA：以 monitor 实时估算为准（当前整体约 约3.2小时）；后续任务按队列动态拉起，期间不开展任何范围外实验。
