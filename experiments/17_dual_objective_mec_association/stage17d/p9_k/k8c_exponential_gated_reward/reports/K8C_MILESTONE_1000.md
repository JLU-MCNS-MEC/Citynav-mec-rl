# K8-C 阶段进展报告：1000 Episodes（初始6组均超过1000局阶段检查）

生成时间：2026-12-17 23:15:16（北京时间 UTC+8）。

## 1. 运行状态与队列

- 状态：completed=0/10，running=6，waiting=4，blocked=0。
- 队列顺序：K8-C1-DQN, K8-C2-DQN, K8-C1-SAC, K8-C2-SAC, K8-C1-TD3, K8-C2-TD3, K8-C1-DDPG, K8-C2-DDPG, K8-C1-PPO, K8-C2-PPO。
- 训练调度/监控/看门狗/GPU 采样/最终化 daemon 均独立 tmux 运行；watchdog 最近检查正常，未触碰其他用户进程/GPU。

## 2. 各任务当前统计（截至本报告时已落盘 Episode）

| 配置 | 算法 | 状态 | 已跑 Ep | 实际奖励 | Ref-C1 | Ref-C2 | Ref-K8B | SR | 成功D ms | 成功单步ms | 失败平均步数 | 失败D ms | M100奖励 | M100 SR | M100成功D ms | M100失败步数 | 最大恒等误差 | Buffer一致 | 失败奖励max|r| | GPU | 最近100局 Ep/min | 剩余 ETA |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---|
| K8-C1 | DQN | running | 1213/5000 | 0.3402 | 0.3402 | 0.3150 | 0.4638 | 51.6% | 8096.7 | 177.0 | 89.78 | 16573.9 | 0.3346 | 50.0% | 7388.2 | 99.54 | 8.882e-16 | True | 8.882e-16 | GPU0 | 27.17 | 约139分 |
| K8-C1 | SAC | running | 1190/5000 | 0.3132 | 0.3132 | 0.2945 | 0.4082 | 44.5% | 6533.0 | 157.9 | 80.43 | 13464.0 | 0.3683 | 53.0% | 6679.5 | 88.09 | 7.772e-16 | True | 7.772e-16 | GPU1 | 27.21 | 约140分 |
| K8-C1 | TD3 | running | 1211/5000 | 0.3325 | 0.3325 | 0.3097 | 0.4460 | 49.2% | 7506.4 | 174.5 | 86.65 | 15563.3 | 0.2928 | 43.0% | 7147.0 | 78.93 | 1.110e-15 | True | 1.110e-15 | GPU2 | 30.11 | 约126分 |
| K8-C1 | DDPG | pending | 0/5000 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | GPU0 | NA | — |
| K8-C1 | PPO | pending | 0/5000 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | GPU1 | NA | — |
| K8-C2 | DQN | running | 1206/5000 | 0.3160 | 0.3399 | 0.3160 | 0.4585 | 50.7% | 7712.5 | 176.3 | 92.77 | 17137.7 | 0.3328 | 55.0% | 8294.8 | 92.60 | 8.882e-16 | True | 8.882e-16 | GPU0 | 28.17 | 约135分 |
| K8-C2 | SAC | running | 1171/5000 | 0.2880 | 0.3082 | 0.2880 | 0.4086 | 44.9% | 7223.7 | 165.1 | 78.87 | 13436.1 | 0.3013 | 45.0% | 6163.0 | 67.04 | 1.110e-15 | True | 1.110e-15 | GPU1 | 32.36 | 约118分 |
| K8-C2 | TD3 | running | 1211/5000 | 0.3026 | 0.3249 | 0.3026 | 0.4364 | 48.1% | 7477.5 | 174.2 | 87.51 | 15831.1 | 0.3234 | 50.0% | 7021.8 | 77.28 | 1.221e-15 | True | 1.221e-15 | GPU2 | 32.10 | 约118分 |
| K8-C2 | DDPG | pending | 0/5000 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | GPU2 | NA | — |
| K8-C2 | PPO | pending | 0/5000 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | GPU2 | NA | — |

## 3. Checkpoint 与日志落盘

- K8-C1-DQN：history 1213 行；last.pt=True；stage checkpoints=['stage_1000.pt', 'stage_500.pt']；DONE=False。
- K8-C1-SAC：history 1190 行；last.pt=True；stage checkpoints=['stage_1000.pt', 'stage_500.pt']；DONE=False。
- K8-C1-TD3：history 1211 行；last.pt=True；stage checkpoints=['stage_1000.pt', 'stage_500.pt']；DONE=False。
- K8-C2-DQN：history 1206 行；last.pt=True；stage checkpoints=['stage_1000.pt', 'stage_500.pt']；DONE=False。
- K8-C2-SAC：history 1171 行；last.pt=True；stage checkpoints=['stage_1000.pt', 'stage_500.pt']；DONE=False。
- K8-C2-TD3：history 1211 行；last.pt=True；stage checkpoints=['stage_1000.pt', 'stage_500.pt']；DONE=False。

## 4. GPU、磁盘与 GitHub

- 只读 nvidia-smi：`0, 27486, 4626, 74
1, 27495, 4617, 78
2, 28125, 3987, 66`
- /data 磁盘：`/dev/sda        7.3T  2.3T  4.7T  33% /data`
- GitHub 最近成功提交：`e556af18c16494aba5a7b6cfd00efac876791c08`（2026-12-17 22:40:06）。

## 5. 阶段结论与 ETA

- 当前阶段各运行奖励恒等误差与 Buffer 一致性均为 PASS（上表）；所有失败局奖励严格为 0；无 OOM/NaN/NUMERIC_FAILURE。
- 阶段指标为训练日志原始统计（M100=末尾连续100局，成功时延仅在窗口内成功任务上计算，不补零/不平滑），最终结论以全部 5000 局后的分析报告为准。
- ETA：以 monitor 实时估算为准（当前整体约 约5.4小时）；后续任务按队列动态拉起，期间不开展任何范围外实验。
