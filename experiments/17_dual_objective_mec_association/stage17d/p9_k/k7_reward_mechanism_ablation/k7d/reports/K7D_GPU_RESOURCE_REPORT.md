# K7-D GPU 资源使用与调度报告

生成时间：2026-12-16 09:26:35（BJT）。

## 1. 硬件与调度策略

- 本地3×NVIDIA GeForce RTX 5090（每卡约32GB显存）；Python `/home/zhangty/envs/citynav-mec/bin/python`（cru128, sm_120）。
- 训练队列 `queue_k7d.py`：五个DRL各占1进程，优先分配 GPU0=DQN+SAC、GPU1=TD3+DDPG、GPU2=PPO；每进程约12GB显存，启动前检查显存空闲与其他用户占用；遇到OOM冷却600s/其他错误300s；从`last.pt`断点续训（仅同算法）并保留日志。
- Max-Quality-Pure评测`run_fixed_maxq_pure.py`：顺序执行Val-Seen/Val-Unseen，优先使用显存空闲≥14.5GB的GPU（训练并行阶段使用GPU2剩余显存）；完成后自动释放GPU供Dev-300/Val使用。
- 评测编排器`k7d_orchestrator.py`：30个Dev-300候选作业依赖各算法`DONE`文件，按优先级动态调度到3卡；每卡默认最多2个评测进程、需要`free - pending >= 12000+2500MiB`；若检测到其他用户/系统进程占用>1000MiB则该卡降为最多1个worker且额外预留8000MiB；失败/退出冷却重试，保留日志，绝不kill其他用户进程。

## 2. 资源隔离与安全

- 全程未使用`sudo`、未修改系统配置、未GPU reset或重启服务器、未删除其他实验数据、未抢占其他用户GPU任务。
- 启动与运行期间GPU2上存在系统/其他进程（`gnome-remote-desktop`约506MiB，另有其他用户任务时编排器自动降并发/避让），未触碰其进程。
- 训练/评测进程均为本用户`zhangty`；共享数据只读；输出只写入`/data/citynav_mec/runs/p9_k/k7d*`及既有K7-D日志目录；历史K6/K7-A/B/C目录未修改。

## 3. 作业与并发时间线（来自queue/fixed_maxq/orchestrator日志）

- [queue.log] [2026-12-16 09:13:51] start D_dqn algo=dqn gpu=0 pid=3224214 free=32087 foreign=0
- [queue.log] [2026-12-16 09:13:51] start D_sac algo=sac gpu=0 pid=3224302 free=32087 foreign=0
- [queue.log] [2026-12-16 09:13:52] start D_td3 algo=td3 gpu=1 pid=3224379 free=32090 foreign=0
- [queue.log] [2026-12-16 09:13:52] start D_ddpg algo=ddpg gpu=1 pid=3224452 free=32090 foreign=0
- [queue.log] [2026-12-16 09:13:52] start D_ppo algo=ppo gpu=2 pid=3224524 free=31456 foreign=506
- [fixed_maxq.log] [2026-12-16 09:15:18] start val_seen gpu=2 pid=3228040 free=19513
- [orchestrator.log] [2026-12-16 09:17:04] initialized eval queue with 30 Dev-300 jobs

## 4. 当前/最终GPU快照与吞吐

```
0, NVIDIA GeForce RTX 5090, 32607 MiB, 23938 MiB, 8174 MiB, 77 %
1, NVIDIA GeForce RTX 5090, 32607 MiB, 23937 MiB, 8175 MiB, 74 %
2, NVIDIA GeForce RTX 5090, 32607 MiB, 24554 MiB, 7558 MiB, 74 %
```

GPU compute processes snapshot:

```
3224214, /home/zhangty/envs/citynav-mec/bin/python, 11948 MiB
3224302, /home/zhangty/envs/citynav-mec/bin/python, 11954 MiB
3224379, /home/zhangty/envs/citynav-mec/bin/python, 11954 MiB
3224452, /home/zhangty/envs/citynav-mec/bin/python, 11950 MiB
775298, /usr/libexec/gnome-remote-desktop-daemon, 506 MiB
3224524, /home/zhangty/envs/citynav-mec/bin/python, 11952 MiB
3228040, /home/zhangty/envs/citynav-mec/bin/python, 11936 MiB
```

### 训练吞吐（各算法历史记录）

| 算法 | Episodes | 平均单Episode秒 | 中位秒 | 最大秒 | 总训练CPU/GPU时间约(h) |
|---|---:|---:|---:|---:|---:|
| DQN | 343 | 2.095 | 1.670 | 6.966 | 0.20 |
| SAC | 329 | 2.197 | 1.819 | 8.543 | 0.20 |
| TD3 | 339 | 2.122 | 1.747 | 6.903 | 0.20 |
| DDPG | 322 | 2.233 | 1.758 | 6.920 | 0.20 |
| PPO | 332 | 2.179 | 1.692 | 6.601 | 0.20 |

### 评测吞吐（新执行Run，由journal时间戳统计）

| 任务集 | 方法 | 任务数 | 吞吐(任务/分) | 耗时约(min) |
|---|---|---:|---:|---:|
| val_seen | fixed_max_quality_pure | 469 | 42.9 | 10.9 |

## 5. 异常与重试记录

- 日志中无OOM/失败重试记录。

### 磁盘快照

```
Filesystem      Size  Used Avail Use% Mounted on
/dev/sda        7.3T  2.3T  4.7T  33% /data
/dev/nvme0n1p2  1.8T  1.3T  504G  72% /
```


说明：本报告基于本机实时快照与K7-D运行日志；GPU利用率为运行期间0–100%动态变化，调度器以显存空闲/占用与作业完成状态为约束，未记录到对其他用户任务的干预。

