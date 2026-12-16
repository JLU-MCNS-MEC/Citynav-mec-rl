# K7-D GPU 资源使用与调度报告

生成时间：2026-12-16 16:11:30（BJT）。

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

- [queue.log] [2026-12-16 16:01:21] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:01:26] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:01:31] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:01:36] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:01:41] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:01:46] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:01:51] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:01:56] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:02:02] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:02:07] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:02:12] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:02:17] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:02:22] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:02:27] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:02:32] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:02:37] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:02:42] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:02:47] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:02:53] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:02:58] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:03:03] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:03:08] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:03:13] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:03:18] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:03:23] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:03:28] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:03:33] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:03:38] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:03:44] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:03:49] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:03:54] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:03:59] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:04:04] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:04:09] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:04:14] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:04:19] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:04:24] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:04:29] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:04:35] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:04:40] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:04:45] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:04:50] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:04:55] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:05:00] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:05:05] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:05:10] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:05:15] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:05:20] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:05:26] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:05:31] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:05:36] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:05:41] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:05:46] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:05:51] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:05:56] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:06:01] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:06:06] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:06:11] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:06:17] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:06:22] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:06:27] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:06:32] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:06:37] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:06:42] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:06:47] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:06:52] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:06:58] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:07:03] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:07:08] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:07:13] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:07:18] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:07:23] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:07:28] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:07:33] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:07:38] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:07:44] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:07:49] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:07:54] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:07:59] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:08:04] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:08:09] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:08:14] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:08:19] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:08:24] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:08:29] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:08:35] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:08:40] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:08:45] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:08:50] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:08:55] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:09:00] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:09:05] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:09:10] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:09:15] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:09:20] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:09:25] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:09:31] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:09:36] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:09:41] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:09:46] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:09:51] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:09:56] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:10:01] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:10:06] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:10:11] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:10:16] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:10:22] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:10:27] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:10:32] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:10:37] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:10:42] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:10:47] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:10:52] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:10:57] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:11:02] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:11:07] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:11:13] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:11:18] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:11:23] K7D_ALL_TRAIN_DONE
- [queue.log] [2026-12-16 16:11:28] K7D_ALL_TRAIN_DONE

## 4. 当前/最终GPU快照与吞吐

```
0, NVIDIA GeForce RTX 5090, 32607 MiB, 24458 MiB, 7654 MiB, 69 %
1, NVIDIA GeForce RTX 5090, 32607 MiB, 23891 MiB, 8221 MiB, 64 %
2, NVIDIA GeForce RTX 5090, 32607 MiB, 28853 MiB, 3259 MiB, 76 %
```

GPU compute processes snapshot:

```
4097207, /home/zhangty/envs/citynav-mec/bin/python, 11936 MiB
4113817, /home/zhangty/envs/citynav-mec/bin/python, 11936 MiB
4135535, /usr/share/rustdesk/rustdesk, 557 MiB
4097206, /home/zhangty/envs/citynav-mec/bin/python, 11936 MiB
4116626, /home/zhangty/envs/citynav-mec/bin/python, 11936 MiB
3514599, /usr/libexec/gnome-remote-desktop-daemon, 506 MiB
4070378, python, 28206 MiB
```

### 训练吞吐（各算法历史记录）

| 算法 | Episodes | 平均单Episode秒 | 中位秒 | 最大秒 | 总训练CPU/GPU时间约(h) |
|---|---:|---:|---:|---:|---:|
| DQN | 5000 | 2.167 | 1.695 | 7.496 | 3.01 |
| SAC | 5000 | 1.904 | 1.738 | 8.549 | 2.64 |
| TD3 | 5000 | 1.808 | 1.568 | 6.903 | 2.51 |
| DDPG | 5000 | 2.298 | 1.742 | 8.008 | 3.19 |
| PPO | 5000 | 2.077 | 1.608 | 7.098 | 2.88 |

### 评测吞吐（新执行Run，由journal时间戳统计）

| 任务集 | 方法 | 任务数 | 吞吐(任务/分) | 耗时约(min) |
|---|---|---:|---:|---:|
| val_seen | k7d_dqn_ep2000 | 2498 | 26.2 | 95.4 |
| val_seen | k7d_sac_ep5000 | 2498 | 35.8 | 69.8 |
| val_seen | k7d_td3_ep4500 | 2498 | 37.7 | 66.3 |
| val_seen | k7d_ddpg_ep1000 | 2498 | 31.4 | 79.5 |
| val_seen | k7d_ppo_ep3000 | 2498 | 26.6 | 94.0 |
| val_seen | fixed_max_quality_pure | 2498 | 26.2 | 95.5 |
| val_unseen | k7d_dqn_ep2000 | 2826 | 25.4 | 111.4 |
| val_unseen | k7d_sac_ep5000 | 2826 | 34.2 | 82.6 |
| val_unseen | k7d_td3_ep4500 | 2826 | 38.2 | 73.9 |
| val_unseen | k7d_ddpg_ep1000 | 2826 | 28.9 | 97.7 |
| val_unseen | k7d_ppo_ep3000 | 2826 | 26.1 | 108.4 |
| val_unseen | fixed_max_quality_pure | 2826 | 22.8 | 124.0 |

## 5. 异常与重试记录

- 日志中无OOM/失败重试记录。

### 磁盘快照

```
Filesystem      Size  Used Avail Use% Mounted on
/dev/sda        7.3T  2.3T  4.7T  33% /data
/dev/nvme0n1p2  1.8T  1.3T  502G  72% /
```


说明：本报告基于本机实时快照与K7-D运行日志；GPU利用率为运行期间0–100%动态变化，调度器以显存空闲/占用与作业完成状态为约束，未记录到对其他用户任务的干预。

