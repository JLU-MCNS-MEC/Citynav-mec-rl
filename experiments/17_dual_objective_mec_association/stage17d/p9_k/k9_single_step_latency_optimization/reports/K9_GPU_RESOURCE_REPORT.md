# K9 GPU 与资源使用报告（最终）

生成时间：2026-12-18 14:39:46。

## 1. 训练任务实际时间与 GPU 分配

| Run ID | 配置 | 算法 | GPU | 状态 | Episodes | 启动时间 | 完成检测时间 | 实际耗时h | 单局均值s | Ep/min |
|---|---|---|---:|---|---:|---|---|---:|---:|---:|
| K9-A-DQN | K9-A | DQN | GPU0 | DONE | 5000/5000 | 2026-12-18 11:19:34 | 2026-12-18 14:27:45 | 3.14 | 2.207 | 27.18 |
| K9-A-DDPG | K9-A | DDPG | GPU1 | DONE | 5000/5000 | 2026-12-18 11:19:34 | 2026-12-18 14:29:18 | 3.16 | 2.226 | 26.96 |
| K9-A-SAC | K9-A | SAC | GPU2 | DONE | 5000/5000 | 2026-12-18 14:29:18 | 2026-12-18 14:29:50 | 0.01 | 2.194 | 27.35 |
| K9-B-DQN | K9-B | DQN | GPU0 | DONE | 5000/5000 | 2026-12-18 11:19:34 | 2026-12-18 14:29:34 | 3.17 | 2.230 | 26.91 |
| K9-B-DDPG | K9-B | DDPG | GPU1 | DONE | 5000/5000 | 2026-12-18 13:51:08 | 2026-12-18 13:52:08 | 0.02 | 1.755 | 34.19 |
| K9-B-SAC | K9-B | SAC | GPU2 | DONE | 5000/5000 | 2026-12-18 11:19:34 | 2026-12-18 14:32:08 | 3.21 | 2.259 | 26.56 |

- 启动时间（队列首次）：2026-12-18 11:19:34；最后完成检测：2026-12-18 14:32:08；总 wall-clock：3.21 小时。
- 总 Episode：30000/30000；3 GPU、每卡最多2进程、全局最多6；GPU 映射按实际可用设备动态确定；未触碰其他用户进程/环境。

## 2. 只读 nvidia-smi 采样统计（每45秒写入 `gpu_history.csv`）

| GPU | 样本数 | 峰值used MiB | 最小free MiB | 平均/最大利用率% | 最高温度°C | 最大功率W |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 267 | 27486 | 4626 | 68.5/81 | 48 | 293 |
| 1 | 267 | 27487 | 4625 | 56.5/81 | 49 | 226 |
| 2 | 267 | 28129 | 3983 | 68.1/84 | 52 | 293 |

## 3. 最终快照与磁盘

- nvidia-smi（只读）：`0, NVIDIA GeForce RTX 5090, 9315, 22797, 0
1, NVIDIA GeForce RTX 5090, 8, 32103, 0
2, NVIDIA GeForce RTX 5090, 642, 31470, 0`
- /data：`/dev/sda        7.3T  2.3T  4.6T  34% /data`

## 4. Checkpoint 与数据留存

- K9-A-DQN：`/data/citynav_mec/runs/p9_k/k9/K9-A/D_dqn/last.pt`，大小 96102525 bytes，SHA256 `7d6002c6629a776cc044be260f3ceddb28208acace835daa9ce07d2875684084`；history 5000行；stage_5000.pt/stage_stats_ep{1000..5000}.json 保留服务器。
- K9-A-DDPG：`/data/citynav_mec/runs/p9_k/k9/K9-A/D_ddpg/last.pt`，大小 98426519 bytes，SHA256 `4bee9b2be779ae3f529ea3f4ec2123c4f8249bfde01faa06366944b5ea247731`；history 5000行；stage_5000.pt/stage_stats_ep{1000..5000}.json 保留服务器。
- K9-A-SAC：`/data/citynav_mec/runs/p9_k/k9/K9-A/D_sac/last.pt`，大小 99808137 bytes，SHA256 `8dc343b9ea7ae5c718be7d609f5ef4630310ba99fdb6a1ac5082d402383b6bbc`；history 5000行；stage_5000.pt/stage_stats_ep{1000..5000}.json 保留服务器。
- K9-B-DQN：`/data/citynav_mec/runs/p9_k/k9/K9-B/D_dqn/last.pt`，大小 97381501 bytes，SHA256 `ffbf341220f06dc52989f03da556376a0333cb434d3b84919dc2bfd9b2e1c11a`；history 5000行；stage_5000.pt/stage_stats_ep{1000..5000}.json 保留服务器。
- K9-B-DDPG：`/data/citynav_mec/runs/p9_k/k9/K9-B/D_ddpg/last.pt`，大小 99543831 bytes，SHA256 `dcf98abd4ac1cb7afc8b1234c5a7b331bcb3badc7e257819ae068d1b769c2702`；history 5000行；stage_5000.pt/stage_stats_ep{1000..5000}.json 保留服务器。
- K9-B-SAC：`/data/citynav_mec/runs/p9_k/k9/K9-B/D_sac/last.pt`，大小 100931017 bytes，SHA256 `e8ae2b0e3eddc6a238f7e1a9d3bc5b76a11b4a02cd8c9fc1a0211f79d161d940`；history 5000行；stage_5000.pt/stage_stats_ep{1000..5000}.json 保留服务器。
