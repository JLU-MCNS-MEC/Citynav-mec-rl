# K8-C GPU 与资源使用报告（最终）

生成时间：2026-12-18 04:46:37。

## 1. 训练任务实际时间与 GPU 分配

| Run ID | 配置 | 算法 | GPU | 状态 | Episodes | 启动时间 | 完成检测时间 | 实际耗时 h | 单局均值 s | Ep/min |
|---|---|---|---:|---|---:|---|---|---:|---:|---:|
| K8-C1-DQN | K8-C1 | DQN | GPU0 | DONE | 5000/5000 | 2026-12-17 22:31:29 | 2026-12-18 01:35:52 | 3.07 | 2.161 | 27.76 |
| K8-C1-SAC | K8-C1 | SAC | GPU1 | DONE | 5000/5000 | 2026-12-17 22:31:29 | 2026-12-18 01:28:33 | 2.95 | 2.073 | 28.95 |
| K8-C1-TD3 | K8-C1 | TD3 | GPU2 | DONE | 5000/5000 | 2026-12-17 22:31:29 | 2026-12-18 01:12:38 | 2.69 | 1.881 | 31.90 |
| K8-C1-DDPG | K8-C1 | DDPG | GPU2 | DONE | 5000/5000 | 2026-12-18 01:07:50 | 2026-12-18 04:22:19 | 3.24 | 2.284 | 26.27 |
| K8-C1-PPO | K8-C1 | PPO | GPU1 | DONE | 5000/5000 | 2026-12-18 01:20:12 | 2026-12-18 04:28:55 | 3.15 | 2.228 | 26.93 |
| K8-C2-DQN | K8-C2 | DQN | GPU0 | DONE | 5000/5000 | 2026-12-17 22:31:29 | 2026-12-18 01:39:25 | 3.13 | 2.203 | 27.23 |
| K8-C2-SAC | K8-C2 | SAC | GPU1 | DONE | 5000/5000 | 2026-12-17 22:31:29 | 2026-12-18 01:20:12 | 2.81 | 1.972 | 30.42 |
| K8-C2-TD3 | K8-C2 | TD3 | GPU2 | DONE | 5000/5000 | 2026-12-17 22:31:29 | 2026-12-18 01:07:50 | 2.61 | 1.824 | 32.89 |
| K8-C2-DDPG | K8-C2 | DDPG | GPU2 | DONE | 5000/5000 | 2026-12-18 01:12:38 | 2026-12-18 04:24:36 | 3.20 | 2.255 | 26.61 |
| K8-C2-PPO | K8-C2 | PPO | GPU1 | DONE | 5000/5000 | 2026-12-18 01:28:33 | 2026-12-18 04:30:56 | 3.04 | 2.152 | 27.89 |

- 正式训练启动（队列首次启动）：2026-12-17 22:31:29；最后任务完成检测：2026-12-18 04:30:56；总 wall-clock：5.99 小时。
- 总 Episode：50000/50000；并发策略：3 GPU × 每卡最多 2 进程、全局最多 6；动态调度按 nvidia-smi 空闲显存与安全余量；未终止/修改任何其他用户进程或环境。

## 2. 只读 nvidia-smi 采样统计（每 45 秒写入 `gpu_history.csv`）

| GPU | 样本数 | 显存峰值 used MiB | 最小空闲 free MiB | 平均/最大利用率 % | 最高温度 °C | 最大功率 W | 采样起止 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 500 | 27900 | 4212 | 39.4 / 82 | 48 | 306 | 2026-12-17 22:31:29 → 2026-12-18 04:46:13 |
| 1 | 500 | 27495 | 4617 | 67.4 / 84 | 53 | 282 | 2026-12-17 22:31:29 → 2026-12-18 04:46:13 |
| 2 | 500 | 28136 | 3976 | 65.5 / 83 | 51 | 268 | 2026-12-17 22:31:29 → 2026-12-18 04:46:13 |

## 3. 最终只读快照与磁盘

- 当前 nvidia-smi（只读）：`0, NVIDIA GeForce RTX 5090, 12, 32100, 0
1, NVIDIA GeForce RTX 5090, 8, 32103, 0
2, NVIDIA GeForce RTX 5090, 642, 31470, 0`
- /data 磁盘：`/dev/sda        7.3T  2.3T  4.6T  33% /data`
- 其他用户/系统进程（例如 gnome-remote-desktop-daemon）自始至终未被触碰；启动前空闲快照见 `data/k8c_gpu_initial_snapshot.json`。

## 4. Checkpoint 与数据留存

- K8-C1-DQN：`/data/citynav_mec/runs/p9_k/k8c/K8-C1/D_dqn/last.pt`，大小 95186941 bytes，SHA256 `27524aad706738d6a3d2788f3d8107d93ed7ebda6f33c20d29e947706a8e00cf`；历史 `history.jsonl` 5000 行；stage_5000.pt/prev.pt 保留服务器。
- K8-C1-SAC：`/data/citynav_mec/runs/p9_k/k8c/K8-C1/D_sac/last.pt`，大小 99022281 bytes，SHA256 `295c3bfe4e90bbde27e278b2e1f469c4d4ff8a8cc4a752a1e10a7f4a54113f0e`；历史 `history.jsonl` 5000 行；stage_5000.pt/prev.pt 保留服务器。
- K8-C1-TD3：`/data/citynav_mec/runs/p9_k/k8c/K8-C1/D_td3/last.pt`，大小 99456253 bytes，SHA256 `0c34c81ea99c6a28e107bf77198fdaa0388dead2670313ed0b3292653bc27710`；历史 `history.jsonl` 5000 行；stage_5000.pt/prev.pt 保留服务器。
- K8-C1-DDPG：`/data/citynav_mec/runs/p9_k/k8c/K8-C1/D_ddpg/last.pt`，大小 97695127 bytes，SHA256 `3e584b649ea49adabeedafdb38be50c8b0f060f1bbcd1be28cfc40a210dcbb66`；历史 `history.jsonl` 5000 行；stage_5000.pt/prev.pt 保留服务器。
- K8-C1-PPO：`/data/citynav_mec/runs/p9_k/k8c/K8-C1/D_ppo/last.pt`，大小 1347383 bytes，SHA256 `3dcb5359b1ef32ed9550ef58ccf9ba2a52cebbcb08afaebde0926f23a3b45840`；历史 `history.jsonl` 5000 行；stage_5000.pt/prev.pt 保留服务器。
- K8-C2-DQN：`/data/citynav_mec/runs/p9_k/k8c/K8-C2/D_dqn/last.pt`，大小 95214269 bytes，SHA256 `440a1de551e363cf9cfc3a39cdba3d999a81c361be041c81ac2452bfbe9a6ea4`；历史 `history.jsonl` 5000 行；stage_5000.pt/prev.pt 保留服务器。
- K8-C2-SAC：`/data/citynav_mec/runs/p9_k/k8c/K8-C2/D_sac/last.pt`，大小 99028873 bytes，SHA256 `24e203304be7afe0744eaccbfc8ab66e05bd8e918755f1a7b17c98d01aa6c5c2`；历史 `history.jsonl` 5000 行；stage_5000.pt/prev.pt 保留服务器。
- K8-C2-TD3：`/data/citynav_mec/runs/p9_k/k8c/K8-C2/D_td3/last.pt`，大小 99443709 bytes，SHA256 `46d80d8c3544945148a9719f516ad6bcbd0292f1d545eee2b4519cd964837872`；历史 `history.jsonl` 5000 行；stage_5000.pt/prev.pt 保留服务器。
- K8-C2-DDPG：`/data/citynav_mec/runs/p9_k/k8c/K8-C2/D_ddpg/last.pt`，大小 97662359 bytes，SHA256 `d4f9addbc9df42c6fd2a4137367be937703cf4f3d55d21b6ba5feb3040eba0bb`；历史 `history.jsonl` 5000 行；stage_5000.pt/prev.pt 保留服务器。
- K8-C2-PPO：`/data/citynav_mec/runs/p9_k/k8c/K8-C2/D_ppo/last.pt`，大小 1347383 bytes，SHA256 `c19f60acc5274042e686f18e214215d622e3968307de6b6505e9d4a30bf315ce`；历史 `history.jsonl` 5000 行；stage_5000.pt/prev.pt 保留服务器。
