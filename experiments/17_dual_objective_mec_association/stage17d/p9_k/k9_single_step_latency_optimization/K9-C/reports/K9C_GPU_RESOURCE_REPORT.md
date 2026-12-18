# K9-C GPU 与资源使用报告

生成时间：2026-12-18 19:14:44。

## 1. GPU 分配与训练状态

| 算法 | GPU | 状态 | Episodes | 开始 | 完成 | 耗时h | 最近100局平均秒 |
|---|---:|---|---:|---|---|---:|---:|
| DQN | GPU1 | DONE | 5000/5000 | 2026-12-18 15:54:35 | 2026-12-18 18:44:03 | 2.82 | 2.16 |
| DDPG | GPU2 | DONE | 5000/5000 | 2026-12-18 15:54:35 | 2026-12-18 18:56:09 | 3.03 | 2.31 |
| SAC | GPU0 | DONE | 5000/5000 | 2026-12-18 15:54:35 | 2026-12-18 18:42:17 | 2.80 | 1.82 |

- 启动时间：2026-12-18 15:54:35；队列 gpu_map={'dqn': 1, 'ddpg': 2, 'sac': 0}；动态选择记录={'eligible_sorted_by_free': [{'gpu': 1, 'free_mib': 32103}, {'gpu': 2, 'free_mib': 31454}, {'gpu': 0, 'free_mib': 21042}], 'chosen': [1, 2, 0], 'min_free_mib': 15000, 'policy': 'one process per GPU; first available GPU (free desc) -> DQN, second -> DDPG, third -> SAC'}；总 wall-clock=3.03h；每卡 1 个本实验训练进程，共 3 进程同时启动。

## 2. 只读 nvidia-smi 采样统计（`/data/citynav_mec/logs/p9_k9c/gpu_history.csv`）

| GPU | 样本数 | 显存峰值 used MiB | 显存最小 free MiB | 平均/最大利用率 % | 最高温度 °C | 最大功率 W |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 267 | 25597 | 6515 | 53.2 / 98.0 | 46.0 | 278.7 |
| 1 | 267 | 13746 | 18366 | 16.9 / 37.0 | 44.0 | 200.1 |
| 2 | 267 | 14397 | 17715 | 21.0 / 38.0 | 47.0 | 211.0 |

## 3. 其他用户/系统 GPU 进程与安全边界

- 启动前快照：`{"captured_at": "2026-12-18 15:54:35", "nvidia_smi_gpu_csv": ["0, GPU-0b98f1bf-f036-f0ae-f100-c2a7c6cdd55d, 10976 MiB, 32607 MiB, 21136 MiB, 32 %, 3 %, 37, 171.32 W", "1, GPU-4c6f16c8-9ac9-6f41-8b62-6a8824068cba, 8 MiB, 32607 MiB, 32103 MiB, 0 %, 0 %, 31, 25.99 W", "2, GPU-0fc51669-72c9-7486-2236-b2f5b48514cb, 658 MiB, 32607 MiB, 31454 MiB, 0 %, 0 %, 31, 31.25 W"], "nvidia_smi_compute_apps": ["GPU-0b98f1bf-f036-f0ae-f100-c2a7c6cdd55d, 2605247, /home/qiuyh/miniconda3/envs/openflyv2-eval/bin/python, 9298 MiB", "GPU-0b98f1bf-f036-f0ae-f100-c2a7c6cdd55d, 2661234, /home/qiuyh/workplace/AIC-VLN/assets/openfly/env_airsim_18/LinuxNoEditor/AirVLN/Binaries/Linux/AirVLN-Linux-Shipping, 1423 MiB", "GPU-0fc51669-72c9-7486-2236-b2f5b48514cb, 3514599, /usr/libexec/gnome-remote-desktop-daemon, 506 MiB"], "relevant_processes": ["root        2187  0.0  0.0 21-20:32:48 /usr/bin/python3 /usr/share/unattended-upgrades/unattended-upgrade-shutdown --wait-for-signal", "dinghf      7428  0.0  0.0  1-23:22:37 tmux new-session -d -s lightnav-view python3 lightnav-view/view.py", "dinghf      7430  0.0  0.0  1-23:22:37 python3 lightnav-view/view.py", "lius     1961525  0.0  0.0 20-19:52:57 python3 -m http.server 8000 --bind 0.0.0.0 --directory /home/lius/openfly_web", "qiuyh    2396692  0.0  0.0 13-20:51:21 /home/qiuyh/miniconda3/envs/aes-dem-vln-r01/bin/python -B annotation/R0.3-p0.1/serve.py --queue /home/qiuyh/workplace/AES-DEM-VLN/outputs/R0.3-p0.1/dataset/annotation_queue.json --capture /home/qiuyh/workplace/AES-DEM-VLN/outputs/R0.3-p0.1/capture_controlled --port 18766", "qiuyh    2413458  0.0  0.0 13-19:53:06 /home/qiuyh/miniconda3/envs/aes-dem-vln-r01/bin/python -B /home/qiuyh/workplace/AES-DEM-VLN/outputs/R0.3-p0.1/source/annotation/R0.3-p0.1/serve.py --queue /home/qiuyh/workplace/AES-DEM-V`
- 本实验仅使用自有进程与自有目录；未终止/修改其他用户进程、文件或 GPU 任务；未全局修改 CUDA/驱动/系统环境。GPU0 在启动时存在其他用户已运行任务，本实验仅在显存安全可共享（free≥15000 MiB）时使用该卡，并持续只读监控显存/利用率。

## 4. 资源与数据留存

- 大型 checkpoint / Replay / 权重保留在 `/data/citynav_mec/runs/p9_k/k9c/D_<algo>/`；完整训练历史副本在 `data/training_history_<algo>.jsonl`（SHA256 见完成清单）；报告/图/源数据提交 Git；`/data` 磁盘使用见监控与完成清单。
