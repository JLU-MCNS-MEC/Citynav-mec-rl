# K8-C GPU 与资源使用报告（启动前初版）

生成时间：2026-12-17 22:31:11。最终版将在全部训练完成后由 GPU 采样历史/训练日志重生成。

## 1. 启动前只读 nvidia-smi 快照
| GPU | 型号 | 已用 MiB | 空闲 MiB | 利用率 |
|---|---|---:|---:|---:|
| GPU0 | NVIDIA GeForce RTX 5090 | 12 | 32100 | 0% |
| GPU1 | NVIDIA GeForce RTX 5090 | 8 | 32103 | 0% |
| GPU2 | NVIDIA GeForce RTX 5090 | 642 | 31470 | 0% |

- 只读计算进程：`['GPU-0fc51669-72c9-7486-2236-b2f5b48514cb, 3514599, /usr/libexec/gnome-remote-desktop-daemon, 506']`（用户已有系统进程，如 gnome-remote-desktop；本实验不触碰任何他人进程/环境）。
- 计划：3 GPU，每卡最多 2 训练进程，全局最多 6 并发；动态检查空闲显存与安全余量；只读采样写入 `/data/citynav_mec/logs/p9_k8c/gpu_history.csv`（每 45 秒）。

## 2. 资源与留存
- 训练输出：`/data/citynav_mec/runs/p9_k/k8c/K8-C{1,2}/D_<algo>/`；checkpoint 每 100 局 last.pt、每 500 局 stage_*.pt，保留服务器不提交 Git；Git 中记录路径/配置/SHA256。
- 日志：`/data/citynav_mec/logs/p9_k8c/`；仓库仅提交代码/配置/统计/图/报告/源数据。
