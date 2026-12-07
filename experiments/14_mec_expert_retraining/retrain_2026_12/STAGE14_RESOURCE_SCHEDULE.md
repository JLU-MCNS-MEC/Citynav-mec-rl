# Stage 14 双 GPU 资源与队列安排

日期：2026-12-07

## 1. GPU 使用原则

- 只用 **GPU 0 / GPU 2**；GPU 1 属于其他用户，禁止使用、终止或干扰。
- 每个 GPU 同时只运行 **一个主要训练进程**；不使用 DDP。
- 一个模型训练结束后，**立即在同一 GPU** 上跑该模型的 2498 条 Val-Seen 闭环；
  另一张 GPU 继续训练。评测结束后该 GPU 再启动队列中的下一个模型。
- 显存不足/OOM：暂停该队列并汇报，不盲目重启；绝不通过改小 batch/改配置绕过。

## 2. 当前 GPU 占用（2026-12-07 11:56，只读观测）

| GPU | 显存占用 | 利用率 | 归属 |
|---|---:|---:|---|
| 0 | 20,976 / 32,607 MiB | 92% | qiuyh（AirVLN 评测） |
| 1 | 9,911 / 32,607 MiB | 15% | qiuyh；**本任务禁用** |
| 2 | 25,406 / 32,607 MiB | 4% | qiuyh（评测/仿真） |

**结论：当前 GPU 0/2 均被其他用户占用，不满足启动条件。** 正式训练必须等
GPU 0 和 GPU 2 都有足够空闲显存后再启动；不得干扰 qiuyh 的进程。

## 3. 显存预算（历史 smoke/实测）

| 模型 | 历史峰值 | 启动最低空闲（峰值 + 2 GB margin） |
|---|---:|---:|
| Small-R3 | 1.64 GB | 3.6 GiB |
| Medium | 4.04 GB | 5.9 GiB |
| Transformer-S | 10.08 GB | 11.7 GiB |
| Transformer-M-R3 | 21.2 GB | 22.3 GiB |
| Large-R4 | 28.29 GB（grad checkpoint，历史 smoke 28.29 GB） | 29.0 GiB |

Large-R4 需要 GPU 几乎完全空闲；如果同卡有其他进程占用 >2.5 GB，队列会拒绝
启动并写诊断。

## 4. 队列

```
GPU 0: Small-R3 -> Transformer-S -> Large-R4
GPU 2: Medium    -> Transformer-M-R3
```

说明：这是按历史耗时/显存做的初始方案。Large-R4 是长杆（约 45–48 h），
放在 GPU 0 最后；GPU 2 的 TM-R3 约 22 h。实际启动时若显存/占用变化，
可在 `configs/schedule.json` 调整队列，但**不得改变模型配置**。

## 5. 磁盘与备份

| 内容 | 路径 | 预计大小 |
|---|---|---:|
| RGBD（重建） | `/data/citynav_mec/datasets/rgbd` | 2.6 GB / 21 图 |
| Stage03 标签 | `/data/citynav_mec/datasets/stage03_labels` | 44 MB |
| candidates24 | `/data/citynav_mec/features/11b_cache/candidates24` | ~1 GB |
| 11B 特征缓存 | `/data/citynav_mec/features/11b_cache` | ~81 GiB |
| train memmap | `/data/citynav_mec/features/11b_data/train_seen_memmap` | ~81 GiB |
| Stage14 checkpoints | `/data/citynav_mec/runs/stage14/<model>` | 约 30 GB（Large last≈12.4GB） |
| 评测输出 | `/data/citynav_mec/evaluations/stage14/<model>` | 每模型 <2 GB |
| 日志/报告 | `/data/citynav_mec/logs/` | <1 GB |
| NAS 备份 | `/mnt/mcns-nas/zhangty/citynav_mec/` | best.pt + reports |

`/data` 当前可用约 6.2 TB，足够；NAS 可用约 7 TB。

## 6. 启动与监控

```bash
cd /home/zhangty/workspaces/Citynav-mec-rl/experiments/14_mec_expert_retraining/retrain_2026_12

# 只打印命令/队列，不占 GPU
scripts/run_stage14_queues.sh --dry-run

# 正式启动（人工显式命令；cron/开机绝不调用）
scripts/run_stage14_queues.sh

# 只跑单个模型（调试/重跑）
scripts/run_stage14_queues.sh --model small_r3 --gpu 0
```

监控（已安装 cron，只读）：

- 每 5 分钟：逐 epoch 对比 `run_epoch_report.sh --quiet`
- 每 30 分钟：健康 + ETA `run_health_report.sh`
- 报告：`/data/citynav_mec/logs/stage14/`、`/data/citynav_mec/logs/health/latest.md`
- 状态：`/data/citynav_mec/runs/stage14/scheduler_state.json`

## 7. 安全默认

- `run_stage14_queues.sh` 未被 crontab 引用；开机恢复不启动训练。
- watchdog 的 `auto_restart_enabled` 保持 `false`；Stage14 队列失败即停，
  不做自动重启。
- 不真实重启服务器、不主动断 SSH 测试。
