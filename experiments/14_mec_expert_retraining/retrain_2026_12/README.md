# Stage 14 Retrain 2026-12 — 五专家重训工作区

独立工作区，不修改任何历史实验目录。所有大产物写入 `/data/citynav_mec/`，
代码/配置/报告留在 Git 仓库。

## 当前状态（2026-12-07）

- 模型/配置/队列/报告工具：**已准备并测试**。
- 数据：21/24 必需地图 rgbd 可用；**缺 cambridge_block_6/7/9**；
  candidates24/11B 特征/memmap **未构建**。
- 正式训练：**未启动**，等待用户明确命令。
- GPU 0/2 当前被其他用户占用；GPU 1 禁用。

## 目录

```
retrain_2026_12/
├── configs/schedule.json          五模型/双 GPU 队列/历史基准
├── data/val_seen_ids.txt          2498 Val-Seen ids
├── scripts/
│   ├── build_rgbd_from_ply.py     PLY -> north-up PNG + max-Z TIF（已用）
│   ├── build_stage03_labels.py    Stage03 四动作标签（已用）
│   ├── build_val_teacher.py       Val-Seen teacher（nDTW 参考）
│   ├── build_candidates24.py      candidates24（待 GPU）
│   ├── build_features_11b.sh      11B 特征缓存（待 GPU + 3 张地图）
│   ├── materialize_11b.sh         特征 -> memmap + ep_ranges（待缓存）
│   ├── recompute_normalizer.py    新 memmap 上的 Train-only 归一化统计量
│   ├── recompute_normalizer.sh    同上（包装）
│   ├── make_ep_ranges.py          episode -> state range
│   ├── prepare_data_root.sh       CITYNAV_DATA/软链布局
│   ├── verify_checkpoint.py       best/last 完整性校验
│   ├── queue_stage14.py           双 GPU 训练+评测队列
│   ├── epoch_report.py            逐 epoch 历史对比/五模型表/ETA
│   ├── health_report.py           30 分钟健康汇报
│   ├── run_stage14_queues.sh      人工启动入口（cron 不调用）
│   ├── run_epoch_report.sh        cron 包装（只读）
│   └── run_health_report.sh       cron 包装（只读）
├── STAGE14_*.md                   8 份准备/审计报告（含旧路径审计）
└── STAGE17_P9_FG_RESTART_PLAN.md  P9-F/G 新专家池方案
```

## 常用命令

```bash
cd /home/zhangty/workspaces/Citynav-mec-rl/experiments/14_mec_expert_retraining/retrain_2026_12

# 数据准备（仅在缺失资产补齐后）
bash scripts/prepare_data_root.sh
GPU=0 bash scripts/build_candidates24.sh
GPU=0 bash scripts/build_features_11b.sh
bash scripts/materialize_11b.sh
bash scripts/recompute_normalizer.sh   # Train-only 统计量

# 队列 dry-run（不占 GPU）
scripts/run_stage14_queues.sh --dry-run

# 正式训练（需要用户明确授权；不会由 cron/开机触发）
scripts/run_stage14_queues.sh

# 单模型
scripts/run_stage14_queues.sh --model small_r3 --gpu 0

# 报告
python -I scripts/epoch_report.py --quiet
python -I scripts/health_report.py
```

## 监控与日志

- 逐 epoch：`/data/citynav_mec/logs/stage14/<model>/`
- 五模型表：`/data/citynav_mec/logs/stage14/FIVE_MODEL_EPOCH_COMPARISON.md`
- ETA：`/data/citynav_mec/logs/stage14/ETA.md`
- 健康：`/data/citynav_mec/logs/health/latest.md`
- 调度状态：`/data/citynav_mec/runs/stage14/scheduler_state.json`

## 安全约束

- 不使用 sudo；不改系统目录/其他用户文件；
- 不使用 GPU 1；不覆盖历史结果；
- 失败即停，不盲目重启；OOM 暂停并汇报；
- 不真实重启服务器、不主动断 SSH；
- 论文初稿未找到；输入契约以 10C 文档 + 实际代码为准。
