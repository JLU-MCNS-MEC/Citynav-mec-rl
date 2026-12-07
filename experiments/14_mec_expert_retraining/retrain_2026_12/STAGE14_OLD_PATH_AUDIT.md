# 旧服务器绝对路径审计

日期：2026-12-07
目的：确认哪些历史脚本仍含旧服务器路径、新的 Stage 14 工作流是否已完全绕开。

## 1. 扫描结果

在以下目录扫描 `/home/jlu-mcns`、`/home/20261024_1`、`/mnt/hdd2t`、
`/mnt/hdd8t`、`/mnt/newhome`：

| 目录 | 含旧路径文件数 |
|---|---:|
| `experiments/14_mec_expert_retraining` | 22 |
| `experiments/17_dual_objective_mec_association` | 42 |
| `experiments/11_teacher_geometry_ablation` | 4 |
| `experiments/06_closed_loop_success_rate` | 1 |
| `experiments/10_goal_query_mec_training` | 4 |

**历史文件全部保留、不修改。**

## 2. Stage 14 关键历史脚本与处理方式

| 文件 | 旧路径 | 新工作流处理 |
|---|---|---|
| `small_r3_original_architecture/train_small_r3.py` | `os.environ.setdefault("CITYNAV_DATA", "/home/20261024_1/...")` | 队列已 `export CITYNAV_DATA=/data/citynav_mec/datasets/citynav_data`，setdefault 不生效 |
| `small_r3_original_architecture/eval_small_r3.py` | 同上 | 同上 |
| `train_expert.py` | 数据路径为仓库相对 `11B/results/data/train_seen_memmap` | 用软链指向 `/data/citynav_mec/features/11b_data` |
| `stability_revision/train_stable.py` | 默认 norm 为仓库相对；数据为仓库相对 | 显式传新 norm 文件；memmap 软链 |
| `stability_revision/prepare_normalizer.py` | `DATA=/home/jlu-mcns/citynav-ssd/11B/train_seen_memmap` | 改用新脚本 `recompute_normalizer.py` |
| `build_val_teacher_11b.py` | `DATA=/mnt/hdd2t/...`、`GROUND=/tmp/...` | 新包装 `build_val_teacher.py` 覆盖 |
| `run_small_r3.sh` / `run_stage14_queue.sh` / `run_after_*.sh` / `run_*_continuation.sh` / `run_tm_r3*.sh` / `run_large_r4*.sh` | 旧 Python `/home/jlu-mcns/...` 与旧 DATA | **不运行**；新队列 `queue_stage14.py` 用新 venv/新路径 |
| `large_r4_lr_continuation/resume` 脚本、`supervise_large_r4.sh` | 旧路径 | **不运行**；新队列的续训逻辑重写 |
| `eval_val_seen*.py` | `CITYNAV_DATA` 默认旧路径 | 队列设置新 `CITYNAV_DATA` |
| `pipeline.py` | `DATA` 默认旧路径 | `CITYNAV_DATA` 环境变量覆盖 |
| P9-F/P9-G 的 `run_p9g_queue.sh` / `p9g_boot_recover.sh` | 旧 Python/旧 DATA | **禁止运行**；见 P9 restart plan |

## 3. 新工作区检查

`retrain_2026_12/scripts/` 中没有任何旧服务器**可执行路径**；所有新路径为：

```
/data/citynav_mec/datasets/rgbd
/data/citynav_mec/datasets/stage03_labels
/data/citynav_mec/datasets/citynav_data
/data/citynav_mec/features/11b_cache
/data/citynav_mec/features/11b_data
/data/citynav_mec/runs/stage14
/data/citynav_mec/evaluations/stage14
/data/citynav_mec/logs
```

旧路径只出现在文档中（作为缺失资产来源/恢复说明），不会被执行。

## 4. 结论

- 历史脚本保持原样，满足“不覆盖历史结果/不修改原实验”；
- 新队列显式设置 `CITYNAV_DATA`、venv、输出目录，完全绕开旧路径；
- 旧 queue/recover/supervise 脚本禁止用于本次重训。
