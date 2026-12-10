# CityNav-MEC-RL — Claude Code 项目指南

## 项目概况

- 仓库：`/home/zhangty/workspaces/Citynav-mec-rl`
- 当前分支：`exp/citynav-mec-fixed50m-topdown`
- 当前协议见 `README.md` 与 `experiments/STATUS.md`；Stage 17 文档在
  `experiments/17_dual_objective_mec_association/stage17d/`。
- 主要训练入口（Stage 17D-P9 系列）：
  `experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/scripts/train_p9g.py`
  （`--algorithm dqn|ppo|sac|ddpg|td3`，`--out <run_dir>`，`--resume <ckpt>`）。

## 本机环境（s8030，用户 zhangty）

- Python 虚拟环境：`/home/zhangty/envs/citynav-mec/bin/python`（torch cu128，
  支持 RTX 5090 sm_120；安装记录见 `~/.local/state/citynav/`）。
- GPU：3 × RTX 5090。2026-12-07 用户明确授权 Stage 14 使用 GPU 0/1/2；
  其他任务占用 GPU 1 前仍需确认。启动前用 `nvidia-smi` 确认空闲显存，
  禁止终止其他用户进程。
- 共享数据（只读）：
  - `CITYNAV_DATA_ROOT=/data/datasets/CityNav/data`
  - `CITYNAV_CITYNAV_SUBDIR=citynav`
  - `CITYNAV_PLY_ROOT=/data/datasets/CityNav/sensaturban/ply`
  - 共享数据缺少项目旧协议需要的 `data/rgbd/`（Stage 05/06 复现需要另行准备）。
- 本地数据盘：`/data`；NAS：`/mnt/mcns-nas`（只读取，不修改他人目录）。
- 统一日志：`/data/logs/citynav-mec/`；运维脚本：`/home/zhangty/citynav_ops/`。
- 快捷命令：`cnav`（进入/创建固定 tmux 工作区）、`cnav-status`（只读状态）。

## 固定 tmux 工作区

会话 `citynav_mec_hetero_rl`，窗口：`0 claude` / `1 project` / `2 train`。
SSH 断开不影响会话；服务器重启由用户级 `@reboot` crontab 调用
`~/citynav_ops/bin/boot_recover.sh` 恢复。恢复流程**绝不自动启动训练**。

## Watchdog 与运行托管

- 配置：`~/citynav_ops/watchdog/config.json`，默认
  `auto_restart_enabled=false`（只监控，不自动重启）。
- 登记：`state/runs.json`；只有 `enabled=true` 且至少人工启动过一次的运行
  才可能被自动恢复。恢复前会校验 checkpoint、回退损坏文件、备份并截断
  `history.jsonl` 中大于 checkpoint episode 的记录。
- 显式启动 P9-G（含前置检查，绝不自动运行）：
  `~/citynav_ops/bin/launch_p9g.sh --algorithm dqn --device 0 --check`
- 状态：`cnav-status`、`~/citynav_ops/bin/report_status.sh`、
  `~/citynav_ops/reports/latest_status.md`
- 停止托管运行：`watchdog.py stop --name <run>`（同时禁用自动恢复）
- Watchdog 测试：`cd ~/citynav_ops/tests && ~/envs/citynav-mec/bin/python -I run_watchdog_tests.py`
- 详细说明：`~/citynav_ops/README.md`

## Stage 14 五专家重训（2026-12）

- 工作区：`experiments/14_mec_expert_retraining/retrain_2026_12/`；
  所有新训练写入 `/data/citynav_mec/runs/stage14/`，不覆盖历史结果。
- 启动入口：`scripts/run_stage14_queues.sh`；用户已授权数据校验通过后由
  `scripts/run_data_pipeline.sh` 自动启动正式训练。未被 cron/开机恢复引用。
- 数据状态：24/24 RGBD 已校验；candidates24 完成；11B 特征并行构建中，
  之后物化 memmap、重算 Train-only 归一化并校验完整池。
- 当前队列：GPU 0 = Small-R3→Medium；GPU 1 = Large-R4；
  GPU 2 = TM-R3→TS。训练完立即同卡跑 2498 条 Val-Seen，再启动下一个模型。
- 汇报机制：`scripts/event_monitor.py` 由 cron 每 2 分钟检查，仅在新 epoch、
  模型完成、异常或距上次报告满 30 分钟时生成简洁报告，写入
  `/data/citynav_mec/logs/monitor/latest.md`；逐 epoch 明细在
  `/data/citynav_mec/logs/stage14/`。
- 详细配置与差异：`STAGE14_RETRAIN_CONFIG_MATRIX.md`；
  准备总报告：`STAGE14_RETRAIN_PREPARATION_REPORT.md`。

## 实验状态与恢复（重要）

- **实验状态文档：`EXPERIMENT_STATE.md`**。训练启动、正常结束、异常退出、
  断点恢复后，必须更新该文档。
- 断点续训审计：`/home/zhangty/citynav_ops/reports/P9_G_RESUME_AUDIT_2026-12-07.md`。
- `history.jsonl` 是追加写。从较早 checkpoint 恢复前，必须先备份并截断
  `episode > checkpoint.episode` 的行，否则会产生重复 episode 记录。
- watchdog 默认**只监控不重启**；只有在 `~/citynav_ops/state/runs.json` 中显式
  登记并启用、且 checkpoint 通过校验后才允许自动恢复。
- 自动上下文压缩不能代替文档持久化：上下文接近阈值前，先把实验状态写入
  `EXPERIMENT_STATE.md`。

## 硬性约束

- 不使用 `sudo`；不修改 `/etc`、`/usr/local`、系统 Python、其他用户目录。
- 不修改奖励函数、训练超参数、实验配置；不删除 checkpoint、数据和 Git 历史。
- 启动/终止训练、覆盖 checkpoint、任何破坏性操作前先询问用户；
  Stage 14 使用 GPU 1 已获授权，其他任务占用 GPU 1 前仍需确认。
- **停止训练必须等当前 epoch 完成**，确认 `last.pt` 与
  `training_history.jsonl` 已落盘且 checkpoint 的 epoch 与最后一条 history
  一致后再停；除 OOM/进程崩溃等不可控异常外，不得中途杀训练进程
  （中途停止会丢失当前 epoch，无法从断点恢复）。
- 已知阻塞：Stage 14 的 5 个 expert checkpoint（`*.pt`）不在本机，
  `pool17.load_pool("p4")` 会失败；旧队列脚本中的 `/home/jlu-mcns/...`、
  `/home/20261024_1/Workspace/DATA` 路径在本机不存在，不可直接运行。

## 常用命令

```bash
# 测试
/home/zhangty/envs/citynav-mec/bin/python -m pytest

# 查看状态（只读）
cnav-status

# 训练（示例；启动前必须确认 GPU 与用户授权）
cd /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association
/home/zhangty/envs/citynav-mec/bin/python -I \
  p9_g_positive_linear_reward/scripts/train_p9g.py \
  --algorithm dqn --delay-weight 2.0 --delay-ref-ms 35000 \
  --episodes 4000 --save-every 100 --out p9_g_positive_linear_reward/runs/dqn
```
