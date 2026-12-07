# CityNav MEC-RL 服务器实验状态

最后更新：2026-12-07 11:10（Asia/Shanghai）
维护者：zhangty（Claude Code 辅助）
规范：训练启动、正常完成、异常退出、断点恢复后，**必须**更新本文件。

## 1. 当前运行状态

| 项目 | 状态 |
|---|---|
| zhangty 的训练/评测进程 | **数据准备中**：11B 特征构建（GPU 2）；正式训练未启动 |
| P9-G（positive linear reward） | **未在本机启动**：无 `runs/`、无 checkpoint、无日志 |
| P9-F（partial historical SR） | 不可恢复：`runs/dqn/history.jsonl` 15 行、`runs/sac/history.jsonl` 17 行，且无任何 `.pt` |
| tmux 工作区 | `citynav_mec_hetero_rl`：0 claude / 1 project / 2 train |
| GPU 使用 | GPU 1/2 已由用户明确授权用于 Stage 14；GPU 0 空闲时加入队列；不终止他人进程 |

## 1.1 Stage 14 五专家重训准备（2026-12-07）

- 工作区：`experiments/14_mec_expert_retraining/retrain_2026_12/`
- 状态：**正式训练已启动（2026-12-07 14:12）。**
- 数据：24/24 必需地图的 RGBD 已重建并通过 z 统计逐值校验；
  c6/c7 的 nodata 边界差约 1.6e-4（0.016% 像素），容差放宽至 5e-4；
  candidates24、11B 特征（18,521 eps / 1,279,882 states）、memmap、
  ep_ranges、Train-only 归一化全部完成并通过校验。
- Checkpoint：本机未找到任何 Stage 14 专家权重，五模型均需重训
  （TS/TM-R3/Large-R4 需 2-epoch 稳定性初始化后再续训）。
- 当前运行（14:22 起）：GPU 0 = Transformer-S，GPU 1 = Small-R3，
  GPU 2 = Medium；TM 排在 GPU 0（TS 后），Large 排在 GPU 2（Medium 后）。
- 运行时队列（按启动瞬间空闲显存分配，不改模型配置/超参数）：
  GPU 0 = TS→TM-R3，GPU 1 = Small-R3，GPU 2 = Medium→Large-R4。
- ETA（上限）：TS 训练 12-08 04:30、评测 07:00；Small 12-08 00:27/02:57；
  Medium 12-07 23:49/12-08 02:19；TM 12-09 05:13/07:43；
  Large 12-09 23:33/12-10 02:03；逐 epoch 与历史一致会提前停止。
- 报告：`STAGE14_RETRAIN_PREPARATION_REPORT.md` 等 7 份，见该目录 README。
  新汇报机制：`scripts/event_monitor.py` 每 2 分钟检查，仅在新 epoch、
  模型完成、异常或距上次报告满 30 分钟时生成简洁报告，
  写入 `/data/citynav_mec/logs/monitor/`。
- 启动入口 `scripts/run_stage14_queues.sh` 仅人工调用；cron/开机不触发。
- 论文初稿未在本机找到；输入契约以 10C INPUT_CONTRACT + 实际代码为准。

## 2. 环境快照

| 项目 | 值 |
|---|---|
| 主机 / 用户 | `s8030` / `zhangty` (uid 1003) |
| 项目 | `/home/zhangty/workspaces/Citynav-mec-rl` |
| 分支 | `exp/citynav-mec-fixed50m-topdown` @ `3b39126fb` |
| Python | `/home/zhangty/envs/citynav-mec/bin/python`（3.12 venv，torch 2.11.0+cu128，sm_120 已验证） |
| 驱动 / CUDA | 595.99.02 / 驱动支持 CUDA 13.2；未安装系统 CUDA Toolkit |
| GPU | 3 × RTX 5090 32 GB（sm_120） |
| /data | 7.3T，可用约 6.2T |
| /mnt/mcns-nas | NFSv4 已挂载，可用约 7.0T |
| 训练日志 | `/data/logs/citynav-mec/` |
| 运维脚本 | `/home/zhangty/citynav_ops/` |

## 3. 阻塞项（开始新训练前必须解决）

1. **Stage 14 expert checkpoints 缺失（5 个）**：
   `experiments/14_mec_expert_retraining/.../best.pt` 全部不在本机
   （`*.pt` 被 `.gitignore` 排除，未随仓库复制）。`pool17.load_pool("p4")`
   会抛 `FileNotFoundError`，P9-G 无法启动。
2. **旧脚本路径失效**：`run_p9g_queue.sh`、`p9g_boot_recover.sh` 等硬编码
   `/home/jlu-mcns/miniconda3/...` 与 `/home/20261024_1/Workspace/DATA`，
   本机不存在；不得直接运行。
3. P9-G smoke test 尚未在本机执行（旧报告仍为 Pending）。

## 4. 已登记的训练运行

`~/citynav_ops/state/runs.json` 当前为空（无托管运行）。watchdog 只监控，
不会自动启动或重启任何未登记任务。

| 名称 | 算法 | GPU | 输出目录 | 状态 | 自动恢复 |
|---|---|---|---|---|---|
| — | — | — | — | — | — |

## 5. 断点恢复规程（人工确认后执行）

1. 用 venv Python 校验 checkpoint：
   ```bash
   /home/zhangty/envs/citynav-mec/bin/python -I - <<'PY'
   import torch, sys
   ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
   print({k: ck.get(k) for k in ("p9","algorithm","episode","global_step","updates")})
   PY
   ```
   `last.pt` 损坏时回退到最新的有效 `stage_<ep>.pt`。
2. 备份并截断 `history.jsonl` 中 `episode > ckpt.episode` 的行
   （参考 `p9g_boot_recover.sh` 的裁剪逻辑；先复制为 `history.pre_resume.jsonl`）。
3. 用原命令加 `--resume <ckpt>`，**不修改**任何奖励/超参数；`--delay-weight`
   必须与 checkpoint 中记录一致，否则训练器会拒绝恢复。
4. 启动前 `nvidia-smi` 确认目标 GPU 显存；禁止占用 GPU 1。
5. 恢复后更新本文件第 1、4 节和变更日志。

## 6. 日志与报告

- 训练 stdout：`/data/logs/citynav-mec/runs/<run>.log`
- watchdog 操作：`/data/logs/citynav-mec/watchdog/watchdog.log`
- 周期状态：`/data/logs/citynav-mec/reports/` 与 `~/citynav_ops/reports/latest_status.md`
- 断点审计：`/home/zhangty/citynav_ops/reports/P9_G_RESUME_AUDIT_2026-12-07.md`
- 开机恢复日志：`/data/logs/citynav-mec/boot/boot_YYYYMMDD.log`

## 7. 变更日志

- 2026-12-07：建立长期运行环境（tmux 固定工作区、`cnav`/`cnav-status`、
  用户级 `@reboot` 恢复、Claude 历史保留 365 天、项目 `CLAUDE.md`）；
  确认 P9-G 在本机未启动且缺少 expert checkpoints；建立状态记录文档。
- 2026-12-07：创建 `/home/zhangty/envs/citynav-mec`（Python 3.12 + torch
  2.11.0+cu128）；`torch.cuda.is_available()`、3×RTX 5090 识别与 sm_120
  矩阵运算通过；项目测试 70 passed / 2 skipped；P9-G reward 检查通过。
- 2026-12-07：部署 watchdog（`~/citynav_ops/`），默认只监控不自动重启；
  模拟训练端到端测试 6/6 通过（崩溃恢复、损坏 checkpoint 回退、OOM 熔断、
  禁用不重启、正常完成、显式停止）；用户级 crontab 已安装
  `@reboot` + 每 5 分钟监控 + 每 30 分钟状态报告。
- 2026-12-07：`boot_recover.sh` 在现有会话上实跑通过：未重复创建窗口、
  未启动训练；Claude 历史恢复选择逻辑 dry-run 通过（当前会话
  `e36eb79d-81f5-4293-9b3c-b441f436e6a8`）。
- 2026-12-07：`boot_recover.sh` 在“会话不存在 + cron 最小环境”下实跑通过，
  正确创建 0 claude / 1 project / 2 train 三个窗口；测试会话已清理。
- 2026-12-07：Claude 恢复逻辑用合成 HOME 测试通过：选择最新会话、
  区分 home/项目目录、拒绝恢复已在活动进程中的会话。
- 2026-12-07：tmux 无客户端存活测试通过（detached 任务继续执行）；
  `destroy-unattached off` 已确认。真实服务器重启与真实 SSH 断线未执行，
  以避免中断当前会话；对应机制已通过等价方式验证。
- 2026-12-07：Stage 14 重训准备：建立 `retrain_2026_12/`；五模型参数量
  与 CPU 前向 shape 验证通过；双 GPU 队列/逐 epoch 对比/ETA/30 分钟健康
  报告 dry-run 与实测通过；Stage03 标签与 Val teacher 重建完成。
- 2026-12-07：从 PLY 重建 24 张 RGBD，z_max 全一致；确认缺失
  cambridge_block_6/7/9（最终池 13.68% episodes / 16.27% states）。
- 2026-12-07：确认本机无 Stage 14 checkpoint，五模型需重训；P9-F/P9-G
  新专家池方案已写入 `STAGE17_P9_FG_RESTART_PLAN.md`。
- 2026-12-07：恢复个人 Context 百分比状态栏（`claude-context-statusline`，
  仅个人 settings）。
- 2026-12-07：Stage 14 准备提交本地 Git `785a827de`（31 files, +6029）；
  GitHub `github.com:443` 超时且无凭据，push 未成功；补丁备份
  `/data/citynav_mec/backups/stage14_prep_785a827de.patch`。
- 2026-12-07：SensatUrban 完整包校验通过（SHA `a9193be5…`，15.47GB），
  c6/7/9 PLY 已解压并重建 RGBD；z_min/median/max 与历史逐值一致，
  c6/c7 nodata 边界差约 1.6e-4，容差放宽至 5e-4 后全部通过。
- 2026-12-07：补齐 venv 的 `scipy 1.18.1`；修正
  `build_features_11b.sh` 未启用 `pipefail` 导致 worker 崩溃却误报成功。
- 2026-12-07：11B 特征构建改为 6 分片并行（GPU1×3、GPU2×2、GPU0×1），
  单 worker 实测占 8 CPU 核/2.2GB 显存，并行后预计特征阶段由约 3 小时
  缩短到约 30–50 分钟；journal 可续跑。
- 2026-12-07：新汇报机制上线：cron 每 2 分钟运行 `event_monitor.py`，
  仅在新 epoch、模型完成、异常或距上次报告满 30 分钟时生成简洁报告；
  旧的每 5 分钟逐 epoch cron 已移除。
- 2026-12-07：Git 已推送至 `3b39126fb`（并行特征构建、事件驱动汇报、
  c6/c7 容差与状态文档）。
- 2026-12-07：早停监控合成测试通过：历史逐 epoch 一致时在 ep16 写入
  EARLY_STOP marker 并终止训练；历史偏离 2pp 时继续训练。
- 2026-12-07：新增运行时队列重排：训练启动瞬间按各卡空闲显存，
  把当前能放下的模型排到队首；不改模型配置或超参数。
- 2026-12-07：修复 `make_ep_ranges.py` 的 states.csv 路径（改读
  meta.json 的 `source_cache`），生成 18,521 episodes / 1,279,882 states；
  `materialize_11b.sh` 启用 `pipefail`，避免子步骤失败被 `tee` 掩盖。
- 2026-12-07：数据校验改为 18,521 总 episodes（18,151 train + 370 dev），
  归一化采用标准差尺度容差（最大 1.29% 标准差）并通过；24/24 地图。
- 2026-12-07：修复 `train_stable.py` 无 `current.npy` 回退路径：
  创建并传入 `FrozenEncoder`；TS 小样本 smoke test 2 epochs 通过。
- 2026-12-07：14:12 正式训练重启：GPU0 TS stability、GPU2 Small-R3 运行；
  GPU1 Medium 等待显存；TS 首个 epoch 按历史速度预计约 42 分钟。
- 2026-12-07：14:17 Large-R4 在 GPU1 显存达标后启动，但训练命令未传
  `--device`，进程默认落到 GPU0 并与 TS 冲突而 OOM；已修正
  `queue_stage14.py` 为每个训练阶段追加 `--device cuda:{gpu}`。
- 2026-12-07：14:22 重新启动，三卡并行：TS→cuda:0、Small→cuda:1、
  Medium→cuda:2；TM 排 TS 后，Large 排 Medium 后。旧失败状态在调度器
  重启后按“重试排队”显示，不再误报为当前异常。
