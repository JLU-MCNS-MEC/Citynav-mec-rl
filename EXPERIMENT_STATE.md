# CityNav MEC-RL 服务器实验状态

最后更新：2026-12-08 12:20（Asia/Shanghai）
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
- 状态：**正式训练进行中（2026-12-08 12:20）。**
- 数据：24/24 必需地图的 RGBD 已重建并通过 z 统计逐值校验；
  c6/c7 的 nodata 边界差约 1.6e-4（0.016% 像素），容差放宽至 5e-4；
  candidates24、11B 特征（18,521 eps / 1,279,882 states）、memmap、
  ep_ranges、Train-only 归一化全部完成并通过校验。
- Checkpoint：本机未找到任何 Stage 14 专家权重，五模型均需重训
  （TS/TM-R3/Large-R4 需 2-epoch 稳定性初始化后再续训）。
- 当前运行：GPU 0 = Transformer-M-R3（epoch 6）；GPU 1 = Large-R4
  （21:48 起从 ep8 checkpoint 以 workers=3 续跑 ep9）；GPU 2 = Medium
  （21:47 暂停，最后 checkpoint ep7；其余为 qiuyh 任务）。
  Transformer-S 与 Small-R3 训练、2498 条闭环评测均已完成并退出 GPU。
- 已完成结果：Small-R3 于 11:12 在 ep18 按早停规则正常结束，best F1
  0.6132@15，闭环 SR 41.79%（历史 43.76%）；Transformer-S 于 ep11 早停，
  best F1 0.6319@1，闭环 SR 46.88%（历史 63.01%）。
- Medium：12:10 自动续训，断点 `medium/checkpoints/Medium/last.pt`（epoch 0，
  best F1 0.5008，含 optimizer/scheduler/RNG），当前运行 epoch 1。
- ETA（按最近完成 epoch 保守估计）：Medium 训练 12-10 03:09、评测 05:39；
  TM 12-09 11:31 / 14:01；Large 12-09 19:40 / 22:10。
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
- 2026-12-07 18:36：为把 GPU2 改回 Small→Medium 串行，停止了并行的
  Medium；checkpoint 只在 epoch 末保存，epoch 1 未落盘，最后断点为
  epoch 0（18:00，best 0.5008）。已确认 checkpoint 含 model/optimizer/
  scheduler/RNG，aux 队列会在 Small 训练+闭环评测后自动 `--resume`，
  从 epoch 1 重跑。新增硬规则：停止训练必须等 epoch 边界并核对
  `last.pt`/`training_history.jsonl` 已落盘，除 OOM/崩溃外不得中途杀。
- 2026-12-08 08:05：Transformer-S 在 ep11 早停（patience=10，best@1）；
  09:39 完成 2498 条闭环评测，SR 46.88% / OSR 50.92% / SPL 41.66%。
- 2026-12-08 09:39：TM-R3 在 GPU0 启动 2-epoch 稳定性训练；
  12:16 完成 ep1，best F1 0.6216@1，随后交接 continuation。
- 2026-12-08 11:12：Small-R3 在 ep18 按早停监控于 epoch 边界正常结束
  （best 0.6132@15，历史 best 0.6107@16）；12:10 完成 2498 条闭环评测，
  SR 41.79% / OSR 42.83% / SPL 39.42%，随后自动退出 GPU2。
- 2026-12-08 11:53：Large-R4 完成 ep6（F1 0.6226，best 0.6315@4），继续训练。
- 2026-12-08 12:10：Medium 在 GPU2 从 epoch 0 checkpoint 自动 `--resume`，
  当前运行 epoch 1；Small 已完成，串行约束满足。
- 2026-12-08 12:38：Large-R4 在 ep7 update 2600/9804 报
  `torch.AcceleratorError: CUDA error: the launch timed out and was terminated`；
  ep6 的 `last.pt`（11:53）与 history 均已落盘，queue 停止且未盲目重试。
  GPU1 空闲后 smoke test 通过（20 次 4096² FP16 matmul 正常）。
- 2026-12-08 12:41：Large-R4 在 tmux `citynav_stage14_large` 中从
  `checkpoints/last.pt`（epoch 6，cosine offset 49015）重启，重跑 ep7。
- 2026-12-08 13:11：Medium 完成续训后的 ep1，F1 0.5590（ep0→1 +5.8pp，
  历史 +6.5pp，方向一致），best 0.5590@1 vs 历史 0.6025@15（-4.3pp）；
  单 epoch 61 分钟，继续 ep2。
- 2026-12-08 14:04：Medium 完成 ep2，F1 0.5474（ep1→2 -1.2pp，
  历史 -1.9pp，方向一致），best 仍为 0.5590@1；单 epoch 51 分钟，
  继续 ep3。期间因 mid-epoch checkpoint 小样本测试造成 /data I/O 竞争，
  Medium 曾从 8000/9804 停滞约 9 分钟，测试结束后恢复，未丢数据。
- 2026-12-08 14:56：TM-R3 完成 ep2，F1 0.6256（ep1→2 +0.4pp，
  历史 +0.4pp，方向一致），best 0.6256@2 vs 历史 0.6407@15（-1.5pp）；
  单 epoch 82 分钟，继续 ep3。
- 2026-12-08 15:02：Medium 完成 ep3，F1 0.5602（ep2→3 +1.3pp，
  历史 +2.0pp，方向一致），best 更新为 0.5602@3 vs 历史 0.6025@15
  （-4.2pp）；单 epoch 58 分钟，继续 ep4。
- 2026-12-08 15:27：Large-R4 完成 ep7，F1 0.6231（ep6→7 +0.1pp，
  历史 +0.0pp，方向一致），best 仍为 0.6315@4 vs 历史 0.6305@16
  （+0.1pp）；单 epoch 158 分钟，继续 ep8。
- 2026-12-08 16:18：Medium 完成 ep4，F1 0.5574（ep3→4 -0.3pp，
  历史 +0.9pp，方向不一致），best 仍为 0.5602@3 vs 历史 0.6025@15
  （-4.2pp）；单 epoch 75 分钟，继续 ep5。
- 2026-12-08 16:50：TM-R3 完成 ep3，F1 0.6224（ep2→3 -0.3pp，
  历史 -0.1pp，方向一致），best 仍为 0.6256@2 vs 历史 0.6407@15
  （-1.5pp）；单 epoch 109 分钟，继续 ep4。
- 2026-12-08 18:08：Medium 完成 ep5，F1 0.5410（ep4→5 -1.6pp，
  历史 -1.6pp，方向一致），best 仍为 0.5602@3 vs 历史 0.6025@15
  （-4.2pp）；单 epoch 107 分钟，继续 ep6。
- 2026-12-08 18:45：主机内存告急（94GB 用满、swap 7GB 满，系统停止
  后台汇报等待器）。按用户决定，TM/Large 保持正常运行；Medium 在
  ep6 边界 checkpoint 落盘后暂停，待 `MemAvailable>=20GB` 且
  GPU2 空闲>=7GB 时自动以 workers=3 续训。守卫脚本：
  `~/citynav_ops/bin/stage14_medium_guard.sh`，tmux
  `citynav_stage14_medium_guard`，暂停标记
  `/data/citynav_mec/runs/stage14/medium_PAUSED.json`。
- 2026-12-08 19:39：Large-R4 完成 ep8，F1 0.6312（ep7→8 +0.8pp，
  历史 +1.1pp，方向一致；累计 7/8 一致），best 仍为 0.6315@4 vs
  历史 0.6305@16（+0.1pp）；进入 ep9。
- 2026-12-08 20:05：TM-R3 完成 ep4，F1 0.6315（ep3→4 +0.9pp，
  历史 +1.0pp，方向一致；累计 4/4 一致），best 更新为 0.6315@4 vs
  历史 0.6407@15（-0.9pp）；进入 ep5。
- 2026-12-08 20:07：主机仅约 8.8GB available、GPU1 仅 96MB 空闲；
  按用户决定在 ep9 中途紧急暂停 Large-R4，丢失 ep9 已跑约 20 分钟，
  从 ep8 `last.pt` 可无损续训。守卫脚本
  `~/citynav_ops/bin/stage14_large_guard.sh`，tmux
  `citynav_stage14_large_guard`，暂停标记
  `/data/citynav_mec/runs/stage14/large_PAUSED.json`；待
  `MemAvailable>=20GB` 且 GPU1 空闲>=29000MiB 后自动 workers=3 续训。
- 2026-12-08 20:10：按用户指示取消 Medium 的暂停计划（Large 暂停已
  释放内存，Medium 与 TM 继续并行训练）；已停止
  `citynav_stage14_medium_guard`，Medium 未暂停、无进度丢失。
- 2026-12-08 20:12：GPU1 上被杀 Large 进程的 PID 4156546 已从 OS 消失，
  但 nvidia-smi 仍显示其占用 24580 MiB（驱动上下文未释放），GPU1 空闲
  仅约 4.1GB；Large 守卫继续等待。GPU2 当前空闲约 12.6GB，即使暂停
  Medium 也只有约 17.9GB，低于 Large 所需的 29027 MiB，因此暂不能把
  Large 放到 GPU2。
- 2026-12-08 20:15：查明 GPU1 残留上下文来自 Large 的 8 个孤儿
  `pt_data_worker`（PPID=1，PID 271922-271933），不是其他用户任务；
  已清理。GPU1 占用从 28.0GB 降到 3.4GB，空闲约 28.7GB；主机
  available 回到约 44GB。
- 2026-12-08 20:15：Medium 完成 ep6，F1 0.5701（ep5→6 +2.9pp，
  历史 +3.5pp，方向一致；累计 4/6 一致），best 更新为 0.5701@6 vs
  历史 0.6025@15（-3.2pp）；单 epoch 125 分钟，继续 ep7。
- 2026-12-08 20:19：清理 Large 孤儿 worker 后 GPU1 空闲 28.7GB；按实测
  占用 24.6GB 将调度器峰值门槛调为 26.5GB（仅内存准入，不改训练配置），
  Large 在 tmux `citynav_stage14_large_resume` 中从 ep8 `last.pt`
  （cosine offset 68621）以 workers=3 续跑 ep9。GPU2 仍不足以容纳
  Large，未使用 GPU2。
- 2026-12-08 21:33：Large ep9 约 2600/9804 时进程消失（日志无 traceback，
  GPU1 显存立即释放，疑似主机 OOM），队列也随之退出；最后 durable
  checkpoint 为 ep8，ep9 约 1 小时进度丢失；调度状态已标为 failed。
- 2026-12-08 21:35：主机再次低内存，系统停止后台汇报等待器；未自动重启。
- 2026-12-08 21:43：TM 完成 ep5，F1 0.6258（ep4→5 -0.6pp，历史
  -1.7pp，方向一致；累计 5/5 一致），best 仍为 0.6315@4 vs 历史
  0.6407@15（-0.9pp）；epoch6 进行中。
- 2026-12-08 21:43：Medium 完成 ep7，F1 0.5740（ep6→7 +0.4pp，
  历史 -1.6pp，方向不一致；累计 5/7 一致），best 更新为 0.5740@7 vs
  历史 0.6025@15（-2.9pp）；epoch8 进行中。
- 2026-12-08 21:47：按用户策略暂停 Medium，保留 ep7 `last.pt`
  （21:37）；ep8 约 1000/9804 的进度（约 5 分钟）未落盘丢失。清理
  Medium 的 8 个孤儿 worker 后，GPU2 释放约 5.3GB，主机 available
  回到约 37GB。
- 2026-12-08 21:48：Large 在 tmux `citynav_stage14_large_resume2` 中
  从 ep8 checkpoint（cosine offset 68621）以 workers=3 重启，重跑 ep9；
  使用实测峰值门槛 26.5GB。当前 GPU1 空闲约 27.8GB，主机 available
  约 33GB；仍持续观察 OOM 风险。
- 2026-12-08 22:05：恢复 30 分钟自动汇报（`report_wait.py`）。启动
  `citynav_stage14_autopilot`：Large 正常时保持 TM+Large；Large 进程
  消失或主机<4GB / GPU1<256MiB 连续 3 次时，暂停 Large、保留最后
  checkpoint，并在 GPU2>=6.5GB、主机>=12GB 时自动以 workers=3 恢复
  Medium（ep7 checkpoint）。自动托管持续到用户再次指令。
- 2026-12-08 23:28：TM 完成 ep6，F1 0.6309（ep5→6 +0.5pp，历史
  +1.0pp，方向一致；累计 6/6 一致），best 仍为 0.6315@4 vs 历史
  0.6407@15（-0.9pp）；单 epoch 106 分钟，继续 ep7。
- 2026-12-09 00:22：Large 完成 ep9，F1 0.6308（ep8→9 -0.0pp，历史
  -0.6pp，方向一致；累计 8/9 一致），best 仍为 0.6315@4 vs 历史
  0.6305@16（+0.1pp）；单 epoch 151 分钟，继续 ep10。
- 2026-12-09 00:52：TM 完成 ep7，F1 0.6303（ep6→7 -0.6pp，历史
  -0.5pp，方向一致；累计 7/7 一致），best 仍为 0.6315@4 vs 历史
  0.6407@15（-0.9pp）；单 epoch 83 分钟，继续 ep8。
- 2026-12-09 00:52：GPU2 的 qiuyh 任务已退出，GPU2 空闲约 31.3GB；
  当前架构仍保持 TM+Large，Medium 暂停，未自动启用。
- 2026-12-09 02:10：TM 完成 ep8，F1 0.6421（ep7→8 +1.7pp，历史
  +1.6pp，方向一致；累计 8/8 一致），best 更新为 0.6421@8，**超过
  历史 best 0.6407@15（+0.1pp）**；单 epoch 76 分钟，继续 ep9。
- 2026-12-09 02:57：Large 完成 ep10，F1 0.6327（ep9→10 +0.2pp，历史
  +0.2pp，方向一致；累计 9/10 一致），best 更新为 0.6327@10，**超过
  历史 best 0.6305@16（+0.2pp）**；单 epoch 153 分钟，继续 ep11。
- 2026-12-09 03:20：TM 完成 ep9，F1 0.6301（ep8→9 -1.2pp，历史
  -0.3pp，方向一致；累计 9/9 一致），best 仍为 0.6421@8 vs 历史
  0.6407@15（+0.1pp）；单 epoch 68 分钟，继续 ep10。
- 2026-12-09 04:26：TM 完成 ep10，F1 0.6304（ep9→10 +0.3pp，历史
  +0.1pp，方向一致；累计 10/10 一致），best 仍为 0.6421@8 vs 历史
  0.6407@15（+0.1pp）；单 epoch 64 分钟，继续 ep11。
- 2026-12-09 05:24：Large 完成 ep11，F1 0.6260（ep10→11 -0.7pp，
  历史 +0.3pp，方向不一致；累计 9/11 一致），best 仍为 0.6327@10
  vs 历史 0.6305@16（+0.2pp）；单 epoch 141 分钟，继续 ep12。
- 2026-12-09 05:30：TM 完成 ep11，F1 0.6289（ep10→11 -0.4pp，
  历史 +0.1pp，方向不一致；累计 10/11 一致），best 仍为 0.6421@8
  vs 历史 0.6407@15（+0.1pp）；单 epoch 62 分钟，继续 ep12。
- 2026-12-09 06:40：TM 完成 ep12，F1 0.6295（ep11→12 +0.8pp，历史
  +0.2pp，方向一致；累计 11/12 一致），best 仍为 0.6421@8 vs 历史
  0.6407@15（+0.1pp）；单 epoch 67 分钟，继续 ep13。
- 2026-12-09 07:52：Large 完成 ep12，F1 0.6354（ep11→12 +0.9pp，
  历史 -0.0pp，方向不一致；累计 9/12 一致），best 更新为 0.6354@12
  vs 历史 0.6305@16（+0.5pp）；单 epoch 141 分钟，继续 ep13。
- 2026-12-09 07:54：TM 完成 ep13，F1 0.6295（ep12→13 -0.0pp，历史
  +0.5pp，方向不一致；累计 11/13 一致），best 仍为 0.6421@8 vs 历史
  0.6407@15（+0.1pp）；单 epoch 70 分钟，继续 ep14。
- 2026-12-09 09:06：TM 完成 ep14，F1 0.6286（ep13→14 -0.9pp，历史
  -1.5pp，方向一致；累计 12/14 一致），best 仍为 0.6421@8 vs 历史
  0.6407@15（+0.1pp）；单 epoch 68 分钟，继续 ep15。
- 2026-12-09 10:18：TM 完成 ep15，F1 0.6298（ep14→15 +1.2pp，历史
  +1.6pp，方向一致；累计 13/15 一致），best 仍为 0.6421@8 vs 历史
  0.6407@15（+0.1pp）；单 epoch 71 分钟，custom early-stop 在 ep15
  边界结束训练。
- 2026-12-09 10:18：队列校验 best.pt 失败，原因是 `verify_checkpoint.py`
  的 `--model` 误传 `tm_r3`（应为 `tm`），不是 checkpoint 损坏。
- 2026-12-09 10:21：手动以 `--model tm` 校验 best.pt 通过（sha256
  2adda2fd…，epoch 8）；修复 `queue_stage14.py` 使用 `train_key`，
  重启 TM 队列跳过训练，10:21 开始 2498 条 Val-Seen 闭环评测。
- 2026-12-09 10:21：Large 完成 ep13，F1 0.6353（ep12→13 -0.0pp，历史
  +0.2pp，方向不一致；累计 9/13 一致），best 仍为 0.6354@12 vs 历史
  0.6305@16（+0.5pp）；继续 ep14。
- 2026-12-09 10:29：评估 TM 闭环分片：理论可把 2498 任务拆两份并在
  GPU0/GPU2 并行，但当前已完成约 275/2498、剩余约 60 分钟；分片需停掉
  当前评测、拆 task-file、维护两个 journal 并合并汇总，预计仅省
  20-30 分钟且增加合并风险，故未分片。
- 2026-12-09 10:29：按用户备选方案在 GPU0 启动 Medium 续训，
  workers=3，从 ep7 checkpoint 开始重跑 ep8；TM 闭环评测继续在 GPU0
  并行运行。Medium 队列 tmux `citynav_stage14_medium_gpu0`。
- 2026-12-09 11:06：Medium 完成 ep8，F1 0.5831（ep7→8 +0.9pp，历史
  +0.5pp，方向一致；累计 6/8 一致），best 更新为 0.5831@8 vs 历史
  0.6025@15（-1.9pp）；单 epoch 36 分钟，继续 ep9。
- 2026-12-09 11:06：TM 闭环评测 1225/2498，因与 Medium 共用 GPU0
  降至约 0.46 ep/s，实际预计约 11:53 完成（报告固定估算为 13:36）。
- 2026-12-09 11:32：Medium 完成 ep9，F1 0.5705（ep8→9 -1.3pp，历史
  +0.2pp，方向不一致；累计 6/9 一致），best 仍为 0.5831@8 vs 历史
  0.6025@15（-1.9pp）；单 epoch 26 分钟，继续 ep10。TM 评测因共用
  GPU0 降至约 0.38 ep/s，1600/2498，实际预计约 12:11 完成。
- 2026-12-09 12:02：Medium 完成 ep10，F1 0.5863（ep9→10 +1.6pp，
  历史 -0.4pp，方向不一致；累计 6/10 一致），best 更新为 0.5863@10
  vs 历史 0.6025@15（-1.6pp）；单 epoch 26 分钟，继续 ep11。
- 2026-12-09 12:02：TM 评测 2050/2498，约 0.34 ep/s，实际预计
  约 12:24 完成（报告固定估算 14:32）。
- 2026-12-09 12:30：TM 闭环评测 2498/2498 完成：SR 56.12%
  （历史 56.04%，+0.1pp）、OSR 58.05%（历史 56.85%，+1.2pp）、
  SPL 49.76%（历史 49.14%，+0.6pp）、NE 85.10m、nDTW 0.4988、
  stop precision 90.92%；success 1402，failure 1096。TM 状态 done。
- 2026-12-09 12:32：Medium 完成 ep11，F1 0.5832（ep10→11 -0.3pp，
  历史 +0.8pp，方向不一致；累计 6/11 一致），best 仍为 0.5863@10
  vs 历史 0.6025@15（-1.6pp）；单 epoch 25 分钟，继续 ep12。
- 2026-12-09 12:50：Large 完成 ep14，F1 0.6269（ep13→14 -0.8pp，
  历史 -1.4pp，方向一致；累计 10/14 一致），best 仍为 0.6354@12
  vs 历史 0.6305@16（+0.5pp）；单 epoch 148 分钟，继续 ep15。
- 2026-12-09 13:04：Medium 完成 ep12，F1 0.5830（ep11→12 -0.0pp，
  历史 -0.3pp，方向一致；累计 7/12 一致），best 仍为 0.5863@10 vs
  历史 0.6025@15（-1.6pp）；单 epoch 29 分钟，继续 ep13。
- 2026-12-09 13:28：Medium 完成 ep13，F1 0.5995（ep12→13 +1.6pp，
  历史 +0.6pp，方向一致；累计 8/13 一致），best 更新为 0.5995@13
  vs 历史 0.6025@15（-0.3pp）；单 epoch 23 分钟，继续 ep14。
- 2026-12-09 13:34：Large 在 ep15 update 2600/9804 报
  `CUDA error: the launch timed out and was terminated`；不是 OOM，
  GPU1 随即空闲。最后 durable checkpoint 为 ep14（12:49），ep15
  约 35 分钟进度丢失。按自动托管策略保持 Large 暂停，Medium 继续。
- 2026-12-09 13:36：按用户指示在空闲 GPU1 重启 Large，从 ep14
  checkpoint 以 workers=3 重跑 ep15（cosine offset 127439）；tmux
  `citynav_stage14_large_resume3`。Medium 按用户要求保持在 GPU0
  运行，不迁移到 GPU2。
- 2026-12-09 14:02：Medium 完成 ep14，F1 0.5896（ep13→14 -1.0pp，
  历史 -0.9pp，方向一致；累计 9/14 一致），best 仍为 0.5995@13 vs
  历史 0.6025@15（-0.3pp）；单 epoch 33 分钟，继续 ep15。
- 2026-12-09 14:02：Large 已于 13:36 重启并在 GPU1 正常训练，
  ep15 进行中；清理了 13:34 自动暂停留下的过期 `large_PAUSED`
  标记，避免报告误显示为暂停。
- 2026-12-09 14:28：Medium 完成 ep15，F1 0.5935（ep14→15 +0.4pp，
  历史 +2.1pp，方向一致但幅度明显偏小；累计 10/15 一致），best 仍为
  0.5995@13 vs 历史 0.6025@15（-0.3pp）；单 epoch 24 分钟，继续 ep16。
- 2026-12-09 14:50：Medium 完成 ep16，F1 0.5981（ep15→16 +0.5pp，
  历史 -0.3pp，方向不一致；累计 10/16 一致），best 仍为 0.5995@13
  vs 历史 0.6025@15（-0.3pp）；单 epoch 22 分钟，继续 ep17。
- 2026-12-09 15:14：Medium 完成 ep17，F1 0.5982（ep16→17 +0.0pp，
  历史无 ep17 对照），best 仍为 0.5995@13 vs 历史 0.6025@15
  （-0.3pp）；单 epoch 23 分钟，继续 ep18。
- 2026-12-09 15:20：TS 早停于 ep11（12 个 epoch），best 0.6319@1，
  patience=10；历史 ep13=0.6454、ep16=0.6500。计划等 Medium 训练+
  闭环评测完成后，备份 TS 结果，在独立 `ts_ext` 目录从 ep11 续跑
  ep12–14（3 epochs）；若 best 超过 0.6319，再续 ep15–16，否则停止。
  已给 `train_stable.py` 增加 `--resume-scheduler`，用于恢复 OneCycle
  scheduler.state_dict，避免续训重置 LR；尚未启动 TS 扩展。
- 2026-12-08 13:24：TM-R3 continuation 在 ep2 update 6400/9804 报与
  Large 相同的 `CUDA error: the launch timed out and was terminated`；
  ep1 的稳定性 checkpoint（12:17）与 history 已落盘，仅损失 ep2 进度。
- 2026-12-08 13:31：TM-R3 在 tmux `citynav_stage14_tm` 中从稳定性
  `last.pt`（epoch 1，cosine offset 0）重启，重跑 ep2。Large 从 ep6
  重启后已越过上次失败的 ep7 update 2600-2800 区间，说明该次失败不是
  固定数据批次可复现；暂按驱动/CUDA 瞬时超时处理并继续观察。
- 2026-12-09 16:46：Medium 训练完成 20 个 epoch；ep19 F1 0.5988
  （ep18→19 +0.3pp，历史无 ep19 对照），最终 best 0.5995@13 vs 历史
  0.6025@15（-0.3pp）。Medium 闭环评测 16:45:39 启动（GPU0），
  17:40 完成 2498 条：SR 35.43% vs 历史 31.95%（+3.5pp）、
  OSR 37.47% vs 32.59%（+4.9pp）、SPL 35.19% vs 31.84%（+3.3pp），
  尽管 F1 略低但闭环指标全面好于历史。
- 2026-12-09 17:41：TS 扩展自动 watcher（`ts_ext_autostart.sh`）在
  Medium 评测完成后按计划尝试启动，但 tmux 环境缺少 `CITYNAV_DATA`，
  trainer 立即退出（未写任何 checkpoint）。17:42:49 手动在 tmux
  `citynav_ts_ext` 中补上环境变量重启：`--resume` TS ep11 `last.pt`
  （epoch 11 → start 12，best 0.6319，global_step 117648），
  `--resume-scheduler` 恢复 OneCycle 状态，首个 lr=2.4515e-5 与 ep11
  结束值一致；`--epochs 15` 即 ep12–14，workers=3，GPU0，输出到
  `/data/citynav_mec/runs/stage14/ts_ext`。TS 原结果已备份到
  `/data/citynav_mec/runs/stage14/ts_backup_20261209_1625/`。
  后续判定：扩展 best > 0.6319 则继续 ep15–16，否则停止并保留原 TS。
- 2026-12-09 18:38：TS 扩展 ep12 完成，F1 0.6226（ep11→12 -0.5pp，
  历史同段 -0.3pp，方向一致；vs 历史 ep12 0.6275 低 0.5pp），best 仍为
  0.6319，未超越；单 epoch 54.8 分钟（workers=3，GPU0 与 qiuyh 任务共享
  时仍快于原 88 分钟），继续 ep13。历史 ep13=0.6454 为关键跳升点。
- 2026-12-09 18:42：Large-R4 完成 ep16，F1 0.6395（ep15→16 +0.2pp），
  刷新当前 best（0.6377@15 → 0.6395@16），vs 历史 best 0.6305@16
  （+0.9pp）；继续 ep17，训练预计 23:36、2498 评测预计 12-10 02:06。
- 2026-12-09 19:38：TS 扩展 ep13 完成，F1 0.6413（ep12→13 +1.9pp，
  历史同段 +1.8pp，方向与幅度均一致；历史 ep13=0.6454，低 0.4pp），
  超过当前 best 0.6319（+0.9pp），扩展 best 更新为 0.6413@13；单 epoch
  62 分钟。按用户规则继续 ep14，并计划在 ep14 后从扩展 last.pt 续跑
  ep15–16（历史 ep16=0.6500 为峰值），随后视结果做 2498 闭环评测。
- 2026-12-09 20:33：TS 扩展 ep14 完成，F1 0.6239（ep13→14 -1.7pp，
  历史同段 -1.6pp，方向一致），扩展 best 保持 0.6413@13；3 个试探
  epoch（12–14）结束。因 0.6413 > 原 best 0.6319，按用户规则继续
  ep15–16：20:35:51 从扩展 last.pt（epoch 14，best 0.6413，
  global_step 147060，sched_last_epoch 127452）续跑，--epochs 17，
  --resume-scheduler 恢复后 lr=1.0860e-5 与 ep14 结束值一致。
- 2026-12-09 21:22：TS 扩展 ep15 完成，F1 0.64187（ep14→15 +1.8pp），
  略高于 ep13 的 0.6413（+0.06pp），扩展 best 更新为 0.64187@15；
  vs 历史 ep15 0.6412（+0.06pp）、vs 原重训 best 0.6319（+1.0pp）；
  单 epoch 48.3 分钟。继续 ep16（历史 best@16=0.6500），ep16 结束后
  视结果对扩展 best.pt 跑 2498 闭环评测。
- 2026-12-09 22:10：P9-G 修订实验准备（新规格 a*S+b*(1-D/80000)、无截断、
  gamma=1）已建立独立目录 `stage17d/p9_g_revised/`，原 P9-G 目录未改动：
  新奖励 `rewards/reward_p9g_linear.py`（单元测试 7 项通过，含成功/失败/
  满时延/越界/恒等式）；训练器 `scripts/train_p9g_revised.py`（改奖励、
  专家池 stage14r、重训归一化、日志新增 delay/success 子奖励、500/1000
  Episode 里程碑）；专家池清单 `configs/expert_pool_stage14r.json`（五个
  2026-12 重训 best.pt，SHA256，FLOPs 同历史）；双卡动态队列
  `queue_p9g_revised.py`（先 DQN+SAC、后 PPO，20 Episode smoke + 时延
  记账校验）；30 分钟监控、MA100 绘图与 2498 闭环评测适配脚本。
  待办：等 Large ep18+评测完成后重生成最终池清单（SHA 会变），在 GPU0/1
  做新专家池加载与 smoke 验证，然后启动 G1-A/B 六组训练。
- 2026-12-09 22:19：TS 扩展 ep16 完成，F1 0.64440（ep15→16 +0.25pp），
  扩展 best 更新为 0.6444@16（ep12–16 全部完成）；vs 历史 best
  0.6500@16（-0.56pp）、vs 原重训 best 0.6319（+1.25pp）。best.pt 已确认
  epoch 16；trainer 正在做收尾 I/O，退出后自动启动 2498 条闭环评测。
- 2026-12-09 23:24：P9-G 双进程并行 smoke 首次启动失败：TS 扩展 best.pt
  在 ep16（22:19）更新后 SHA 变化，而专家池清单是 22:09 生成的（对应
  ep15），load_pool 按设计拒绝加载（sha mismatch）。已将清单 ts 条目更新
  为 ep16 的 SHA（a63328df…）与 F1 0.64440，生成器同步修正。另 qiuyh
  在 GPU0 重新启动 17.25GB 训练，GPU0 仅剩约 12GB，只能容纳 1 个 P9-G
  进程；并行 smoke 改到 Large 训练结束（约 23:45）后在 GPU1 执行。
- 2026-12-09 23:47：TS 扩展 best（0.6444@16，SHA a63328df…）完成 2498 条
  闭环评测：SR 56.73% vs 原重训 46.88%（+9.85pp）、vs 历史 63.01%
  （-6.28pp）；OSR 57.53% vs 原 50.92%（+6.61pp）、vs 历史 63.97%；
  SPL 50.48% vs 原 41.66%（+8.81pp）、vs 历史 54.50%；NE 73.98m、
  nDTW 0.5253、stop precision 85.26%。扩展方案列入 TS 最终结果。
- 2026-12-09 23:48：Large-R4 ep18 完成（ep17→18 -0.7pp），best 保持
  0.6395@16；19 个 epoch 训练全部结束，best.pt/SHA 已稳定，queue 自动
  转入 2498 条闭环评测（GPU1）。
- 2026-12-10 07:45：修复 01:22 后监控等待器未重启导致的 6 小时静默；Large
  评测实际 01:33 完成（SR 53.68% vs 历史 59.21%、OSR 57.89%、SPL 47.38%）。
  07:45 启动 P9-G G1 队列：4 个 smoke 全部 20/20 通过（时延记账校验通过），
  07:47 起 A-DQN/A-SAC（GPU1）与 B-DQN/B-SAC（GPU0）四个正式 4000
  Episode 训练并行启动，PPO 待空槽接续。
- 2026-12-10 07:54：按用户选择在 GPU2 启动 TM ep16–17 续训
  （tm_ext，gradient checkpointing，workers=8）：从 ep15 last.pt 恢复，
  start_epoch 16、best 0.6421、cosine offset 137256/176472，
  恢复 LR 1.0264e-6 与 ep15 结束值一致；预计 2 个 epoch 约 3–3.5 小时。
- 2026-12-11 01:24：E/F 6000 Episode 扩展连续遇到两个问题并修复：
  (1) 恢复检查把字符串 reward_mode 当 float 比较（已改为字符串比较）；
  (2) 训练循环 round_idx=(ep-1)//1000 在 ep>4000 时越界
  （round_orders 只有 4 轮），已改为按 len(orders) 循环取轮
  （ep4001 起 round=5/6、order_round=1/2），history 新增 order_round 字段。
  E-PPO/F-PPO/E-TD3 已验证越过 4000（4024/4027/4030）。
  (3) qiuyh 用户在 GPU0/1 新增大进程（GPU0 约 21.5GB、GPU1 约 19.2GB），
  DQN 进程加载五专家峰值约 9.7GB，F-DQN 两次在 GPU0 OOM（history 仍为
  4000，未丢数据）。队列已改为按算法设显存门槛
  （dqn 10.5GB / td3 13.0GB / ddpg 13.0GB / sac 13.5GB / ppo 14.5GB）、
  加载期预留 240s，OOM 自动重新排队。当前 3 个进程继续：
  E-PPO/F-PPO（GPU2）、E-TD3（GPU1）；其余 7 个由 phase-2 队列
  在显存释放后自动启动。
- 2026-12-11 05:30：G1-E/G1-F 十个算法全部完成 6000 Episode（10/10
  DONE.json=6000，history 各 6000 行）。6000 终值（MA100 reward / SR /
  累积 E2E）：E-DQN 0.539/60%/12287ms、E-SAC 0.549/61%/13470ms、
  E-PPO 0.497/56%/12967ms、E-TD3 0.537/58%/8466ms（SR+8pp 且时延
  −1000ms，双目标同时改善）、E-DDPG 0.523/58%/12429ms；
  F-DQN 0.500/55%/13753ms、F-SAC 0.557/62%/13728ms、
  F-PPO 0.563/62%/14386ms（SR−1pp、时延+2922ms，退化）、
  F-TD3 0.481/51%/8066ms（SR+9pp）、F-DDPG 0.473/52%/14539ms
  （末段回落）。报告 `p9_g_revised/reports/G1_EF_6000_RESULTS.md`，
  曲线 `reports/plots/g1_ef_6000/`（每组五算法 reward/SR/E2E MA100，0–6000）。
- 2026-12-11 07:30：启动 G2 任务轮次实验（E 组门控奖励 a=0.01/b=0.99，
  6000 Episode/算法，五算法）。任务池从 1000 任务改为固定分层子集：
  G2-500 = 500 任务 × 12 轮，G2-250 = 250 任务 × 24 轮；子集按
  (map, 距离四分位) 比例抽取，seed=20261211，文件与 SHA 在
  `configs/g2/` 与 `selection_meta_g2.json`；每轮为子集重排。训练器新增
  `--tasks-file/--orders-file`，轮长按 orders 长度计算（不再硬编码 1000）。
  LR/epsilon 仍按 SCHEDULE=4000 衰减后保持，与 E/F 的 0–6000 轨迹一致。
  显存约束：qiuyh 在 GPU0/1 各占约 22GB，仅剩约 10.0GB，低于 DQN 约
  9.9GB 的峰值（GPU1 实测 OOM，expandable_segments 也无法容纳），因此
  10 个运行先全部排在 GPU2，两个并发槽位；GPU0/1 释放后再扩展。
  监控/watchdog/finalizer 已重启，每 30 分钟汇报。
- 2026-12-11 20:07：G2 全部 10 个运行完成 6000 Episode（文件损坏恢复后
  续训，history 截断到 checkpoint episode 并备份）。1000/500/250 三档对比
  显示 500/250 任务轮次效果一般（用户确认后续实验统一用 1000 任务），
  对比图与报告在 `p9_g_revised/reports/`。
- 2026-12-11 22:12：G1-E 五个 1000 任务/6000 Episode DRL 代理在 2498 条
  Val-Seen 上闭环评测完成；final checkpoint 由 Dev-300（300 条、与训练/评测
  不相交）按 g_eval 选出（非 last.pt）：DQN ep5500、SAC ep4500、PPO ep4000、
  TD3 ep4000、DDPG ep6000。结果：weighted05 SR 57.25%/E2E 8441ms/
  g 0.5351、max_quality 58.33%/11114ms/0.5317 最优；DRL 中 DDPG/SAC
  约 0.489、PPO 0.4776、DQN 0.4772、min_latency 0.4569、TD3 0.4396。
  报告 `p9_g_revised/reports/P9G_VALSEEN_EVAL.md`。
- 2026-12-11 22:39：P9-H0 关联策略诊断完成：五专家导航动作在 93.4% 状态
  完全一致；DRL 跨策略节点一致率仅 4–17%；一致状态下 DRL 仍付 58–108ms
  Regret（weighted05 16.7ms）；任务身份解释 60–65% 成功率方差（eta²），
  重复相关 0.48–0.53。报告 `p9_h/reports/H0_DIAGNOSIS.md`。
- 2026-12-11 22:42：P9-H1 部分成功门控奖励启动（G = aS +
  b[λ+(1−λ)S](1−D/U)，a=0.01、b=0.99、U=80000；H1-A λ=0.95、H1-B λ=0.90；
  DQN/SAC，1000 任务 ×4 轮=4000 Episode）。16 项奖励单测全部通过。
- 2026-12-12 01:44：P9-H3 部署审计完成：500m 覆盖半径下 24 张地图的
  可通行区域（300–500m）几乎被单节点全覆盖，M0/M1/M2/M3 的 all-10 覆盖
  96.4–100%、最小可用数 9–10；部署只能改变候选时延排序（极差
  145–185ms）。筛选 M2（混合）与 M1（均匀）进入固定策略筛选。
  报告 `p9_h/reports/H3_DEPLOYMENT_AUDIT.md`。
- 2026-12-12 01:47：P9-H1 四组全部完成 4000 Episode。第 4 轮门控 g：
  H1-B/SAC 0.4498、H1-B/DQN 0.4155、H1-A/DQN 0.4049、H1-A/SAC 0.3991，
  均未超过 G1-E（DQN 0.4560/SAC 0.4730）；部分门控只降低时延
  （E2E 降 3.5–6s），SR 损失更多。按协议不续训 6000、不扩算法。
  报告 `p9_h/reports/H1_RESULTS.md`。
- 2026-12-12 01:43：H3 固定策略筛选启动（tmux p9h_h3_screen，3 卡并行）：
  M0/M1/M2 × {min_latency, max_quality, weighted05}，各 300 条训练任务；
  日志 `/data/citynav_mec/logs/p9h/h3_screen_*.log`。结果决定是否启动
  M1/M2 的 DQN/SAC 4000 Episode 对照训练。
- 2026-12-12 02:19：H3 固定策略筛选完成（9/9）。相对 M0：weighted05 的
  g_eval M1 +0.0032、M2 −0.0082；max_quality 持平；min_latency 在 M1/M2
  SR 下降 1.0/3.3pp。全部差异在 n=300 噪声内（SR SE≈2.9pp）。按任务书
  7.5/7.8，M1/M2 不构成有意义的新部署，**不启动 DRL 训练**；H3 结论：
  500m 半径下部署位置不是有效干预。报告 `p9_h/reports/H3_RESULTS.md`；
  P9-H 综合报告 `p9_h/reports/FINAL_SUMMARY.md`（回答 11 个问题）。
  H0/H1/H3 全部完成；H2/H4 未开展。
- 2026-12-12 07:49：启动 P9-I 动作一致性 Oracle 与优化空间验证。目录
  `stage17d/p9_i/`；专家池 stage14r SHA 与 P9-G 2498 评估一致（5/5）。
  Oracle 以 `OracleEnv17`（单次 perception + 全部可行专家前向 + step 缓存）
  实现，含固定轨迹回放与真实闭环两种模式；单元/轻量测试 40 条训练任务。
  I1 使用 2 分片、GPU0/1 两路（每进程约 13.7 GB，GPU2 空闲不足 14 GB
  不启用），队列 tmux `p9i_oracle`；监控 `p9i_monitor`、watchdog
  `p9i_watchdog`，每 30 分钟汇报。
- 2026-12-12 10:50：用户明确：I2 采集/反事实实验**不要**额外利用 GPU1/GPU2
  的空闲显存，保持当前 4 个 Oracle 进程的使用方式；I2 只在 I1 队列完成后按
  现有并发规模启动，不增加并发进程。
- 2026-12-12 13:39：P9-I1 全部 8 个 2498 任务作业完成（Weighted05、Max-Quality
  各 replay+closed，2 分片，4 worker，三卡）。Weighted05-Oracle：SR 57.25%
  不变，累积 E2E 8441→7340ms（−1101ms，95% CI 1047–1162，−13.04%），
  Regret 13.3→0.5ms；Max-Quality-Oracle：SR 58.33% 不变，E2E 11114→7127ms
  （−3988ms，95% CI 3811–4151，−35.88%），Regret 49.8→1.1ms；两组轨迹
  一致率均 2498/2498。经验 Pareto 前沿变为 {Min-Latency, Max-Quality-Oracle}，
  Max-Quality-Oracle 同时支配 Weighted05 的 SR 与 E2E。报告
  `p9_i/reports/P9_I1_RESULTS.md`。
- 2026-12-12 14:29：P9-I2 完成（GPU0 单进程，未额外占用 GPU1/2 空闲显存）：
  148 条训练任务采集 1491 个专家分歧状态，分层选取 100 个做两层反事实。
  41% 的分歧状态存在不同最终成功结果、84% 改变步数；参考失败→存在成功分支
  29.6%，参考成功→存在失败分支 54.3%；最佳专家与 Max-Quality 一致率仅 20%；
  低复杂度专家（small/medium）在约 44% 状态最优。判定为情况 C（常规状态
  低时延 + 关键分歧状态专家选择均值得研究）。综合报告
  `p9_i/reports/P9_I_FINAL_SUMMARY.md`；I2 报告 `p9_i/reports/P9_I2_RESULTS.md`。
  P9-I 全部完成（I0/I1/I2），未训练任何 DRL。
- 2026-12-12 16:41：启动 P9-J（轻量专家动作一致性预测与状态感知关联），目录
  `stage17d/p9_j/`。J0 状态审计完成：129 维不含视觉/语言/belief，需对比
  Feature-S 与 Feature-M。Dataset-R 生成中（3 GPU、1000 训练任务 ×
  {max_quality, weighted05, min_latency}、五专家标签、任务级 80/10/10）；
  已生成约 1 万状态、分歧率约 6.6%，与 H0 的 6.62% 一致。专家加载改为
  CPU→GPU 逐个加载，峰值 7.3 GB，适配共享 GPU。J1 六个 MLP（动作/一致性
  × S/M + 分歧头）、J2 预测驱动闭环、J3 开销分析代码已就绪；自动链
  `p9j_j1`、`p9j_j2` 等待 J0 完成后依次执行。监控 `p9j_monitor`、watchdog
  `p9j_watchdog` 每 30 分钟汇报。
- 2026-12-12 20:52：P9-J 全部完成。J0：Dataset-R 1000 训练任务 ×3 固定策略 =
  208,201 状态（分歧率 6.61%）；Dataset-T 教师轨迹抽样 18,823 状态（分歧率
  14.20%）。J1：Feature-M 一致性 Macro-F1 0.66（Feature-S 0.51），
  AUROC 0.87；τ=0.95 捕获 87%–97% Oracle 时延收益，错误替换 1.0%–1.7%。
  J2（选中 A_M，2498 Val-Seen）：SR 54.80% vs Max-Quality 58.33%
  （−3.52pp，McNemar p=3.6e-6），净 E2E 7621ms（−31.4%），Regret
  8.64ms，Oracle 收益捕获 87.6%，错误替换率 1.54%；222/222 个失败任务
  均由错误替换导致。判定为第二类（初步有效）。J3：预测器 1.7µs/步。
  报告 `p9_j/reports/P9_J_FINAL_SUMMARY.md`；未训练 DRL。
- 2026-12-12 22:30：启动 P9-K（预测增强状态空间 + SR≥50% 约束 DRL 训练）。
  K1 原 129 维、K2 159 维（129+20 动作概率+4 一致概率+1 分歧+5 质量先验）；
  基础奖励恢复 G1-C 0.01/0.99，新增 mu_sr 约束（初始 0、步长 0.05、
  窗口/周期 100 Episode）；DQN/SAC/TD3/DDPG 的 Replay 保存基础奖励与成功
  标签并在采样时用当前 mu 重算，PPO 每 rollout 固定 mu。预测器 J1A_M/
  J1BC_M 冻结并计入 3.65µs/步开销。1000 任务 ×6 轮（第 5/6 轮复用 1/2），
  与 Val-Seen 无重叠（0.1m 舍入）。K0 单元测试与恢复测试通过；五种算法
  smoke 中。训练队列 tmux `p9k_k` 将按 2+1+2 启动 K1，完成后自动启动 K2；
  监控 `p9k_monitor`、watchdog `p9k_watchdog`。
- 2026-12-12 22:43：K0 全部通过（10/10 smoke rc=0，单元/恢复测试通过），
  K1 正式训练启动。实测单进程峰值显存 11.94 GB，队列改为 need=12 GB +
  2 GB 余量、每卡每轮最多启动 1 个；当前 GPU0=DQN+PPO、GPU1=SAC、
  GPU2=TD3，DDPG 等待显存（qiuyh 占用 GPU1 约 14.1 GB、GPU2 约 19.0 GB）。
  队列每 120s 重试，K1 全部 DONE 后才启动 K2；OOM 冷却 600s 后从
  `last.pt` 恢复。状态文件 `/data/citynav_mec/logs/p9k/queue_status.json`。
- 2026-12-12 22:50：用户调整协议——K2 不再等待 K1 全部结束：任一 GPU 槽位
  释放即按 K1 优先、K2 随后的顺序逐个启动，保持并行训练；K3 全量评测暂停，
  等用户检查 K1/K2 结果后再定。队列已去掉 k1_done 门控，K2 余量按 +0.5GB。
  DDPG 于 22:47 在 GPU2 启动（qiuyh 释放 GPU2），K1 五算法现已全部并行
  （GPU0 DQN+PPO、GPU1 SAC、GPU2 TD3+DDPG）。watchdog 增加队列/监控进程
  自动重启（flock 防重复）；后续 K2 任务将随槽位释放自动接续。
- 2026-12-12 22:55：按用户要求把全局并行上限降为 **4 个训练进程**，为共享
  服务器其他用户预留显存。停在检查点的任务为 DDPG（GPU2，ep200 检查点后
  停止）；GPU2 留出约 20 GB 空闲。队列恢复时自动截断 checkpoint 之后的
  history 行，避免重复；DDPG 在任一槽位释放后按 K1 优先恢复。
- 2026-12-13 10:10：K1/K2 首轮各 6000 Episode 跑完。**K1 有效**：最后 100
  Episode SR 44%–55%，最终 mu_sr 0.006–0.282；但最后 1000 Episode 中多数
  窗口 SR_est<50%，约束在 6000 Episode 内未稳定满足（详见
  `p9_k/reports/K1_RESULTS.md`）。**K2 首轮无效**：K2Env 的单步 percept
  缓存在 episode 结束后未清空，新 episode 首步复用了上一 episode 的
  percept（状态特征与 env.step 同时受影响）。同动作随机策略诊断：K2 SR
  0.100 vs K1 0.367；修复后在 episode 开始清空缓存，K2 与 K1 逐任务完全
  一致（0.367/0.367，步数与累计时延相同）。已在 `K2Env.start()` 修复并
  新增单元测试；旧 K2 结果归档到
  `/data/citynav_mec/runs/p9_k/k2_INVALID_cache_leak_20261213`（带说明），
  K2 五算法于 10:10 用修复后代码重新开跑（4 并发上限）。K3 仍等用户检查
  K1/K2 结果后再执行。
- 2026-12-13 10:14：用户把全局并行上限提高到 **5**。DDPG 在 GPU2 与 PPO
  同卡启动，K2 五算法现已全部并行：GPU0 = DQN + TD3、GPU1 = SAC（另
  qiuyh 14.2 GB）、GPU2 = PPO + DDPG。仍保留 GPU0 约 8 GB、GPU2 约 8 GB
  空闲；K2 完成后队列停止并置 `ALL_DONE`，K3 仍等用户检查后再执行。
- 2026-12-13 13:34：K2 五算法（缓存修复后）全部完成 6000 Episode，
  `ALL_DONE` 已置。最终训练 SR100：DQN 48%、SAC 45%、PPO 37%、TD3 41%、
  DDPG 48%，五算法均低于 K1（44%–55%）；E2E_succ 普遍更低但成功率损失
  更大；mu_sr 升至 0.096–0.318，约束仍未满足。SAC 在约 Episode 1300
  出现奖励/时延震荡后恢复。结果表 `K1_RESULTS.md`、`K2_RESULTS.md`，
  阶段报告 `P9_K_TRAINING_REPORT.md`；曲线为 5 张 K1 + 5 张 K2 + 1 张
  六面板对比（`plots/`），所有指标纵轴统一。K3 未启动。K2 完成，
  30 分钟例行 cron 已删除。
- 2026-12-13 13:49：启动 P9-K4/K5。三张 5090 全部空闲（0%）。K2 五个
  Episode 6000 Checkpoint 逐项校验（policy/target/optimizer/replay 50k/
  mu/RNG/predictor_sha），SHA256 清单在
  `/data/citynav_mec/runs/p9_k/k2_ep6000_protected/`；已完整备份到 NAS
  `/mnt/mcns-nas/zhangty/p9_k/k2_ep6000_20261213/`（7.1GB，逐文件 SHA
  复核一致）。J1A_M/J1BC_M 可加载且 SHA 与清单/K2 checkpoint 一致（各约
  1.3M 参数）。教师池 18,521 episode（剩余 17,521 未用于 DRL），新建
  300 任务独立开发集 `k4_predictor_enhancement/datasets/k4_dev_tasks.json`
  （与 DRL 1000 任务、Val-Seen 均不重叠）。K4-A 已用 K2 五算法在 300
  任务上采集闭环状态（GPU0 DQN+SAC、GPU1 PPO+TD3、GPU2 DDPG），数据写入
  `/data/citynav_mec/runs/p9_k/k4/dataset_k/<algo>/shard0`。
- 2026-12-13 13:50：用户修正 K5 方案——**取消基于 K2 的续训**。K5 在 K4
  选出有效预测器后，五算法全部**随机初始化、从 Episode 1 重新训练
  6000 Episode**；不加载 K2 权重/Replay/Optimizer/Scheduler/mu/SR 窗口，
  不再做旧预测器续训控制组。K1/K2 作为历史对照（129/159 维，原预测器）。
  K4 诊断、数据增强、架构改进、适用性预测与闭环验证要求不变。K5 未启动。
  30 分钟汇报 cron `8334fab1`、watchdog `k45_watchdog` 已建立。
- 2026-12-13 14:00：用户追加数据隔离约束——DRL 训练产生的现象/结果/数据
  不得回流到预测器生成、状态空间修改或任何提升 DRL 的措施。K4-A 的 K2
  状态标记为 `DIAGNOSTIC_ONLY`（目录内有隔离说明），只用于分布偏移诊断
  报告，不进入任何训练或模型选择；K4-B 取消 Dataset-K 增强组（只保留
  B0=R、B1=R+教师轨迹）；K4-D 反事实只用固定策略/教师轨迹，不用 K2 轨迹；
  预测器选择只用独立监督验证集；K5 使用独立训练的预测器。政策文档：
  `k4_predictor_enhancement/reports/DATA_ISOLATION_POLICY.md`。
- 2026-12-13 18:30：K4 主体结果完成，**K5 未启动**。K4-A：原预测器在
  K2 访问状态上明显退化（动作 Macro-F1 PPO 0.209、TD3 0.266、SAC 0.392、
  DQN/DDPG 0.53；分歧 F1 0.13–0.27）；动作索引修正为 0=Stop、1=Fwd、
  2=Left、3=Right，Stop-F1 实际约 0.07–0.10。K4-B：R2 96,197 状态，
  B1 共同 R 测试动作 F1 0.5914 vs B0 0.5789。K4-C：M2 离线最优
  （动作 0.767、Stop 0.491、一致性 0.687、分歧 F1 0.506/AUROC 0.924）。
  K4-E 闭环（300 独立任务）：Max-Quality 62.7%、B0 61.7%、B1 60.0%、
  M2 57.0%；M2 vs B0 McNemar 9/23，p=0.020，SR 显著下降，M2 不通过
  闭环验证。SR 诊断：无探索 SR（39.0%–47.7%）与训练 SR 基本一致，
  非探索导致；Replay/N-step/mu/PPO 审计未发现明确代码错误。报告：
  `k4_predictor_enhancement/reports/K4_A_DISTRIBUTION_SHIFT.md`、
  `K4_C_ARCH_RESULTS.md`、`K4_E_CLOSED_LOOP_RESULTS.md`、
  `K4_SR_CONSTRAINT_DIAGNOSIS.md`。
- 2026-12-14 00:45：K3 五算法完整 Val-Seen（2498）全部完成：DQN 47.00%、
  SAC 40.39%、PPO 38.59%、TD3 36.63%、DDPG 44.84%，均未满足 SR≥50%；
  Reward 0.8850–0.9185，SR 加权 E2E 14.70–21.12 s。报告
  `p9_k/k3_closed_loop/P9_K3_VALSEEN_RESULTS.md`（含 CSV 与四指标图）。
  K4-D：3,918 状态 / 6,380 反事实分支，20.1% 状态存在专家导致的成败
  差异；条件化适用性模型 Macro-F1 0.581、最佳专家识别 0.614，但成对
  排序 0.498（随机），未通过预注册标准 → 负结果，K5-B 不启动。K5-A
  因 M2 分歧门控无效（SR 57.0% vs B0 61.0%）也不启动。K5 未启动。
- 2026-12-14 08:21：用户要求启动新一轮 K5（与前述 K5-A/B 不同）：164 维
  状态（K2 159 + 5 适用性）、奖励 `0.01S+0.99(1−D/(80000·SR_est))`、
  无 SR≥50% 约束、mu=0，五算法随机初始化 6000 Episode。08:21 启动，
  11:43 全部完成（DQN/SAC/PPO/TD3/DDPG 各 6000，history 唯一无重复）。
  最终最近 100 Episode：SR 39%–45%（SAC 45% 最高），Reward 0.9095–0.9284，
  累积 E2E 5292–6843 ms，SR 加权 E2E 12789–16292 ms。SR 仍全部低于 50%。
  期间修复队列进程识别 bug（train_p9k5.py）与 DQN 重复启动问题，损坏的
  DQN 目录归档后从 Episode 1 重训；未使用 K2 权重/Replay。报告
  `p9_k/k5_fresh_training/reports/P9_K5_RESULTS.md` 与四面板图；
  最终检查点 SHA 清单 `k5_fresh_training/checkpoints_manifest.json`。
- 2026-12-14 12:53：启动 P9-K6 奖励权重敏感性实验（159 维 K2 状态，无 SR
  约束）。A/B/C 三组权重 0.01/0.99、0.10/0.90、0.20/0.80，每组 DQN+SAC，
  共六个 Run，各 5000 Episode，随机初始化，不使用 K2/K5 权重或 Replay。
  12:51–12:52 完成六 Run ×2 Episode Smoke Test：state_dim=159、奖励记账
  恒等式 0 误差、mu=0、无 OOM，报告
  `p9_k/k6_reward_weight_ablation/reports/K6_SMOKE_TEST_REPORT.md`。
  首次启动发现队列放置 bug（A/B/C 被拆到不同 GPU），三个进程在产生任何
  checkpoint/history 前停止并清理空目录，修正后 12:53:56 重新启动：
  A→GPU0、B→GPU1、C→GPU2，每卡 DQN+SAC 两个 Run。监控 tmux
  `k6_monitor`、watchdog `k6_watchdog`，30 分钟报告 cron 12de04d1。
- 2026-12-14 15:46：P9-K6 六个 Run 全部完成 5000 Episode（ALL_DONE，进程
  正常退出，无 OOM/NaN/Inf/重复）。最近 500 Episode：DQN SR A 40.2%、
  B 44.0%、C 44.0%；SAC SR A 40.0%、B 37.2%、C 39.6%；公用参考 Reward
  0.770–0.821。最近 100 Episode SR 降至 27%–39%，末段策略震荡明显，三组
  权重均未达到 SR≥50%，组间差异在 n=500 的噪声范围内。共同区间
  4501–5000 的公用参考 Reward 0.8955–0.9270，与 K5 相当。结果与推荐见
  `p9_k/k6_reward_weight_ablation/reports/P9_K6_RESULTS.md`，九面板图
  `plots/k6_ma100_9panel.png/pdf`，检查点 SHA `K6_CHECKPOINT_MANIFEST.json`。
  未启动 K7，未覆盖 K1/K2/K5 检查点。
- 2026-12-14 16:00：启动 P9-K7（三奖励机制）与 K6 checkpoint 补充诊断。
  Dev-300 新构建：排除 train1000、Val-Seen、K4-A dev300、K4-B train500，
  22 张地图、距离四分位 76/76/76/72，manifest SHA
  `a1477d25…c1e239`。K6 诊断覆盖 A/B × DQN/SAC ×
  ep1000/2000/3000/4000/4500/5000，冻结策略、同 300 任务、Seed=42。
- 2026-12-14 16:12：K7-A/B/C 三个奖励类与单元测试完成；六组 2-Episode
  Smoke 通过（159 维、奖励恒等式零误差、C 失败奖励为 0）。K6-B 保持为
  历史 SR 加权对照，不重训。
- 2026-12-14 16:19：K7 正式训练启动；每卡先一个 DQN（K6 诊断占显存），
  诊断结束后队列自动补齐 A/B/C 的 SAC；全部随机初始化、5000 Episode、
  mu=0、无 SR 约束。代码 `p9_k/k7_reward_mechanism_ablation/`，报告同步
  写入其中；K7 结束前不启动 K8。
- 2026-12-14 17:19：K6 补充诊断全部完成（24 个 checkpoint ×300 任务，无缺失/
  重复）。关键结果：A-DQN 冻结 SR 50.0%(ep1000)→39.7%(ep5000)，A-SAC
  52.3%→41.0%，B-DQN 43.3%→40.0%，B-SAC 42.3%→37.7%；E2E 同期由
  7.1–9.2 s 降至 5.2–6.6 s，Regret 与单步时延下降，成功/失败步数总体缩短；
  失败任务 E2E 仍高于成功任务（如 A-DQN ep5000 7208 vs 3549 ms），失败以
  out_of_bounds 为主（约 54%–58%），不能认定为快速失败；低开销专家占比
  变化方向不一致（SR 相关 -0.32）；历史 SR 上下文从约 0.43–0.47 降至
  0.29–0.36。报告 `p9_k/k6_reward_weight_ablation/diagnostics/reports/`，
  提交 f2dba9fa4。K7 诊断释放显存后，17:15–17:19 队列补齐 A/B/C 的 SAC，
  六个训练进程并行（2/GPU，23.9 GB/卡）。
- 2026-12-14 21:09：P9-K7 全部完成（六 Run 各 5000 Episode，20:27
  ALL_DONE；Dev-300 冻结评测 12 checkpoint ×300 任务完成；按用户指示
  **未开展 Val-Seen**）。训练最后 500 局 SR：K7-A DQN/SAC 48.6%/39.2%，
  K7-B 56.4%/50.2%，K7-C 57.2%/50.0%（K6-B 44.0%/37.2%）；代价是
  B/C 的 E2E 与 Regret 明显升高（训练 E2E +3.8~5.2 s）。Dev-300 ep5000
  冻结 SR：A 46.3%/43.7%、B 53.0%/47.3%、C 55.0%/47.7%（K6-B 40.0%/
  37.7%），K7-B/C 的 DQN step_cap 7.3%/9.3%、失败/成功步数均更长，非快速
  失败。建议固定 K7-B 做多 Seed 复现后再扩展五算法；不自动启动 K8。
  报告 `p9_k/k7_reward_mechanism_ablation/reports/P9_K7_RESULTS.md`、
  图 `plots/`，checkpoint SHA `K7_CHECKPOINT_MANIFEST.json`。K7 专属
  监控/watchdog/cron 已停止；K1–K6 检查点未覆盖。
- 2026-12-14 22:07：启动 P9-K6 拓展阶段。六个新训练随机初始化、159 维、
  K6 历史 SR 加权奖励、5000 Episode、Seed=42、mu=0、无 SR 约束：
  K6-D/E/F-DQN（0.30/0.70、0.40/0.60、0.50/0.50）与 K6-B-TD3/DDPG/PPO
  （0.10/0.90），按 GPU0 D-DQN+TD3、GPU1 E-DQN+DDPG、GPU2 F-DQN+PPO
  双进程并行（23.9 GB/卡）。奖励单元测试与六组 Smoke 通过；专家/预测器/
  任务 SHA 与 K6 一致。Dev-300 评测任务列表（D/E/F 4500/5000 + K6-B 五
  算法 1000–5000 各 checkpoint，共 36 个 checkpoint ×2 片）由动态评测队列
  在显存允许时自动执行；D/E/F 完成后自动筛选权重并在合格时启动对应 SAC，
  随后五算法 Dev-300 选 checkpoint → 2498 Val-Seen 双片区评测（五算法 +
  三种固定策略 min_latency/max_quality/weighted05）→ 八方法四指标汇总。
  专属 tmux 监控/看门狗/队列/评测/编排/追加 SAC 运行器已启动，cron
  30 分钟汇报已建立。
- 2026-12-15 07:11：P9-K6 拓展阶段全部完成。六训练均5000（D/E/F-DQN 与
  K6-B TD3/DDPG/PPO，随机初始化、159维、历史SR加权奖励、无SR约束）。
  K6-D/E/F last500 SR 51.8%/51.2%/54.0%、E2E 8915/10219/11882 ms、Ref
  0.852/0.836/0.820；K6-B-DQN 44.0%/7216 ms/0.863。权重筛选未选出满足
  全部预注册条件的配置（D Dev-300 E2E 8186 ms 略超上限7979 ms；E/F 时延
  超限），未启动追加 SAC（SAC_SKIPPED）。Dev-300 36 checkpoint ×300 完成
  （10,800条），五算法选定 DQN ep4500、SAC ep4500、TD3 ep1000、DDPG
  ep4500、PPO ep4500。Val-Seen 2498 条八方法（5 DRL+min_latency/
  max_quality/weighted05）完成并校验 2498/2498 唯一：平均 K6-B Reward
  min_latency 0.7902 最高、weighted05 0.7811、SAC 0.7507（DRL最高）、
  TD3 0.7314、max_quality 0.7303、DDPG 0.7215、DQN 0.7129、PPO 0.6544；
  SR max_quality 58.33% 最高、weighted05 57.25%、min_latency 48.24%、
  DRL最高 DQN 41.39%；平均累积E2E最低 SAC 5929 ms；SR加权E2E最低
  min_latency 13327 ms。报告位于 p9_k/k6_reward_weight_ablation/
  {k6_def_extension,k6b_five_algorithm_training,k6b_val_seen_evaluation,
  selected_sac_validation}/。K6 专属监控/watchdog/队列/评测/cron已停止，
  未启动 K8；K1–K7 检查点未覆盖。
- 2026-12-15 10:13：K6-B Val-Unseen 扩展闭环评测完成（8方法×2826=22,608条，
  16/16 shard，合并校验每方法 2826/2826 唯一、0重复0缺失）。使用与 Val-Seen
  相同 checkpoint（DQN ep4500、SAC ep4500、TD3 ep1000、DDPG ep4500、
  PPO ep4500）与三种固定策略；因 4 张 Val-Unseen 地图不在 official 部署中，
  使用同源 mec_positions_k10_all_tasks.json（24张共享地图位置与 official 完全
  一致，4张新图按同一均匀规则）。四指标：平均 K6-B Reward 最高 min_latency
  0.7718、weighted05 0.7290、SAC 0.6942（DRL最高）、max_quality 0.6876、
  TD3 0.6837、DDPG 0.6561、PPO 0.6437、DQN 0.6362；SR 最高 max_quality
  51.59%、weighted05 50.28%、min_latency 41.37%，DRL最高 TD3 38.54%；
  平均累积E2E最低 min_latency 6076 ms（SAC 6946 为DRL最低）；SR加权E2E
  最低 min_latency 14689 ms、weighted05 19261 ms、SAC 19908 ms。与 Val-Seen
  相比所有方法奖励与SR均下降（SR -2.3~-6.9pp），排序基本一致，固定策略仍
  优于全部DRL。报告/图位于 p9_k/k6_reward_weight_ablation/
  k6b_val_seen_evaluation/{reports,plots}（K6B_VAL_UNSEEN_*、
  K6B_VAL_SEEN_VS_UNSEEN_COMPARISON.md、k6b_val_unseen_8methods_4metrics.png/pdf、
  k6b_val_seen_vs_unseen_4metrics.png/pdf）。本轮专属监控/watchdog/评测/cron
  已停止；未启动其他新实验。
- 2026-12-15 21:45：启动 Stage 17D-P9-K6 新阶段：K6-D五算法补全（新增SAC/TD3/
  DDPG/PPO从0训练5000）、历史SR状态敏感性诊断、动态历史SR非分片闭环评测协议、
  K6-B/K6-D动态Dev-300选择与Val-Seen/Val-Unseen完整评测。已修正K6-D四新训练在
  GPU1/2双卡并行（GPU0他人占用约10.6GB不叠加训练）；K6-D-SAC/PPO在GPU1，
  TD3/DDPG在GPU2，均从空目录随机初始化、159维、Seed=42、0.30/0.70、mu=0。
  新评测器动态历史SR：空窗口初始0.5、逐任务更新、状态索引128=reward.sr_base、
  奖励分母=clip(sr_est,0.2,1.0)、单进程非分片、逐任务journal含任务后历史窗口、
  断点恢复重建窗口、在线/离线奖励一致、评测前后参数校验和不变；单元测试与
  smoke（固定策略等价、旧协议首任务一致、第二任务动态SR改变动作轨迹、半条
  journal截断恢复）通过。动态评测编排器在GPU0单worker运行K6-B动态Dev-300
  候选（优先旧选中5个ckpt），K6-D各算法训练完成后自动解锁其Dev-300评测，
  Dev-300完成后自动选择checkpoint并加入Val作业；monitor/watchdog/30分钟
  cron已建立，状态与日志在 /data/citynav_mec/logs/p9_k6d 与 p9_k6dyn。
  报告目录：k6_reward_weight_ablation/{k6d_five_algorithm_training,
  history_sr_diagnostics,dynamic_sr_evaluation}/。未启动K8；历史固定0.5结果
  全部保留不覆盖。
- 2026-12-16 06:40：Stage 17D-P9-K6 新阶段全部完成（K6-D五算法补全 + 历史SR诊断 +
  动态历史SR完整非分片闭环评测）。K6-D新增SAC/TD3/DDPG/PPO均5000 Episodes随机初始化
  完成（DONE：TD3 00:10:46、SAC 00:16:47、PPO 00:28:47、DDPG 00:48:18）；K6-D训练
  最终报告/MA100三面板已推送（f86e8bdda）。历史SR诊断完成：8446个真实状态，索引
  128=reward.sr_base；DQN显著敏感（0.3/0.6相对0.5动作改变率16.6%/9.7%，原始动态相对
  0.5为5.0%），其余四算法<1%；Dev-300动态SR减固定0.5的ΔReward：DQN -0.0095、
  SAC -0.0025、TD3 -0.0400、DDPG -0.0005、PPO -0.0065；固定策略等价性6/6任务集×策略
  跨分片复跑完全一致，双奖励重算审计通过。动态协议下选中checkpoint：K6-B DQN ep4500/
  SAC ep4500/TD3 ep5000/PPO ep4000/DDPG ep4500；K6-D DQN ep4000/SAC ep2000/TD3 ep5000/
  DDPG ep1000/PPO ep5000。Val-Seen/Val-Unseen动态SR结果全部完成（K6-B与K6-D各5算法×
  2任务集，共20个完整非分片Run，2498/2826条全部校验唯一0重复0缺失，在线/离线奖励一致）。
  K6-B Val-Seen DRL平均奖励/加权SR最高SAC 0.7395/固定最高min_latency 0.7902；Val-Unseen
  DRL最高SAC 0.6882/固定最高min_latency 0.7718。K6-D Val-Seen实际奖励最高weighted05
  0.7347（DRL最高DDPG 0.6679）；Val-Unseen固定最高min_latency 0.6922（DRL最高SAC 0.6128）。
  全部四张8方法四指标图、新旧协议/K6B-K6D/Seen-Unseen对比、固定策略审计、最终报告
  （dynamic_sr_evaluation/reports/K6_DYNAMIC_SR_FINAL_REPORT.md）、建议与两个Manifest已
  生成并推送；最终流水线提交73ef0d7f9（06:38:16远程核对成功），随后修复完成清单路径
  校验并再次提交推送。本次专属监控/watchdog/调度器/30分钟cron已按要求停止；未启动K8，
  历史固定0.5结果全部保留。
- 2026-12-16 09:19：启动 Stage 17D-P9-K7-D（K7-D = K7-A固定分母奖励机制，权重0.3/0.70，
  无历史SR分母；159维状态保留动态历史SR通道）。已完成Phase0历史审计（K5/K6-B/K6-D/
  K7-A/B/C共21 Run、110000 Episode：no_feasible_mec=0、invalid_mec_action=0、
  energy_budget_exhausted=0，遗漏终止奖励总量0；代码层面无可行MEC分支未入缓冲区缺陷
  已确认并修复）；新增 `k7d/scripts/k7d_utils.py`、`train_p9k7d.py`、`k7d_eval.py`
  （K7-D固定分母奖励+动态历史SR状态、逐任务在线/离线奖励一致、断点恢复），单元测试
  8类场景及五算法1-Episode集成smoke通过（reward_identity_diff≤1.1e-16,
  buffer_reward_matches_log=True）。K7-D五算法（DQN/SAC/TD3/DDPG/PPO）从空目录随机
  初始化5000 Episode训练已启动：GPU0 DQN+SAC，GPU1 TD3+DDPG，GPU2 PPO；输出
  /data/citynav_mec/runs/p9_k/k7d/D_{algo}，日志/data/citynav_mec/logs/p9_k7d。
  Max-Quality-Pure（最高质量可行MEC内按 sha256(seed|task_id|decision_step) 均匀随机平局）
  Val-Seen/Val-Unseen完整非分片评测已启动（GPU2剩余显存）；Min-Latency/Weighted05
  旧Val逐任务日志已核验完整（2498/2826唯一无缺失）并按K7-D奖励重算。K7-D评测编排器、
  monitor、watchdog、push重试循环、30分钟汇报cron已启动；状态持久化于
  /data/citynav_mec/logs/p9_k7d 与 p9_k7d_eval。目录：k7_reward_mechanism_ablation/k7d/。
  未覆盖K6-B/K6-D/K7-A/B/C任何历史结果。

- 2026-12-16：Stage 17D-P9-K7-D 全阶段完成（K7-D固定分母奖励0.3/0.70，无历史SR分母；五算法DQN/SAC/TD3/DDPG/PPO各5000 Episodes从0随机初始化；动态SR状态159维保留；K7-D动态协议k7d_dynamic_sr_v1）。Phase0历史审计（21 runs/110000 episodes no_feasible_mec=0）与no-feasible-MEC缓冲区修复/单元测试/smoke通过；Max-Quality-Pure（最高质量可行MEC内均匀随机平局）修正并完成Val-Seen 2498/Val-Unseen 2826完整闭环；Min-Latency/Weighted05旧完整日志复用并按K7-D奖励重算；Dev-300 6候选×5算法选择完成（DQN=ep2000, SAC=ep5000, TD3=ep4500, DDPG=ep1000, PPO=ep3000）；五DRL+三固定策略正式Val-Seen/Val-Unseen完整非分片评测与逐任务奖励独立重算/线性恒等式审计全部通过。 val_seen最优DRL DDPG 0.7618 / 最优固定 Weighted05 0.7979；val_unseen最优DRL DDPG 0.7441 / 最优固定 Min-Latency 0.7709。 报告：k7_reward_mechanism_ablation/k7d/reports/P9_K7D_FINAL_REPORT.md、K7D_FINAL_COMPLETION_MANIFEST.json及同目录全部K7-D报告/图/CSV；最终结果与验证已推送至GitHub；本次专属K7-D监控/队列/评测/推送/watchdog/cron已按停止条件停止。未修改/覆盖K6-B/K6-D/K7-A/B/C历史结果。

- 2026-12-16：Stage 17D-P9-K7-D-SR 全阶段完成（MEC专家闭环导航质量先验消融）。在K7-D完整结果基础上，未重训/修改K7-D五DRL或专家权重；Phase0完成历史配置/任务重叠审计（Dev-300与专家训练重叠294/300+内部Dev6/300，与DRL/预测器/Val无重叠，明确训练侧校准局限）；Phase1完成五专家在固定Dev-300上各300条独立闭环导航评测并冻结SR先验（small=46.33%, medium=31.67%, ts=60.33%, tm=50.00%, large=55.33%）；新增Max-Quality-SR（最高SR可行专家+同一确定性随机平局）与Weighted05-SR（SR质量+时延等权归一化），通过代码审计与单元测试；完成 Val-Seen 2498/Val-Unseen 2826 上两策略共10648条新增正式闭环评测，并与复用K7-D结果形成5DRL+5固定策略十策略对比、F1-vs-SR消融及正确性审计。val_seen最优奖励 Weighted05-F1 0.7979 (SR 57.25%, E2E 8441)；val_unseen最优奖励 Min-Latency 0.7709 (SR 41.37%, E2E 6076)。报告：k7_reward_mechanism_ablation/k7d_sr/reports/K7D_SR_FINAL_REPORT.md、K7D_SR_COMPLETION_MANIFEST.json及全部K7-D-SR报告/图/CSV；最终结果已推送并远程核对。专属K7-D-SR监控/队列/编排/监控/watchdog/推送/cron按停止条件停止；未覆盖K7-D/K6/K7历史结果。

- 2026-12-17 14:53：启动 Stage 17D-P9-K8-A（K8-A = Fractional SR-Weighted Latency Optimization）。基于 K6-B/K6-D/K7-D/K7-D-SR/K7-D-Failure-Analysis 历史结果，新建独立目录 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k8a_fractional_sr_weighted_latency/`，不覆盖/修改任何历史报告、checkpoint、日志或评测结果。Phase0 已审计并实现分式奖励 `G_i=(η S_i - D_i)/80000`（逐步 `r_t=-d_t/80000`，成功终端一次性 `+η/80000`，γ=1）、η₀=25000ms 每 500 完整 Episodes 用本算法块 `η_next=D_avg,k/SR_k` 更新（SR=0 保留原 η 并记录告警，无裁剪/平滑/未来泄漏，ep5000 记录终态估计但不回改奖励）、Replay 保存原始逐时延与成功终端标记并按当前 η 重采样重算，159 维状态/网络/优化器/探索/任务/种子与 K7-D 保持一致（η 不进入状态）；单元测试 6 类场景与三算法真实环境 smoke 通过，Phase0 提交 3c8873afe 已推送并远端核对。正式训练 DQN/SAC/TD3 各 5000 Episodes 从随机初始化（无 K6/K7 warm-start/微调/续训）已于 14:53:28 在三 GPU 并行启动（GPU0 DQN、GPU1 SAC、GPU2 TD3），单实例队列 `k8a_queue` 自动在训练完成后进行 Dev-300 6 候选 checkpoint 评测与最小 SR 加权平均累积时延 D_avg/SR 选点（不使用 Val-Seen/Val-Unseen，不施加 SR≥50% 事后约束，单独报告最佳 SR≥50% 候选）以及正式 Val-Seen 2498 / Val-Unseen 2826 全量非分片冻结策略评测；阶段推送守护 `k8a_stage`、监控 `k8a_monitor`、watchdog `k8a_watchdog`、GPU 只读采样与 30 分钟自动汇报 cron 已启动。状态与日志位于 `/data/citynav_mec/logs/p9_k8a`，训练/评测输出位于 `/data/citynav_mec/runs/p9_k/k8a` 与 `/data/citynav_mec/runs/p9_k/k8a_eval`。未触碰其他用户进程/文件/GPU 任务，未启动 K8-B/K8-C。

- 2026-12-17 18:27：Stage 17D-P9-K8-A（按用户更新范围：五算法训练-only + 三张 M100 汇总图）全部完成并远端验证。依用户 2026-12-17 最新指示，原 K8-A 的 Dev-300 checkpoint 测试与正式 Val-Seen/Val-Unseen 闭环评测已取消（不执行、不产出四指标闭环结果）。五 DRL 算法 DQN/SAC/TD3/DDPG/PPO 均从随机初始化完成 5000 Episodes（DQN GPU0，SAC+DDPG GPU1，TD3+PPO GPU2 并行；DDPG/PPO 为本次扩展实现，保持 K8-A 奖励/η 机制；PPO 新增 K8APpoBuffer 按当前 η 重算 raw delay/succ_term 奖励）；全部 5000 行日志连续、奖励恒等式误差≤5.6e-16、buffer 奖励一致 100%、每算法 10 次 η 更新（SR=0 警告 0、无裁剪/平滑）、审计 PASS、五项训练日志字段审计缺失 0；最终 η：DQN 19964.8、SAC 15674.9、TD3 17260.6、DDPG 17061.4、PPO 21335.3 ms。训练-only 结果：全 5000 SR DQN 50.6%/SAC 43.9%/TD3 42.6%/DDPG 50.0%/PPO 49.5%；末 500 SR DQN54.6%/SAC43.0%/TD3 37.6%/DDPG53.2%/PPO49.0%；末 500 平均累积 E2E ms 10901/6740/6490/9077/10454，失败步数 SAC/TD3 继续降至 64.2/60.5（OOB 占失败 88.1%/90.4%，step_cap 基本消失），DQN/DDPG/PPO 失败步数 90.4/86.6/81.5。三张 M100 汇总图（reward/SR/cumulative latency，PNG 300dpi+PDF，另三合一图）、源数据 CSV、五算法训练报告、完整统计/η历史/Shapley分解/快速失败诊断/正确性审计已生成并推送；交付提交：内容 4250807b0432081b43948e5eff1dd4dc3aa4061e、清单 24cd17f17bc9081eb45f58948d5782bcfa6caa02、最终远端验证提交 f68af251031a2fe69c8c51d7d9a41132cead637a（ls-remote 一致，18 项远端路径校验无缺失；K8A_COMPLETION_MANIFEST.json all_tasks_complete=true/remote_verified=true）。专属 tmux 会话（k8a_monitor/k8a_gpuwatch 等）与本次 cron 已停止；未启动 K8-B/K8-C，未触碰其他用户进程/文件/GPU 任务，历史阶段结果全部保留。

- 2026-12-17 21:50：Stage 17D-P9-K8-B（Success-Gated Latency Reward Optimization）全部完成并远端验证。新建独立目录 `k8b_success_gated_latency_reward`，未修改 K6/K7/K8-A 历史数据。奖励 `G_i=S_i×(1−D_i/80000)`，逐步 `r_t=−d_t/80000`，成功终端一次性 `+1`，失败终端一次性 `+D_i/80000`（严格抵消累计时延惩罚，失败完整回报=0）；gamma=1；无动态η/历史SR分母/固定权重/额外失败惩罚/进展项；历史SR仅保留为状态通道；固定奖励 Replay 存 raw delay/r_latency/terminal_comp/success/done/reward/d_cum_ms；DQN 用 n-step 原始记录。三算法 DQN/SAC/TD3 从 0 随机初始化各 5000 Episodes（GPU0/1/2 并行，seed=42；不开展 Dev-300/Val/DDPG/PPO）；启动 18:56:12，TD3 完成 21:18:40、DQN 21:41:03、SAC 21:49:39，全部训练完成 21:49:39。审计 PASS：三算法 5000 行连续、max|reward−identity|≤7.77e-16、失败 max|reward|≤7.77e-16（严格0）、Buffer 不一致0、terminal_events 全1、失败终端补偿误差0、日志字段缺失0、checkpoint Replay 原始数组审计通过（DQN/SAC/TD3 终态失败行含补偿 1551/308/550）。全5000 SR/K8-B参考奖励/成功D/成功单步：DQN 52.90%/0.4745/8235ms/179.9ms；SAC 52.48%/0.4795/6908ms/155.0ms；TD3 45.32%/0.4194/5975ms/149.0ms。末500 SR：DQN 55.2%、SAC 57.8%、TD3 42.2%（K8-A 54.6/43.0/37.6%，K7-D 55.2/41.2/39.0%）；末500成功D：DQN8489、SAC6718、TD3 4771ms（仍高于K8-A/K7-D，显示SR-时延权衡）；末500失败步数：DQN103.1、SAC101.9、TD3 63.5（SAC/DQN失败持续更久而K8-A上为64/64；TD3快速失败仍接近K7-D，OOB占85.8%）；失败任务奖励严格0。产出全部要求报告/CSV/300dpi PNG+PDF（图1–图4及对照图）、源数据、脚本、K8B_COMPLETION_MANIFEST.json（all_tasks_complete=true/remote_verified=true）；内容提交193b2f8eaeb8019091498f1fca47922f9ea70f11，最终远端验证提交836e94f8a2120c02d902a340b22b1fcfd9b05ad2（ls-remote一致、27项远端路径无缺失）。专属tmux会话与cron已停止；未自动开启范围外实验。


- 2026-12-18 04:50：Stage 17D-P9-K8-C（指数型成功门控奖励双目标联合优化，K8-C1 α=0.3/β=0.7 vs K8-C2 α=0.2/β=0.8，D_ref=10000ms，γ=1）全部完成并远端验证。独立目录 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward/`，内部 `K8-C1/`、`K8-C2/`；未修改/覆盖 K6/K7/K8-A/K8-B 历史结果。奖励 `G_i=S_i[α+β exp(−D_i/10000)]`，逐步 `r_latency,t=β[exp(−C_t/10000)−exp(−C_{t−1}/10000)]≤0`，成功终止+1一次，失败终止 β[1−exp(−D_i/10000)] 一次，失败总奖励严格0；不使用历史SR分母/动态η/拉格朗日/额外辅助奖励；平均奖励正确公式 `SR×[α+β×E(exp(−D|成功))]`，50,000局重算审计通过（最大奖励恒等误差 1.443e-15、失败奖励最大绝对值 1.443e-15/非零计数0、步和/终止补偿一次/Buffer一致性全部PASS、10个checkpoint Replay/PPO审计PASS）。10组（K8-C1/K8-C2 × DQN/SAC/TD3/DDPG/PPO）各5000 Episodes从Episode0随机初始化，2026-12-17 22:31:29启动、2026-12-18 04:30:56全部完成（总wall-clock 5.99h；每卡最多2进程/全局6并发动态调度；GPU0/1/2，未触碰他人进程/环境）。全5000/last500 结果：K8-C1 DQN SR52.8%/53.0% 成功D 7929.6/7487.2ms，SAC 47.0%/49.2% 5762.9/5689.9ms，TD3 46.7%/44.6% 6087.5/4435.1ms，DDPG 51.1%/52.6% 7009.6/6652.0ms，PPO 54.2%/58.2% 8186.4/8516.3ms；K8-C2 DQN 51.6%/56.0% 7713.4/7558.6ms，SAC 45.1%/44.0% 5534.1/4414.3ms，TD3 42.9%/41.4% 5880.5/4313.0ms，DDPG 52.0%/56.4% 7088.3/7053.6ms，PPO 52.7%/58.2% 7463.9/7523.4ms。权重对比主要结论：K8-C2 last1000 M100奖励/CV与SR稳定性更优（CV 0.1136 vs 0.1201；SR std 0.0549 vs 0.0602）；统一参考/物理指标跨算法区分度C2更强（8/10项范围更大）；C2 last500成功D在3/5算法更低（平均−383.5ms；all5000 4/5更低），但SR在2/5算法更低（last500平均−0.32pp；all5000 4/5更低），存在SR-时延权衡；last500最优SR为K8-C1-PPO 58.2%，最低成功D为K8-C2-TD3 4313ms，最高Ref-K8B为K8-C2-PPO 0.5273。快速失败/分解：所有失败奖励0；TD3/C2-SAC失败步数与失败D下降但伴随SR下降/OOB占比升至~90%；成功时延下降主要来自成功单步时延贡献（如C1-SAC类内L贡献−961ms、C1-TD3−2168ms），PPO SR提升以时延为代价（C1-PPO成功D+424ms）；SAC未同时保持K8-B SR（K8-C1/C2 last500 49.2%/44.0% vs K8-B 57.8%）但成功D更低（5689.9/4414.3 vs 6718.4ms）；DQN C1 SR+4.80pp/成功D−461.1ms、C2 SR+9.20pp/单步−12.3ms但成功D+114.6ms；DDPG C1/C2双目标同时改善，PPO C2同时改善而C1仅SR改善。对K7-D/K8-A/K8-B统一参考比较：K8-C2 Ref-K8B高于K7-D/K8-A 5/5算法、高于K8-B 1/3共同算法，但成功D均高于K7-D/K8-A（0–1/5更低）而低于K8-B 3/3，属部分指标占优/权衡而非全面优于。产出全部报告/CSV/六面板+六单图（300dpi PNG+PDF）、M100源数据49,010行、每500统计100行、权重消融/收敛/快速失败/13问最终报告与完成清单；内容提交3b00faeea4726d649cc7597eec0ae09fd97a4a9e，最终清单/远端验证提交2df9748ed3aab8a10b102bd9da6a0c36fcc42220（ls-remote一致、47项远端路径无缺失、all_tasks_complete=true/remote_verified=true）。专属tmux（k8c_queue/k8c_monitor/k8c_watchdog/k8c_gpu/k8c_final）与30分钟cron已停止；未开展Dev-300/Val-Seen/Val-Unseen/固定策略复评或其他权重/奖励/消融实验；历史结果全部保留。

- 2026-12-18 11:13：Stage 17D-P9-K8-C1 五算法 Val-Seen 闭环测试完成并远端验证。按用户 2026-12-18 追加指令，仅对 K8-C1（α=0.3, β=0.7, D_ref=10000ms）DQN/SAC/TD3/DDPG/PPO 冻结 Episode 5000 策略在 val_seen 原始 manifest（2498 任务，非分片顺序，历史SR状态通道从空窗口按任务顺序更新，确定性 explore=False，策略校验和不变）进行闭环评测；三卡 GPU、每卡≤2进程（GPU0 DQN+SAC、GPU1 TD3+DDPG、GPU2 PPO；5 个独立评测进程）。共 5×2498=12,490 局，全部审计 PASS（行数/唯一任务/顺序/配置权重/checkpoint SHA/策略不变/奖励恒等误差0/失败奖励严格0/terminal_events=1/历史SR通道）。Val-Seen 闭环结果：DQN SR 53.6%/成功平均单步158.5ms/成功平均累积D 7690.2ms/奖励0.3611；SAC 46.4%/132.8ms/5613.0ms/0.3397；TD3 43.2%/130.6ms/5120.9ms/0.3233；DDPG 52.7%/159.6ms/7904.9ms/0.3533；PPO 56.9%/194.6ms/9815.6ms/0.3592；统一 Ref-K8B 最高 PPO 0.4994；SR最高 PPO 56.9%，成功累积D最低 TD3 5120.9ms。报告/CSV/JSON已推送并远端验证：最终提交 96191f07bd3bdbeac007dc6c903145892f967dcc（ls-remote一致，11项必需远端路径无缺失；K8C1_VAL_SEEN_MANIFEST.json audit_pass=true、remote_verify.json remote_verified=true）。专属 tmux（k8c_vs_queue/k8c_vs_monitor/k8c_vs_final）与 val-seen cron 已停止；未执行 Val-Unseen/Dev-300/固定策略/K8-C2 等其他范围外测试。随后开始 Stage 17D-P9-K9 实验。

- 2026-12-18 11:19：启动 Stage 17D-P9-K9（成功任务平均单步服务时延优化，K9-A 无SR约束 / K9-B 整体SR≥0.5动态拉格朗日；独立目录 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/`）。奖励口径：`T_i`=实际有效MEC服务次数，`D_i=Σd_{i,t}`，`L_i=D_i/T_i`（T=0时 c=0不除零），`D_ref=400ms`，`c_i=L_i/D_ref`；K9-A `R_i=S_i(1-0.7c_i)`（逐步 `r_latency,t=-0.7(c_t-c_{t-1})`，成功终端一次性 `+1`，失败终端 `+0.7c_T` 抵消，成功总回报 `1-0.7c_T`，失败严格0）；K9-B `R_i^full=S_i(ρ-c_i)+λ(S_i-0.5)`，训练剥离常数 `R_i=S_i(ρ+λ-c_i)`（逐步 `-(c_t-c_{t-1})`，成功终端 `+(ρ+λ)`，失败终端 `+c_T` 抵消，完整失败值 `-0.5λ` 单独记录），`ρ0=0.5, λ0=1.0` 每100完整局更新：`ρ←0.9ρ+0.1 mean(c_i|success)`（无成功保留），`λ←max(0,λ+0.1(0.5-SR_M100))`；统一评估参考 `R_ref=S_i(1-0.7c_i)` 双配置均记录不用于K9-B训练。其余设置与K8-C一致（159维状态含历史SR通道、冻结预测器/五MEC专家、10节点部署、覆盖、单步400ms约束、UAV能量、训练任务集/顺序、网络/学习率/回放/batch/探索/最大导航步/seed=42；K9-A/B同算法同seed/初始化/任务顺序从Episode0训练，不加载任何历史权重/回放/优化器）。Phase0：奖励/恒等式/动态参数/动态重采样Replay/checkpoint隔离/真实环境105局6组smoke全部PASS（6/6，含每100局参数更新；checkpoint隔离6/6 PASS）。正式训练 2026-12-18 11:19:34 六进程并行启动（tmux `k9_queue` 动态选卡: GPU0 K9-A-DQN+K9-B-DQN，GPU1 K9-A-DDPG+K9-B-DDPG，GPU2 K9-A-SAC+K9-B-SAC，每卡2进程；每进程5000局，共30000局，从空目录随机初始化）；监控 `k9_monitor`、watchdog `k9_watchdog`、GPU只读采样 `k9_gpu`、完成后自动analysis/plots/final/mandatory GitHub推送+远端验证守护 `k9_final` 与30分钟cron已启动。日志 `/data/citynav_mec/logs/p9_k9`，输出 `/data/citynav_mec/runs/p9_k/k9/{K9-A,K9-B}/D_{algo}`；未修改/覆盖K6/K7/K8历史，未触及他人进程/GPU任务；不开展Dev-300/Val-Seen/Val-Unseen/固定策略复评/TD3/PPO/额外权重搜索等范围外实验。

- 2026-12-18 14:40：Stage 17D-P9-K9（成功任务平均单步服务时延优化，K9-A无SR约束 / K9-B整体SR≥0.5动态拉格朗日）全部完成并远端验证。六组（K9-A/K9-B × DQN/DDPG/SAC）各5000 Episodes、共30000局，从Episode 0随机初始化，seed=42；训练2026-12-18 11:19:34启动，最后K9-B-SAC于14:32:08完成（总wall-clock约3.21h）。独立目录 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/`，未修改/覆盖K6/K7/K8历史。奖励口径：`T_i`实际有效MEC服务次数，`L_i=D_i/T_i`，`D_ref=400ms`，`c_i=L_i/400`（T=0不除零）；K9-A `R_i=S_i(1-0.7c_i)`（失败0，步级反馈+成功终端一次+失败终端补偿一次）；K9-B 训练剥离常数 `R_i=S_i(ρ+λ-c_i)`（失败0）、完整拉格朗日 `S_i(ρ-c_i)+λ(S_i-0.5)` 单独记录，ρ/λ每100局按规则动态更新50次，无警告/负成功训练奖励0局；统一参考 `R_ref=S_i(1-0.7c_i)` 仅评估。审计全部PASS：6×5000行连续、奖励恒等误差≤7.77e-16、失败任务训练奖励严格0（非零0）、步和/终止补偿一次/Buffer一致/Replay与checkpoint审计/每100参数更新/Buffer动态重采样全部通过；30,000局完整记录。最终结果（all5000 / last500）：SR DQN-K9A 52.9%/56.0%、K9B 52.2%/53.2%；DDPG-K9A 52.7%/53.2%、K9B 41.2%/34.8%；SAC-K9A 49.1%/52.6%、K9B 49.8%/52.4%；last500成功单步(任务等权) DQN A/B 165.3/156.6ms、DDPG 170.3/155.6ms、SAC 130.2/132.4ms；last500成功累积D DQN 7693.6/7179.5ms、DDPG 8027.6/4940.1ms、SAC 5853.6/5671.1ms；last500统一R_ref A/B DQN 0.3980/0.3862、DDPG 0.3735/0.2533、SAC 0.4061/0.4026。K9-B DDPG末1000仅0.1% M100窗口SR≥50%（λ 1.000→1.439、44次上升/5次下降），约束未有效满足且出现SR下降换取低时延/累积D的选择性放弃；K9-A-DDPG也弱改善；其余K9-A/K9-B DQN/SAC双目标同时改善。最终报告（reports/K9_FINAL_REPORT.md）、完成清单（reports/K9_COMPLETION_MANIFEST.json：all_tasks_complete=true、remote_verified=true）、全部要求报告/CSV/图（核心2×4+8单图+源CSV、实际训练奖励1×2、快速失败2×3、SR约束3×3，PNG300dpi+PDF）已生成并推送远端验证：内容提交 4d79a5ee687bb94340fb375b06113429702ed11c，最终报告/清单提交 619faffa243afcbc8cd44204456ab6fb2665d752（ls-remote一致、58项必需远端路径缺失0）。期间自动诊断修复4个本实验脚本问题（队列完成审计K9-B final rho/lambda更新口径、K9-A-SAC alpha/SAC熵温度日志键冲突、k9_analysis agg字段引用错误、面板图期望文件名与plots输出不一致）；均不修改奖励/超参/训练数据，训练进程未中断重启（仅队列/阶段守护自身重启）。K9专属tmux（k9_queue/k9_monitor/k9_watchdog/k9_gpu/k9_final）与30分钟cron已停止；无K9训练/监控进程残留；未触碰其他用户进程/GPU任务；未开展Dev-300/Val-Seen/Val-Unseen/固定策略复评/TD3/PPO/额外权重搜索等范围外实验。

- 2026-12-18 15:54：启动 Stage 17D-P9-K9-C（成功门控单步时延奖励优化，K9-C 单一配置）。独立目录 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/`（configs/、scripts/、tests/、reports/、plots/、data/），未修改/覆盖 K9-A/K9-B 历史文件。奖励：`R_i=S_i*(1-c_i)=S_i*(1-D_i/(T_i*400))`，成功 `1-L_i/400`，失败严格0；完全移除 K9-A 0.3 固定成功奖励（β=1，fixed_success_reward=0）；步级 `r_latency,t=-(c_t-c_{t-1})`、成功终止+1一次、失败补偿+c_T一次、γ=1；无 SR 约束/动态 λ/历史SR分母/累积时延直接目标/难度约束；统一评价同时记录 R_ref_C=S(1-c)（须等于训练奖励）与 R_ref_A=S(1-0.7c)（仅对比），K9-A 历史日志按 K9-C 公式离线重算 R_ref_C。除奖励外设置严格同 K9-A（159维状态、冻结预测器/五专家、10节点部署、覆盖、400ms约束、UAV能量、训练任务集/顺序SHA、网络/lr/探索/Replay/batch/γ/其他超参、seed=42；三算法从 Episode0 随机初始化，禁止加载 K9-A/K9-B/历史 DRL 权重/Replay/优化器）。Phase0：环境检查 env500 `d_max_ms=400.0` ms 与 D_ref 一致；单元测试 `ALL_K9C_REWARD_REPLAY_TESTS_PASSED`（公式/步和/失败0/终止一次/T=0无除零/无可用MEC无虚假动作/全部终止场景×三算法24组合/DQN n-step含终态/DDPG-SAC Replay实际奖励/R_ref_C与R_ref_A）；真实环境105局 smoke 3/3 PASS（DQN GPU1 pid2661728、DDPG GPU2 pid2661729、SAC GPU0 pid2661730；max reward identity err ≤2.22e-16，失败奖励0，Buffer/字段/R_ref双口径/β=1全部通过）；checkpoint隔离与恢复测试 PASS（拒绝K9-A/K9-B checkpoint，K9-C own resume 106局连续无重复）。正式训练 2026-12-18 15:54:35 三进程同时启动（每卡一进程，实际 GPU 由 nvidia-smi 可用显存动态选择：GPU1 DQN、GPU2 DDPG、GPU0 SAC；GPU0 启动时存在其他用户 qiuyh 进程，本实验仅在 free≥15000 MiB 安全可共享时使用，未触碰其他用户进程/任务；每算法5000局共15000局），输出 `/data/citynav_mec/runs/p9_k/k9c/D_{dqn,ddpg,sac}`，日志 `/data/citynav_mec/logs/p9_k9c`；tmux `k9c_queue/k9c_monitor/k9c_watchdog/k9c_gpu/k9c_final` 与30分钟cron `ebe20ed5` 已启动。本阶段仅训练 DQN/DDPG/SAC + 训练结果分析，不开展 K9-B/TD3/PPO/额外权重消融/Dev-300/Val-Seen/Val-Unseen/固定策略复评/预测器重训/状态空间修改等范围外实验。

- 2026-12-18 19:15：Stage 17D-P9-K9-C（成功门控单步时延奖励优化）全部完成并远端验证。独立目录 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/`，未修改/覆盖 K9-A/K9-B 历史。奖励 `R_i=S_i*(1-c_i)=S_i*(1-D_i/(T_i*400))`（移除0.3固定成功项、β=1，失败严格0；步级 `-(c_t-c_{t-1})`、成功终止+1一次、失败补偿+c_T一次、γ=1；无SR约束/动态λ/历史SR分母/累积时延直接目标）；统一评价同时记录 R_ref_C（=训练奖励）与 R_ref_A 并离线重算 K9-A R_ref_C；除奖励外严格同 K9-A（159维状态/冻结预测器五专家/10节点/覆盖/400ms约束/UAV能量/任务集与顺序/lr探索Replay等，seed=42，三算法从Episode0训练，不加载历史DRL权重/Replay/优化器）。Phase0 单元测试 ALL PASS、真实环境105局 smoke 3/3 PASS、checkpoint隔离与恢复测试 PASS；正式训练 2026-12-18 15:54:35 三进程同时启动（GPU1 DQN、GPU2 DDPG、GPU0 SAC，每卡一进程；GPU0 与其他用户安全共享未触碰），DQN 18:44:03、SAC 18:42:17、DDPG 18:56:09 全部完成（总wall-clock 3.03h，15000局）。最终审计 PASS：3算法×5000行连续、最大奖励恒等误差2.22e-16、失败训练奖励最大绝对值1.11e-16/非零0、R_ref_C=训练奖励、fixed_success_reward=0、步和/终止一次/有效服务次数一致/Buffer一致/Replay与checkpoint审计全部PASS。结果 all5000/last500：DQN SR 51.3%/55.6% R_ref_C 0.2933/0.3333 成功单步171.5/160.2ms 累积D 7827.1/7308.3ms；DDPG 52.8%/57.8% 0.3160/0.3787 160.6/137.9ms 7394.7/6320.5ms；SAC 44.9%/46.6% 0.2995/0.3208 133.1/124.6ms 5534.6/5295.4ms。相对 K9-A last500：成功单步更低3/3、累积D更低3/3、R_ref_C更高2/3、SR保持(≥-1pp)2/3（DQN -0.40pp、DDPG +4.60pp、SAC -6.00pp）；但last1000 M100实际奖励CV更低0/3（未优于K9-A稳定性），区分度分离度提高2/5。快速失败：失败奖励严格0，未发现典型四条件选择性放弃信号，但OOB占比仍高（DQN64.4%、DDPG54.5%、SAC83.1%），SAC SR下降需关注。产出全部要求14份报告/CSV/JSON、核心2×3、K9-A vs K9-C 2×5、快速失败2×3及全部独立子图/源CSV（25 stems×PNG300dpi+PDF=50文件）、完整3份训练历史与全部源数据；内容提交 612bbc51ef35d4b1c6d96bcf7a365a3bda689a40，最终报告/清单提交 e73037619d65e96c7cb23e5529967e7816cba7e9（ls-remote 一致、107项必需远端路径缺失0；K9C_COMPLETION_MANIFEST.json all_tasks_complete=true/remote_verified=true）。最终化期间修复本实验脚本4个小问题（analysis failure行补n_failure列、final_report读取兼容、报告存在性检查顺序、文档f-string花括号），仅修改本实验脚本，未改奖励/超参/训练数据，未中断训练进程。K9-C专属tmux（k9c_queue/k9c_monitor/k9c_watchdog/k9c_gpu/k9c_final）与30分钟cron已停止，无K9-C进程残留；未触碰其他用户任务，未开展K9-B/TD3/PPO/权重消融/Dev-300/Val-Seen/Val-Unseen/固定策略复评/预测器重训/状态空间修改等范围外实验；完成后未自行开展新阶段。

- 2026-12-18 20:48：启动 Stage 17D-P9-K10 奖励函数改进实验（K10-A 固定分母加性单步时延奖励 + K10-B 历史SR调节加性单步时延奖励，各配置 DQN/DDPG/SAC 三算法，从 Episode0 随机初始化各 5000 Episode，共 30000 Episode）。独立目录 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/`，不覆盖历史。Phase0 已完成 K5/K6-B/K7-A/K7-D/K9-A/K9-C 审计；单元测试 `ALL_K10_REWARD_TESTS_PASSED`、真实环境 smoke 6/6 PASS、checkpoint 隔离与恢复 `ALL_K10_CHECKPOINT_RESUME_TESTS_PASSED`；Phase1 提交 `0132cde59` 已推送并远端核对。正式训练 2026-12-18 20:48:21 六进程启动：GPU0 K10-A/B-DQN、GPU1 K10-A/B-DDPG、GPU2 K10-A/B-SAC（每卡2进程），输出 `/data/citynav_mec/runs/p9_k/k10/{K10-A,K10-B}/D_{dqn,ddpg,sac}`，日志 `/data/citynav_mec/logs/p9_k10`；tmux `citynav_k10_ab_training`（queue/monitor/watchdog/gpu/final）与30分钟持久cron `23c150b1` 已启动；k10_queue/monitor/watchdog/gpu_sampler/publish 已运行，analysis/plots/final_report/stage_daemon 脚本正在完善。未触碰其他用户进程/文件，未开展范围外实验。


- 2026-12-19 06:40：Stage 17D-P9-K10（K10-A 固定分母加性单步时延奖励 / K10-B 历史SR调节加性单步时延奖励，含用户追加授权的 TD3/PPO 扩展）全部完成并远端验证。全部 10 Run（K10-A/K10-B × DQN/DDPG/SAC/TD3/PPO）各 5000 Episode 从 Episode 0 随机初始化，共 50,000 Episode（基础 6 Run 30,000 + 扩展 4 Run 20,000，均 DONE、episode 连续无重复、zero_service=0、奖励恒等误差≤1.39e-15、步和恒等≤2.22e-16、Buffer/Replay/PPO 审计 PASS、历史SR逐行无泄漏 0 错误；PPO final_buffer_audit pass=true（最终 residual update 后 buffer n=0）；TD3 Replay final_buffer_audit size=50000 pass=true）。最终 M100（actual/R_ref_A/SR/成功单步ms）：K10-A DQN 0.6843/0.6843/54.0%/117.2、DDPG 0.6689/0.6689/41.0%/118.9、SAC 0.6830/0.6830/31.0%/105.8、TD3 0.6718/0.6718/32.0%/111.2、PPO 0.6290/0.6290/45.0%/135.9；K10-B DQN 0.5884/0.6815/47.0%/122.4、DDPG 0.5522/0.6530/43.0%/124.9、SAC 0.4430/0.5965/36.0%/149.0、TD3 0.5666/0.6773/35.0%/112.6、PPO 0.5364/0.6496/39.0%/121.4。训练 wall-clock：基础 6 Run 20:48:21–00:06:08（约3.30h）；扩展 4 Run 00:09:55 启动（B-PPO 排队后于 03:05:33 自动启动），最后 K10-B-PPO 06:21:00 完成；总训练 20:48:21–06:21:00（约9.54h）；最终化完成 06:40:13。最终内容提交 A `d409e9153f0454c93ba4ffed913876dc3f2c88e2`（146 files），最终报告/清单提交 B `a49964776a7f68d01524cdccc88350f259a36add`（9 files，远端 HEAD/ls-remote 一致，required_files_missing/extra_files_missing 均空，remote_verified=true，HTTP 200，K10_COMPLETION_MANIFEST all_tasks_complete=true/runs=10/total_episodes=50000/audit_pass=true）。产出位于 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/`：reports/K10_FINAL_REPORT.md 等全部报告、plots/（8 图 stem 的 PNG≥300dpi+PDF+source CSV）、data/（K10_EPISODE_METRICS.csv 50,000 行等）、manifests/K10_COMPLETION_MANIFEST.json 与 K10_CHECKPOINT_MANIFEST.json；固定链接见 K10_FINAL_REPORT.md 与完成清单。期间修复：扩展 PPO buffer 正步时延反馈误校验（CPU smoke 捕获、正式训练前修复并测试）；动态 GPU 调度/加载中显存预留避免超卖（未触碰其他用户 qiuyh 进程）；基础 monitor 覆写 latest_report.md 冲突改写到 latest_base6_report.md；GitHub 多次网络超时均重试成功；未修改奖励/超参/轮数，未覆盖历史结果。K10 专属 tmux `citynav_k10_ab_training` 与 k10_queue/monitor/watchdog/gpu_sampler/ext_orchestrator 进程均已结束/停止，无本实验进程残留，30分钟 cron `171fda34` 已删除；未触碰其他用户进程/文件，未开展授权范围外实验。

- 2026-12-19 15:21：Stage 17D-P9-K10-C/D（固定加性单步时延奖励权重消融：K10-C α=0.2/β=0.8、K10-D α=0.3/β=0.7，λ_hist=0、D_ref=400ms、γ=1；含用户追加授权的 K10-C TD3/SAC 扩展）全部完成并远端验证。基础 6 Run（K10-C/D × DQN/PPO/DDPG）各 5000 Episode 共 30,000 Episode；用户追加扩展 2 Run（K10-C × TD3/SAC）各 5000 Episode 共 10,000 Episode；新增合计 8 Run/40,000 Episode（全部从 Episode 0 独立随机初始化，seed=42）；历史 K10-A/B 10 Run = 50,000 Episode；累计 K10-A/B/C/D 18 Run = 90,000 Episode（基础累计 16 Run/80,000 + 扩展 2 Run/10,000）。全部 8 Run 均 DONE，连续无重复、必需字段缺失 0、奖励恒等误差≤1.50e-15、步和误差≤2.22e-16、历史SR无泄漏 bad=0、零服务规则 bad=0/零服务任务 0、Replay/PPO/Buffer/checkpoint 审计全部 PASS（基础6 Run与扩展2 Run audit_pass=True）。最终 last500（actual/R_ref_10A/R_ref_9A/SR/成功单步ms）：K10-C DQN 0.6543/0.6661/0.4357/56.00%/126.9、PPO 0.6357/0.6446/0.4294/56.40%/136.4、DDPG 0.5558/0.5788/0.2667/37.20%/161.7；K10-D DQN 0.6285/0.6412/0.4446/58.40%/136.4、PPO 0.6033/0.6088/0.4283/58.40%/152.3、DDPG 0.6012/0.6159/0.4076/55.00%/148.0；K10-C 扩展 TD3 0.5871/0.6070/0.3186/42.80%/146.0、SAC 0.6548/0.6876/0.3169/39.20%/109.5。K10-A/C/D 三算法等权 last500：K10-A SR 55.20%/R_ref_9A 0.4347/单步121.2ms；K10-C SR 49.87%/R_ref_9A 0.3773/141.7ms；K10-D SR 57.27%/R_ref_9A 0.4268/145.6ms；按三算法等权 R_ref_9A 推荐保留 K10-A（K10-D SR 最高但 R_ref_9A 与波动略逊；K10-C DDPG 明显偏低）；单 seed 探索性，无显著性/全局最优宣称。K10-A/B 历史报告修正已单独提交并推送（`79e73fdf5`/`4fac31fed`；10/10 Run 审计 PASS、50000/50000 Episode，未重训/未覆盖历史数据）。最终内容提交 A `220d8a57be1091ee587b9e4b463c2de514c966a3`（146 files），最终报告/清单提交 B `c814ab1c47817efd04a62d2cb81d07d2c535e935`（20 files）；远端 HEAD=B，`cd_remote_verify.json` remote_verified=true、required_files_missing=[]、remote_completion_manifest_ok=true、HTTP 200；完成清单 all_tasks_complete=true/audit_pass=true/base 6 Run 30,000 + extension 2 Run 10,000 = new total 8 Run 40,000，historical 10 Run 50,000，cumulative 18 Run 90,000。产出位于 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/`：cd_reports（13份 core 报告 + K10_C_EXT_TD3_SAC_REPORT.md 扩展报告等）、cd_data（核心10份CSV + 扩展 episode/M100/summary CSV/JSON）、cd_plots（8 core stems + K10_C_FIVE_ALGORITHMS_M100 + K10_C_THREE_ALGORITHMS_M100 的 PNG≥300dpi+PDF+source CSV）、cd_manifests（completion/checkpoint manifests）、K10-C/K10-D 各 run 紧凑 artifacts 与 gz 历史。异常与修复：10:44 GPU2 双启动 OOM（D-PPO/D-DDPG attempt1 ep0）由编排器自动恢复；12:02 为纳入扩展队列重启自建 orchestrator 导致 D-PPO/D-DDPG 从 prev.pt(ep1500) 断点恢复（历史备份并截断后连续写入、无数据损坏）；D-PPO/D-DDPG 分别 14:35/14:26 完成，TD3 15:17:57 完成；GitHub 多次临时网络超时均保留本地提交并重试成功；未改奖励/超参/轮数，未覆盖历史结果。任务专属 cron 与 tmux `citynav_k10_cd_training`/k10_cd_* 进程已完成停止；未触碰其他用户进程/文件，未开展授权范围外新实验。

- 2026-12-19 22:04：Stage 17D-P9-K10-A Dev-300 checkpoint 筛选与 Val-Seen 完整闭环测试全部完成并远端验证。45 个 K10-A 原始 DRL checkpoint（5 算法×9 候选 Episode 1000-5000）全部完成固定 Dev-300 300 条连续非分片评测（13,500 条记录），唯一按 K10-A 原始平均奖励（分母300，成功失败全部计入）锁定最佳 checkpoint：DQN ep4000（平均奖励 0.700595，SR56.67%，成功单步109.77ms，成功累积4.846s）、DDPG ep1500（0.703897，46.67%，106.79ms，4.303s）、TD3 ep3000（0.685837，37.33%，107.79ms，3.412s）、SAC ep5000（0.711986，43.33%，99.06ms，3.449s）、PPO ep5000（0.661975，53.33%，125.91ms，5.521s）。Val-Seen 正式八策略各 2498 条共 19,984 条完成独立审计 PASS：DQN(ep4000)平均奖励0.681759/SR50.96%/成功单步118.23ms/成功累积5.531s；DDPG(ep1500)0.702846/48.04%/108.21ms/5.051s；TD3(ep3000)0.681417/39.87%/113.99ms/4.175s；SAC(ep5000)0.702471/42.07%/104.44ms/4.305s；PPO(ep5000)0.651945/50.36%/127.80ms/6.185s；Min-Latency(复用)0.745031/48.24%/91.03ms/4.266s；Max-Quality-SR(复用，专家闭环SR先验来自固定Dev-300校准)0.567215/58.33%/171.99ms/8.887s；Weighted05-SR(复用)0.711138/55.76%/107.90ms/5.455s。用户追加授权补充 Val-Seen Episode 5000 对照（仅选中非5000的算法，各2498条共7494条，独立目录不改变正式结果）：DQN ep5000 平均奖励0.660581/SR47.44%/单步124.74ms/累积5.930s；DDPG ep5000 0.683497/52.96%/119.63ms/5.815s；TD3 ep5000 0.680924/39.19%/114.64ms/3.988s；三项补充及正式八策略合计27,478条 Val-Seen 逐任务记录，连同Dev-300共40,978条策略-任务记录。K10-A 原始奖励实现与15项单元测试、短时smoke（含固定策略首任务逐字段等价）均通过；独立复核确认平均值分母、成功任务单步时延 mean(D_i/T_i)、累积时延、历史SR窗口无泄漏、每步重新选择MEC、普通失败任务奖励保留、非分片连续、选中checkpoint SHA一致，无重复遗漏。异常与修复：初始三卡调度优先级偏差经在完整任务边界暂停多余自身DQN候选并自动续评修正；补充任务加入时调度器规格重建错误修复（重启调度器未中断运行中评测）；GitHub多次临时网络超时保留本地提交重试，并因raw.githubusercontent超时改用git ls-remote/API ref+GitHub API blob SHA逐文件与完成清单内容验证。最终结果提交 2111f18ac79f9f5dcb52e9d7ddc937c2f340d2a4（远端HEAD一致，remote_verified=true，required_files_missing=[], 28/28文件blob/HTTP校验通过），位于 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/k10a_dev300_val_seen/`；专属tmux `citynav_k10a_dev300_val_seen`、watchdog/monitor/orchestrator/发布与GPU采样进程及30分钟cron已停止/删除，未触碰其他用户进程/文件。

