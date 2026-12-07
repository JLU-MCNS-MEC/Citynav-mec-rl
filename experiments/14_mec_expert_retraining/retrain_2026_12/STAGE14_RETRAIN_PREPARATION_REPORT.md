# Stage 14 五模型重训 — 正式训练前准备报告

日期：2026-12-07 12:00（Asia/Shanghai）
状态：**准备与审计完成；数据未完全就绪；未启动任何正式训练。**
代码基：`exp/citynav-mec-fixed50m-topdown` @ `35e9e540f`
新工作区：`experiments/14_mec_expert_retraining/retrain_2026_12/`

## 0. 一句话结论

五种模型的代码、配置、入口、双 GPU 队列、逐 epoch 历史对比、30 分钟监控和
Val-Seen 自动评测都已准备并通过 dry-run/单元测试；但**本机缺少
cambridge_block_6/7/9 的 PLY/rgbd**，导致 11B 的 18,521/1,279,882 协议池
无法完整构建，且 85 GB 级特征缓存与 memmap 尚未生成。**在补齐这 3 张地图并
构建缓存之前，不建议启动正式训练。**

## 1. 按你要求的 13 项汇报

### 1. 五种模型是否全部准备完成？

**模型配置/代码：完成。数据：未完成。**

- 五模型参数量实测与历史完全一致：
  2,239,236 / 166,011,908 / 211,181,060 / 498,567,684 / 1,034,877,444。
- 五模型 CPU 前向 shape 测试通过（104-token 契约，输出 `(1,4)`，finite）。
- pytest：`70 passed, 2 skipped`。
- 双 GPU 队列、两阶段训练、逐 epoch 报告、ETA、健康报告均已 dry-run/实测。
- 数据：21/24 必需地图的 rgbd 可用；Stage03 标签、Val teacher 已重建；
  candidates24 / 特征缓存 / memmap **未构建**。

### 2. 哪些 checkpoint 找到了？

**没有找到任何 Stage 14 专家权重。**
搜索范围：`/home/zhangty`、`/data/zhangty`、`/data/citynav_mec`、
`/mnt/mcns-nas/zhangty`、`/data/datasets`、Git 跟踪文件、Git LFS、全部 Git 历史。
仅发现 Stage 16 DRL 的 `final.pt`（不是 MEC 专家）。
详见 `STAGE14_CHECKPOINT_RECOVERY_AUDIT.md`。

旧服务器（若仍可访问）的历史权重路径：
`/mnt/hdd2t/workspaces/Citynav-mec-rl-fixed50m/experiments/14_mec_expert_retraining/.../best.pt`
（Small-R3、Medium、TS、TM-R3、Large-R4 共 5 个）。

### 3. 哪些模型需要从头训练？

**五种全部需要重新训练**：

- Small-R3、Medium：从头训练；
- Transformer-S、TM-R3、Large-R4：重新执行 **2-epoch 稳定性初始化**，
  再从该 checkpoint 执行正式续训（不允许跳过稳定性阶段）。
- P9-F/P9-G 的旧 DRL checkpoint **不复用**（专家 SHA 已变）。

### 4. 数据集是否完整？

**不完整。** 详见 `STAGE14_DATA_AUDIT.md`。

已具备：
- CityNav JSON：train 22,002 / val_seen 2,498 / val_unseen 2,826 / test 5,311；
- GROUND_LEVEL 40 条；
- 11A 池 18,521 episodes / 1,279,882 states 的 manifest 与审计；
- 06 manifest SHA `2da37816…` 与历史一致；
- 2498 Val-Seen task ids；
- Stage03 标签重建：22,002 / 19,105 / 2,571,989 states，与历史一致；
- Val teacher 重建：2,145/2,498 条，146,480 states；
- 24 张地图的 rgbd 重建（其中 21 张是训练必需），统计校验通过。

缺少：
- **cambridge_block_6 / 7 / 9 的 PLY/rgbd**：影响最终池 2,533 episodes
  （13.68%）、208,197 states（16.27%）、Val-Seen 375 条（15.0%）；
- candidates24（可重建，需 GPU）;
- 11B 特征缓存 ~81 GiB、memmap ~81 GiB、`ep_ranges.json`（需 GPU/磁盘）；
- 新数据上的 Train-only 归一化统计量（需在 memmap 完成后重算并与历史对比）。

### 5. 五种模型的完整训练配置

见 `STAGE14_RETRAIN_CONFIG_MATRIX.md`。摘要：

| 模型 | 优化器/LR/调度 | Batch | Epochs/Patience | Norm | 历史 best F1 |
|---|---|---|---|---:|---:|
| Small-R3 | AdamW 3e-4, OneCycle 3% | 128×1 | 20/10 | 无 | 0.6107 |
| Medium | AdamW 3e-4, OneCycle 3% | 128×1 | 20/10 | 无 | 0.6025 |
| Transformer-S | AdamW 5e-5, OneCycle warmup 10% | 128×1 | 20/10 | Train-only | 0.6500 |
| TM-R3 | 2ep 5e-5 → cosine 5e-6→5e-7 | 128×1 | 20/0 | Train-only | 0.6407 |
| Large-R4 | 2ep 5e-5 → cosine 5e-6→5e-7 | 64×2 | 20/0 | Train-only | 0.6305 |

### 6. GPU 0/2 的具体分配

```
GPU 0: Small-R3  -> Transformer-S -> Large-R4
GPU 2: Medium     -> Transformer-M-R3
```

- 每卡同时只跑一个训练进程；训练完立即同卡跑 2498 条 Val-Seen；
- 评测结束后该卡启动下一个模型；
- GPU 1 禁用；
- 显存预算：Small 3.6 / Medium 5.9 / TS 11.7 / TM 22.3 / Large 29.0 GiB 空闲。
- **当前 GPU 0/2 被 qiuyh 占用（20,976 / 25,406 MiB），暂不具备启动条件。**

### 7. 每个模型预计训练时间

| 模型 | 训练 |
|---|---:|
| Small-R3 | 10.08 h |
| Medium | 8.02 h（17 ep 历史；20 ep 上限 9.44 h） |
| Transformer-S | 14.13 h |
| TM-R3 | 22.21 h（2+18） |
| Large-R4 | 45.23 h（2+17，历史停在 ep18） |

### 8. 每个模型预计 Val-Seen 评测时间

单进程保守 **2.5 h/模型**（2498 条，20 m，200 步）。历史两分片并行约
52–75 min；默认不启用并行分片。

### 9. 五种模型全部完成的预计时间

- GPU 0 队列：**76.94 h**（历史口径）/ **79.32 h**（全 20 epoch）
- GPU 2 队列：**35.23 h**
- 总体（两卡并行）：**约 77–79 h（3.2–3.3 天）**，从实际启动时刻起算。
- **当前 GPU 被占用，实际启动时间未定；数据准备还需 4–7 h（GPU 空闲后）。**

### 10. 每 Epoch 历史对比表是否已经准备好？

**已准备好并生成模板。**

- `scripts/epoch_report.py` 读取 GitHub 历史 `training_history.jsonl`，
  逐 epoch 输出：当前/历史 Train Loss、Dev F1、F1 变化、LR、耗时、Train/Dev Acc、
  各类别 P/R/F1、Grad Norm、NaN/Inf、GPU 利用率/显存、当前 Best、历史 Best、
  提升/下降 pp、是否刷新 Best。
- 五模型横向表：`FIVE_MODEL_EPOCH_COMPARISON.{csv,md}`；历史横向表也已生成。
- 数据完整性：
  - Small/Medium/TS/TM-R3 历史逐 epoch 完整；
  - **Large-R4 的历史 `training_history.jsonl` 未入库**，epoch 2–14 从
    `PROGRESS_REPORT.md` 解析，epoch 16 的 Dev F1 来自 `EVAL_REPORT.md`
    （0.6305）；epoch 15/17/18/19 标记 **N/A**，未编造。
- 报告位置：`/data/citynav_mec/logs/stage14/<model>/`。

### 11. 30 分钟监控是否正常？

**正常。** 已安装并实测：

- crontab：`*/5` 逐 epoch 报告、`*/30` 健康报告（只读，不启动训练）；
- 健康报告包含：时间、阶段、模型/epoch/step、GPU 温度/利用率/显存、CPU load、
  RAM、/data、NAS、tmux、训练进程、最新 checkpoint 时间、ETA；
- 样例：`/data/citynav_mec/logs/health/latest.md`。

### 12. P9-F/P9-G 新专家池切换方案

见 `STAGE17_P9_FG_RESTART_PLAN.md`。核心：

- Stage14 完成后生成新 `expert_manifest_v5.json`（模型、版本、参数、FLOPs、
  best epoch、Dev F1、Val-Seen SR、checkpoint 路径、SHA256、输入/归一化版本）；
- P9-F/P9-G **引用同一份新 manifest**；
- 不复用旧 DRL checkpoint；
- GPU 0：P9-F DQN → P9-G DQN；GPU 2：P9-F SAC → P9-G SAC；
- 每 500 episodes 与每 30 分钟汇报；每组完成后 2498 条闭环；
- 新 P9 启动前先做配置检查、40-episode smoke、checkpoint restore test。

### 13. 仍未解决的问题

1. **缺失 3 张地图**（cambridge_block_6/7/9）：需从旧服务器复制
   `/mnt/hdd8t/Citynav-MEC/DATA/rgbd/`（3.4 GB，34 图）或 3 个 PLY。
2. **GPU 0/2 当前被其他用户占用**：不能启动；需等待空闲。
3. **特征缓存/memmap 未生成**：需 GPU + 3 张地图补齐；预计 4–7 h。
4. **归一化统计量需在新 memmap 上重算并对比**（Train-only）；目前使用的是
   历史 `normalization_statistics.json`。
5. **论文初稿未找到**：全盘搜索无 PDF/DOCX/draft/论文；当前以 10C
   INPUT_CONTRACT + 实际代码为准，请提供初稿以做最终逐字段核对。
6. **TS scheduler 不可无损续训**：`train_stable.py` 不恢复 scheduler；
   TS 中断后必须从 2-ep checkpoint 重跑续训（历史行为，未修改代码）。
7. **Large 历史停在第 18 epoch（19 个 epoch）**：本次计划跑满 20；
   若需严格复刻历史请确认改为 18。
8. **GitHub 不可达/无凭据**：`github.com:443` TCP 超时，`git push` 还提示
   `could not read Username`。本地已提交 `785a827de`
   （“Stage 14: preparation, data audit and dual-GPU retraining queue”），
   补丁备份 `/data/citynav_mec/backups/stage14_prep_785a827de.patch`；
   待网络/代理恢复后从该 commit push。
9. Large-R4 的 `SMOKE_AUDIT.md` 与 R4 配置在 gradient checkpointing 上不一致；
   本计划按用户配置使用 **true**。
10. candidates24 / 特征缓存 / memmap 的 SHA 与历史的一致性只能在构建后核对。

## 2. 本阶段实际完成的工作

### Phase 1：服务器与代码准备

- 继承 A–C 的 tmux/`cnav`/`cnav-status`/watchdog/开机恢复/venv；
- 检查 Git 分支/HEAD/工作区、GPU 0/2、/data/NAS、Python 环境、cron/监控；
- 恢复个人 Context 百分比状态栏
  （`/home/zhangty/.local/bin/claude-context-statusline`，仅个人 settings）；
- 确认 GPU 1 禁用、GPU 0/2 当前被 qiuyh 占用。

### Phase 2：数据与 checkpoint 审计

- 确认 5 个历史 checkpoint 均不在本机；
- 确认 11B memmap/cache 不存在；
- 重建 Stage03 标签（计数与历史一致）与 Val teacher（2,145/2,498）；
- 从 PLY 重建 24 张 rgbd，z_max 全一致、z_min 最大偏差 0.11 m、
  nodata 最大偏差 3.2e-4；
- 确认缺失 c6/7/9，量化影响；
- 核对 manifest/2498 ids/norm SHA。

### Phase 3：训练代码与配置准备

- 新建 `retrain_2026_12/`，不修改任何历史实验文件；
- 五模型调度配置、两阶段流程、双 GPU 队列、checkpoint 验证、逐 epoch 报告、
  健康报告、候选库/特征/物化脚本；
- 旧服务器绝对路径全部通过新脚本覆盖，不直接运行旧 queue/recover 脚本。

### Phase 4：测试与验收

- pytest 70 passed / 2 skipped；
- 五模型 params MATCH；CPU forward shape（104-token）通过；
- 合成 best/last checkpoint 验证通过；缺 RNG 正确拒绝；
- 队列 dry-run 通过；逐 epoch 报告/ETA/健康报告生成通过；
- 合成 memmap 测试：`make_ep_ranges.py` 与 `recompute_normalizer.py` 通过；
- 逐 epoch 梯度范数从 `grad_trace.jsonl` 聚合（历史 TS 20 epoch 验证）；
- 未执行正式训练、未真实重启、未断 SSH、未测试其他用户 GPU。

### Phase 5：报告

本报告 + 另外 6 份文档（见 §3）。

## 3. 文档索引

| 文档 | 内容 |
|---|---|
| `STAGE14_RETRAIN_PREPARATION_REPORT.md` | 本报告 |
| `STAGE14_RETRAIN_CONFIG_MATRIX.md` | 五模型完整配置、输入契约、代码差异 |
| `STAGE14_DATA_AUDIT.md` | 数据完整性、缓存规格、缺失地图影响 |
| `STAGE14_CHECKPOINT_RECOVERY_AUDIT.md` | 权重搜索与恢复结论 |
| `STAGE14_RESOURCE_SCHEDULE.md` | GPU/存储/队列安排 |
| `STAGE14_OLD_PATH_AUDIT.md` | 旧服务器绝对路径扫描与绕开方式 |
| `STAGE14_ETA_ESTIMATION.md` | 历史 epoch 耗时与 ETA |
| `STAGE17_P9_FG_RESTART_PLAN.md` | P9-F/P9-G 新专家池方案 |

## 3.1 本地 Git

- 分支：`exp/citynav-mec-fixed50m-topdown`
- 本地提交：`785a827de`（31 files, +6,029）
- 远端：`JLU-MCNS-MEC/Citynav-mec-rl`（HTTPS）；push 失败（网络/凭据）。
- 补丁：`/data/citynav_mec/backups/stage14_prep_785a827de.patch`

## 4. 需要你确认/提供的

1. 是否可以从旧服务器复制 `DATA/rgbd/`（3.4 GB）或 3 个缺失 PLY；
2. 是否授权在 GPU 0/2 空闲后开始 4–7 h 的缓存构建（非正式训练）；
3. Large-R4 跑满 20 epoch 还是严格复刻历史 19 epoch（停在第 18）；
4. 论文初稿文件路径；
5. GitHub 推送通道（当前 443 超时，是否需要代理/镜像）。

**在收到你的明确“启动五种 MEC 正式训练”命令之前，不会运行
`run_stage14_queues.sh`，不会启动任何正式训练。**
