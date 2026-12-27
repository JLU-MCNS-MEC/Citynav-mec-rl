# K11-A-DDQN-DDPG-B64-LR5e5

新增**超参数敏感性对照实验**（不替换 `K11-A-Baseline-Final` 或任何正式基线）：
在历史 K11-A NetDepth-FixedLR 三层 `[256,256,256]` ReLU 配置 E 基础上，仅将
**Batch Size 128 → 64**、**固定学习率 1e-4 → 5e-5**（所有优化器参数组），
对 DDQN（严格 Double DQN）与 DDPG（原版单 Critic、actor/critic 目标网络、
tau=0.005、离散 MEC 映射）自 **Episode 0、seed=42 独立随机初始化**各训练
**5000 Episode**（2×5000=10000，恰为两组新训练）。

## 关键边界

- 仅两组新正式训练：`K11-A-DDQN-B64-LR5e5`、`K11-A-DDPG-B64-LR5e5`。
- 不加载任何历史/Baseline-Final 权重、优化器、Replay；不复用历史记录/检查点。
- 与并行中的 `K11-A-Baseline-Final` 完全隔离（独立目录、tmux、ops/watchdog/autopilot、
  cron 汇报、锁、PID、状态、日志、checkpoint 根）。
- 不修改状态/动作/专家/预测器/奖励/任务顺序/RNG/其他超参数；不变更 tau/更新频率/
  TD3 delay/twin critic/探索/映射/目标网络更新/Replay 容量/warmup。
- 不做 Dev-300/C1/Val-Seen/Val-Unseen/Test、不做新 TD3/SAC/PPO、不做其他超参搜索；
  不因结果好坏自动调参；不自动替换正式 Baseline。
- GPU 动态协调，优先既有 Baseline-Final，不抢占/不终止其他用户与其他实验进程；
  不强制占用显存或修改系统 GPU 配置。

## 目录

- `configs/config.json`：实验配置（研究变量、历史引用、协议、审计节点、scope）。
- `scripts/bb_train.py`：新实验训练入口（fresh Ep0 seed42；batch64；fixed LR 5e-5；
  完整 per-episode/update 日志；每100 ep last.pt + stage 500..5000）。
- `scripts/bb_ops.py`：独立动态调度/进程托管（优先不干扰 Baseline；自动恢复最近完整 last.pt）。
- `scripts/bb_watchdog.py`：独立 45 分钟 watchdog（20 项检查、仅修复自身汇报/进程）。
- `scripts/bb_state.py`：独立 30 分钟汇报（`【K11-A-DDQN-DDPG-B64-LR5e5 实验进展】`）。
- `scripts/bb_config_audit.py`：与历史三层配置 E 的逐键一致性审计及源码审计。
- `scripts/bb_audit.py`：最终全量训练/固定 LR/Batch Size/checkpoint/日志导出审计。
- `scripts/bb_analysis.py`：13 个窗口指标、M100/M150/M200 曲线、稳定性、动作集中度。
- `scripts/bb_plots.py`：图 1–5（PNG≥300dpi + 矢量 PDF + 源 CSV）。
- `scripts/bb_git_push.py`：选择性提交/推送（与 Baseline-Final 共享协调锁，仅暂存本实验文件）。
- `audit/`：配置一致性审计、smoke 测试、LR/Batch Size 审计、导出摘要。
- `data/`：训练窗口/稳定性/动作集中度/图源数据。
- `plots/`、`plots/source/`：图与源数据。
- `reports/`：Stage1 启动报告与最终报告。
- `monitor/`：汇报状态、心跳、进度快照。
- 服务器运行根：`/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr5e5`
  （`runs/K11-A-DDQN-B64-LR5e5`, `runs/K11-A-DDPG-B64-LR5e5`, `ops/`, `smoke/`）。
- 日志根：`/data/citynav_mec/logs/p9_k/k11a_ddqn_ddpg_b64_lr5e5`。

## 协议摘要（仅两个研究变量变化）

| 项 | 历史三层配置 E | 新实验 |
|---|---|---|
| Hidden | `[256,256,256]` ReLU | 同 |
| State / Action | 159 / 10 | 同 |
| Batch Size | 128 | **64** |
| Fixed LR（所有优化器参数组） | 1e-4 | **5e-5** |
| Optimizer | Adam，无 scheduler/衰减/warmup | 同 |
| Gamma / Tau / Target sync | 1.0 / 0.005 / 200 steps | 同 |
| Warmup / Update every / Replay | 2000 / 4 / 50000 | 同 |
| Epsilon | 1.0→0.05 over 4000，之后 0.05 | 同 |
| Reward | K10-A `0.1*S + 0.9*(1-L/400)` | 同（不改） |
| Episodes / Seed / Init | 5000 / 42 / fresh Ep0 | 同（两组） |
| 算法 | DDQN 真 Double DQN；DDPG 原版 | 同 |

## 恢复与审计

- 每 100 Episode 更新可恢复 `last.pt`；stage 500,1000,...,5000；
  保存模型/目标/优化器/Replay/buffer ptr/计数器/epsilon/RNG/env/task order 状态。
- `CONFIG_CONSISTENCY_AUDIT.md`、`audit/smoke_test_results.json`、
  `reports/STAGE1_LAUNCH_REPORT.md` 记录启动前审计；
  最终 `LR_BATCHSIZE_AUDIT.md`、`lr_batchsize_audit.csv`、`checkpoint_manifest.csv`
  与 `K11A_DDQN_DDPG_B64_LR5E5_FINAL_REPORT.md` 在完成后生成。
