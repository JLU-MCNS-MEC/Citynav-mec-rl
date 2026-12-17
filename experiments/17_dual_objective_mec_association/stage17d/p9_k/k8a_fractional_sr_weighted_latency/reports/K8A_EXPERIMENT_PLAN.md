# K8-A 实验计划（Fractional SR-Weighted Latency Optimization）

生成时间：2026-12-17 14:52:33（北京时间 UTC+8）。仓库 `JLU-MCNS-MEC/Citynav-mec-rl`，分支 `exp/citynav-mec-fixed50m-topdown`。

## 1. 研究问题与依据

- 基于 K7-D-Failure-Analysis 的发现：K7-D 五种 DRL 成功任务单步时延下降，但 SAC/TD3 在训练后期 SR 下降、失败步数明显减少；SAC/TD3 总体累积时延下降分别 77.9%/78.9% 来自失败任务时延下降，且相同成功任务上 DRL 的累积/单步时延均高于 Min-Latency 与 Weighted05-F1。
- K8-A 直接优化 `min J(pi)=E[D]/E[S]=D_avg/SR`，采用分阶段近似 Dinkelbach 奖励 `G=(eta*S-D)/80000`，每 500 Episode 用自身训练块更新 `eta=D_avg/SR`（初始 25000ms），Replay Buffer 保存 raw delay/terminal-success 并按当前 η 重算训练奖励。
- 明确限制：这是基于有限训练样本的近似机制，不是严格求解每个子问题的 Dinkelbach 收敛保证；η 阶段变化仍有非平稳性。

## 2. 实验阶段

1. Phase 0（已完成）：历史代码/配置/报告核对；奖励/Buffer/η 单元测试；真实环境三算法 smoke；有效配置与审计文档。
2. Phase 1：三 GPU 并行训练 K8-A-DQN/SAC/TD3 各 5000 Episodes（从 0 随机初始化；seed=42；各自 GPU0/1/2；每 100 Episode 保存 checkpoint，500/1000/…/5000 里程碑）；每 Episode 完整日志；每 500 Episode 阶段统计与 η 更新记录。
3. Phase 2：每算法完成 5000 Episodes 后做奖励/Buffer/η 正确性审计；采用 Dev-300（300 条）对候选 checkpoint {1000,2000,3000,4000,4500,5000} 进行动态历史 SR 状态闭环评测；按 SR 加权平均累积时延最低选点（排除 SR=0/异常/不完整；tie 取 SR 更高；另报告 SR≥50% 最佳候选，不用于正式选择）。
4. Phase 3：选定的 3 个 K8-A checkpoint 在 Val-Seen（2498条）与 Val-Unseen（2826条）上做完整、非分片、单进程连续闭环评测（冻结网络、不更新；动态历史 SR 状态；固定 η=25000 参考奖励 + 真实 SR 加权 E2E）；同时复用 K7-D 对应 DQN/SAC/TD3 日志与五种固定策略（Min-Latency、Max-Quality-F1、Max-Quality-SR、Weighted05-F1、Weighted05-SR）逐任务结果；固定策略按公式由 S,D 重算固定分式参考奖励，不重跑。
5. Phase 4：训练/闭环统计分析、快速失败诊断、Shapley 对称时延贡献分解、相同 task_id 配对分析（四类任务及总体时延差距贡献）、图 1–5（PNG≥300dpi+PDF+源数据）、最终 13 问报告、GitHub 分阶段推送与远端验证。

## 3. 监控、资源与恢复

- 使用 3 张 GPU（按 nvidia-smi 可用性动态确认；当前 GPU0/1/2 空闲，GPU2 有系统远程桌面约 642MiB 不触碰）；tmux 持久会话托管调度器、监控、watchdog、推送循环。
- 每 30 分钟自动汇报；超过 45 分钟无正常汇报或进度停滞触发 watchdog 异常检查（进程/GPU/OOM/NaN/η/奖励/Buffer/日志/磁盘/评测卡顿/推送）。
- 所有任务单实例锁；训练中断优先从本次 K8-A 自身最近有效 checkpoint 恢复（网络/优化器/Replay/η/随机状态/历史SR/progress）；无法完整恢复时记录影响；不得使用 K6/K7 DRL 权重。
- 不修改奖励公式/eta 初始值/更新周期/其他配置以规避异常；发现异常保持设计不变修复并汇报。

## 4. 交付物（reports/ 下）

- K8A_EXPERIMENT_PLAN.md, K8A_REWARD_SPEC.md, K8A_REPLAY_BUFFER_REWARD_AUDIT.md, K8A_EFFECTIVE_CONFIG_MATRIX.md, K8A_UNIT_TEST_REPORT.md
- K8A_ETA_UPDATE_HISTORY.csv, K8A_TRAINING_PROGRESS_REPORT.md, K8A_TRAINING_STATISTICS.csv, K8A_REWARD_CORRECTNESS_AUDIT.md
- K8A_FAST_FAILURE_ANALYSIS_REPORT.md, K8A_LATENCY_DECOMPOSITION.csv, K8A_K7D_COMPARISON_REPORT.md
- K8A_DEV300_CHECKPOINT_SELECTION.md, K8A_SELECTED_CHECKPOINT_MANIFEST.json, K8A_VAL_SEEN_RESULTS.md, K8A_VAL_UNSEEN_RESULTS.md, K8A_PAIRED_TASK_COMPARISON.csv, K8A_FIXED_STRATEGIES_COMPARISON.md
- K8A_GPU_RESOURCE_REPORT.md, K8A_FINAL_REPORT.md (13问), K8A_COMPLETION_MANIFEST.json，全部代码/测试/图/源数据。

## 5. 当前启动状态与预计耗时

- 单元测试全部通过：True；真实环境 smoke 三算法通过；未发现缺失接口/奖励恒等式误差（≤1e-15）。
- GPU 启动快照：0, 12 MiB, 32100 MiB, 0 %
1, 8 MiB, 32103 MiB, 0 %
2, 642 MiB, 31470 MiB, 0 %
- 预计单 Episode 耗时：smoke 实测约 2.5–3.1 s/Episode（含 90–160 步与模型初始化）；K7-D 稳态约 1.8–2.2 s/Episode。预计每算法 5000 Episodes 约 2.5–3.5 小时（3 GPU 并行，GPU0=DQN、GPU1=SAC、GPU2=TD3）。
- 预计训练完成：约 17:40–18:25（开始 15:00 左右推算；后续按实际速率更新）。
- Dev-300 checkpoint 选择：18 个候选评测，利用训练释放 GPU 即刻启动，预计约 30–60 分钟（与训练交错/训练后并行）。
- 正式闭环：3 算法×2 split=6 个完整非分片（2498/2826）评测，预计约 1.5–2.2 小时（动态利用空闲 GPU，2 eval/GPU 限制按显存/其他用户安全判定）；分析与报告推送约 20–30 分钟。
- 全部实验预计完成时间：约 19:45–21:00（动态更新；以监控汇报为准）。

