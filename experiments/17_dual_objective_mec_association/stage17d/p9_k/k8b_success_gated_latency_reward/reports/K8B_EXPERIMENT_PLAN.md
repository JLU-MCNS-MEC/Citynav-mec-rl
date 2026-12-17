# K8-B 实验计划（Success-Gated Latency Reward Optimization）

生成时间：2026-12-17 18:55:32（北京时间 UTC+8）。

## 目标
基于 K6-B、K7-D、K7-D-Failure-Analysis 与 K8-A 的结果，验证成功门控奖励 `G_i=S_i(1-D_i/80000)` 能否消除快速失败直接提高任务累计奖励的激励，并研究 SR 与成功任务累积时延的双目标联合优化。

## 范围
- 仅训练 K8-B-DQN / K8-B-SAC / K8-B-TD3，各 5000 Episodes，全部从 Episode 0 随机初始化，禁止加载 K6/K7/K8-A 模型权重/优化器/Replay Buffer。
- 保持 K8-A/K7-D 配置：159 维状态、预测器、专家、部署、通信/计算/覆盖/能量参数、400ms 单次服务时延约束、成功判定、200 步上限、网络/优化器/lr schedule/探索衰减、gamma=1、训练任务及顺序、seed=42。
- 不开展 Dev-300 checkpoint 选择、Val-Seen/Val-Unseen 正式闭环、DDPG/PPO 训练、奖励尺度/其他奖励函数/预测器/状态消融。

## 执行阶段
1. Phase 0（已完成）：阅读 K8-A 与 K7-D-FA 报告；新建独立目录 `k8b_success_gated_latency_reward`；实现 K8-B 奖励/Replay/n-step/训练脚本；完成单元测试与三算法真实环境 smoke；生成计划/规范/配置/单元测试报告；阶段性 Git 提交推送。
2. Phase 1：三 GPU 并行训练 K8-B DQN/SAC/TD3 各 5000 Episodes（GPU0/1/2；每 100 Episode 保存可恢复 checkpoint，每 500 Episode 保存阶段 checkpoint；断点仅从本次 K8-B 自己的最新有效 checkpoint 恢复）。
3. Phase 2：每 500 Episodes 统计核心/辅助指标，离线重算 K6-B/K7-D/K8-A 历史日志的统一 Reference-K8B、SR、成功任务时延等指标；首500 vs 末500 快速失败诊断、失败类型/终止步数分析、五因子精确 Shapley 时延分解、K6-B/K7-D/K8-A 对比、同任务训练配对诊断（明确探索性局限）。
4. Phase 3：图1（2×3 核心训练结果）、图2（3×3 四阶段奖励设计对比）、图3（3×2 快速失败专项诊断及 K7-D/K8-A 对照）、图4（训练前后快速失败贡献分析）；输出全部 CSV/PNG(300dpi)/PDF、最终报告与完成清单，GitHub 推送并远端验证。

## 交付物（至少）
K8B_EXPERIMENT_PLAN.md、K8B_REWARD_SPEC.md、K8B_REWARD_CORRECTNESS_AUDIT.md、K8B_UNIT_TEST_REPORT.md、K8B_EFFECTIVE_CONFIG_MATRIX.md、K8B_TRAINING_PROGRESS_REPORT.md、K8B_TRAINING_STATISTICS.csv、K8B_FAST_FAILURE_ANALYSIS_REPORT.md、K8B_FAILURE_TYPE_ANALYSIS.csv、K8B_LATENCY_DECOMPOSITION.csv、K8B_K6B_K7D_K8A_COMPARISON_REPORT.md、K8B_GPU_RESOURCE_REPORT.md、K8B_FINAL_REPORT.md、K8B_COMPLETION_MANIFEST.json 及全部脚本、数据、PNG/PDF。

## 验收与限制
- 仅以完整数据与正确性审计为准；不因奖励曲线高低或区分度大直接断言综合性能改善。
- 不触碰其他用户进程/文件/GPU 任务；不覆盖/修改 K6、K7、K8-A 历史结果；不自动开启未授权实验。

