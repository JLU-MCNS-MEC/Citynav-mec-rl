# K9-C 实验计划：成功门控单步时延奖励优化

生成时间：2026-12-18 15:54:29。

## 1. 实验范围与目标

- 独立目录：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/`（configs/、scripts/、tests/、reports/、plots/、data/）；不覆盖/修改 K9-A、K9-B 历史文件。
- 仅训练 DQN、DDPG、SAC 三算法，各 5000 Episode，从 Episode 0 随机初始化（seed=42），共 15000 Episode；不开展 K9-B 动态拉格朗日、TD3/PPO、额外权重消融、Dev-300、Val-Seen/Val-Unseen、固定策略复评、预测器重训、状态空间修改或其他未授权实验。
- 研究目标：在 K9-A 基础上去掉固定 0.3 成功奖励项，将奖励直接变为 `R_i=S_i*(1-c_i)`，验证奖励曲线收敛稳定性、算法区分度、单步时延学习效果、SR 保持能力，以及是否出现快速失败/选择性放弃复杂任务的虚假收益。

## 2. 阶段划分

1. Phase 0 准备：环境 400ms 单步时延约束与单位检查；奖励/步级/Replay/checkpoint 实现；单元测试（11 类要求 + 全部终止场景）；真实环境 smoke（DQN/DDPG/SAC）；审计并推送第一阶段代码/配置/文档。
2. Phase 1 正式训练：三张 GPU 各运行一个算法（动态实际 GPU ID；每卡一进程，全局 3 进程同时启动），各 5000 Episode；每 100 局保存 last.pt、每 500 局 stage checkpoint、每 1000 局阶段统计 `stage_stats_ep1000..5000.json`；独立 tmux + 调度/监控/watchdog；每 30 分钟自动汇报。
3. Phase 2 分析交付：奖励正确性最终审计、M100 源数据、2×3 K9-C 核心曲线、K9-A vs K9-C 2×5 对比图、快速失败 2×3 图、全部单图与 CSV、收敛/区分度/SR 保持/快速失败/历史对比分析与全部报告、完成清单、GitHub 推送并远端验证。

## 3. 运行与托管

- 输出目录：`/data/citynav_mec/runs/p9_k/k9c/D_{dqn,ddpg,sac}`；日志：`/data/citynav_mec/logs/p9_k9c/`。
- 命令行：`scripts/train_p9k9c.py --algorithm {dqn,ddpg,sac} --config-name K9-C --episodes 5000 --seed 42 --device cuda:<GPU> --out <dir> --save-every 100`。
- 仅允许加载冻结预测器与五类 MEC 专家；禁止加载 K9-A/K9-B/K6/K7/K8 任何 DRL 权重/Replay/优化器。
- 三卡同时启动；每卡一进程；不终止/修改其他用户任务，不修改他人配置/文件，不全局修改 CUDA/驱动/系统环境；若 GPU 不可安全共享则等待并报告，不改超参数。
- 异常处理：watchdog 监控心跳（>45 分钟触发检查）、进程退出、episode 停滞、日志停滞、OOM/NaN/Inf、奖励/Replay/checkpoint 异常、磁盘 ≥95%、检查点/阶段统计缺失、GitHub 推送失败；仅从本实验自身最新有效 K9-C checkpoint 恢复并核对 episode 连续性、防重复统计；不改奖励/超参数/删除数据。

## 4. 预计时间

- 准备/单元测试/smoke：10–20 分钟；正式训练 3×5000 Episode 并行：约 2–3 小时（按实测每 episode 耗时更新 ETA）；分析/绘图/报告/推送：20–30 分钟；总计约 2.5–4 小时（启动后按实际速度更新）。
