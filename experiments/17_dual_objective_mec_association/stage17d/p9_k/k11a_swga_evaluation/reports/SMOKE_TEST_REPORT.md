# SMOKE_TEST_REPORT — SWGA 正式测试前验证

生成时间：2026-12-23（正式任务启动前；smoke 不计入正式2498条统计）

## 1. 单元测试（tests/test_swga.py）

- 9/9 通过：正确公式 `Q*(1-0.9*D/400)` 与其他三种易错公式区分；同专家低时延选择；同时延高质量选择；混合候选手工 argmax 复算；部分不可行排除；全部不可行返回 None 并沿用原处理；精确并列首个可行候选；专家质量来源与 K11-A/RAGA-SR 一致；SLE/奖励恒等式。

## 2. 实际环境 smoke test（独立 diagnostics/smoke_swga_env，非正式）

- 配置：`diagnostics/smoke_swga_env/run_meta.json`；3 条 Val-Seen 任务，新进程重新初始化环境与随机状态（seed=42），正式任务另用全新输出目录重新开始。
- 任务结果：3 条任务；逐任务 fields：val_seen:01942 success=False T=12 reward=0.690215 switches=0 same_expert_low_latency=12/12; val_seen:02273 success=True T=10 reward=0.722445 switches=0 same_expert_low_latency=10/10; val_seen:00836 success=True T=9 reward=0.679669 switches=0 same_expert_low_latency=9/9
- 决策诊断 trace：`diagnostics/swga_decision_trace.csv`，共 310 行候选记录，覆盖 **31 个有效决策步（≥20）**；字段包含 task_id, step_id, candidate_mec_id, expert_type, expert_closed_loop_sr, candidate_latency_ms, feasibility, swga_utility, selected_mec_id, executed_mec_id。
- 独立复算验证：对每个 trace 决策步从候选行独立计算 `Q_m*(1-0.9*D_m/400)` 并 argmax/首个并列，与实际 selected 比较：**31 步检查，不一致 0**。
- selected_mec_id == executed_mec_id：0 不一致（31 步）；执行时延增量与所选候选 d_coll_ms 最大绝对差：1.137e-13 ms。
- 每步均重新调用 `env.candidate_table()` 更新候选时延/可行性并选择 MEC；smoke 中 3 条任务平均有效服务步数正常，`candidate_latency_vs_increment_max_abs_diff` ≤ 1.2e-13。
- 部署/质量映射核验：`run_meta.json` 记录节点0..9类型 `[small, medium, ts, tm, large, small, medium, ts, tm, large]`，每专家2节点；smoke 首步检查真实 `env.nodes` 与 candidate_table 类型匹配。
- 无可行节点/部分不可行/并列情形由上述单元测试覆盖；环境交互逻辑与 RAGA-SR 原始 evaluator 保持一致（无新增回退/终止规则）。

