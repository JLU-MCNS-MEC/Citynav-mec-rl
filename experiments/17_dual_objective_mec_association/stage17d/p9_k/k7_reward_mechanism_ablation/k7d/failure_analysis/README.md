# K7-D-Failure-Analysis

专项诊断 K7-D 五种 DRL 的累积端边协同服务时延下降来源：MEC 关联策略优化，还是导航失败/提前终止/导航步数减少。

- 只读复用 K7-D 训练历史（5 算法 × 5000 Episode）与 K7-D/K7-D-SR 正式闭环逐任务日志（10 方法 × 2498/2826）。
- 不修改奖励函数、159 维状态、预测器、MEC 专家权重、部署/通信/计算/覆盖/能量约束、导航成功判定与终止条件、训练任务顺序；不重训；不覆盖历史结果。
- 本目录为全部新增结果；无补充闭环测评需求（CPU 离线分析）。

## 文件

- `K7D_FAILURE_ANALYSIS_FINAL_REPORT.md`：最终报告（含 9 问逐项回答与数据证据）。
- `K7D_TRAIN_SUCCESS_FAILURE_STATISTICS.csv`：训练前/后 500、每 500、全部 5000 Episode 的成功/失败条件统计。
- `K7D_LATENCY_DECOMPOSITION.csv`：三因素对称 Shapley 分解 + 成功/失败内部“服务次数 × 单次时延”精确二因素分解。
- `K7D_VAL_SEEN_SUCCESS_FAILURE.csv` / `K7D_VAL_UNSEEN_SUCCESS_FAILURE.csv`：10 方法正式闭环成功/失败条件指标表。
- `K7D_PAIRED_TASK_COMPARISON.csv`：5 DRL × {Min-Latency, Weighted05-F1} 按 task_id 四类配对分析。
- `K7D_FAILURE_TYPE_ANALYSIS.csv`：训练前/末 500 与 Val-Seen/Val-Unseen 失败类型、终止步数分位数、时延/奖励。
- `K7D_DATA_INTEGRITY_AUDIT.md`：输入日志/checkpoint 完整性与来源审计。
- `K7D_FAILURE_ANALYSIS_COMPLETION_MANIFEST.json`：完成清单与校验。
- `plots/`：图1–图6（PNG ≥300dpi + PDF）；`data/`：绘图源数据及审计 JSON；`scripts/`：分析、绘图、报告、推送、监控脚本。
