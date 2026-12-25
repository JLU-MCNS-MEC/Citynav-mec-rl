# 历史基准结果复用审计（Original PPO + Min-Latency + Max-Quality-SR + RAGA-SR）

- 生成时间：2026-12-25 19:46:54；基准复用核验 all_ok=True
- 复用条件核验：同一 Val-Seen 2498 任务 ID/顺序（与 manifest 严格一致）、相同环境/奖励/专家/预测器/历史 SR 更新/无分片顺序协议；逐任务奖励公式、平均单步时延、history SR 连续性与 SLE 公式均独立复核；与历史 all_strategy_val_seen_metrics.csv 及 source_journal_sha256 对齐。

| 策略 | 行数 | 唯一 task_id | 顺序匹配 | 成功/失败 | journal SHA 匹配 | 奖励公式 err | 历史指标重算匹配 | SLE 公式 diff | audit_ok |
|---|---|---|---|---|---|---|---|---|---|
| orig_ppo | 2498 | 2498 | True | 1355/1143 | True | 6.661338147750939e-16 | True | 5.551115123125783e-17 | True |
| min_latency | 2498 | 2498 | True | 1205/1293 | True | 1.1102230246251565e-16 | True | 4.440892098500626e-16 | True |
| max_quality_sr | 2498 | 2498 | True | 1457/1041 | True | 1.1102230246251565e-16 | True | 7.216449660063518e-16 | True |
| raga_sr | 2498 | 2498 | True | 1225/1273 | True | 4.440892098500626e-16 | True | 2.7755575615628914e-16 | True |

## 策略规则核验

- **orig_ppo**: Original K11-A PPO ep6000, historical Val-Seen 2498 sequential closed-loop reuse
- **min_latency**: argmin feasible d_coll_ms; first feasible index on tie
- **max_quality_sr**: argmax frozen historical expert closed-loop SR Q_SR; pure sha256(seed|task_id|decision_step) uniform random tie (corrected K7-D rule, no latency tie-break)
- **raga_sr**: argmax 0.1*Q_SR + 0.9*(1-d_coll_ms/400), raw values, deterministic first feasible index on tie

- 固定策略规则代码：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/k10a_dev300_val_seen/scripts/k10a_fixed_policy.py` SHA256 `331313a272dd05d280399d23ec790905aebe7d7273c7e9dfcd00beb7dcc6eae6`；未使用 Macro-F1 替代 Q_SR，未使用 Weighted05，未重调 RAGA-SR 0.1/0.9 权重。
- 结论：历史基准数据严格可复用，无需重复运行对应闭环测试。
