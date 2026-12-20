# K12-A SAC Val-Seen 完整闭环报告

**生成时间**：2026-12-20 20:52:09；**任务集合**：Val-Seen 全部 2498 条，连续非分片、确定性 eval、不用 SEML、独立初始化/历史 SR；checkpoint Ep1000 SHA256 `368ed6dae11a2a5b4886f27cf0e75eaa411e024e71829fe2b5fffc0baa25213d`。

| 指标 | 数值 |
|---|---|
| 平均奖励 | 0.608187 |
| SR | 41.7934% |
| 成功/失败 | 1044 / 1454 |
| 成功任务平均单步时延 (ms) | 144.94 |
| 成功任务平均累积时延 (ms / s) | 6103.2 / 6.103 |
| LCSR@100/120/150/200 | 6.8455% / 13.8911% / 23.3787% / 37.2298% |
| 同专家最低时延选择率 | 79.0562% |
| 同专家平均Regret / P95 (ms) | 11.14 / 80.39 |
| Top-4 动作占比 / N_eff | 100.0000% / 1.00 |
| 使用节点 / 专家数 | 1 / 1 |
| 状态时延最大一致性误差 (ms) | 4.768e-05 |
| 状态时延节点一致率 / 排序反转率 | 100.0000% / 0.000000% |
| Journal 审计 / reward 最大误差 | True / 8.326672684688674e-16 |

- 完成时间：2026-12-20 20:44:50；耗时 4422.2s；数据文件 `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/val_seen/sac/journal.jsonl`（2498 条，含逐任务诊断聚合）。
- 本模型为同算法 Dev-300 C1 唯一选中 checkpoint；未执行额外 Ep5000 对照或 Val-Unseen/Test-Unseen。
