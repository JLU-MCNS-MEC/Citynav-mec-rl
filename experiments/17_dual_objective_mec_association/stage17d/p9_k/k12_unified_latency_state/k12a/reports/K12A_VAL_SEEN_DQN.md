# K12-A DQN Val-Seen 完整闭环报告

**生成时间**：2026-12-20 20:56:43；**任务集合**：Val-Seen 全部 2498 条，连续非分片、确定性 eval、不用 SEML、独立初始化/历史 SR；checkpoint Ep4000 SHA256 `94922a6690b62b4097ce831877dbb34d9ab76870f8aba34b5ab399cc47a6a87d`。

| 指标 | 数值 |
|---|---|
| 平均奖励 | 0.682132 |
| SR | 52.8022% |
| 成功/失败 | 1319 / 1179 |
| 成功任务平均单步时延 (ms) | 117.71 |
| 成功任务平均累积时延 (ms / s) | 5679.7 / 5.680 |
| LCSR@100/120/150/200 | 14.0112% / 32.0657% / 46.7574% / 52.4019% |
| 同专家最低时延选择率 | 82.5486% |
| 同专家平均Regret / P95 (ms) | 9.17 / 70.45 |
| Top-4 动作占比 / N_eff | 63.1646% / 8.24 |
| 使用节点 / 专家数 | 10 / 5 |
| 状态时延最大一致性误差 (ms) | 4.768e-05 |
| 状态时延节点一致率 / 排序反转率 | 100.0000% / 0.000000% |
| Journal 审计 / reward 最大误差 | True / 7.771561172376096e-16 |

- 完成时间：2026-12-20 20:56:20；耗时 5625.4s；数据文件 `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/val_seen/dqn/journal.jsonl`（2498 条，含逐任务诊断聚合）。
- 本模型为同算法 Dev-300 C1 唯一选中 checkpoint；未执行额外 Ep5000 对照或 Val-Unseen/Test-Unseen。
