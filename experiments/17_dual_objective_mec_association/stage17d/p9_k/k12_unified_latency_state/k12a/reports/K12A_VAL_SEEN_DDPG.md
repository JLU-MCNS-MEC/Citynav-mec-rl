# K12-A DDPG Val-Seen 完整闭环报告

**生成时间**：2026-12-20 20:52:05；**任务集合**：Val-Seen 全部 2498 条，连续非分片、确定性 eval、不用 SEML、独立初始化/历史 SR；checkpoint Ep4500 SHA256 `917aeca0bd8f84aa3fbb52fc6c11a9e96f17cdb55d1cae5bff7d1f61853b4b26`。

| 指标 | 数值 |
|---|---|
| 平均奖励 | 0.658161 |
| SR | 41.1129% |
| 成功/失败 | 1027 / 1471 |
| 成功任务平均单步时延 (ms) | 127.65 |
| 成功任务平均累积时延 (ms / s) | 4958.8 / 4.959 |
| LCSR@100/120/150/200 | 13.4508% / 20.8967% / 28.8231% / 38.6709% |
| 同专家最低时延选择率 | 90.7750% |
| 同专家平均Regret / P95 (ms) | 5.06 / 35.24 |
| Top-4 动作占比 / N_eff | 100.0000% / 3.57 |
| 使用节点 / 专家数 | 4 / 3 |
| 状态时延最大一致性误差 (ms) | 4.768e-05 |
| 状态时延节点一致率 / 排序反转率 | 100.0000% / 0.000000% |
| Journal 审计 / reward 最大误差 | True / 6.661338147750939e-16 |

- 完成时间：2026-12-20 20:45:23；耗时 4226.6s；数据文件 `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/val_seen/ddpg/journal.jsonl`（2498 条，含逐任务诊断聚合）。
- 本模型为同算法 Dev-300 C1 唯一选中 checkpoint；未执行额外 Ep5000 对照或 Val-Unseen/Test-Unseen。
