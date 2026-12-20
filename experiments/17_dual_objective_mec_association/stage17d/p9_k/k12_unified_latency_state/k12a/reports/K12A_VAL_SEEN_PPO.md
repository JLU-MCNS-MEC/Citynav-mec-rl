# K12-A PPO Val-Seen 完整闭环报告

**生成时间**：2026-12-20 20:56:45；**任务集合**：Val-Seen 全部 2498 条，连续非分片、确定性 eval、不用 SEML、独立初始化/历史 SR；checkpoint Ep5000 SHA256 `6d4be0dfb631f8e50399f20381b99e76da04bec2252255ff3d7824e53634031e`。

| 指标 | 数值 |
|---|---|
| 平均奖励 | 0.694923 |
| SR | 47.3979% |
| 成功/失败 | 1184 / 1314 |
| 成功任务平均单步时延 (ms) | 112.49 |
| 成功任务平均累积时延 (ms / s) | 5182.8 / 5.183 |
| LCSR@100/120/150/200 | 16.6934% / 30.5845% / 42.6741% / 47.1978% |
| 同专家最低时延选择率 | 91.8193% |
| 同专家平均Regret / P95 (ms) | 3.30 / 23.61 |
| Top-4 动作占比 / N_eff | 100.0000% / 3.56 |
| 使用节点 / 专家数 | 4 / 4 |
| 状态时延最大一致性误差 (ms) | 4.768e-05 |
| 状态时延节点一致率 / 排序反转率 | 100.0000% / 0.000000% |
| Journal 审计 / reward 最大误差 | True / 8.881784197001252e-16 |

- 完成时间：2026-12-20 20:56:32；耗时 5153.7s；数据文件 `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/val_seen/ppo/journal.jsonl`（2498 条，含逐任务诊断聚合）。
- 本模型为同算法 Dev-300 C1 唯一选中 checkpoint；未执行额外 Ep5000 对照或 Val-Unseen/Test-Unseen。
