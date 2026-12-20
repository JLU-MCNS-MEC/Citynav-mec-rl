# K12-A TD3 Val-Seen 完整闭环报告

**生成时间**：2026-12-20 20:52:07；**任务集合**：Val-Seen 全部 2498 条，连续非分片、确定性 eval、不用 SEML、独立初始化/历史 SR；checkpoint Ep4000 SHA256 `e481554dfaf654561d162652542eb34aa05010c517c1e6fea4e63c7991e4f502`。

| 指标 | 数值 |
|---|---|
| 平均奖励 | 0.696443 |
| SR | 38.6309% |
| 成功/失败 | 965 / 1533 |
| 成功任务平均单步时延 (ms) | 107.34 |
| 成功任务平均累积时延 (ms / s) | 3889.3 / 3.889 |
| LCSR@100/120/150/200 | 19.7758% / 28.7030% / 34.4676% / 38.5909% |
| 同专家最低时延选择率 | 92.1903% |
| 同专家平均Regret / P95 (ms) | 2.85 / 19.44 |
| Top-4 动作占比 / N_eff | 87.7780% / 4.84 |
| 使用节点 / 专家数 | 5 / 4 |
| 状态时延最大一致性误差 (ms) | 4.768e-05 |
| 状态时延节点一致率 / 排序反转率 | 100.0000% / 0.000000% |
| Journal 审计 / reward 最大误差 | True / 4.440892098500626e-16 |

- 完成时间：2026-12-20 20:31:57；耗时 3621.7s；数据文件 `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/val_seen/td3/journal.jsonl`（2498 条，含逐任务诊断聚合）。
- 本模型为同算法 Dev-300 C1 唯一选中 checkpoint；未执行额外 Ep5000 对照或 Val-Unseen/Test-Unseen。
