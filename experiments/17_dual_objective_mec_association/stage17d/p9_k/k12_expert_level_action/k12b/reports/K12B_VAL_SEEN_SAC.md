# K12-B SAC Val-Seen 完整连续闭环报告（2498 任务）

- 选中 checkpoint：ep1000；路径 `/data/citynav_mec/runs/p9_k/k12/K12-B/D_sac/stage_1000.pt`；SHA256=`fcbd1fc7ef13bd2480ad6956e66a2eba7b34bbda3fd8a6bd01d317e455d99fdb`
- 连续闭环 2498 任务，同一 task manifest/顺序，确定性无探索，独立 history 初始化，无分片/跳过；严格连续任务日志（journal.jsonl）审计通过。

## 核心指标

| 指标 | 数值 |
|---|---|
| 全部任务平均 K10-A Reward | 0.631473 |
| 任务成功率 SR | 41.7934%（1044/2498） |
| 成功任务平均单步时延 sum(S*L)/sum(S) | 135.16 ms |
| 成功任务平均累计时延 | 5685.41 ms（5.685 s） |
| LCSR@100/120/150/200 ms | 10.4083% / 17.4940% / 26.7414% / 38.7510% |
| 零服务任务数 | 0 |

## 专家动作与 MEC 选择诊断（Val-Seen）

- 专家动作计数：{"small": 160191, "medium": 0, "ts": 0, "tm": 0, "large": 0}
- 专家动作占比：{"small": 1.0, "medium": 0.0, "ts": 0.0, "tm": 0.0, "large": 0.0}
- 专家可行步数：{"small": 160191, "medium": 160191, "ts": 160191, "tm": 160191, "large": 160191}；条件选择率：{"small": 1.0, "medium": 0.0, "ts": 0.0, "tm": 0.0, "large": 0.0}
- Top1=100.0000%；Top2=100.0000%；Top4=100.0000%；used_experts=1
- Entropy H=-0.0000；H_norm=-0.0000；N_eff=1.000；HHI=1.0000
- 全5专家可行步数=160191；其动作占比：{"small": 1.0, "medium": 0.0, "ts": 0.0, "tm": 0.0, "large": 0.0}
- 实际执行 MEC 计数（G1..G10）：[32825, 0, 0, 0, 0, 127366, 0, 0, 0, 0]
- 同专家双可行比较步数=156729；最低时延选择次数=156729；选择率=100.0000%；slower=0
- 同专家 regret mean/p95/max = 0.000000 / 0.000000 / 0.000000 ms；mapping mismatch=0；infeasible=0
- 状态时延恒等 max error=0.00004768 ms；min-node agreement=100.0000%；pairwise reversal=0.000000

## 成功/失败任务诊断

- 成功任务：平均步数 41.73；平均单步时延 135.16 ms；平均累计时延 5685.4 ms；平均奖励 0.6959
- 失败任务：平均步数 80.21；平均单步时延 139.90 ms；平均累计时延 11430.3 ms；平均奖励 0.5852
- 终止原因计数：{"premature_stop": 200, "success": 1044, "out_of_bounds": 1181, "step_cap": 71, "collision": 2}；零服务任务=0；含无可行步任务=0
- 完整任务日志：`val_seen/sac/journal.jsonl`（2498 行）；摘要：`data/val_seen_summary_sac.json`；与历史/启发式的同任务配对 Bootstrap 见 `K12B_FINAL_COMPARATIVE_REPORT.md` 与 `K12B_ALL_METRICS.csv`。
