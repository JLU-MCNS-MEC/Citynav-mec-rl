# K7-D Min-Latency/Weighted05 复用等价性复跑Smoke

日期：2026-12-16 12:57:35。用K7-D新评测器（动态SR状态、K7-D固定奖励公式）重新执行每个split前5个任务，与旧K6-B完整固定策略journal逐任务比较 success/failure/steps/d_sum_ms/expert_selection/model_selection；固定策略不读取159维状态/历史SR，因此轨迹应完全一致。

| 任务集 | 策略 | 新任务数 | 完全一致 | 最大在线-离线奖励差 |
|---|---|---:|---|---:|
| val_seen | min_latency | 5 | True | 2.220e-16 |
| val_seen | weighted05 | 5 | True | 1.110e-16 |
| val_unseen | min_latency | 5 | True | 2.220e-16 |
| val_unseen | weighted05 | 5 | True | 2.220e-16 |

结论：全部等价=True。明细：`K7D_FIXED_EQUIVALENCE_SMOKE.json`；smoke journal在 `/data/citynav_mec/runs/p9_k/k7d_equiv_smoke/`。

