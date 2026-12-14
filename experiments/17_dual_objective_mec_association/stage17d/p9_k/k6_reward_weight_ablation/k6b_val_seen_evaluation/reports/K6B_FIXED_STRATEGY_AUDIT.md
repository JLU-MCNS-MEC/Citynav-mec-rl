# 三种固定关联策略审计

日期：2026-12-14。

## 1. 历史定义（P9-G）

从 `p9_g_revised/scripts/eval_p9g_revised.py` 的 `choose_fixed` 确认，此前
K1/K2 用于确定参考水平的三种固定策略为：

1. **min_latency**：在可行节点中选 `latency.d_coll_ms` 最小者。
2. **max_quality**：选 `pool.quality[model_type]` 最大者，平局取
   `d_coll_ms` 最小。
3. **weighted05**：可行节点内对 quality 与 latency 做 min-max 归一化，
   最大化 `0.5·q_norm + 0.5·(1 − d_norm)`。

P9-G 在 2498 Val-Seen 上的历史结果（129-d EpisodeEnv17，无预测器开销）：
min_latency SR 48.24%/E2E 6429 ms；max_quality 58.33%/11114 ms；
weighted05 57.25%/8441 ms；逐任务 CSV 位于
`/data/citynav_mec/runs/p9g_eval_2498/{policy}/episodes.csv`（2498 唯一）。

## 2. 本次执行方式

为严格统一 K6 环境（K2Env，含 `extra_uav_ms=0.00365` 预测器开销、159-d
协议、env500.json、stage14r、同一 2498 任务与双片区），本次用
`k6b_val_seen_evaluation/scripts/k6b_eval.py` 重新运行三种固定策略的完整
2498 条闭环评测，而不是直接复用 P9-G 的 129-d 数值。

- 决策规则与 P9-G `choose_fixed` 逐行一致；
- 固定策略不读取 159 维状态，不受历史 SR 状态上下文影响；
- 每任务记录 success、failure、steps、d_sum_ms、expert_selection 等，
  合并后按统一协议离线计算 K6-B 平均奖励与 Fixed Ref。
- 与历史 P9-G 结果对比作为环境一致性校验（微小差异预期来自
  extra_uav_ms 与评测版本差异）。
