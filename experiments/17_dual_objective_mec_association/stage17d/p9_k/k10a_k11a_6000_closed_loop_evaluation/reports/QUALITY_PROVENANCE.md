# QUALITY_PROVENANCE — RAGA-F1 Q_F1 与 RAGA-SR Q_SR 来源审计

生成时间：2026-12-22 19:12:28

- 专家顺序：['small', 'medium', 'ts', 'tm', 'large']
- 池配置：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/configs/expert_pool_stage14r.json` (SHA256 `13b7055dd03142ae872f9f2e7eba1d2d2287d652023d7039cdcd1a4faac417f7`)
- SR prior：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k7_reward_mechanism_ablation/k7d_sr/reports/K7D_EXPERT_SR_PRIOR.json` (SHA256 `a6e3f1ec39b6d79d6c11c410dfc07f9c1ba3b3eac8ec6a86f674cc353228f914`)
- 所有专家 checkpoint SHA 在 prior 与 pool config 中一致：True；所有 Q 值在 [0,1]：True。

| 顺序 | 专家 | Q_SR | Q_F1 (dev_macro_f1) | checkpoint SHA(前12) |
|---|---|---:|---:|---|
| 0 | small | 0.463333333333 | 0.613245410368 | 7c6832765686… |
| 1 | medium | 0.316666666667 | 0.599473990158 | ed025abc40eb… |
| 2 | ts | 0.603333333333 | 0.645911391410 | 92f7e9caf135… |
| 3 | tm | 0.500000000000 | 0.642129280586 | 2adda2fd88f3… |
| 4 | large | 0.553333333333 | 0.639459163678 | 3296183d2426… |

## Q_SR 来源与泄露风险

- 来源：固定 Dev-300（300任务）训练侧校准；`fixed Dev-300 (300 tasks; training-side calibration, overlap with expert Stage14 training 294/300 + internal dev 6/300; not independent generalization)`
- 未使用 Val-Seen/Val-Unseen 标签构造 Q_SR；但 Dev-300 与 Stage14 训练池有 294/300 重叠（原卡记录），作为固定启发式权重存在训练侧校准重叠风险，特此披露。

## Q_F1 来源与泄露风险

- Macro-F1 computed on Stage-14 internal held-out Dev split (2% of Train-Seen, make_dev_split(seed=42), 370 episodes/25,089 states); not Val-Seen/Val-Unseen/Test. See experiments/14_mec_expert_retraining/retrain_2026_12/STAGE14_DATA_AUDIT.md. No Val-Seen labels or trajectories are used; however Dev-300 tasks overlap Stage-14 training pool 294/300 as documented for Q_SR; Q_F1 is independent of Val-Seen task outcomes but shares the original expert training pipeline.
- 读取自原始 `expert_pool_stage14r.json` 的 `dev_macro_f1`，未手填、未改写、未做跨专家 min-max；RAGA-F1 仅使用原始 [0,1] 值。
- 与 Val-Seen 无任务标签/结果泄漏；但 Q_F1 来自 Stage14 内部 Dev 划分（Train-Seen 的2%），不是独立外部验证集，存在训练分布接近性限制，不能声称完全无偏。

## RAGA 规则一致性

- U=0.1*Q_raw+0.9*(1-d_coll_ms/400.0), argmax over feasible candidates, deterministic first feasible tie; raw Q, raw d_coll_ms, fixed 400ms denominator, no cross-expert min-max
- identical with Q=Q_SR
- identical with Q=Q_F1 (raw dev_macro_f1 from pool config)
- 两种 RAGA 均逐步在所有可行 MEC 上重新选择，不使用历史 DRL SR、未来成功信息、动态 min-max 或累计时延。

