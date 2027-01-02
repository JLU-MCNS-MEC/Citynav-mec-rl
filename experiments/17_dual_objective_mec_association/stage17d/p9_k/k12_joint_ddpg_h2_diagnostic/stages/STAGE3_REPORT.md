# Stage 3 报告：诊断4 跨专家同导航动作 + 诊断5 同专家反事实经验 + Fig5/6/8

## 诊断4（重构36episodes/2160状态，冻结stage14r五专家真实前向）
- 环境重放自一致：159状态误差0、reward/latency/remaining energy误差0、导航/专家/终局不一致0、无污染；vs D1 regret最大差6.68e-6ms。
- 五专家动作全一致 92.55%，至少两一致 100.00%；两两一致95.19-97.41%；同动作候选均值9.53 vs 同专家1.98；99.44%状态候选集更大；68.29%状态最小值严格更低。
- 同动作遗憾均值41.385ms/中位24.187ms vs同子集同专家15.212ms/0ms；同动作命中率25.00% vs同专家70.97%；额外优化空间+26.173ms（超集参考定义差异，非策略更差）。分导航动作：STOP44.39/18.74，Forward41.41/15.14，Turn Left31.93/13.41，Turn Right47.97/17.35ms（同动作/同专家）。
- 离线任务级同动作替换（36ep/17成功，非全分布非闭环）：成功任务时延87.90→同专家76.16→同动作58.35ms（-11.746/-29.556ms）；奖励0.7218→0.7522→0.7999（+0.0304/+0.0781）；SLE 0.3788→0.3913→0.4102（+0.0125/+0.0314）。真实专家动作在线不可得，有Oracle泄漏风险。

## 诊断5（全量412435转移分类+A子集克隆验证）
- A类280（0.068%）完整MDP转移可构造并验证；B类400213（97.037%）即时奖励/成本精确但完整s_{t+1}不可由159状态重建；C类0；D类11942（2.895%）替代节点固定P/B不可行。
- 即时反事实（400487可行）：替代更快28.32%/更慢71.68%；Δ时延均值+22.45ms、Δ服务能耗均值+3.79J、Δstep reward均值-0.00334；最小剩余能量302145.9J，无<10000J/1000J/耗尽。
- A子集克隆验证：原动作状态/奖励/latency/energy误差0，污染0，nav/专家/终局不一致0，自一致原动作next state差0，Δr公式误差9.0e-17；cf后 mean_e2e100%、energy99.64%、cum_latency100%、predictor特征60.36%状态变化；xy/step/节点特征/参考候选/quality prior0变化；next feasible mask改变0节点。
- 判定：仅A类适合额外replay；B/A即时辅助监督；同专家候选物理时延序可做Critic排序辅助约束；禁止简单复制s_{t+1}（隐藏状态/非马尔可夫偏差）。

## 图
Figure 5（5×5一致矩阵/同专家vs同动作遗憾/导航动作/进度）、Figure 6（A/B/C/D占比/能耗差/下一状态字段变化/重建误差）、Figure 8（H2潜在收益：实际vs同专家vs同动作离线参考；标注非闭环估计）。

## 文件
`diagnostics/d4_cross_expert_actions.json`, `d4_same_action_per_episode.csv`, `d5_counterfactual.json`, `d5_class_counts.csv`, `d5_worker_cf_records.csv.gz`, `d5_delta_*_hist.csv`; `data/replay_states_manifest.json`, `data/selected_episodes_summary.json`; `plots/fig5_*`, `fig6_*`, `fig8_*`及source。
