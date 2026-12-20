# K11-A Extension 最终对比分析报告

**阶段**：Stage17D-P9-K11-A Extension — Five-DRL Completion and Reward-Aligned Greedy Association Evaluation  
**范围**：K11-A 159 维状态（Q_SR 替换 Macro-F1）下补训 SAC/TD3（各 0→5000），C1 Dev-300 筛选 + Val-Seen 2498；新增 RAGA（0.1*raw Q_SR + 0.9*(1-D/400)）Dev-300 与 Val-Seen；复用 K11-A 历史 DQN/DDPG/PPO 与 K10-A 五算法历史结果及 K11-D 11 个 Weighted alpha。未修改奖励、状态空间、预测器或专家；未开展 K11-B 后续、C2/C3/C4、Ep5000 额外对照、Val-Unseen/Test-Unseen。  
**一致性**：全部 DRL 训练/评估与 RAGA 最终评价均用未修改 K10-A 奖励 `K10Reward("K10-A")`/`ref_k10a`；K11-A 与 K10-A 同一轨迹奖励差 0；K11-A 状态 [154:159]=冻结专家闭环 SR q_SR，base154 与历史一致，不包含 Macro-F1；预测器 J1A_M/J1BC_M 与专家池 stage14r SHA 校验通过；SAC/TD3 从 Episode 0 随机初始化，未加载历史 DRL 权重或 Replay Buffer。详见 `K11A_EXTENSION_PRETRAIN_AUDIT.md`、`RAGA_IMPLEMENTATION_AUDIT.md`。

## 1. 最终 Val-Seen 2498 全策略指标

| 策略 | Avg Reward | SR | 成功单步时延(ms) | 成功累积(s) | LCSR@100 | LCSR@120 | LCSR@150 | LCSR@200 |
|---|---|---|---|---|---|---|---|---|
| K11-A DQN (ep5000) | 0.690177 | 51.6413% | 113.92 | 5.506 | 18.4948% | 35.7086% | 46.1970% | 50.5204% |
| K11-A DDPG (ep5000) | 0.700394 | 51.4011% | 111.19 | 5.339 | 22.6181% | 36.9095% | 45.5564% | 50.0400% |
| K11-A PPO (ep5000) | 0.682687 | 54.0032% | 119.35 | 6.054 | 16.6133% | 31.3050% | 45.8367% | 52.3219% |
| K11-A SAC (ep5000) | 0.713284 | 42.8343% | 102.10 | 4.161 | 23.2986% | 34.9480% | 40.9528% | 42.7942% |
| K11-A TD3 (ep4000) | 0.674887 | 37.9504% | 116.69 | 4.064 | 13.7310% | 22.2178% | 31.5853% | 37.6301% |
| Min-Latency | 0.745031 | 48.2386% | 91.03 | 4.266 | 37.1497% | 43.7150% | 47.1577% | 48.2386% |
| Max-Quality-SR | 0.567215 | 58.3267% | 171.99 | 8.887 | 1.8815% | 7.2058% | 17.9343% | 43.0344% |
| Weighted01-SR | 0.744584 | 49.5196% | 91.30 | 4.276 | 38.1105% | 44.8359% | 48.4788% | 49.5196% |
| Weighted03-SR | 0.736212 | 53.4027% | 95.86 | 4.705 | 36.8695% | 47.2378% | 52.2018% | 53.4027% |
| Weighted05-SR | 0.711138 | 55.7646% | 107.90 | 5.455 | 22.6982% | 41.5532% | 53.0024% | 55.7646% |
| RAGA | 0.744879 | 49.0392% | 91.07 | 4.257 | 37.9904% | 44.4355% | 47.9584% | 49.0392% |

## 2. K10-A vs K11-A（相同五算法集合）与训练统计摘要

| 指标 | K10-A 五算法均值 | K11-A 五算法均值 | Δ(K11-A−K10-A) |
|---|---|---|---|
| Avg Reward | 0.684088 | 0.692286 | +0.008198 |
| SR | 46.2610% | 47.5661% | +1.31pp |
| 成功任务总数 / 12490 | 5778 | 5941 | +163 |
| 成功单步时延(ms) | 114.53 | 112.65 | -1.88ms |
| 成功累积(s) | 5.050 | 5.025 | -0.025s |
| LCSR@120 | 29.4396% | 32.2178% | +2.78pp |

训练首/末窗口统计（完整表见 `K10A_VS_K11A_FIVE_DRL_COMPARISON.md` / `data/k11a_training_stats.csv`）：SAC F500→L500 reward 0.5904→0.7030（+0.1126，std 0.0725），SR 39.8%→43.2%，L 156.18→104.22ms；TD3 F500→L500 reward 0.5500→0.6739（+0.1239，std 0.0824），SR 47.8%→38.6%，L 175.34→116.50ms；K11-A 五算法均呈现奖励上升但并非每个算法 SR/稳定性都一致改善。

## 3. 重点问题回答（12 项）

1. **K11-A 的 SAC 和 TD3 训练效果如何？** SAC 奖励提升 +0.1126（F500→L500），末段 std 0.0725 为五算法最低，SR 39.8%→43.2%、单步时延 156.18→104.22ms，Dev-300 C1 选 Ep5000，Val-Seen Avg Reward 0.713284、SR 42.8343%、成功单步时延 102.10ms、LCSR@120 34.9480%；TD3 奖励提升 +0.1239 但 SR 47.8%→38.6%、时延 175.34→116.50ms，Dev C1 选 Ep4000，Val-Seen Avg Reward 0.674887、SR 37.9504%、单步时延 116.69ms、LCSR@120 22.2178%，表现为偏低 SR 与较低时延的权衡。
2. **五种 DRL 是否获得稳定奖励提升？** 是，五算法 F500→L500 奖励均上升（平均变化 +0.008198 为闭环均值差；训练提升见表）；但 SR/时延并非每算法一致改善，TD3 SR 下降明显，稳定性也非一致优于 K10-A。
3. **闭环 SR 替换 Macro-F1 是否对五种算法整体有效？** 在完全相同五算法集合上，K11-A 相对 K10-A 平均 Avg Reward +0.008198、SR +1.31pp、成功单步时延 -1.88ms、LCSR@120 +2.78pp；3/5 算法奖励提高（DQN、SAC、PPO），4/5 SR 提高（TD3 下降），3/5 时延降低。整体小幅正向但非一致占优；且专家 SR 5 维为静态常数，第一层 bias 可吸收，不携带任务动态信息，不能将改进解释为动态信息增强。
4. **K11-A 和 K10-A 哪一种状态空间更好？** 按五算法同集均值，K11-A 在 Avg Reward/SR/单步时延/累积时延/LCSR@120 上均略优（Δ如表）；但 K10-A 在 DDPG/TD3 上 Avg Reward 更高（0.7028 vs 0.7004；0.6814 vs 0.6749），差异幅度小且仅单 seed；若需在两者间优先选择，K11-A 在平均 SR/LCSR 上更好但需多 seed/独立测试确认，不能宣称全面优越。
5. **哪种 DRL 在 SR 和成功单步时延之间权衡最好？** 按 SR 优先、时延次优，最佳 DRL 为 K11-A PPO (ep5000)（SR 54.0032%，成功单步时延 119.35ms，Avg Reward 0.682687，LCSR@120 31.3050%）；SAC 时延最低（102.10ms）但 SR 仅 42.8343%；DDPG/DQN 为较均衡点但均未进入 Pareto 前沿。
6. **RAGA 固定分母策略的实际表现如何？** Dev-300：Reward 0.744145、SR 48.3333%、单步时延 89.34ms、LCSR@120 45.0000%；Val-Seen：Reward 0.744879、SR 49.0392%、单步时延 91.07ms、成功累积 4.257s、LCSR@120 44.4355%；进入 Val-Seen 23 点真实非支配集合（Min-Latency 与 Weighted01 之间的低位延时区域）。
7. **RAGA 与 Weighted01 的区别是否明显？** 中等且非单调：Val-Seen SR RAGA 49.0392% vs Weighted01 49.5196%（-0.48pp），成功单步时延 91.07 vs 91.30ms（-0.23ms），Avg Reward 0.744879 vs 0.744584（+0.000295），LCSR@120 44.4355% vs 44.8359%；同状态反事实选择不同 5229 / 176485 步（2.96%），高质量专家 TS+Large 选择比例不同，见 `K11A_DRL_VS_GREEDY_ANALYSIS.md`。
8. **是否存在 DRL 同时超过 RAGA 的 SR 和时延表现？** 无（`drl_strictly_beating_RAGA_both_metrics` = []）。
9. **是否存在 DRL 同时超过 Weighted01 或 Weighted05？** 无。`drl_strictly_beating_Weighted01_both_metrics` = []；`drl_strictly_beating_Weighted05_both_metrics` = []。
10. **是否有 DRL 进入完整 Pareto 前沿？** 无；非支配集合为 weighted_a0.0, weighted_a0.1, weighted_a0.2, weighted_a0.3, weighted_a0.4, weighted_a0.5, weighted_a0.6, weighted_a0.7, weighted_a0.8, weighted_a0.9, RAGA；所有 10 个 DRL 点被启发式支配（`drl_dominated_by_any_heuristic` 列出全部）。RAGA 进入前沿。
11. **当前 DRL 相较于逐步贪心决策的主要优势和不足是什么？** 优势：DRL 能学习与状态相关的时延/专家权衡，SAC 单步时延 102.10ms 明显低于 Weighted05 107.90ms 且 Avg Reward 0.7133 接近 Weighted01 0.7446；PPO 在 DRL 中 SR 最高 54.00%。不足：所有 DRL 的 SR 均低于 Weighted05 55.76%，也低于 RAGA/Weighted01 约 49%，因此没有 DRL 同时超越任一强启发式的 SR 与时延；配对共同成功任务中 DRL 时延优势有限，且专家质量特征为静态常数、状态信息与优化方差限制明显。
12. **是否已经具备支撑论文中采用 DRL 方法的实验依据？** 目前不足以宣称 DRL 优于奖励同形/多目标贪心基线：在 2498 条 Val-Seen 上无 DRL 同时超过 RAGA、Weighted01 或 Weighted05 的 SR 与时延，也无 DRL 进入 23 点 Pareto 前沿。DRL 的实验依据主要是提供状态条件化策略与在部分时延/SR 位置接近强基线，但要支撑论文主方法仍需动态任务级专家质量特征、多 seed、多目标约束优化/预注册 checkpoint 标准与 Val-Unseen/Test-Unseen 独立验证；当前诚实结论是贪心基线（尤其 RAGA/Weighted01/Weighted05）仍强，DRL 尚未形成决定性优势。

## 4. 推荐

- **推荐状态空间**：K11-A（159-d，Q_SR 替换 Macro-F1）在五算法同集均值上小幅优于 K10-A（ΔReward +0.008198, ΔSR +1.31pp, ΔLCSR@120 +2.78pp），可作为后续候选状态空间；但专家质量维是静态常数（可由首层 bias 吸收），改进幅度小且 2/5 算法回退，必须多 seed 与独立测试验证，不能视为动态信息增强。
- **推荐 DRL 算法**：综合 SR 与时延，K11-A PPO（SR 54.00%, L 119.35ms）为最佳 DRL 折中；若以 Avg Reward/低时延为主，K11-A SAC（0.7133, L 102.10ms）较好但 SR 仅 42.83%。当前不建议以任一 DRL 替代加权/贪心基线作为唯一正式方法。
- **推荐启发式/权重**：RAGA 与 Weighted01/03/05 构成 Val-Seen 非支配前沿的重要位置；RAGA 在固定 400ms 分母/原始 Q_SR 下 Reward 0.7449、L 91.07ms、SR 49.04% 进入非支配集合；Weighted05 SR 最高折中（55.76%, L 107.90ms）；推荐后续以 RAGA/Weighted 系列为强基线，Dev-300 预注册选择规则（K11-D 已选 alpha=0.1 等）并报告多目标位置。
- **推荐 checkpoint 筛选**：仅 C1 已按预注册在 SAC/TD3 上执行（SAC ep5000、TD3 ep4000）；后续建议在 Dev-300 预注册 C1 与多目标标准（如 LCSR/SR 约束）并行，禁止用 Val-Seen 反选。
- **下一阶段建议**：动态任务条件化专家质量/不确定性预测；多 seed 重复；在固定最终配置后做 Val-Unseen/Test-Unseen 独立评估；改进奖励/Lagrange 约束以直接优化 SR 与 LCSR；分析 DRL 专家分布与失败模式；对 RAGA 也可研究保留奖励权重但引入有限前瞻/学习残差。

## 5. 完成时间、资源与交付

- **任务起点**：2026-12-20 08:22:12；**训练启动**：2026-12-20 08:25:08；**本报告生成**：2026-12-20 12:06:53；**总耗时**：3 小时 44 分钟。

| 阶段/任务 | 完成时间 (CST) | 说明 |
|---|---|---|
| K11-A SAC 训练 5000 ep | 2026-12-20 10:34:08 | GPU0；from Ep0 random init |
| K11-A TD3 训练 5000 ep | 2026-12-20 10:34:04 | GPU1；from Ep0 random init |
| RAGA Dev-300 | 2026-12-20 08:39:09 | GPU2；300/300 连续 |
| RAGA Val-Seen | 2026-12-20 09:51:30 | GPU2/多槽；2498/2498 连续 |
| SAC/TD3 Dev-300 18 候选 | 2026-12-20 10:42:20 | SAC/TD3 各 9 候选全部完成；见 dev300/* |
| SAC C1 选择 / Val-Seen | 2026-12-20 11:53:26 | C1 选 ep5000；2498/2498 |
| TD3 C1 选择 / Val-Seen | 2026-12-20 11:38:32 | C1 选 ep4000；2498/2498 |
| 统计/8 图/报告生成 | 2026-12-20 12:06:53 | plots/、reports、manifest |

- **三张 GPU 使用**：GPU0 训练 SAC（后释放用于 TD3 ep5000 Dev-300 评估），GPU1 训练 TD3（后用于 SAC Val-Seen/Dev 评估），GPU2 优先执行 RAGA Dev-300/Val-Seen 并接续已生成 checkpoint 的 Dev-300 评估；显存感知调度按空闲显存/预留动态排队，训练与评估均独立日志/锁/目录；未触碰其他用户进程/文件/GPU 任务；无 force push、无大 checkpoint/Replay Buffer 入库。
- **交付文件**：12 份 Markdown 报告、`K11A_EXTENSION_COMPLETION_MANIFEST.json`、`K11A_EXTENSION_ALL_METRICS.csv/json`、`K11A_C1_CHECKPOINT_SELECTION.csv`、`K11A_PAIRED_SUCCESS_ANALYSIS.csv`、`K11A_EXPERT_SELECTION_RATIOS.csv`、`K11A_EXTENSION_LCSR_CURVES.csv`、8 张图（PNG 300dpi + PDF + 源 CSV，含 fig2b 奖励放大版）+ 绘图脚本、SAC/TD3 训练日志与 checkpoint 路径/SHA256 清单。
- **最终 GitHub 结果交付 commit**：`90f36128c93aac7b4165bf677447165d6072c9ae`；远端验证记录见 `K11A_EXTENSION_COMPLETION_MANIFEST.json`；链接：repo: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl; branch: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/exp/citynav-mec-fixed50m-topdown; final_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/K11A_EXTENSION_FINAL_REPORT.md; manifest: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/K11A_EXTENSION_COMPLETION_MANIFEST.json; all_metrics_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/K11A_EXTENSION_ALL_METRICS.csv; all_metrics_json: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/K11A_EXTENSION_ALL_METRICS.json; c1_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/K11A_C1_CHECKPOINT_SELECTION.csv; paired_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/K11A_PAIRED_SUCCESS_ANALYSIS.csv; expert_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/K11A_EXPERT_SELECTION_RATIOS.csv; lcsr_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/K11A_EXTENSION_LCSR_CURVES.csv; plots_dir: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/plots; raga_audit: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/RAGA_IMPLEMENTATION_AUDIT.md; pretrain_audit: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/K11A_EXTENSION_PRETRAIN_AUDIT.md; raga_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/RAGA_DEV300_VAL_SEEN_REPORT.md; fig1: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/plots/fig1_k10a_k11a_five_drl_training_curves_2x3.png; fig2: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/plots/fig2_k11a_five_algorithm_training_curves_1x3.png; fig3: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/plots/fig3_per_algorithm_k10a_vs_k11a_5x3.png; fig4: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/plots/fig4_k11a_five_drl_vs_heuristics_val_seen.png; fig5: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/plots/fig5_k10a_vs_k11a_same_algorithm_2x2.png; fig6: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/plots/fig6_sr_latency_pareto_front.png; fig7: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/plots/fig7_lcsr_curves.png; fig8: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/plots/fig8_expert_selection_ratios.png; fig2b: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/90f36128c93aac7b4165bf677447165d6072c9ae/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/plots/fig2b_k11a_five_algorithm_reward_zoom.png。
