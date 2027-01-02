# Stage 2 报告：诊断3 H2 Critic Q值排序、Actor-Critic一致性

## 范围
离线冻结12个H2 checkpoint的pi/pit/q/qt eval无更新；共同H2冻结状态集；精确Critic动作编码（10 onehot MEC + 全局归一化pn/bn）；同专家固定历史物理资源可行候选；Protocol C独立于A/B。

## 核心结果
- 趋势（历史候选C_hist）：Ep500 online一致率45.12%，Ep4000最佳71.50%（target72.03%），Ep6000退化至57.98%（target62.77%）；Critic命中ge2 Ep4000 71.49%/遗憾12.415ms，Ep6000 57.98%/20.405ms。
- Ep6000：n_ge2=400487；online正确232129/错误168220，pairwise一致率/P_Qmin 57.98%；target 62.77%；Qmin遗憾online20.405ms/target17.529ms；正确对平均Q差0.00220 vs 错误|Q差|0.00193；正确对时延差55.34ms vs 错误48.56ms；Spearman0.1156/Pearson0.1068/Kendall tau-b0.0794（50k固定抽样）。
- 时延差阈值（Ep6000 online）：>1/3/5/10/20ms一致率58.07/58.22/58.36/58.72/59.44%，>5/10/20ms不可靠识别；Ep4000最好也仅72.43/73.28/75.00%。
- 子集：Ep6000能量充足(rem>10000J) 57.98%，QoS<=200ms 57.48%，下一状态可行 57.89%；高/低饱和 57.57%/58.66%；无统一高饱和退化。
- 即时Δr对比：Ep6000平均Δr 0.1181 vs 平均|Q差| 0.002087；相关Pearson 0.0626/Spearman 0.0667；最佳Ep4000 Pearson0.1566。
- Actor-Critic一致性（Actor自选候选，n_eff>=2）：Ep6000 online P_ActorQ 55.25%/target 62.69%；Q regret online 0.000813/target 0.000566；Ep4000 P_ActorQ 74.56%。错误类型Ep6000 A50.06%/B6.36%/C5.15%/D38.39%/tie0.04%；Ep4000 A67.67%/D19.90%。
- 分专家Critic Ep6000命中：small36.63%/35.06ms，medium66.10%/13.94ms，ts73.04%/9.73ms，tm64.63%/18.82ms，large42.21%/31.79ms。
- 结论：Critic排序弱、Ep6000明显退化、>5/10/20ms识别差，Actor自身选择显著优于Critic，Actor-Critic不一致；Q长期属性不能完全解释弱排序。

## 文件
`diagnostics/d3_critic_q_ranking.json`, `d3_checkpoint6000_last500_pairs.csv.gz`; `plots/fig3_h2_critic_q_ranking.png/pdf`及source；`plots/figures_manifest.json`（Stage2条目）。
