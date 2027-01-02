# Stage 1 报告：配置/数据/物理审计 + 诊断1/2 + DDPG-C统一口径对比 + Fig1/2/4

## 范围
严格离线：无重训/续训/梯度更新/闭环/Dev-300；复用H2/C/D历史运行与原始环境物理模型。Stage0已推送配置、审计、缓存manifest与校验。

## 核心结果
- 数据：H2全量412435状态/6000episode；C last500 35941状态；D last500 40079状态；物理校验all_passed=true；H2/C/D参考last500核对通过。
- 诊断1（同专家最低时延选择，历史实际Protocol A）：
  - H2全量命中ge2 71.68%（all 72.50%；随机参考all 51.45%）；遗憾ge2 15.021ms（all 14.586ms）。
  - H2 last500 micro命中ge2 86.09%（all 86.21%；95%CI [84.63%,87.55%]），遗憾 4.234ms（all 4.199ms）；macro命中86.22%/86.16%，遗憾3.849/3.873ms。
  - 分阶段命中ge2：49.73%→57.69%→70.11%→78.87%→84.97%→86.09%；遗憾33.43→4.16ms。
  - 探索true/false命中ge2 46.66%/85.11%，遗憾35.96/3.79ms；tm专家最差46.53%/37.81ms。
  - 确定性Actor Ep6000（共同冻结H2状态集，Protocol B）：命中ge2 88.48%，遗憾2.233ms；C Ep6000 88.42%/2.146ms。
- DDPG-C统一replay口径：micro命中all 80.84%/ge2 80.68%、遗憾5.967ms；macro 84.01%/83.94%、遗憾4.820/4.844ms。既有报告84.01%/83.94%/4.820/4.844为episode-macro，micro差异已解释。
- 诊断2（同专家时延遗憾）：H2 last500 micro all/ge2 4.199/4.234ms，macro 3.849ms；成功任务task-macro遗憾3.338ms；误差状态113411（27.50%）条件均值53.04ms；>1/5/10/20/50ms状态占比27.06/25.31/23.32/19.78/11.73%，贡献99.98/99.63/98.62/95.00/76.14%。离线同专家最低替换H2成功任务时延71.73→68.39ms（-3.34ms，-4.65%），奖励+0.0087，SLE+0.0041；C -4.22ms，奖励+0.0108，SLE+0.0044。
- 图：Figure 1（选择能力checkpoint/专家/差距，4面板，实际/确定性/Critic分开）、Figure 2（H2 vs C选择/遗憾/节点与专家分布）、Figure 4（遗憾CDF/分专家/实际vs同专家离线参考）。
- 结论：H2已学到同专家选择但未饱和，仍有3-4ms实际/2.2ms确定性空间；探索掩蔽早期；H2历史实际优于C，确定性Actor与C接近。

## 文件
`diagnostics/d1_same_expert_selection.json`, `d2_same_expert_regret.json`, `actor_eval_summary_*.json`, `d1_fig1_supplement.csv/json`, `d1_breakdowns_h2.csv`, `d2_overall_summary.csv`, `c_last500_task_success_regret.json`; `plots/fig1_*`, `fig2_*`, `fig4_*`及source CSV/PY；`plots/figures_manifest.json`（Stage1条目）。
