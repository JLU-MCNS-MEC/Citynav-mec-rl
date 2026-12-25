# PHYSICAL_PRIOR_UTILIZATION_DIAGNOSTIC — PPO 对已知 MEC 服务时延/成本规律的利用诊断

- 生成时间：2026-12-25 11:06:12
- 主要对象：K11-A PPO Episode 6000；冻结评估，无参数更新。

## 1. 同专家节点选择与额外时延（ep6000 确定性 Dev-300）

| 指标 | 数值 |
|---|---|
| 可比步数（至少两个同专家可行节点） | 19631 |
| 同专家最低时延命中率 | 86.99% |
| 非最低比例 | 13.01% |
| 平均遗憾 ms | 5.5332 |
| P50/P90/P95/P99 ms | 0.000/12.044/50.654/94.531 |
| 最低节点平均策略概率 / 选中节点平均概率 | 0.67599 / 0.75765 |
| 同专家节点对 delay-prob Pearson/Spearman | -0.3893 / -0.4852 |
| 单任务累计额外时延 mean/P95/max ms | 362.077 / 2620.776 / 4807.385 |

按专家/进度/任务长度/checkpoint 分组结果见 `data/same_expert_regret_by_group.csv`；checkpoint 趋势见 `data/same_expert_regret_summary.csv`；逐任务累计额外时延见 `data/same_expert_task_extra_latency.csv`。

## 2. 即时物理支配关系违反

| 指标 | 数值 |
|---|---|
| 总决策步 | 19801 |
| 存在被支配可行动作的状态比例 | 100.00% |
| 选择被支配节点比例 | 12.90% |
| 存在被支配动作时选择被支配节点比例 | 12.90% |
| 平均分配给被支配节点的策略概率质量（每状态） | 0.15169 |
| 违反导致总/平均额外时延 ms | 108623.23 / 42.531 |
| 违反导致总/平均额外能耗 J | 18312.790 / 7.1702 |

- 即时支配定义为：同专家、同决策状态专家输入与导航动作相同、节点 A 服务时延更低且能耗不高于节点 B。注意节点选择仍影响累计时延/能耗与未来状态（159维状态中的累计量、可行性能量等），故不将即时成本更高直接断言为整个长期优化问题必然错误；诊断仅量化即时可避免成本。

## 3. 同专家节点时延敏感性（离线物理一致扰动）

- 状态样本：2000 / 19631 个 eligible 状态；有效时延扰动 24000 条；顺序翻转 482 条；因保持可行性被跳过 0；基线状态字段一致性 mismatch=0。
- 同步更新字段：base comm/100, base e2e/100, candidate latency/400, candidate energy/360000, deadline mask, feasible mask; predictor/Q_SR/past cumulative latency/energy unchanged。
- 扰动结果：action_change_rate=2.04%，期望方向率=89.94%，单调性违反率=10.04%，95%CI {'point': 0.10041666666666667, 'ci_low_95': 0.07217773280773553, 'ci_high_95': 0.13198663512365144}。
- 顺序翻转：动作变化率=2.28%，切换到目标节点率=0.62%，期望方向率=86.93%。
- 局部敏感性：{'n_pairs': 4000, 'mean_dprob_dms': -0.0013755973471414305, 'median_dprob_dms': -0.00039620697498321533, 'share_nonpositive_sensitivity_violation': 0.10025, 'note': 'local sensitivity = (p(prob at +5ms) - p(prob at -5ms))/10ms; positive expected when lowering latency raises probability; violation if > +1e-11 (prob higher for higher latency).'}

| condition | stratum | value | n | action_change | expected_dir | monotonic_violation | mean prob delta |
|---|---|---|---|---|---|---|---|
| delta_perturbation | all | all | 24000 | 2.04% | 89.94% | 10.04% | -0.00075 |
| delta_perturbation | selected | 0 | 12000 | 1.16% | 79.88% | 20.08% | 0.00017 |
| delta_perturbation | selected | 1 | 12000 | 2.93% | 100.00% | 0.00% | -0.00166 |
| order_flip_to_5ms_faster | all | all | 482 | 2.28% | 86.93% | 13.07% | 0.02343 |

## 4. PPO-SEML 配对测试与历史对照

- avg_reward: baseline=0.69067, SEML=0.70463, Δ(SEML-PPO)=0.01396, 95%CI [0.00436, 0.03015], excludes0=True
- sr: baseline=0.55333, SEML=0.55333, Δ(SEML-PPO)=0.00000, 95%CI [-0.01409, 0.01724], excludes0=False
- success_single_step_latency_ms: baseline=114.50697, SEML=109.65993, Δ(SEML-PPO)=-4.84704, 95%CI [-10.22251, -1.16625], excludes0=True
- success_cumulative_latency_ms: baseline=5649.34940, SEML=5381.23130, Δ(SEML-PPO)=-268.11811, 95%CI [-475.26035, -105.47527], excludes0=True
- sle: baseline=0.41077, SEML=0.41681, Δ(SEML-PPO)=0.00603, 95%CI [-0.00695, 0.02449], excludes0=False
- lcsr_120ms: baseline=0.00333, SEML=0.00333, Δ(SEML-PPO)=0.00000, 95%CI [0.00000, 0.00000], excludes0=False
- avg_decision_steps: baseline=66.00333, SEML=66.45000, Δ(SEML-PPO)=0.44667, 95%CI [-0.65543, 1.75536], excludes0=False
- energy_j: baseline=18025.66571, SEML=18090.31451, Δ(SEML-PPO)=64.64881, 95%CI [-252.64270, 425.35911], excludes0=False

- 修正统计：{"correction_total": 2588, "correction_tasks": 155, "correction_avg_per_task": 8.626666666666667, "correction_task_share": 0.5166666666666667, "both_success": 164, "only_baseline_success": 2, "only_seml_success": 2, "both_fail": 132, "success_flip_net": 0}
- 共同成功任务 ΔL_succ：{"n_common_success_tasks": 164, "mean_delta_latency_ms_seml_minus_base": -4.8619603679609655, "ci95_low": -10.375308631464474, "ci95_high": -1.2930625351328078, "seml_lower_latency_task_ratio": 0.4146341463414634, "median_delta_latency_ms": 0.0}
- 历史 K11-E Ep5000 对照：{"baseline_sr": 0.5333333333333333, "baseline_success_single_step_latency_ms": 115.92869003619913, "seml_sr": 0.54, "seml_success_single_step_latency_ms": 109.65673142687504}；Ep6000 仍存在同专家时延问题但受益幅度较 Ep5000 有变化，详见上文实际数字。

## 5. 结论

Episode 6000 确定性 Dev-300 中，同专家至少两可行节点可比步数=19631，最低时延节点命中率=86.99%，非最低比例=13.01%，平均同专家时延遗憾=5.533 ms，P50=0.000 ms，P90=12.044 ms，P95=50.654 ms，P99=94.531 ms，max=151.375 ms；单任务累计额外时延 mean=362.08 ms，P95=2620.78 ms，max=4807.39 ms。PPO-SEML 配对修正共 2588 次、涉及 155/300 个任务（51.67%）；修正后 L_succ 从 114.507ms 降至 109.660ms（Δ=-4.847ms，map-cluster 95%CI [-10.223, -1.166]ms，CI excl 0=True），C_succ 变化=-268.12ms（95%CI [-475.26, -105.48]），共同成功任务平均 Δlatency=-4.862ms（95%CI [-10.375, -1.293]，164 tasks）；平均奖励 Δ=0.0140（95%CI [0.0044, 0.0301]），SR 变化=0.000pp，SLE 变化=0.00603（CI excludes 0: False；95%CI [-0.00695, 0.02449]），LCSR@120 不变=0.003333。成败翻转：both_success=164, only_baseline=2, only_seml=2, both_fail=132。结论：截至 Ep6000 同专家节点间的非最小时延开销仍真实存在（13.01% 可比步未选最低时延），PPO-SEML 在不改变专家类型、网络参数和奖励的前提下显著降低 L_succ/C_succ 并提高平均奖励，且不损 SR（净翻转 0），但 SLE/LCSR 无显著改善。

已知服务时延规律利用是部分而非充分的。离线同步扰动候选节点时延（24000 条有效扰动、2000 个状态，来自 19631 个 eligible）：动作变化率=2.04%（95%CI [1.57%, 2.62%]），期望方向率=89.94%（95%CI [86.79%, 92.75%]），单调性违反率=10.04%（95%CI [7.22%, 13.20%]）；扰动当前选中节点时方向符合率=100.00%/违反率=0.00%，扰动非选中同专家节点时为 79.88% / 20.08%；节点顺序翻转测试（n=482）动作变化率=2.28%、切换到目标节点率=0.62%、期望方向率=86.93%。局部概率敏感性均值=-0.00138/ms（中位=-0.00040；方向违反比例=10.03%）。即时物理支配违反率=12.90%（2554/19801 步），被支配节点策略概率质量均值=0.1517，违反导致额外时延总计=108623.2ms（平均 42.53ms/次）、额外能耗总计=18312.8J。结论：PPO 对当前选中节点时延扰动 100% 方向正确，说明已有一定成本敏感性；但对非选中同专家节点动作变化仅约 1.2%，20.1% 扰动方向违反单调性，仍有 12.9% 步选择被即时支配节点，说明跨节点时延/支配物理规律利用不充分，存在可避免的即时成本。注意离线扰动是冻结前向代理，不包含真实导航动作改变后的长期状态/成功变化；不能将其直接等同于重训收益或长期最优性证明。
