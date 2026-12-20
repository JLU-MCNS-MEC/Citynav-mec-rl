# K12-A 最终综合比较报告（统一时延状态表征下的五种 DRL 训练与闭环性能验证）

**生成时间**：2026-12-20 20:59:37（CST）；**任务起点**：2026-12-20 15:40:58；**总耗时**：5 小时 18 分钟；**实验类型**：单因素状态消融（仅修改 DRL 状态 base74 旧时延字段为当前 Stage17 真实时延；159维布局、q_SR、预测器、K10-A 奖励、网络结构/超参数/种子、C1 标准严格不变；无 SEML、无5维动作空间、无共享评分网络、无C2-C4、无额外Ep5000/Val-Unseen/Test-Unseen）。

## 一、核心数据表

### 1. 状态与奖励审计

- 预训练/代码/模型审计 PASS；状态一致性 4,410 真实状态 PASS（时延恒等最大误差 1.19e-5 / 2.67e-5 ms，最低时延节点一致率 100%，排序反转 0%）；预测器兼容性 0.0 差异；奖励恒等式固定轨迹 0.0 差异；单元测试 6/6 PASS。
- 正式评估中状态时延一致性最大值：4.768e-05 ms；异常步数 0；最低时延节点一致率 100.00%。

### 2. 训练（K11-A vs K12-A）

| 算法 | K11-A 后1000奖励 | K12-A 后1000奖励 | Δ | K11-A M100std | K12-A M100std | K11-A Top4 | K12-A Top4 |
|---|---|---|---|---|---|---|---|
| DQN | 0.6056 | 0.6053 | -0.0003 | 0.0120 | 0.0167 | 53.627% | 51.735% |
| DDPG | 0.6260 | 0.6009 | -0.0251 | 0.0137 | 0.0085 | 67.097% | 88.667% |
| TD3 | 0.6175 | 0.6282 | +0.0107 | 0.0078 | 0.0100 | 97.109% | 84.105% |
| SAC | 0.6754 | 0.6039 | -0.0715 | 0.0059 | 0.0108 | 68.940% | 100.000% |
| PPO | 0.6204 | 0.6369 | +0.0166 | 0.0113 | 0.0096 | 93.383% | 93.985% |

### 3. Dev-300 C1（K11-A Original / K11-E SEML / K12-A Original）

| 算法 | Orig Reward | SEML Reward | K12 Reward | Origms | SEMLms | K12ms | OrigSR | SEMLSR | K12SR |
|---|---|---|---|---|---|---|---|---|---|
| DQN | 0.694525 | 0.710700 | 0.696744 | 113.76 | 106.26 | 112.70 | 53.000% | 53.333% | 57.000% |
| DDPG | 0.705688 | 0.713536 | 0.673672 | 107.90 | 104.51 | 115.62 | 52.000% | 52.000% | 38.667% |
| TD3 | 0.687844 | 0.692722 | 0.699120 | 109.68 | 107.72 | 105.99 | 40.667% | 40.667% | 41.667% |
| SAC | 0.716208 | 0.719061 | 0.622921 | 98.27 | 97.33 | 139.36 | 42.667% | 42.667% | 46.333% |
| PPO | 0.681548 | 0.698687 | 0.703051 | 115.93 | 109.66 | 109.16 | 53.333% | 54.000% | 52.000% |

### 4. Val-Seen 闭环（K11-A vs K12-A）

| 算法 | K11 Reward | K12 Reward | K11 SR | K12 SR | K11单步ms | K12单步ms | K11累积ms | K12累积ms | K12 LCSR@120 |
|---|---|---|---|---|---|---|---|---|---|
| DQN | 0.690177 | 0.682132 | 51.641% | 52.802% | 113.92 | 117.71 | 5506.3 | 5679.7 | 32.066% |
| DDPG | 0.700394 | 0.658161 | 51.401% | 41.113% | 111.19 | 127.65 | 5339.0 | 4958.8 | 20.897% |
| TD3 | 0.674887 | 0.696443 | 37.950% | 38.631% | 116.69 | 107.34 | 4064.1 | 3889.3 | 28.703% |
| SAC | 0.713284 | 0.608187 | 42.834% | 41.793% | 102.10 | 144.94 | 4160.7 | 6103.2 | 13.891% |
| PPO | 0.682687 | 0.694923 | 54.003% | 47.398% | 119.35 | 112.49 | 6054.0 | 5182.8 | 30.584% |

- 五算法等权平均 Val-Seen：K11-A Reward 0.692286 / SR 47.5661% / 单步 112.65ms；K12-A Reward 0.667969 / SR 44.3475% / 单步 122.02ms。
- 明确标注的 DQN/PPO/SAC 三算法同集合均值：K11-A Reward 0.695383；K12-A Reward 0.661747。

### 5. 同专家选择与动作集中

| 算法 | K11-A 选最低率 | K12-A Dev选最低率 | K12-A Val选最低率 | K11-A Regret ms | K12-A Dev Regret ms | K12-A Val Regret ms | K12-A Val P95 ms |
|---|---|---|---|---|---|---|---|
| DQN | 85.2465% | 81.2615% | 82.5486% | 7.98 | 8.84 | 9.17 | 70.45 |
| DDPG | 91.2994% | 90.5109% | 90.7750% | 4.07 | 3.86 | 5.06 | 35.24 |
| TD3 | 92.7875% | 88.1217% | 92.1903% | 1.96 | 4.40 | 2.85 | 19.44 |
| SAC | 94.7736% | 76.9794% | 79.0562% | 1.24 | 12.47 | 11.14 | 80.39 |
| PPO | 85.2726% | 89.2347% | 91.8193% | 6.62 | 4.14 | 3.30 | 23.61 |

### 6. 启发式（Val-Seen）对比

| 策略 | Reward | SR | 成功单步ms | 成功累积ms | LCSR@120 |
|---|---|---|---|---|---|
| DQN | 0.682132 | 52.8022% | 117.71 | 5679.7 | 32.0657% |
| DDPG | 0.658161 | 41.1129% | 127.65 | 4958.8 | 20.8967% |
| TD3 | 0.696443 | 38.6309% | 107.34 | 3889.3 | 28.7030% |
| SAC | 0.608187 | 41.7934% | 144.94 | 6103.2 | 13.8911% |
| PPO | 0.694923 | 47.3979% | 112.49 | 5182.8 | 30.5845% |
| weighted01_sr | 0.744584 | 49.5196% | 91.30 | 4275.9 | 44.8359% |
| weighted03_sr | 0.736212 | 53.4027% | 95.86 | 4704.7 | 47.2378% |
| weighted05_sr | 0.711138 | 55.7646% | 107.90 | 5454.9 | 41.5532% |
| min_latency | 0.745031 | 48.2386% | 91.03 | 4265.8 | 43.7150% |
| max_quality_sr | 0.567215 | 58.3267% | 171.99 | 8887.2 | 7.2058% |
| raga | 0.744879 | 49.0392% | 91.07 | 4256.6 | 44.4355% |

## 二、最终报告 20 个必答问题（基于真实数据）

1. **K12-A 是否彻底解决历史双时延计算口径不一致？** 是。预训练与正式评估状态中 base 统一字段对实际 d_coll 最大误差 ≤4.77e-05 ms；Val-Seen 最低时延节点一致率 100.00%、排序反转率 0.000e+00，异常状态 0；旧 K11-A 同状态 62.34% 节点一致率已消除。奖励执行继续使用环境实际 d_coll。
2. **修正状态后两个冻结预测器是否保持原始输入兼容性？** 是。4,410 真实状态 legacy state129 与 K11-A 最大差 0.0；J1A_M 动作概率、J1BC_M agreement/disagreement、q_SR 最大差均 0.0；预测器无重训/无梯度。
3. **K12-A 五算法训练奖励是否稳定提升？** K12-A 后500 vs 前500 奖励全部为正改善 = True；各算法前500→后500、后1000 值为：DQN 0.5476→0.6053（后1000 0.6053）；DDPG 0.5479→0.6009（后1000 0.6009）；TD3 0.5506→0.6282（后1000 0.6282）；SAC 0.5964→0.6039（后1000 0.6039）；PPO 0.5587→0.6369（后1000 0.6369）。
4. **相较 K11-A，奖励收敛是否改善？** 后1000 平均奖励差值（K12-A−K11-A）：DQN -0.0003；DDPG -0.0251；TD3 +0.0107；SAC -0.0715；PPO +0.0166；五算法等权 Val-Seen Reward 差 -0.0243。
5. **奖励波动是否降低？** 后1000 M100 标准差变化（K12-A−K11-A）：DQN +0.0047（0.0120→0.0167）；DDPG -0.0052（0.0137→0.0085）；TD3 +0.0022（0.0078→0.0100）；SAC +0.0049（0.0059→0.0108）；PPO -0.0017（0.0113→0.0096）；降低算法数 2/5。
6. **不同 DRL 间是否获得更明显区分度？** 近1000 Episode 奖励均值极差：K11-A 0.0698 vs K12-A 0.0360；平均两两绝对差：0.0296→0.0192；算法自身 M100 波动均值 0.0102→0.0111。单 seed 下仅作实测描述。
7. **成功任务平均单步时延是否进一步下降？** Val-Seen 中 K12-A 相对 K11-A 单步时延下降的算法：TD3, PPO；逐算法 Δms：DQN +3.78；DDPG +16.45；TD3 -9.35；SAC +42.84；PPO -6.86。
8. **SR 是否提高/是否以牺牲 SR 换低时延？** Val-Seen ΔSR：DQN +1.16pp；DDPG -10.29pp；TD3 +0.68pp；SAC -1.04pp；PPO -6.61pp；SR 提高算法 DQN, TD3，SR 下降算法 DDPG, SAC, PPO；详细配对 CI 见 K11A_VS_K12A_COMPARISON.md。
9. **是否降低同专家节点时延选择损失？** Dev-300 中同时提高选最低率且降低平均 regret 的算法：PPO；逐算法 Δ选最低率/ΔRegret：DQN -3.98pp/+0.86ms；DDPG -0.79pp/-0.20ms；TD3 -4.67pp/+2.43ms；SAC -17.79pp/+11.23ms；PPO +3.96pp/-2.48ms。
10. **是否自主达到 K11-E SEML 部分修正效果？** Dev-300 对照：DQN SEML Reward 0.7107 / 单步 106.26ms vs K12-A 0.6967 / 112.70ms（K11-A Orig 0.6945 / 113.76ms）；DDPG SEML Reward 0.7135 / 单步 104.51ms vs K12-A 0.6737 / 115.62ms（K11-A Orig 0.7057 / 107.90ms）；TD3 SEML Reward 0.6927 / 单步 107.72ms vs K12-A 0.6991 / 105.99ms（K11-A Orig 0.6878 / 109.68ms）；SAC SEML Reward 0.7191 / 单步 97.33ms vs K12-A 0.6229 / 139.36ms（K11-A Orig 0.7162 / 98.27ms）；PPO SEML Reward 0.6987 / 单步 109.66ms vs K12-A 0.7031 / 109.16ms（K11-A Orig 0.6815 / 115.93ms）。K12-A 为无任何后处理器的从零训练策略，SEML 为 K11-A 推理后处理；不混淆二者口径。
11. **TD3/PPO 动作集中是否改善？** Dev-300 Top4：TD3 K11-A 100.000%→K12-A 83.636%（Val-Seen 87.778%，K12-A 使用节点 5.0）；PPO K11-A 99.885%→K12-A 100.000%（Val-Seen 100.000%，使用节点 4.0）；SAC Val-Seen Top4 100.000%、使用节点 1.0（仍单节点坍缩）。
12. **DQN、DDPG、TD3、SAC、PPO 分别受到怎样的影响？** 训练后1000奖励Δ、Val-Seen RewardΔ、Val单步msΔ：DQN train Δ-0.0003, Val ΔReward -0.0080, ΔL +3.78ms, ΔSR +1.16pp；DDPG train Δ-0.0251, Val ΔReward -0.0422, ΔL +16.45ms, ΔSR -10.29pp；TD3 train Δ+0.0107, Val ΔReward +0.0216, ΔL -9.35ms, ΔSR +0.68pp；SAC train Δ-0.0715, Val ΔReward -0.1051, ΔL +42.84ms, ΔSR -1.04pp；PPO train Δ+0.0166, Val ΔReward +0.0122, ΔL -6.86ms, ΔSR -6.61pp。各算法详细机制与早期/最终变化见各自训练报告与诊断报告。
13. **哪种算法取得了最好的导航成功率？** Val-Seen SR 最高：DQN（52.8022%）。
14. **哪种算法在 SR 和单步时延之间具有较好的权衡？** K12-A Val-Seen 最低单步时延：TD3（107.34ms，SR 38.631%）；最高 Reward：TD3（0.69644）；非支配前沿详见 K12A_PARETO_AND_LCSR_ANALYSIS.md。
15. **K12-A 是否优于 RAGA？** Val-Seen 对照：DQN Reward 0.6821 vs RAGA 0.7449，SR 52.802% vs 49.039%，单步 117.71 vs 91.07ms；DDPG Reward 0.6582 vs RAGA 0.7449，SR 41.113% vs 49.039%，单步 127.65 vs 91.07ms；TD3 Reward 0.6964 vs RAGA 0.7449，SR 38.631% vs 49.039%，单步 107.34 vs 91.07ms；SAC Reward 0.6082 vs RAGA 0.7449，SR 41.793% vs 49.039%，单步 144.94 vs 91.07ms；PPO Reward 0.6949 vs RAGA 0.7449，SR 47.398% vs 49.039%，单步 112.49 vs 91.07ms；综合结论：K12-A 未全面优于 RAGA（个别算法 SR 可高于 RAGA，但最佳 Reward 与单步时延仍低于 RAGA）。
16. **是否存在 DRL 同时超过 Weighted01/Weighted03/Weighted05？** Val-Seen 同时严格超过对应权重点的 Reward+SR+单步时延的（算法,权重点）：无；Dev-300 C1 同时严格超过（Reward+SR+单步时延）：无。逐项对比数据见 K12A_ALL_METRICS.csv 与 K12A_ALL_METRICS.json。
17. **是否存在 DRL 进入完整 SR-Latency Pareto 前沿？** 非支配前沿：['Weighted alpha=0.0', 'Heuristic min_latency', 'Heuristic raga', 'Weighted alpha=0.1', 'Heuristic weighted01_sr', 'Weighted alpha=0.2', 'Weighted alpha=0.3', 'Heuristic weighted03_sr', 'Weighted alpha=0.4', 'Weighted alpha=0.5', 'Heuristic weighted05_sr', 'Weighted alpha=0.6', 'Weighted alpha=0.7', 'Weighted alpha=0.8', 'Weighted alpha=0.9']；K11-A/K12-A DRL 进入情况：{'K12-A DQN': False, 'K12-A DDPG': False, 'K12-A TD3': False, 'K12-A SAC': False, 'K12-A PPO': False, 'K11-A DQN': False, 'K11-A DDPG': False, 'K11-A TD3': False, 'K11-A SAC': False, 'K11-A PPO': False}。
18. **K12-A 是否值得替代 K11-A 成为下一阶段实验基准？** 基于真实结果：K12-A 解决了状态双时延冲突并保持预测器/奖励/实现一致，但五算法等权 Val-Seen 平均 Reward 0.69229→0.66797、SR 47.566%→44.347%、单步时延 112.65→122.02ms，整体未优于 K11-A；仅 TD3/PPO 出现 Reward/时延改善，DDPG/SAC 明显退化。因此本阶段**不建议用当前 K12-A 结果直接无条件替代 K11-A 作为唯一下一阶段基准**；建议继续以 K11-A 作为历史对照基准，K12-A 统一时延状态作为已验证修复方向，仅在同时改进动作学习机制（尤其 SAC/DDPG 坍缩）后重新训练验证，再决定新基准（单 seed 结论，不作普遍性断言）
19. **是否仍然有必要开展 5 维专家动作空间 K12-B？** 依据：同专家最低时延选择率与 Regret 在 K12-A 中仍有明显剩余损失（见上表），且动作集中在部分算法/场景仍存在；即使状态统一，同专家节点内选择与专家类型选择仍可分离研究，因此 5 维专家动作空间（K12-B）仍有探索价值，但其收益需独立训练验证，不能由本实验直接断言。
20. **下一阶段最值得优先研究的改进方向是什么？** 综合诊断：优先处理仍存在的动作饱和/集中（尤其 DDPG/SAC 早期单节点饱和与 TD3/PPO 集中）、在统一时延状态基础上验证逐候选显式质量/时延评分网络与 5 维专家动作空间（K12-B）；持续保持统一时延与预测器兼容审计；启发式（Weighted/RAGA）仍作为强基线与对照。所有推断明确为基于单种子/固定任务集的实测建议，需后续重训验证。

## 三、交付文件与边界说明

- 本阶段无重训练导航专家/预测器/奖励修改；无 SEML 执行于 K12-A；无 Val-Unseen/Test-Unseen；数据划分为历史同口径（Val-Seen 2497/2498 与训练任务重合问题如实保留），不作为完全独立泛化验证。
- 全部 Dev-300 45 候选×300 + Val-Seen 5×2498 任务闭环结果、训练曲线、诊断、CSV/JSON、12 图（PNG 300dpi+PDF+源 CSV）与完成清单见本目录；大 checkpoint/训练日志仅存服务器路径与 SHA256。
- 最终 GitHub commit/远端验证记录：b5eeae1651894a3aa7bfc7918474a1350f4cbed4；链接：repo: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl; branch: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/exp/citynav-mec-fixed50m-topdown; final_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K12A_FINAL_COMPARATIVE_REPORT.md; manifest: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K12A_COMPLETION_MANIFEST.json; all_metrics_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K12A_ALL_METRICS.csv; all_metrics_json: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K12A_ALL_METRICS.json; training_stats_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K12A_TRAINING_STATS.csv; c1_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K12A_C1_CHECKPOINT_SELECTION.csv; same_expert_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K12A_SAME_EXPERT_REGRET.csv; node_selection_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K12A_NODE_SELECTION.csv; action_concentration_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K12A_ACTION_CONCENTRATION.csv; lcsr_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K12A_LCSR_CURVES.csv; plots_dir: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/plots; K12A_FIVE_DRL_TRAINING_REPORT.md: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K12A_FIVE_DRL_TRAINING_REPORT.md; K12A_DEV300_C1_SELECTION.md: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K12A_DEV300_C1_SELECTION.md; K12A_VAL_SEEN_CLOSED_LOOP_REPORT.md: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K12A_VAL_SEEN_CLOSED_LOOP_REPORT.md; K11A_VS_K12A_COMPARISON.md: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K11A_VS_K12A_COMPARISON.md; K11E_SEML_VS_K12A_DEV300_COMPARISON.md: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K11E_SEML_VS_K12A_DEV300_COMPARISON.md; K12A_SAME_EXPERT_DIAGNOSTICS.md: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K12A_SAME_EXPERT_DIAGNOSTICS.md; K12A_ACTION_CONCENTRATION_REPORT.md: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K12A_ACTION_CONCENTRATION_REPORT.md; K12A_PARETO_AND_LCSR_ANALYSIS.md: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K12A_PARETO_AND_LCSR_ANALYSIS.md; fig1_k11a_k12a_five_algorithm_training_comparison: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/plots/fig1_k11a_k12a_five_algorithm_training_comparison.png; fig2_k12a_five_algorithm_training_curves: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/plots/fig2_k12a_five_algorithm_training_curves.png; fig2b_k12a_five_algorithm_reward_zoom: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/plots/fig2b_k12a_five_algorithm_reward_zoom.png; fig3_k10a_k11a_k12a_historical_evolution: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/plots/fig3_k10a_k11a_k12a_historical_evolution.png; fig4_per_algorithm_k11a_vs_k12a_training_curves: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/plots/fig4_per_algorithm_k11a_vs_k12a_training_curves.png; fig5_k11a_vs_k12a_val_seen_performance: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/plots/fig5_k11a_vs_k12a_val_seen_performance.png; fig6_k12a_five_drl_vs_heuristics_val_seen: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/plots/fig6_k12a_five_drl_vs_heuristics_val_seen.png; fig7_dev300_original_seml_k12a_comparison: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/plots/fig7_dev300_original_seml_k12a_comparison.png; fig8_same_expert_node_selection_diagnostics: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/plots/fig8_same_expert_node_selection_diagnostics.png; fig9_action_concentration_mec_heatmaps: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/plots/fig9_action_concentration_mec_heatmaps.png; fig10_sr_latency_pareto_front: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/plots/fig10_sr_latency_pareto_front.png; fig11_lcsr_comparison: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/plots/fig11_lcsr_comparison.png; fig12_latency_state_consistency_before_after: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b5eeae1651894a3aa7bfc7918474a1350f4cbed4/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/plots/fig12_latency_state_consistency_before_after.png。

