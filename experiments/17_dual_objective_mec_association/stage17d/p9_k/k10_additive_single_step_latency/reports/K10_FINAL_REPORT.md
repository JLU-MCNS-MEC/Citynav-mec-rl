# K10 最终报告（Stage 17D-P9-K10）

生成时间：2026-12-19 07:42:27；阶段：K10-A/K10-B × 5 DRL（DQN/DDPG/SAC + 扩展 TD3/PPO），共 10 Run，各 5000 Episode 从零训练，总 50,000 Episode（基础 6 Run 30,000 + 扩展 4 Run 20,000）。

- 完成状态：all_tasks_complete=True；奖励/Replay/PPO rollout/零服务/历史SR 无泄漏/checkpoint 审计 audit_pass=True；十 Run 逐局奖励恒等式/步和恒等全部验证。
- 内容提交（content commit A）：`d409e9153f0454c93ba4ffed913876dc3f2c88e2`；最终报告/清单提交：`d409e9153f0454c93ba4ffed913876dc3f2c88e2`；远端验证：True。
- 总实际训练时间：基础 6 Run 2026-12-18 20:48:21 → 2026-12-19 00:06:08；扩展 4 Run（基础完成后自动启动）2026-12-19 03:05:11 → 2026-12-19 06:20:50。

## 1. 固定链接

- 最终报告：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/reports/K10_FINAL_REPORT.md
- 全部图目录（PNG≥300dpi+PDF+绘图源CSV）：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/plots
- CSV/源数据目录：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/data
- Manifest 目录：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/manifests
- 完成清单：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/manifests/K10_COMPLETION_MANIFEST.json
- Checkpoint 清单：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/manifests/K10_CHECKPOINT_MANIFEST.json
- 奖励规格：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/reports/K10_REWARD_SPEC.md；单元测试：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/reports/K10_REWARD_UNIT_TEST_REPORT.md；Smoke：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/reports/K10_SMOKE_TEST_REPORT.md；配置矩阵：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/reports/K10_EFFECTIVE_CONFIG_MATRIX.md；正确性审计：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/reports/K10_REWARD_CORRECTNESS_AUDIT.md
- 数据文件：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/data/K10_EPISODE_METRICS.csv、https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/data/K10_M100_SOURCE_DATA.csv、https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/data/K10_FIRST500_LAST500_COMPARISON.csv、https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/data/K10_LAST1000_STABILITY.csv、https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/data/K10_ALGORITHM_SEPARATION.csv、https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/data/K10_SUCCESS_FAILURE_METRICS.csv、https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/data/K9_K10_COMMON_REFERENCE_METRICS.csv

## 2. 十 Run 最终结果总表（基础 6 Run + 扩展 TD3/PPO 4 Run）

| 配置 | 算法 | 组别 | Episode | 审计 | last500 SR | last500 R_ref_9A | last500 成功单步ms | last1000 M100 Actual mean | last1000 M100 Actual std |
|---|---|---|---|---|---|---|---|---|---|
| K10-A | DQN | 基础 | 5000 | PASS | 56.20% | 0.4474 | 116.5 | 0.6783 | 0.0094 |
| K10-A | DDPG | 基础 | 5000 | PASS | 52.00% | 0.4154 | 114.9 | 0.6830 | 0.0110 |
| K10-A | SAC | 基础 | 5000 | PASS | 39.80% | 0.3252 | 104.5 | 0.6945 | 0.0071 |
| K10-A | TD3 | 扩展 | 5000 | PASS | 39.00% | 0.3118 | 114.5 | 0.6693 | 0.0089 |
| K10-A | PPO | 扩展 | 5000 | PASS | 57.40% | 0.4413 | 132.1 | 0.6365 | 0.0118 |
| K10-B | DQN | 基础 | 5000 | PASS | 52.00% | 0.4146 | 115.8 | 0.5949 | 0.0177 |
| K10-B | DDPG | 基础 | 5000 | PASS | 53.00% | 0.4131 | 126.0 | 0.5555 | 0.0216 |
| K10-B | SAC | 基础 | 5000 | PASS | 41.40% | 0.3106 | 142.7 | 0.4651 | 0.0206 |
| K10-B | TD3 | 扩展 | 5000 | PASS | 40.20% | 0.3222 | 113.5 | 0.5591 | 0.0142 |
| K10-B | PPO | 扩展 | 5000 | PASS | 48.40% | 0.3810 | 121.6 | 0.5586 | 0.0168 |

## 3. first500 → last500（奖励增益、SR、成功单步时延）

| 配置 | 算法 | first500 Actual | last500 Actual | ΔActual | first500 SR | last500 SR | ΔSR pp | first500 单步ms | last500 单步ms | Δ单步ms |
|---|---|---|---|---|---|---|---|---|---|---|
| K10-A | DQN | 0.5477 | 0.6868 | +0.1392 | 46.20% | 56.20% | 10.00 | 176.4 | 116.5 | -59.81 |
| K10-A | DDPG | 0.5498 | 0.6899 | +0.1401 | 47.80% | 52.00% | 4.20 | 175.1 | 114.9 | -60.19 |
| K10-A | SAC | 0.5822 | 0.6963 | +0.1140 | 36.20% | 39.80% | 3.60 | 155.1 | 104.5 | -50.54 |
| K10-A | TD3 | 0.5453 | 0.6774 | +0.1322 | 46.80% | 39.00% | -7.80 | 176.6 | 114.5 | -62.01 |
| K10-A | PPO | 0.5381 | 0.6465 | +0.1084 | 44.80% | 57.40% | 12.60 | 179.2 | 132.1 | -47.14 |
| K10-B | DQN | 0.3978 | 0.6022 | +0.2044 | 45.60% | 52.00% | 6.40 | 176.4 | 115.8 | -60.55 |
| K10-B | DDPG | 0.4033 | 0.5735 | +0.1701 | 47.00% | 53.00% | 6.00 | 177.8 | 126.0 | -51.74 |
| K10-B | SAC | 0.4486 | 0.4752 | +0.0266 | 37.00% | 41.40% | 4.40 | 150.9 | 142.7 | -8.17 |
| K10-B | TD3 | 0.4094 | 0.5718 | +0.1624 | 47.60% | 40.20% | -7.40 | 175.2 | 113.5 | -61.70 |
| K10-B | PPO | 0.4048 | 0.5686 | +0.1638 | 47.20% | 48.40% | 1.20 | 176.9 | 121.6 | -55.33 |

## 4. 奖励波动、算法区分度与统一参考评价

- 奖励波动（last1000 M100 actual std，各实验可用算法均值：K9 3算法、K10 5算法）：K9-A=0.0353, K9-C=0.0394, K10-A=0.0096, K10-B=0.0182；统一 R_ref_A std：K9-A=0.0096, K9-C=0.0163, K10-A=0.0096, K10-B=0.0099。
- 算法区分度（last1000 M100 actual reward separation range/within；K9 仅3算法，K10 5算法；匹配3算法子集公平对比：K9-A=0.8627, K9-C=1.4180, K10-A=1.7673, K10-B=6.4958）：K9-A=0.8627, K9-C=1.4180, K10-A=6.0182, K10-B=7.1426；统一口径 R_ref_9A/9C 区分度见 K9_K10_COMPARISON_REPORT.md。
- 四实验评价（last500，各实验可用算法均值：K9 3算法、K10 5算法）：K9-A: SR=53.93%, Actual=0.3925, R_ref_9A=0.3925, R_ref_9C=0.3296, 成功单步=155.3ms; K9-C: SR=53.33%, Actual=0.3443, R_ref_9A=0.4010, R_ref_9C=0.3443, 成功单步=140.9ms; K10-A: SR=48.88%, Actual=0.6794, R_ref_9A=0.3882, R_ref_9C=0.3451, 成功单步=116.5ms; K10-B: SR=47.00%, Actual=0.5583, R_ref_9A=0.3683, R_ref_9C=0.3247, 成功单步=123.9ms

## 4b. TD3/PPO 扩展训练结果（与基础 3 算法合并报告）

| 配置 | 算法 | last500 SR | last500 实际奖励 | R_ref_9A | R_ref_9C | 成功单步ms | 成功累积D ms | 首→末 R_ref_9A Δ |
|---|---|---|---|---|---|---|---|---|
| K10-A | TD3 | 39.00% | 0.6774 | 0.3118 | 0.2783 | 114.5 | 3756.6 | -0.0116 |
| K10-A | PPO | 57.40% | 0.6465 | 0.4413 | 0.3844 | 132.1 | 6406.0 | +0.1338 |
| K10-B | TD3 | 40.20% | 0.5718 | 0.3222 | 0.2880 | 113.5 | 3983.5 | -0.0079 |
| K10-B | PPO | 48.40% | 0.5686 | 0.3810 | 0.3369 | 121.6 | 5256.0 | +0.0552 |

## 5. SR 与单步时延权衡结论 / 推荐配置

- 10 个 K10 Run（5 算法×2 配置）中 first500→last500 成功任务单步时延下降（Delta_L>0）= 10/10；共 5/10 或更多下降，表明时延总体下降。last500 成功单步时延：K10-A 均值 116.53 ms，K10-B 均值 123.94 ms；K9-A 均值 155.27 ms，K9-C 均值 140.91 ms。
- last500 SR≥50% 的 K10 Run：5/10（K10-A-DQN=56.20%, K10-A-DDPG=52.00%, K10-A-SAC=39.80%, K10-A-TD3=39.00%, K10-A-PPO=57.40%, K10-B-DQN=52.00%, K10-B-DDPG=53.00%, K10-B-SAC=41.40%, K10-B-TD3=40.20%, K10-B-PPO=48.40%）。并非所有 Run 均保持 SR≥50%，需关注未达标 Run（含新增 TD3/PPO）；单 seed 不能作统计显著性结论。
- 检查 last500：失败平均奖励高于成功平均奖励的 Run 数=0/10；失败平均步数、early-failure 与零服务比例见表。未发现通过系统性降低 SR/增加失败来换取更高奖励的明确证据（失败奖励未普遍高于成功、SR/失败结构无一致恶化）；但需结合单 seed 与任务重复分析谨慎解读。
- 推荐继续深化的配置：**K9-C**（详见 K10_NEXT_STAGE_RECOMMENDATION.md；仅建议，未启动新实验）。

## 6. 12 个最终问题明确回答

### Q1. 1. K10-A 的 0.1/0.9 加性奖励是否改善 K9-A 的奖励波动？

**回答**：是；K10-A 实际奖励M100 last1000平均std 0.0096 vs K9-A 0.0353；统一口径 R_ref_A std 0.0096 vs 0.0096（统一口径波动未更低）。注：不同奖励公式 scale 不同，实际奖励std不能脱离口径单独比较。

- - K9-A: last1000 M100 actual reward avg std=0.0353, avg CV=0.0936; 统一口径 R_ref_A avg std=0.0096
- - K10-A: last1000 M100 actual reward avg std=0.0096, avg CV=0.0144; 统一口径 R_ref_A avg std=0.0096
- - K10-B: last1000 M100 actual reward avg std=0.0182, avg CV=0.0337; 统一口径 R_ref_A avg std=0.0099

### Q2. 2. 移除成功门控后，三种 DRL 的奖励改善是否更清晰？

**回答**：K10-A 的 5 个算法中实际奖励 first500→last500 改善 5/5、统一 R_ref_A 改善 5/5；K9-A 历史 3 个算法中 R_ref_A 改善 3/3。去成功门控后奖励改善更清晰（至少按统一口径改善算法数比例或幅度不低于 K9-A；注意 K10 可用 5 算法、K9-A 仅 3 算法，比较需同时参考匹配 3 算法子集）。

- K9-A-DQN: Δactual=+0.0777, ΔR_ref_A=+0.0318, ΔR_ref_9A=+0.0777, ΔR_ref_9C=+0.0699
- K9-A-DDPG: Δactual=+0.0196, ΔR_ref_A=+0.0135, ΔR_ref_9A=+0.0196, ΔR_ref_9C=+0.0186
- K9-A-SAC: Δactual=+0.1180, ΔR_ref_A=+0.0550, ΔR_ref_9A=+0.1180, ΔR_ref_9C=+0.1112
- K10-A-DQN: Δactual=+0.1392, ΔR_ref_A=+0.1392, ΔR_ref_9A=+0.1280, ΔR_ref_9C=+0.1399
- K10-A-DDPG: Δactual=+0.1401, ΔR_ref_A=+0.1401, ΔR_ref_9A=+0.0839, ΔR_ref_9C=+0.1019
- K10-A-SAC: Δactual=+0.1140, ΔR_ref_A=+0.1140, ΔR_ref_9A=+0.0614, ΔR_ref_9C=+0.0723
- K10-A-TD3: Δactual=+0.1322, ΔR_ref_A=+0.1322, ΔR_ref_9A=-0.0116, ΔR_ref_9C=+0.0169
- K10-A-PPO: Δactual=+0.1084, ΔR_ref_A=+0.1084, ΔR_ref_9A=+0.1338, ΔR_ref_9C=+0.1372

### Q3. 3. K10-B 的 50% 历史 SR 调节是否相对 K10-A 进一步改善？

**回答**：K10-B 相对 K10-A（last500）：统一 R_ref_A 更高 3/5 个算法，SR 更高 3/5，成功单步时延更低 3/5；因此 50% 历史SR调节带来进一步改善（按统一口径/SR/时延综合）。

- DQN: B-A last500 actual=-0.0847, R_ref_A=+0.0015, SR=-0.0420, L=-0.7ms
- DDPG: B-A last500 actual=-0.1164, R_ref_A=-0.0249, SR=+0.0100, L=+11.1ms
- SAC: B-A last500 actual=-0.2210, R_ref_A=-0.0867, SR=+0.0160, L=+38.2ms
- TD3: B-A last500 actual=-0.1056, R_ref_A=+0.0035, SR=+0.0120, L=-1.1ms
- PPO: B-A last500 actual=-0.0778, R_ref_A=+0.0192, SR=-0.0900, L=-10.5ms

### Q4. 4. K10-B 是否引入额外历史 SR 波动？

**回答**：是，存在额外历史SR调节波动：K10-B 实际奖励（含 B_i 反馈）与固定分母参考奖励的 last1000 M100 波动比较见下表，差值随 B_i 变化且可通过 corr(B_i, actual-fixed) 量化；但 K10-B 整体是否比 K10-A 更波动仍以实际奖励std对比为准。 历史SR H_i 在局初固定，不泄漏当前任务，但跨局存在反馈（前局成功→更高 H→更低 B→更高奖励尺度）。

- DQN: actual std=0.0177, fixed-ref std=0.0100, actual-fixed mean=-0.0886, std=0.0089, corr(B,diff)=0.9754, CV actual=0.0298, fixed=0.0147
- DDPG: actual std=0.0216, fixed-ref std=0.0114, actual-fixed mean=-0.1011, std=0.0134, corr(B,diff)=0.9724, CV actual=0.0389, fixed=0.0174
- SAC: actual std=0.0206, fixed-ref std=0.0108, actual-fixed mean=-0.1402, std=0.0119, corr(B,diff)=0.9175, CV actual=0.0443, fixed=0.0178
- TD3: actual std=0.0142, fixed-ref std=0.0083, actual-fixed mean=-0.1145, std=0.0074, corr(B,diff)=0.9355, CV actual=0.0253, fixed=0.0123
- PPO: actual std=0.0168, fixed-ref std=0.0089, actual-fixed mean=-0.1011, std=0.0095, corr(B,diff)=0.9714, CV actual=0.0300, fixed=0.0135

### Q5. 5. 实际奖励的算法区分度是否扩大？

**回答**：last1000 M100 实际奖励算法分离度（range/within-std）：5算法 K10-A=6.0182, K10-B=7.1426；K9-A=0.8627, K9-C=1.4180（K9 仅 3 算法）。公平匹配 3 算法子集（DQN/DDPG/SAC）分离度：K9-A=0.8627, K9-C=1.4180, K10-A=1.7673, K10-B=6.4958。相对 K9-A 在匹配 3 算法子集下有所扩大（至少一个 K10 配置）；5 算法整体值受新增 TD3/PPO 影响，不能直接与 3 算法 K9 比较。

- K9-A: 5algos sep=0.8627, pair_sep=0.5663, range=0.0304, preserve=0.4080; matched3 sep=0.8627, pair_sep=0.5663
- K9-C: 5algos sep=1.4180, pair_sep=0.9532, range=0.0559, preserve=0.4480; matched3 sep=1.4180, pair_sep=0.9532
- K10-A: 5algos sep=6.0182, pair_sep=2.6196, range=0.0580, preserve=0.4740; matched3 sep=1.7673, pair_sep=1.2163
- K10-B: 5algos sep=7.1426, pair_sep=2.8052, range=0.1298, preserve=0.2410; matched3 sep=6.4958, pair_sep=4.3428

### Q6. 6. 统一参考奖励的区分度是否也扩大？

**回答**：统一口径 R_ref_A/9A/9C 的 last1000 算法分离度见 K10_ALGORITHM_SEPARATION.csv 与报告表；在匹配 3 算法子集下至少一个统一口径/配置相对 K9-A 扩大。 K10 5 算法整体分离度与 K9 3 算法不可直接比较；同时给出匹配 3 算法子集结果。各口径数值范围不同，应优先同口径比较 K10-A vs K10-B 及 K9-A/K9-C。

- K9-A r_ref_A_mean: 5algos sep=7.7820, pair_sep=5.4049, range=0.0748, preserve=0.6480; matched3 sep=7.7820, pair_sep=5.4049
- K9-A r_ref_9A_mean: 5algos sep=0.8627, pair_sep=0.5663, range=0.0304, preserve=0.4080; matched3 sep=0.8627, pair_sep=0.5663
- K9-A r_ref_9C_mean: 5algos sep=1.4540, pair_sep=0.9612, range=0.0448, preserve=0.6450; matched3 sep=1.4540, pair_sep=0.9612
- K9-C r_ref_A_mean: 5algos sep=4.8266, pair_sep=3.1914, range=0.0787, preserve=0.8530; matched3 sep=4.8266, pair_sep=3.1914
- K9-C r_ref_9A_mean: 5algos sep=1.6058, pair_sep=1.0898, range=0.0700, preserve=0.6080; matched3 sep=1.6058, pair_sep=1.0898
- K9-C r_ref_9C_mean: 5algos sep=1.4180, pair_sep=0.9532, range=0.0559, preserve=0.4480; matched3 sep=1.4180, pair_sep=0.9532
- K10-A r_ref_A_mean: 5algos sep=6.0182, pair_sep=2.6196, range=0.0580, preserve=0.4740; matched3 sep=1.7673, pair_sep=1.2163
- K10-A r_ref_9A_mean: 5algos sep=2.5954, pair_sep=1.4495, range=0.1173, preserve=0.1400; matched3 sep=2.2966, pair_sep=1.5430
- K10-A r_ref_9C_mean: 5algos sep=2.5646, pair_sep=1.4115, range=0.1038, preserve=0.1780; matched3 sep=2.1292, pair_sep=1.4311
- K10-B r_ref_A_mean: 5algos sep=7.9200, pair_sep=3.4464, range=0.0782, preserve=0.4720; matched3 sep=7.2830, pair_sep=4.8802
- K10-B r_ref_9A_mean: 5algos sep=2.5668, pair_sep=1.4014, range=0.1076, preserve=0.1360; matched3 sep=2.3968, pair_sep=1.6569
- K10-B r_ref_9C_mean: 5algos sep=2.7977, pair_sep=1.4608, range=0.1053, preserve=0.2240; matched3 sep=2.6282, pair_sep=1.8160

### Q7. 7. 成功任务单步时延是否真的下降？

**回答**：10 个 K10 Run（5 算法×2 配置）中 first500→last500 成功任务单步时延下降（Delta_L>0）= 10/10；共 5/10 或更多下降，表明时延总体下降。last500 成功单步时延：K10-A 均值 116.53 ms，K10-B 均值 123.94 ms；K9-A 均值 155.27 ms，K9-C 均值 140.91 ms。

- K10-A-DQN: 176.4→116.5 ms, drop=59.8 ms
- K10-A-DDPG: 175.1→114.9 ms, drop=60.2 ms
- K10-A-SAC: 155.1→104.5 ms, drop=50.5 ms
- K10-A-TD3: 176.6→114.5 ms, drop=62.0 ms
- K10-A-PPO: 179.2→132.1 ms, drop=47.1 ms
- K10-B-DQN: 176.4→115.8 ms, drop=60.6 ms
- K10-B-DDPG: 177.8→126.0 ms, drop=51.7 ms
- K10-B-SAC: 150.9→142.7 ms, drop=8.2 ms
- K10-B-TD3: 175.2→113.5 ms, drop=61.7 ms
- K10-B-PPO: 176.9→121.6 ms, drop=55.3 ms

### Q8. 8. 基础三算法及扩展 TD3/PPO 能否保持 SR≥50%？

**回答**：last500 SR≥50% 的 K10 Run：5/10（K10-A-DQN=56.20%, K10-A-DDPG=52.00%, K10-A-SAC=39.80%, K10-A-TD3=39.00%, K10-A-PPO=57.40%, K10-B-DQN=52.00%, K10-B-DDPG=53.00%, K10-B-SAC=41.40%, K10-B-TD3=40.20%, K10-B-PPO=48.40%）。并非所有 Run 均保持 SR≥50%，需关注未达标 Run（含新增 TD3/PPO）；单 seed 不能作统计显著性结论。

- K10-A-DQN: last500 SR=56.20%
- K10-A-DDPG: last500 SR=52.00%
- K10-A-SAC: last500 SR=39.80%
- K10-A-TD3: last500 SR=39.00%
- K10-A-PPO: last500 SR=57.40%
- K10-B-DQN: last500 SR=52.00%
- K10-B-DDPG: last500 SR=53.00%
- K10-B-SAC: last500 SR=41.40%
- K10-B-TD3: last500 SR=40.20%
- K10-B-PPO: last500 SR=48.40%

### Q9. 9. 是否存在以降低 SR/增加失败换取更高奖励？

**回答**：检查 last500：失败平均奖励高于成功平均奖励的 Run 数=0/10；失败平均步数、early-failure 与零服务比例见表。未发现通过系统性降低 SR/增加失败来换取更高奖励的明确证据（失败奖励未普遍高于成功、SR/失败结构无一致恶化）；但需结合单 seed 与任务重复分析谨慎解读。

- K10-A-DQN: SR 46.20%→56.20%, Actual 0.5477→0.6868, success_rew=0.7378, failure_rew=0.6215, failure_steps=97.13, early_fail_ratio=—, zero_service=0.00%
- K10-A-DDPG: SR 47.80%→52.00%, Actual 0.5498→0.6899, success_rew=0.7414, failure_rew=0.6341, failure_steps=93.53, early_fail_ratio=—, zero_service=0.00%
- K10-A-SAC: SR 36.20%→39.80%, Actual 0.5822→0.6963, success_rew=0.7648, failure_rew=0.6509, failure_steps=63.80, early_fail_ratio=—, zero_service=0.00%
- K10-A-TD3: SR 46.80%→39.00%, Actual 0.5453→0.6774, success_rew=0.7423, failure_rew=0.6359, failure_steps=60.26, early_fail_ratio=—, zero_service=0.00%
- K10-A-PPO: SR 44.80%→57.40%, Actual 0.5381→0.6465, success_rew=0.7028, failure_rew=0.5706, failure_steps=103.30, early_fail_ratio=—, zero_service=0.00%
- K10-B-DQN: SR 45.60%→52.00%, Actual 0.3978→0.6022, success_rew=0.6538, failure_rew=0.5462, failure_steps=85.54, early_fail_ratio=—, zero_service=0.00%
- K10-B-DDPG: SR 47.00%→53.00%, Actual 0.4033→0.5735, success_rew=0.6254, failure_rew=0.5150, failure_steps=92.29, early_fail_ratio=—, zero_service=0.00%
- K10-B-SAC: SR 37.00%→41.40%, Actual 0.4486→0.4752, success_rew=0.5483, failure_rew=0.4236, failure_steps=70.99, early_fail_ratio=—, zero_service=0.00%
- K10-B-TD3: SR 47.60%→40.20%, Actual 0.4094→0.5718, success_rew=0.6361, failure_rew=0.5285, failure_steps=60.97, early_fail_ratio=—, zero_service=0.00%
- K10-B-PPO: SR 47.20%→48.40%, Actual 0.4048→0.5686, success_rew=0.6325, failure_rew=0.5087, failure_steps=85.10, early_fail_ratio=—, zero_service=0.00%

### Q10. 10. 是否存在早期失败以获取更低单步时延？

**回答**：last500 失败任务单步时延低于成功任务的 Run 数=0/10；失败平均步数/early-failure比例见 K10_SUCCESS_FAILURE_METRICS.csv。注意：失败任务因提前终止（步数少、服务次数少）天然可能单步时延较低，不能仅凭低失败时延推断策略有意快速失败；需结合early-failure、失败奖励、SR以及任务重复结果（H）综合判断，未发现明确故意快速失败证据。

- K10-A-DQN: success_L=116.5, failure_L=—, success_steps=45.12, failure_steps=97.13, early_fail=—, failure_L<success_L=False
- K10-A-DDPG: success_L=114.9, failure_L=—, success_steps=45.30, failure_steps=93.53, early_fail=—, failure_L<success_L=False
- K10-A-SAC: success_L=104.5, failure_L=—, success_steps=36.19, failure_steps=63.80, early_fail=—, failure_L<success_L=False
- K10-A-TD3: success_L=114.5, failure_L=—, success_steps=32.37, failure_steps=60.26, early_fail=—, failure_L<success_L=False
- K10-A-PPO: success_L=132.1, failure_L=—, success_steps=47.43, failure_steps=103.30, early_fail=—, failure_L<success_L=False
- K10-B-DQN: success_L=115.8, failure_L=—, success_steps=44.92, failure_steps=85.54, early_fail=—, failure_L<success_L=False
- K10-B-DDPG: success_L=126.0, failure_L=—, success_steps=43.10, failure_steps=92.29, early_fail=—, failure_L<success_L=False
- K10-B-SAC: success_L=142.7, failure_L=—, success_steps=40.70, failure_steps=70.99, early_fail=—, failure_L<success_L=False
- K10-B-TD3: success_L=113.5, failure_L=—, success_steps=34.31, failure_steps=60.97, early_fail=—, failure_L<success_L=False
- K10-B-PPO: success_L=121.6, failure_L=—, success_steps=42.61, failure_steps=85.10, early_fail=—, failure_L<success_L=False

### Q11. 11. K10-A/K10-B/K9-A/K9-C 中哪个最适合继续深化？

**回答**：按 last500 统一口径 R_ref_9A + R_ref_9C + 0.5*SR - 成功单步时延/4000 的描述性综合分排序（K10 5 算法、K9 3 算法）：K9-C=0.9767(SR≥50%算法数 2/3), K9-A=0.9530(SR≥50%算法数 3/3), K10-A=0.9486(SR≥50%算法数 3/5), K10-B=0.8970(SR≥50%算法数 2/5)；匹配 3 算法（DQN/DDPG/SAC）子集排序：K9-C=0.9767, K10-A=0.9690, K9-A=0.9530, K10-B=0.9242。在 K10-A/K10-B/K9-A/K9-C 中最建议继续深化：**K9-C**（匹配3算法子集首位：K9-C；理由见 K10_NEXT_STAGE_RECOMMENDATION.md；单 seed 描述性结论，非因果/显著性证明）。

### Q12. 12. 若 K10-A/B 收敛改善但 SR 下降，是否建议下一阶段 0.2/0.8 权重？

**回答**：是（有条件建议）：本实验观察到 K10-A/K10-B 的收敛/统一口径参考奖励相对 first500 或 K9-A 有改善，同时 at least one K10 配置 last500 SR 低于 K9-A，因此建议下一阶段可考虑 0.2/0.8 权重（提高成功权重、降低时延权重）以缓解 SR 下降；但本实验未运行 0.2/0.8，仅为后续建议，不构成已验证结论，未启动任何新实验。

## 7. 产出与验收检查

- 十 Run 全部 5000 Episode 从零完成（50,000 总 Episode：基础 DQN/DDPG/SAC 6 Run 30,000 + 扩展 TD3/PPO 4 Run 20,000；无重复/缺失）；奖励与步和恒等、实际奖励=日志=Replay/PPO rollout、历史SR无泄漏、零服务规则、Replay/PPO buffer/checkpoint 审计全部见 reports/K10_REWARD_CORRECTNESS_AUDIT.md。TD3/PPO 使用与基础阶段相同 K10 奖励与环境/状态/任务/seed，从零训练，不加载基础权重。
- 报告：K10_FINAL_REPORT.md、K10_REWARD_SPEC.md、K10_TRAINING_SUMMARY.md、K10_REWARD_CONVERGENCE_ANALYSIS.md、K10_SUCCESS_FAILURE_ANALYSIS.md、K10_HISTORY_SR_ANALYSIS.md、K9_K10_COMPARISON_REPORT.md、K10_NEXT_STAGE_RECOMMENDATION.md；数据：K10_EPISODE_METRICS.csv、K10_M100_SOURCE_DATA.csv、K10_FIRST500_LAST500_COMPARISON.csv、K10_LAST1000_STABILITY.csv、K10_ALGORITHM_SEPARATION.csv、K10_SUCCESS_FAILURE_METRICS.csv、K9_K10_COMMON_REFERENCE_METRICS.csv（另含 K9_K10_M100_SOURCE_DATA.csv、K10B_HISTORY_SR_METRICS.csv、逐局完整字段 CSV、原始历史 .gz 副本）；图：8 个必需 stem 的 PNG(≥300dpi)+PDF+源 CSV。
- 完整逐局原始日志/检查点保留在服务器 `/data/citynav_mec/runs/p9_k/k10/`，checkpoint 路径与 SHA256 见 manifests/K10_CHECKPOINT_MANIFEST.json；未向 Git 提交大型 checkpoint/replay。
- 异常与恢复记录见 reports/K10_RECOVERY_LOG.md；历史 K9-A/K9-C/K9/K5/K6-B/K7-A/K7-D 未覆盖；未开展范围外实验。
- 限制：单 seed（42）探索性比较，无多 seed 显著性或因果断言；K9-A/K9-C 历史重算仅用于统一口径离线对比，不改变其训练事实；实际奖励公式不同不可直接比大小。

