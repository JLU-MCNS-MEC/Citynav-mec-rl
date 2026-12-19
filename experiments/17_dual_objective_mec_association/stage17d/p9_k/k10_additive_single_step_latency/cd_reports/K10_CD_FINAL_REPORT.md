# K10-C / K10-D 最终报告（Stage 17D-P9-K10-C/D 奖励权重消融）

生成时间：2026-12-19 15:20:49。本阶段新增：**基础 K10-C(0.2/0.8)/K10-D(0.3/0.7) × DQN/PPO/DDPG = 6 Run × 5000 = 30,000 Episode + 用户追加 K10-C × TD3/SAC 扩展 = 2 Run × 5000 = 10,000 Episode，新增合计 8 Run / 40,000 Episode**；历史 K10-A/B：**10 Run / 50,000 Episode**；累计 K10-A/B/C/D：**18 Run / 90,000 Episode**（基础累计16 Run/80,000 + 扩展2 Run/10,000）。

- 完成状态：all_tasks_complete=True；audit_pass=True；基础6 Run+扩展2 Run逐局奖励恒等/步和/零服务/历史SR无泄漏/Replay/PPO/checkpoint 审计见 K10_CD_REWARD_CORRECTNESS_AUDIT.md 与 K10_C_EXT_TD3_SAC_REPORT.md。
- Content commit A：`220d8a57be1091ee587b9e4b463c2de514c966a3`；Final report/manifest commit B：`220d8a57be1091ee587b9e4b463c2de514c966a3`；remote_verified=True。

## 1. 固定链接

- 最终报告：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_reports/K10_CD_FINAL_REPORT.md
- 全部图目录：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_plots
- CSV/数据目录：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_data
- Manifest目录：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_manifests
- 完成清单：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_manifests/K10_CD_COMPLETION_MANIFEST.json；Checkpoint清单：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_manifests/K10_CD_CHECKPOINT_MANIFEST.json
- 奖励规格：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_reports/K10_CD_REWARD_SPEC.md；单元测试：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_reports/K10_CD_UNIT_TEST_REPORT.md；Smoke：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_reports/K10_CD_SMOKE_TEST_REPORT.md；配置矩阵：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_reports/K10_CD_EFFECTIVE_CONFIG_MATRIX.md；正确性审计：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_reports/K10_CD_REWARD_CORRECTNESS_AUDIT.md
- 权重消融：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_reports/K10_ACD_WEIGHT_ABLATION_REPORT.md；共同任务：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_reports/K10_ACD_MATCHED_TASK_ANALYSIS.md；SR-时延权衡：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_reports/K10_ACD_SR_LATENCY_TRADEOFF.md；K9A-K10D：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_reports/K9A_K10D_GATING_COMPARISON.md；下一阶段建议：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_reports/K10_CD_NEXT_STAGE_RECOMMENDATION.md
- 关键图：九宫格 https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_plots/K10_ACD_WEIGHT_ABLATION_M100_3x3.png；六子图 https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_plots/K10_CD_M100_2x3.png；权衡散点 https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_plots/K10_ACD_SR_LATENCY_TRADEOFF.png
- K10-C 扩展报告：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_reports/K10_C_EXT_TD3_SAC_REPORT.md；五算法对比图：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_plots/K10_C_FIVE_ALGORITHMS_M100.png；扩展摘要：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/220d8a57be1091ee587b9e4b463c2de514c966a3/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/cd_data/K10_C_EXT_TD3_SAC_SUMMARY.json

## 2. K10-C / K10-D 六个 Run 最终结果（last500，实际奖励与统一参考）

| 配置 | 算法 | 审计 | SR | Actual Reward | R_ref_10A | R_ref_10C | R_ref_10D | R_ref_9A | 成功单步ms | 成功累积D ms | Last1000 M100 std |
|---|---|---|---|---|---|---|---|---|---|---|---|
| K10-C | DQN | PASS | 56.00% | 0.6543 | 0.6661 | 0.6543 | 0.6425 | 0.4357 | 126.9 | 6100.6 | 0.0234 |
| K10-C | PPO | PASS | 56.40% | 0.6357 | 0.6446 | 0.6357 | 0.6267 | 0.4294 | 136.4 | 6939.2 | 0.0186 |
| K10-C | DDPG | PASS | 37.20% | 0.5558 | 0.5788 | 0.5558 | 0.5328 | 0.2667 | 161.7 | 5955.8 | 0.0254 |
| K10-D | DQN | PASS | 58.40% | 0.6285 | 0.6412 | 0.6348 | 0.6285 | 0.4446 | 136.4 | 6614.1 | 0.0336 |
| K10-D | PPO | PASS | 58.40% | 0.6033 | 0.6088 | 0.6060 | 0.6033 | 0.4283 | 152.3 | 7141.8 | 0.0200 |
| K10-D | DDPG | PASS | 55.00% | 0.6012 | 0.6159 | 0.6086 | 0.6012 | 0.4076 | 148.0 | 7080.4 | 0.0212 |

## 3. K10-A / K10-C / K10-D 权重对比（三算法等权平均，last500；同算法集合3算法，公平平均）

| 配置 | 权重 | SR | Actual Reward | R_ref_10A | R_ref_9A | 成功单步ms | 成功累积D ms | Last1000 M100 std均值 |
|---|---|---|---|---|---|---|---|---|
| K10-A | 0.1/0.9 | 55.20% | 0.6744 | 0.6744 | 0.4347 | 121.2 | 5696.7 | 0.0107 |
| K10-C | 0.2/0.8 | 49.87% | 0.6153 | 0.6298 | 0.3773 | 141.7 | 6331.8 | 0.0225 |
| K10-D | 0.3/0.7 | 57.27% | 0.6110 | 0.6219 | 0.4268 | 145.6 | 6945.5 | 0.0249 |

## 4. Last500 vs Last1000 指标对比（六新 Run）

| 配置 | 算法 | Last500 SR | Last1000 SR | Last500 Actual | Last1000 Actual | Last500 R_ref_9A | Last1000 R_ref_9A | Last500 成功单步 | Last1000 成功单步 | Last1000 M100 actual std | Last1000 M100 CV |
|---|---|---|---|---|---|---|---|---|---|---|---|
| K10-C | DQN | 56.00% | 52.80% | 0.6543 | 0.6345 | 0.4357 | 0.4044 | 126.9 | 133.8 | 0.0234 | 0.0370 |
| K10-C | PPO | 56.40% | 54.30% | 0.6357 | 0.6235 | 0.4294 | 0.4098 | 136.4 | 140.2 | 0.0186 | 0.0299 |
| K10-C | DDPG | 37.20% | 35.20% | 0.5558 | 0.5337 | 0.2667 | 0.2491 | 161.7 | 167.1 | 0.0254 | 0.0479 |
| K10-D | DQN | 58.40% | 53.00% | 0.6285 | 0.5998 | 0.4446 | 0.3975 | 136.4 | 142.9 | 0.0336 | 0.0559 |
| K10-D | PPO | 58.40% | 56.10% | 0.6033 | 0.5932 | 0.4283 | 0.4094 | 152.3 | 154.4 | 0.0200 | 0.0338 |
| K10-D | DDPG | 55.00% | 50.30% | 0.6012 | 0.5872 | 0.4076 | 0.3707 | 148.0 | 150.3 | 0.0212 | 0.0363 |

## 5. first500→last500 奖励提升与 SR/成功单步变化（六新 Run）

| 配置 | 算法 | Actual first500→last500 | ΔActual | R_ref_10A first500→last500 | ΔR_ref_10A | SR first500→last500 | ΔSR pp | 成功单步 first500→last500 | Δ单步ms |
|---|---|---|---|---|---|---|---|---|---|
| K10-C | DQN | 0.5392→0.6543 | +0.1151 | 0.5476→0.6661 | +0.1185 | 47.20%→56.00% | +8.80 | 175.9→126.9 | -49.04 |
| K10-C | PPO | 0.5350→0.6357 | +0.1007 | 0.5438→0.6446 | +0.1008 | 46.40%→56.40% | +10.00 | 178.4→136.4 | -42.02 |
| K10-C | DDPG | 0.5352→0.5558 | +0.0206 | 0.5444→0.5788 | +0.0344 | 46.20%→37.20% | -9.00 | 177.8→161.7 | -16.12 |
| K10-D | DQN | 0.5272→0.6285 | +0.1013 | 0.5447→0.6412 | +0.0965 | 46.60%→58.40% | +11.80 | 178.8→136.4 | -42.37 |
| K10-D | PPO | 0.5328→0.6033 | +0.0705 | 0.5479→0.6088 | +0.0609 | 48.00%→58.40% | +10.40 | 176.4→152.3 | -24.05 |
| K10-D | DDPG | 0.5273→0.6012 | +0.0739 | 0.5466→0.6159 | +0.0693 | 46.00%→55.00% | +9.00 | 176.4→148.0 | -28.39 |

## 6. 奖励波动稳定性（last1000 M100）

| 配置 | 算法 | Actual mean | std | CV | slope/window | R_ref_10A mean | std | R_ref_10A CV | SR mean | SR std | SR<50%窗口占比 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| K10-C | DQN | 0.6324 | 0.0234 | 0.0370 | 4.939e-05 | 0.6460 | 0.0204 | 0.0315 | 52.35% | 0.0663 | 0.3660 |
| K10-C | PPO | 0.6227 | 0.0186 | 0.0299 | 3.528e-05 | 0.6325 | 0.0145 | 0.0230 | 54.38% | 0.0669 | 0.2110 |
| K10-C | DDPG | 0.5306 | 0.0254 | 0.0479 | 4.469e-05 | 0.5536 | 0.0267 | 0.0483 | 34.66% | 0.0583 | 0.9900 |
| K10-D | DQN | 0.6009 | 0.0336 | 0.0559 | 5.862e-05 | 0.6200 | 0.0234 | 0.0378 | 53.41% | 0.0775 | 0.3150 |
| K10-D | PPO | 0.5931 | 0.0200 | 0.0338 | 1.593e-05 | 0.6017 | 0.0113 | 0.0187 | 56.31% | 0.0593 | 0.1350 |
| K10-D | DDPG | 0.5854 | 0.0212 | 0.0363 | 2.082e-05 | 0.6095 | 0.0113 | 0.0186 | 50.10% | 0.0680 | 0.4900 |

## 7. SR提升与时延代价、算法区分度与共同任务
- 权重消融中 last500 相对 K10-A 的 ΔSR/Δ成功单步/Δ成功累积D 及 ms/pp 详见 K10_ACD_SR_LATENCY_TRADEOFF.md 与图7；Pareto(最后500)=['K10-A-DDPG', 'K10-A-DQN', 'K10-A-PPO', 'K10-D-DQN']
- 算法区分度（last1000 M100）实际奖励 normalized separation：K10-A=4.3319, K10-C=4.5281, K10-D=0.6219；统一R_ref_9A：K10-A=0.3567, K10-C=3.3948, K10-D=0.8038
- 共同任务匹配序列一致：{'dqn': True, 'ppo': True, 'ddpg': True}；详细转换/共同成功时延见 K10_ACD_MATCHED_TASK_ANALYSIS.md。
- K9-A仅DQN/DDPG（PPO=N/A）；K10-D vs K9-A取消成功门控对照见 K9A_K10D_GATING_COMPARISON.md。

## 8. 推荐配置与下一阶段

- 推荐保留/深化：**K10-A**（依据见 K10_CD_NEXT_STAGE_RECOMMENDATION.md；不提前预设权重，由实际数据判定）。
- 是否扩展 SAC/TD3：暂不建议优先扩展 SAC/TD3：最佳配置K10-A相对K10-A在 R_ref_9A 上改善算法数=0/3，平均ΔR_ref_9A=+0.0000，平均ΔSR=+0.00pp，平均ΔL=+0.00ms，最差算法SR变化=+0.00pp。是否扩展到SAC/TD3还需考虑实现成本与能否保持3/3算法一致收益；本阶段不自动开展。
- 是否开展 Val-Seen/Val-Unseen：值得后续开展最佳配置K10-A的 Val-Seen/Val-Unseen 完整闭环测试：三算法平均last500 SR=55.20%，相对K10-A ΔSR=+0.00pp，ΔL=+0.00ms；当前仅训练集单seed，闭环泛化未验证。本阶段不自动启动顺序外实验。

## 8b. 用户追加 K10-C TD3/SAC 扩展结果（2 Run/10,000 Episode）

| 算法 | 审计 | last500 SR | last500 Actual | R_ref_10A | R_ref_9A | 成功单步ms | 成功累积D ms | 末100局Actual | 末100局SR |
|---|---|---|---|---|---|---|---|---|---|
| TD3 | PASS | 42.80% | 0.5871 | 0.6070 | 0.3186 | 146.0 | 5871.3 | 0.5685 | 36.00% |
| SAC | PASS | 39.20% | 0.6548 | 0.6876 | 0.3169 | 109.5 | 3821.5 | 0.6445 | 32.00% |

- 扩展 Run 与基础6 Run独立训练，保持同一K10-C奖励/环境/任务/seed；详见 K10_C_EXT_TD3_SAC_REPORT.md。

## 9. 17 个最终问题明确回答

### 1. K10-C相比K10-A，SR是否提高？

**回答**：否（last500 SR，提高的算法 0/3；平均 ΔSR=-5.33 pp）：DQN: K10-A 56.20%→K10-C 56.00% (-0.20 pp)；PPO: K10-A 57.40%→K10-C 56.40% (-1.00 pp)；DDPG: K10-A 52.00%→K10-C 37.20% (-14.80 pp)

### 2. K10-D相比K10-A，SR是否提高？

**回答**：是（last500 SR，提高的算法 3/3；平均 ΔSR=+2.07 pp）：DQN: K10-A 56.20%→K10-D 58.40% (+2.20 pp)；PPO: K10-A 57.40%→K10-D 58.40% (+1.00 pp)；DDPG: K10-A 52.00%→K10-D 55.00% (+3.00 pp)

### 3. 三算法是否均能保持50%以上的SR？

**回答**：否：并非全部 ≥50%（K10-C-DQN 56.00%；K10-C-PPO 56.40%；K10-C-DDPG 37.20%；K10-D-DQN 58.40%；K10-D-PPO 58.40%；K10-D-DDPG 55.00%）。另列 all5000 SR：K10-C-DQN 51.94%；K10-C-PPO 53.72%；K10-C-DDPG 41.16%；K10-D-DQN 52.14%；K10-D-PPO 55.14%；K10-D-DDPG 51.14%

### 4. 是否有算法能够稳定达到55%以上的SR？

**回答**：有达到≥55%的候选：K10-A-DQN(last500 SR=56.20%, last1000 M100 SR均值=52.88%, SR<50%窗口占比=0.2070)；K10-A-PPO(last500 SR=57.40%, last1000 M100 SR均值=52.49%, SR<50%窗口占比=0.3760)；K10-C-DQN(last500 SR=56.00%, last1000 M100 SR均值=52.35%, SR<50%窗口占比=0.3660)；K10-C-PPO(last500 SR=56.40%, last1000 M100 SR均值=54.38%, SR<50%窗口占比=0.2110)；K10-D-DQN(last500 SR=58.40%, last1000 M100 SR均值=53.41%, SR<50%窗口占比=0.3150)；K10-D-PPO(last500 SR=58.40%, last1000 M100 SR均值=56.31%, SR<50%窗口占比=0.1350)；K10-D-DDPG(last500 SR=55.00%, last1000 M100 SR均值=50.10%, SR<50%窗口占比=0.4900)

### 5. 提高SR权重付出了多少成功任务单步时延代价？

**回答**：last500 对比 K10-A：K10-C-DQN: ΔSR=-0.20pp, Δ成功单步=+10.34ms, Δ成功累积D=+707.2ms, ms/pp=NA(未提高SR)；K10-C-PPO: ΔSR=-1.00pp, Δ成功单步=+4.31ms, Δ成功累积D=+533.2ms, ms/pp=NA(未提高SR)；K10-C-DDPG: ΔSR=-14.80pp, Δ成功单步=+46.75ms, Δ成功累积D=+664.9ms, ms/pp=NA(未提高SR)；K10-D-DQN: ΔSR=+2.20pp, Δ成功单步=+19.84ms, Δ成功累积D=+1220.8ms, ms/pp=9.02；K10-D-PPO: ΔSR=+1.00pp, Δ成功单步=+20.23ms, Δ成功累积D=+735.8ms, ms/pp=20.23；K10-D-DDPG: ΔSR=+3.00pp, Δ成功单步=+33.07ms, Δ成功累积D=+1789.5ms, ms/pp=11.02

### 6. 成功任务平均累积时延是否出现明显退化？

**回答**：相对 K10-A last500：K10-C-DQN: Δ成功累积D=+707.2ms；K10-C-PPO: Δ成功累积D=+533.2ms；K10-C-DDPG: Δ成功累积D=+664.9ms；K10-D-DQN: Δ成功累积D=+1220.8ms；K10-D-PPO: Δ成功累积D=+735.8ms；K10-D-DDPG: Δ成功累积D=+1789.5ms（正值=累积时延增加，负值=降低；是否“明显退化”需结合单步与共同成功任务分析，单seed谨慎）

### 7. 奖励提升幅度是否仍然明显？

**回答**：K10-A 三算法平均 first500→last500: ΔActual=+0.1292, ΔR_ref_10A=+0.1292, 平均 SR 46.27%→55.20%；K10-C 三算法平均 first500→last500: ΔActual=+0.0788, ΔR_ref_10A=+0.0846, 平均 SR 46.60%→49.87%；K10-D 三算法平均 first500→last500: ΔActual=+0.0819, ΔR_ref_10A=+0.0756, 平均 SR 46.87%→57.27%（K10-C/D 逐算法明细见权重消融报告；奖励提升幅度是否“明显”跨算法不一，单seed谨慎）

### 8. 奖励收敛波动是否增大？

**回答**：K10-A 三算法平均 M100 actual std=0.0107, CV均值=0.0162, peak-end均值=0.0283；K10-C 三算法平均 M100 actual std=0.0225, CV均值=0.0383, peak-end均值=0.0458；K10-D 三算法平均 M100 actual std=0.0249, CV均值=0.0420, peak-end均值=0.0713；M100 actual std 最高配置=K10-D（是否是 C/D 增加波动请对照数值；单seed与窗口波动限制）

### 9. 不同DRL之间的区分度是否改善？

**回答**：K10-A: 实际奖励 normalized=4.3319, range=0.0465, 排名保持=0.6710; R_ref_9A normalized=0.3567; 时延 range=18.7; SR range=0.0232；K10-C: 实际奖励 normalized=4.5281, range=0.1018, 排名保持=0.7620; R_ref_9A normalized=3.3948; 时延 range=33.1; SR range=0.1972；K10-D: 实际奖励 normalized=0.6219, range=0.0155, 排名保持=0.4520; R_ref_9A normalized=0.8038; 时延 range=11.2; SR range=0.0621（数值越大区分度越强；不同指标方向需综合看）

### 10. 统一参考奖励下哪个配置最优？

**回答**：按 last500 三算法等权 R_ref_9A 均值：K10-A=0.4347, K10-C=0.3773, K10-D=0.4268 → 最优配置 K10-A；逐算法 R_ref_9A 最高：DQN=K10-A；PPO=K10-A；DDPG=K10-A

### 11. 是否出现通过牺牲SR降低时延的现象？

**回答**：未发现某配置相对 K10-A 同时 SR 下降且成功单步时延降低的系统性牺牲SR换时延证据（单seed；失败奖励/失败步数见成功失败分析）

### 12. 新增成功任务是否导致时延统计发生变化？

**回答**：DQN K10-A_vs_K10-C: 新增成功n=591, 新增成功L=163.5ms vs 共同成功L=159.0ms; 共同成功旧→新L 150.6→159.0ms；DQN K10-A_vs_K10-D: 新增成功n=616, 新增成功L=165.9ms vs 共同成功L=162.8ms; 共同成功旧→新L 149.9→162.8ms；PPO K10-A_vs_K10-C: 新增成功n=683, 新增成功L=161.9ms vs 共同成功L=156.3ms; 共同成功旧→新L 151.4→156.3ms；PPO K10-A_vs_K10-D: 新增成功n=702, 新增成功L=165.9ms vs 共同成功L=159.0ms; 共同成功旧→新L 150.7→159.0ms；DDPG K10-A_vs_K10-C: 新增成功n=403, 新增成功L=171.4ms vs 共同成功L=167.0ms; 共同成功旧→新L 141.8→167.0ms；DDPG K10-A_vs_K10-D: 新增成功n=576, 新增成功L=158.9ms vs 共同成功L=156.9ms; 共同成功旧→新L 140.9→156.9ms（新增成功任务时延与共同成功任务时延差异可解释总体统计变化；详见匹配任务CSV）

### 13. 在共同成功任务上，时延是否仍然得到优化？

**回答**：DQN K10-A_vs_K10-C: 共同成功L 150.6→159.0ms (n=2006)；DQN K10-A_vs_K10-D: 共同成功L 149.9→162.8ms (n=1991)；DQN K10-C_vs_K10-D: 共同成功L 158.8→163.3ms (n=1978)；PPO K10-A_vs_K10-C: 共同成功L 151.4→156.3ms (n=2003)；PPO K10-A_vs_K10-D: 共同成功L 150.7→159.0ms (n=2055)；PPO K10-C_vs_K10-D: 共同成功L 156.6→159.4ms (n=2178)；DDPG K10-A_vs_K10-C: 共同成功L 141.8→167.0ms (n=1655)；DDPG K10-A_vs_K10-D: 共同成功L 140.9→156.9ms (n=1981)；DDPG K10-C_vs_K10-D: 共同成功L 166.8→156.5ms (n=1648)（负值表示后一配置在共同成功任务上单步时延更低）

### 14. K10-D与K9-A相比，取消成功门控的效果如何？

**回答**：last500 对照：DQN: K9-A SR 56.00%, 成功L 165.3ms, R_ref_9A 0.3980, 失败奖励 0.0000; K10-D SR 58.40%, L 136.4ms, R_ref_9A 0.4446, 失败奖励 0.4420；DDPG: K9-A SR 53.20%, 成功L 170.3ms, R_ref_9A 0.3735, 失败奖励 0.0000; K10-D SR 55.00%, L 148.0ms, R_ref_9A 0.4076, 失败奖励 0.4304；K10-D 取消成功门控后失败任务获得正时延奖励（K9-A 失败=0），成功奖励公式相同；效果依赖算法/seed，不能仅据此断言因果优劣。

### 15. K10-A、K10-C、K10-D哪一组最值得保留？

**回答**：按 last500 三算法等权共同参考 R_ref_9A，最高为 K10-A（K10-A=0.4347, K10-C=0.3773, K10-D=0.4268）；其平均 SR=55.20% (相对K10-A Δ=+0.00pp)，平均成功单步时延=121.2ms (Δ=+0.00ms)，平均成功累积D=5696.7ms，M100 std均值=0.0107。综合建议优先保留/深化 K10-A（若另一配置在 SR 或时延上更优，需结合权重消融与匹配任务权衡；单seed谨慎）。

### 16. 是否值得后续扩展SAC和TD3？

**回答**：暂不建议优先扩展 SAC/TD3：最佳配置K10-A相对K10-A在 R_ref_9A 上改善算法数=0/3，平均ΔR_ref_9A=+0.0000，平均ΔSR=+0.00pp，平均ΔL=+0.00ms，最差算法SR变化=+0.00pp。是否扩展到SAC/TD3还需考虑实现成本与能否保持3/3算法一致收益；本阶段不自动开展。

### 17. 是否值得后续开展Val-Seen和Val-Unseen完整闭环测试？

**回答**：值得后续开展最佳配置K10-A的 Val-Seen/Val-Unseen 完整闭环测试：三算法平均last500 SR=55.20%，相对K10-A ΔSR=+0.00pp，ΔL=+0.00ms；当前仅训练集单seed，闭环泛化未验证。本阶段不自动启动顺序外实验。

## 10. 交付物与数量核对
- 基础新增实验：**6 Runs / 30,000 Episodes**（K10-C/D × DQN/PPO/DDPG，各5000，全部从零训练，seed=42）。
- 用户追加扩展：**2 Runs / 10,000 Episodes**（K10-C × TD3/SAC，各5000，从零独立训练，seed=42）；本次新增合计 **8 Runs / 40,000 Episodes**。
- 历史 K10-A/B：**10 Runs / 50,000 Episodes**（保持不变，仅修正历史报告展示审计状态与50000/30000分母错误；未重训、未覆盖原始数据）。
- 累计 K10-A/B/C/D：**18 Runs / 90,000 Episodes**（基础累计16 Runs/80,000 + K10-C扩展2 Runs/10,000）。
- 全部报告/flags/CSV/图/清单：reports 清单见 cd_reports/；数据见 cd_data/；图8 stem（PNG>=300dpi+PDF+source CSV，另含zoom 0-1与last1000散点补充）；清单 cd_manifests/K10_CD_COMPLETION_MANIFEST.json 与 K10_CD_CHECKPOINT_MANIFEST.json。
- 限制：单 seed(42) 探索性训练对比，无多 seed 统计显著性/全局最优宣称；K9历史仅DQN/DDPG/3算法历史存档，PPO无K9数据标N/A；未开展 Dev-300/Val-Seen/Val-Unseen/固定策略评测/预测器或专家重训/超参搜索；所有奖励/状态/超参与K10-A对齐。

