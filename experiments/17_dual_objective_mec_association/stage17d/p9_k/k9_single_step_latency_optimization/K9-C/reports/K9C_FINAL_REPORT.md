# Stage 17D-P9-K9-C 最终报告：成功门控单步时延奖励优化

生成时间：2026-12-18 19:15:28。仓库：JLU-MCNS-MEC/Citynav-mec-rl；分支：`exp/citynav-mec-fixed50m-topdown`。

## 1. 实验范围与奖励机制

- 独立目录 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/`（configs/、scripts/、reports/、plots/、data/）；未修改/覆盖 K9-A/K9-B 历史文件。
- 奖励：`R_i=S_i*(1-c_i)=S_i*(1-D_i/(T_i*400))`；成功任务 `1-L_i/400`；失败严格 0；完全移除 K9-A 的 0.3 固定成功奖励项，β=1；无 SR 约束、无动态 λ/ρ、无历史 SR 分母、无累积时延直接目标、无任务难度分类/参考轨迹。
- 步级：`r_latency,t=-(c_t-c_{t-1})`，成功终止 +1 一次，失败终止补偿 +c_T 一次，γ=1；成功和 `1-c_T`，失败和严格 0。
- 统一评价：`R_ref_C=S_i*(1-c_i)`（=训练奖励），`R_ref_A=S_i*(1-0.7c_i)`（仅对比）；K9-A 历史日志按 K9-C 公式离线重算 R_ref_C；成功条件时延奖励 `1-Mean(L|S=1)/400`。注意平均奖励仍等于 `SR*[1-Mean(L|S=1)/400]`，并非与 SR 无关。
- 三算法 DQN/DDPG/SAC 各 5000 局，从 Episode 0 随机初始化，seed=42，共 15000 局；只加载冻结预测器/专家；除奖励外设置与 K9-A 一致。

## 2. 实际耗时与 GPU

| 算法 | GPU | Episodes | 开始 | 完成 | 耗时h | 最近100局平均秒 | 审计 |
|---|---:|---:|---|---|---:|---:|---|
| DQN | GPU1 | 5000/5000 | 2026-12-18 15:54:35 | 2026-12-18 18:44:03 | 2.82 | 2.16 | PASS |
| DDPG | GPU2 | 5000/5000 | 2026-12-18 15:54:35 | 2026-12-18 18:56:09 | 3.03 | 2.31 | PASS |
| SAC | GPU0 | 5000/5000 | 2026-12-18 15:54:35 | 2026-12-18 18:42:17 | 2.80 | 1.82 | PASS |
- 总 wall-clock：3.03h；三卡各一进程同时启动（gpu_map={'dqn': 1, 'ddpg': 2, 'sac': 0}）；未触碰其他用户任务；GPU0 启动时存在其他用户任务，仅在其显存安全可共享（free≥15000 MiB）时使用。

## 3. 三算法核心结果（all5000 / last500）

| 算法 | All SR | All R_ref_C | All 单步ms | All 累积Dms | All 条件奖励 | Last500 SR | Last500 R_ref_C | Last500 单步ms | Last500 累积Dms | Last500 条件奖励 | Last500 成功均步数 | Last500 失败均步数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DQN | 51.3% | 0.2933 | 171.5 | 7827.1 | 0.5714 | 55.6% | 0.3333 | 160.2 | 7308.3 | 0.5995 | 44.67 | 102.43 |
| DDPG | 52.8% | 0.3160 | 160.6 | 7394.7 | 0.5985 | 57.8% | 0.3787 | 137.9 | 6320.5 | 0.6552 | 44.96 | 104.26 |
| SAC | 44.9% | 0.2995 | 133.1 | 5534.6 | 0.6673 | 46.6% | 0.3208 | 124.6 | 5295.4 | 0.6884 | 40.75 | 76.73 |

## 4. 最终 8 问明确回答

### Q1. 将成功任务平均单步时延直接转化为训练奖励后，DRL训练效果是否改善？
- 是/部分改善：K9-C 三算法首500→末500 实际训练奖励（R_ref_C）变化为 DQN +0.0660（首500 0.2674→末500 0.3333）；DDPG +0.1096（首500 0.2691→末500 0.3787）；SAC +0.0911（首500 0.2297→末500 0.3208），3/3 算法首末500提高；首1000→末1000 提高 3/3。相对 K9-A 末500：SR 更高 1/3、成功单步更低 3/3、成功累积D更低 3/3、统一R_ref_C更高 2/3。
### Q2. 实际训练奖励曲线是否更加稳定收敛？
- 稳定性（last1000 M100）：K9-C 实际奖励 CV 各算法 DQN 0.1543；DDPG 0.1096；SAC 0.1147，跨算法平均 std=0.0394、CV=0.1262；相对 K9-A 实际奖励 CV 更低 0/3，统一R_ref_C CV 更低 0/3。是否更稳定收敛：否（未优于 K9-A）。
### Q3. 不同算法之间的奖励区分度是否更加明显？
- 算法区分度（last1000 M100，分离度=跨算法均值范围/类内平均std）：K9-C 实际奖励 1.4180（K9-A 0.8627），统一R_ref_C 1.4180（K9-A 1.4540），条件时延奖励 4.3765（K9-A 7.3606），SR 1.8950（K9-A 0.8858），成功单步 4.3765（K9-A 7.3606）；5项分离度提高 2/5。末500三算法 SR 分别为 DQN 55.6%、DDPG 57.8%、SAC 46.6%；区分度变化是否来自真实效率而非某算法 SR 异常退化需结合该 SR 与快速失败报告判断。
### Q4. 是否能够在增强时延优化能力的同时保持 K9-A 的 SR 水平？
- K9-C 末500 SR 相对 K9-A 变化：DQN 55.6% vs 56.0%（-0.40pp）；DDPG 57.8% vs 53.2%（+4.60pp）；SAC 46.6% vs 52.6%（-6.00pp），保持（Δ≥-1pp）算法数 2/3；同时成功单步降低 3/3、成功累积D降低 3/3。结论：部分保持；三算法未能同时满足 SR 保持+单步下降
### Q5. 是否真正学习到降低成功任务平均单步服务时延的子目标？
- 成功单步时延首500→末500 各算法变化：DQN 179.0→160.2ms（-18.9ms）；DDPG 178.5→137.9ms（-40.6ms）；SAC 151.7→124.6ms（-27.1ms），降低算法数 3/3；成功条件时延奖励提高 3/3。结论：三算法均学习到单步时延降低子目标
### Q6. 是否仍然存在牺牲 SR、快速失败或选择性放弃复杂任务的问题？
- 失败任务训练奖励严格0；末500 OOB 占比：DQN 64.4%、DDPG 54.5%、SAC 83.1%。选择性放弃风险标记（SR明显下降+成功/失败步数缩短+累积D下降+单步下降）：无。结论：未发现典型同时满足四条件的选择性放弃信号；但仍需关注OOB主导与成功/失败步数变化，不能仅凭失败奖励0宣称问题完全消除
### Q7. K9-C 相比 K9-A 是否具有实质性优势？
- K9-C 相对 K9-A：末500统一R_ref_C更高 2/3、SR更高 1/3、成功单步更低 3/3、成功累积D更低 3/3；最后1000 M100实际奖励CV更低 0/3；分离度提高 2/5。相对 K7-D/K8-B/K8-C2 的历史胜负统计见 `K9C_HISTORICAL_COMPARISON_REPORT.md`。实质性优势判断：K9-C 在多数算法上同时改善统一目标/单步/累积或稳定性，具有实质优势
### Q8. 当前最值得保留的奖励函数和 DRL 算法是什么？
- 按末500统一 R_ref_C 选优：K9-C 最佳为 DDPG（R_ref_C=0.3787、SR=57.8%、成功单步=137.9ms、累积D=6320.5ms）；K9-A 最佳为 SAC（R_ref_C=0.3548、SR=52.6%、成功单步=130.2ms、累积D=5853.6ms）。当前最值得保留：K9-C 奖励函数 + DDPG。单 seed 训练日志后验结果，无闭环评测/统计显著性检验，建议复验后再定最终默认。

## 5. 关键审计与统计口径

- 15000 局奖励/步和/失败零/终止一次/有效服务次数/Buffer 一致性审计：PASS；最大奖励恒等误差=2.220e-16；失败奖励最大绝对值=1.110e-16。
- 成功单步主口径为任务等权 `mean(L_i|S=1)`；pooled `ΣD/ΣT` 仅补充；M100 为连续100局真实窗口，无插值/平滑/异常删除；无成功窗口成功指标记 NaN。
- K9-A 历史逐任务日志按 K9-C 公式离线重算；原始奖励尺度不同的数值不做直接比较。
- 环境单步时延约束 `d_max_ms=400.0 ms`；未对时延/奖励做任意裁剪。

## 6. 主要发现与限制

- 结论来自训练日志后验统计与单 seed 轨迹；按阶段范围不执行 Dev-300/Val-Seen/Val-Unseen、固定策略复评、TD3/PPO、额外权重搜索、任务难度约束、预测器重训或状态空间修改，因此非冻结策略闭环/统计显著性结论。
- 159 维状态未扩充：包含进度、运行平均时延、累积时延与历史 SR 通道，但无显式 T_i 或精确 c_i 特征，可能影响策略对单步平均时延的估计（已记录，不扩状态）。

## 7. 交付文件与固定链接

- 内容提交（pinned 链接基础）：`612bbc51ef35d4b1c6d96bcf7a365a3bda689a40`；远端验证：True；远端验证提交：`612bbc51ef35d4b1c6d96bcf7a365a3bda689a40`。
- 目录树：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/
- 最终报告：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/reports/K9C_FINAL_REPORT.md
- 完成清单：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/reports/K9C_COMPLETION_MANIFEST.json
- 核心 2×3：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/plots/K9C_CORE_2X3_M100_TRAINING_CURVES.png；PDF：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/plots/K9C_CORE_2X3_M100_TRAINING_CURVES.pdf
- K9-A vs K9-C 2×5：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/plots/K9A_VS_K9C_CORE_2X5.png；PDF：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/plots/K9A_VS_K9C_CORE_2X5.pdf
- 快速失败 2×3：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/plots/K9A_VS_K9C_FAST_FAILURE_2X3.png；PDF：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/plots/K9A_VS_K9C_FAST_FAILURE_2X3.pdf
- 历史对比报告：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/reports/K9C_HISTORICAL_COMPARISON_REPORT.md
- 收敛分析：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/reports/K9C_CONVERGENCE_ANALYSIS_REPORT.md；K9-A对比：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/reports/K9C_K9A_COMPARISON_REPORT.md；快速失败：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/reports/K9C_FAST_FAILURE_ANALYSIS_REPORT.md
- 三算法结果：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/reports/K9C_THREE_ALGORITHMS_RESULTS.md；审计：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/reports/K9C_REWARD_CORRECTNESS_AUDIT.md；GPU：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/reports/K9C_GPU_RESOURCE_REPORT.md
- 源数据目录：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/data；图形目录：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/plots；报告目录：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/612bbc51ef35d4b1c6d96bcf7a365a3bda689a40/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/reports

## 8. 最终完成条件核对

- 3算法×5000=15000 局完整记录与审计、全部图形（PNG300dpi+PDF+独立子图+CSV）、全部报告与清单：PASS（本地+远端验证）。
