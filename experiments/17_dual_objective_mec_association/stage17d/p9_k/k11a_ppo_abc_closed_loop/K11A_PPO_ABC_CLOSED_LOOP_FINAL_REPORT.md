# K11-A-PPO-ABC-ClosedLoop — 最终实验报告（Final Report）

- 实验名称：**K11-A-PPO-ABC-ClosedLoop**
- 生成时间：2026-12-26 00:22:36（BJT，UTC+8）
- 范围：在已训练完成的 K11-A-PPO-A / B / C（各 6000 Episode）基础上，补齐 Dev-300 C1 checkpoint 筛选与 Val-Seen 完整闭环测试；**不重新训练任何算法**。
- 对比策略严格限定为 7 个：**Original PPO、PPO-A、PPO-B、PPO-C、Min-Latency、Max-Quality-SR、RAGA-SR**。其他算法（固定排除清单）未运行、未展示；未执行 Val-Unseen/Test；未修改奖励函数/权重；未修复历史 diagnostic LCSR bug；所有新结果独立保存，未覆盖历史结果或 A/B/C 训练日志/checkpoint/报告。

## 0. 最终回复摘要（15 项）

1. **实际总耗时**：4.62 小时（约 277.3 分钟；从实验目录建立/准备审计开始到全部实验完成并完成结果分析、绘图、报告与推送）。
2. **各算法 C1 锁定 checkpoint Episode**：Original PPO = Episode 6000；PPO-A = Episode 6000；PPO-B = Episode 1000；PPO-C = Episode 6000。
3. **Dev-300 选中 checkpoint 的平均奖励与 SR**：Original PPO ep6000: Dev-300 Avg Reward 0.6907 / SR 55.33%；PPO-A ep6000: Dev-300 Avg Reward 0.6892 / SR 50.67%；PPO-B ep1000: Dev-300 Avg Reward 0.7322 / SR 47.67%；PPO-C ep6000: Dev-300 Avg Reward 0.6644 / SR 49.33%。
4. **7 策略 Val-Seen 完整指标（见下表）**：

| 策略 Algorithm | 选中 Episode | Dev-300 Avg Reward | Val-Seen Avg Reward | SR | L_success (ms) | C_success (ms) | SLE | N_success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original PPO | 6000 | 0.6907 | 0.6891 | 54.24% | 116.76 | 5883.61 | 0.3999 | 1355/2498 |
| PPO-A | 6000 | 0.6892 | 0.6923 | 48.80% | 113.48 | 5312.57 | 0.3634 | 1219/2498 |
| PPO-B | 1000 | 0.7322 | 0.7325 | 47.60% | 96.58 | 4458.29 | 0.3726 | 1189/2498 |
| PPO-C | 6000 | 0.6644 | 0.6667 | 48.72% | 124.16 | 5862.59 | 0.3511 | 1217/2498 |
| Min-Latency | N/A | N/A | 0.7450 | 48.24% | 91.03 | 4265.80 | 0.3836 | 1205/2498 |
| Max-Quality-SR | N/A | N/A | 0.5672 | 58.33% | 171.99 | 8887.21 | 0.3576 | 1457/2498 |
| RAGA-SR | N/A | N/A | 0.7449 | 49.04% | 91.07 | 4256.59 | 0.3899 | 1225/2498 |

5. **A/B/C 相对 Original PPO 的提升/退化**：
   - **PPO-A vs Original PPO**：Avg Reward +0.0032 (+0.47%)；SR -5.44 pp (-10.04%)；L_success -3.29 ms (-2.81%)；C_success -571.04 ms (-9.71%)；SLE -0.0365 (-9.13%)。
   - **PPO-B vs Original PPO**：Avg Reward +0.0434 (+6.30%)；SR -6.65 pp (-12.25%)；L_success -20.19 ms (-17.29%)；C_success -1425.32 ms (-24.23%)；SLE -0.0274 (-6.85%)。
   - **PPO-C vs Original PPO**：Avg Reward -0.0224 (-3.25%)；SR -5.52 pp (-10.18%)；L_success +7.39 ms (+6.33%)；C_success -21.02 ms (-0.36%)；SLE -0.0488 (-12.21%)。

6. **A/B/C 相对 RAGA-SR 的差异**：
   - **PPO-A vs RAGA-SR**：Avg Reward -0.0526 (-7.06%)；SR -0.24 pp (-0.49%)；L_success +22.41 ms (+24.61%)；C_success +1055.98 ms (+24.81%)；SLE -0.0265 (-6.80%)。
   - **PPO-B vs RAGA-SR**：Avg Reward -0.0124 (-1.66%)；SR -1.44 pp (-2.94%)；L_success +5.51 ms (+6.05%)；C_success +201.70 ms (+4.74%)；SLE -0.0174 (-4.45%)。
   - **PPO-C vs RAGA-SR**：Avg Reward -0.0782 (-10.50%)；SR -0.32 pp (-0.65%)；L_success +33.09 ms (+36.33%)；C_success +1606.00 ms (+37.73%)；SLE -0.0388 (-9.96%)。

7. **是否有方法同时提高 SR 且降低成功延迟（相对 Original PPO）**：没有（A/B/C 中无任一方法在相对 Original PPO 同时实现 SR 提高且 L_success 降低；详见逐指标对比与 Pareto 分析）。
8. **是否优于固定策略的联合指标**：
   - 固定策略单项最优：Avg Reward=Min-Latency (0.7450)，SR=Max-Quality-SR (58.33%)，SLE=RAGA-SR (0.3899)，最低 L_success=Min-Latency (91.03 ms)。
   - DRL/PPO 单项最优：Avg Reward=PPO-B (0.7325)，SR=Original PPO (54.24%)，SLE=Original PPO (0.3999)，最低 L_success=PPO-B (96.58 ms)。
   - Original PPO 优于全部固定策略的指标集合：SLE；是否严格 Pareto 支配全部固定策略：需结合前沿判断（Pareto 前沿成员：Original PPO, Min-Latency, Max-Quality-SR, RAGA-SR）。
   - PPO-A 优于全部固定策略的指标集合：无单一指标同时优于全部固定策略最优；是否严格 Pareto 支配全部固定策略：否（Pareto 前沿成员：Original PPO, Min-Latency, Max-Quality-SR, RAGA-SR）。
   - PPO-B 优于全部固定策略的指标集合：无单一指标同时优于全部固定策略最优；是否严格 Pareto 支配全部固定策略：否（Pareto 前沿成员：Original PPO, Min-Latency, Max-Quality-SR, RAGA-SR）。
   - PPO-C 优于全部固定策略的指标集合：无单一指标同时优于全部固定策略最优；是否严格 Pareto 支配全部固定策略：否（Pareto 前沿成员：Original PPO, Min-Latency, Max-Quality-SR, RAGA-SR）。
   - 结论：在平均奖励/SLE 等联合指标上，PPO 类方法并非自动全面超过固定策略；固定策略在平均奖励（Min-Latency）或 SR（Max-Quality-SR）或最低延迟（Min-Latency）各有所长，需按多目标前沿与 SLA 选择。

9. **PPO-B 相对纯 RAGA-SR prior 是否带来额外收益**：
   - 同访问状态行为：MEC action 与纯 RAGA-SR 一致率 71.48%，expert-type 一致率 72.66%，correction rate 28.52%；修正中较高静态质量比例 31.83%，较低延迟比例 11.33%，修正平均延迟差 18.34 ms，平均静态质量差 -0.0418。
   - Val-Seen 完整指标对比 PPO-B vs RAGA-SR：Avg Reward -0.0124 (-1.66%)，SR -1.44 pp，L_success +5.51 ms，SLE -0.0174。
   - 解释：correction 是描述性行为统计而非因果改进；PPO-B 的 prior+residual 融合确实在部分状态修改了纯 RAGA-SR 决策，修正更多指向更高静态 expert 质量但延迟也发生变化；最终是否产生额外收益应以 Val-Seen 指标与配对 bootstrap 为准（见第 3/4 节与 Fig.6），且受单 seed/状态依赖限制。

10. **最值得进入下一阶段的候选**：
   - 从本轮 7 策略完整闭环结果看，建议优先将 **Original PPO** 作为下一阶段主线候选（其 Val-Seen SLE=0.3999、SR=54.24%、L_success=116.76 ms、Avg Reward=0.6891），并结合 Pareto 前沿与固定策略对比决定是否引入混合/约束策略；PPO-B 的 prior-residual 机制与 PPO-A 的物理支配统计值得作为消融/稳健性验证的机制线索。下一阶段应使用多随机种子并在独立 Test 集上验证，避免将单 seed 结果外推。

11. **GPU 使用、异常与恢复**：3×RTX 5090 并行，三算法流水线分别绑定 GPU0/1/2（实际按空闲显存调度），每进程约 8.1 GB 显存；运行期间未终止其他用户进程；watchdog 独立巡检与恢复记录见 `ops/RECOVERY_LOG.md`（记录 19 行）与 `ops/watchdog_anomalies.jsonl`（3 条）；详见第 6 节。
12. **最终 Git 提交 SHA**：`868cd1a238ffd6bbf506378b0c2ff1a51a1c2a3b`（以最终推送后记录为准）。
13. **最终报告链接**：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_abc_closed_loop/K11A_PPO_ABC_CLOSED_LOOP_FINAL_REPORT.md`（相对仓库：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_abc_closed_loop/K11A_PPO_ABC_CLOSED_LOOP_FINAL_REPORT.md`）。
14. **全部图链接**（PNG≥300dpi + PDF + source CSV，均位于本实验目录）：
   - Fig.1 训练 M100 曲线：`plots/fig1_four_ppo_training_m100_curves.png` / `plots/fig1_four_ppo_training_m100_curves.pdf` / `plots/source/fig1_training_m100_curves.csv`
   - Fig.2 Dev-300 C1：`plots/fig2_dev300_c1_curves.png` / `plots/fig2_dev300_c1_curves.pdf` / `plots/source/fig2_dev300_c1.csv`
   - Fig.3 Val-Seen 7 策略 2×2：`plots/fig3_val_seen_7strategies_2x2_bars.png` / `plots/fig3_val_seen_7strategies_2x2_bars.pdf` / `plots/source/fig3_val_seen_7strategies_bars.csv`
   - Fig.4 SLE：`plots/fig4_val_seen_sle.png` / `plots/fig4_val_seen_sle.pdf` / `plots/source/fig4_val_seen_sle.csv`
   - Fig.5 SR vs L_success Pareto：`plots/fig5_val_seen_pareto_sr_vs_latency.png` / `plots/fig5_val_seen_pareto_sr_vs_latency.pdf` / `plots/source/fig5_val_seen_pareto_sr_latency.csv`
   - Fig.6 PPO-B prior correction：`plots/fig6_ppo_b_prior_correction_behavior.png` / `plots/fig6_ppo_b_prior_correction_behavior.pdf` / `plots/source/fig6_ppo_b_prior_correction.csv`

15. **完整 CSV 与逐任务数据链接**：
   - `dev300/dev300_all_checkpoints.csv`；`dev300/c1_selected_checkpoints.csv`；`dev300/C1_SELECTION_REPORT.md`；`dev300/ppo_a/`；`dev300/ppo_b/`；`dev300/ppo_c/`；`data/val_seen_7strategies_metrics.csv`；`data/val_seen_metrics.json`；`data/val_seen_task_rows.csv.gz`；`val_seen/ppo_a/tasks.csv.gz`；`val_seen/ppo_b/tasks.csv.gz`；`val_seen/ppo_c/tasks.csv.gz`；`val_seen/orig_ppo/tasks.csv.gz`；`val_seen/min_latency/tasks.csv.gz`；`val_seen/max_quality_sr/tasks.csv.gz`；`val_seen/raga_sr/tasks.csv.gz`；`data/comparison_abs_rel.csv`；`data/bootstrap_paired_vs_baselines.csv`；`data/bootstrap_paired_vs_original_ppo.csv`；`data/bootstrap_paired_vs_raga_sr.csv`；`data/common_success_latency.csv`；`data/pareto_7.csv`；`data/ppo_a_physical_stats.csv`；`data/ppo_b_prior_correction_stats.csv`；`data/ppo_c_critic_stats.csv`；`data/action_concentration_val_seen.csv`；`audit/task_alignment_audit.csv`；`audit/reward_recompute_audit.csv`；`audit/METRICS_CONSISTENCY_AUDIT.md`；`reports/C1_SELECTION_REPORT.md`；`reports/CHECKPOINT_INTEGRITY_AUDIT.md`；`reports/PPO_INFERENCE_CONSISTENCY_AUDIT.md`；`reports/BASELINE_REUSE_AUDIT.md`；`plots/plots_manifest.json`；`K11A_PPO_ABC_CLOSED_LOOP_COMPLETION_MANIFEST.json`

## 1. 实验范围、约束与未改变协议

- **仅补齐闭环阶段**：A/B/C 的 6000 Episode 训练权重与训练日志未改动、未重训；每个算法 11 个候选（Episode 1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000；无 Episode 500、无额外 M100-best、无默认 6000 替代）共 33 个新候选；Original PPO 11 个历史 Dev-300 候选/Val-Seen ep6000 结果在基线审计通过后复用。
- **状态/环境/奖励不变**：159 维 K11-A 状态；10 个 MEC 节点；5 个冻结导航专家（large/medium/small/tm/ts）与 2 个冻结预测器；原始专家闭环 SR 特征；原始 UAV/部署/通信/计算/时延/能耗/终止/seed/task order/history-SR 初始化；K10-A 原始奖励 `G_i=0.1*S_i+0.9*(1-L_i/400)`（`L_i=D_i/T_i`，`T_i>0`；`T_i=0` 失败 `G=0`），未做成功门控、all-fail-zero、失败延迟改写、权重调整或历史 SR 分母修改。SLE/SR/LCSR 不参与 C1。
- **指标口径**：平均奖励=ΣG_i/2498（成功+失败全部参与）；SR=N_success/2498；L_success=成功任务 L_i 的任务等权均值（仅成功任务，不用失败填补）；C_success=成功任务 D_i 任务等权均值；SLE=(1/2498)Σ S_i(1-0.9 L_i/400)=SR*(1-0.9 L_success/400)。展示精度：平均奖励内部 6 位/展示 4 位，SR 2 位百分比，单步时延 2 位 ms，累积时延 2 位 ms，SLE 4 位；CSV 保留完整 float。
- **C1 规则**：仅 C1，按完整精度 Dev-300 平均奖励最大；并列依次取更高 SR -> 更低 L_success -> 更低 Episode -> 固定算法顺序。每候选独立 300 条任务、同 ID/顺序/环境、独立 history SR、无分片、每决策步重选 MEC；不使用 Val-Seen/辅助 loss/Critic/SLE/SR-only 信息。
- **Val-Seen**：每个算法锁定 C1 checkpoint 后，完整 2498 条任务顺序闭环（无分片/补丁/ID/场景切分、独立完整 history SR、无 Dev-300 或其他策略继承、每步 MEC 关联决策）；3×2498=7494 新任务记录。未基于 Val-Seen 重新选 checkpoint，未额外测试 ep6000（除非 C1 选中）。
- **推理一致性**：`model.eval()` + `torch.no_grad()` + 确定性选择；PPO-A 仅用训练后的 Actor、原始 feasible mask 与原始 PPO 确定性 argmax（物理排序辅助 loss 仅在训练，无强制替换/改写 logits）；PPO-B 必须复用完整 prior+residual 融合策略（`U_prior=0.1*Q_SR+0.9*(1-d/400)`，`z=10*U_prior+Delta_theta(s)`，原始 feasible mask，确定性 argmax，真实候选 MEC 信息、同一专家闭环 SR 特征与延迟；未只取 residual、未忽略 prior、未替换为 RAGA-SR、未改系数/归一化/residual 缩放、无额外 SEML、未使用 Val-Seen 标签构造质量特征）；PPO-C 严格加载共享 body/Actor/两 value heads（无 `strict=False` 静默加载），推理仅用 Actor，不用 value head 重排或新双目标选择。审计详见 `reports/PPO_INFERENCE_CONSISTENCY_AUDIT.md` 与 `audit/inference_consistency.json`。

## 2. Checkpoint 完整性、C1 筛选与 Baseline 复用审计

- **Checkpoint 完整性**：33/33 候选核验完成（存在性、大小、内部 episode、algorithm/variant、state_dict 完整性、结构、state_dim=159、action_dim=10、SHA256 对 manifest、加载与前向推理、同 episode stage/milestone/last/backup 一致性；无重复、无缺失、无静默跳过、无重训替代）。审计：`reports/CHECKPOINT_INTEGRITY_AUDIT.md`、`audit/checkpoint_inventory.csv`。
- **C1 选择**：4 算法 × 11 候选 = 44 候选（12 新/复用合计 13,200 条 Dev-300 记录：新 9900 + 历史复用 3300），锁定：Original PPO=ep6000（Avg Reward 0.690669, SR 55.33%, L_success 114.51 ms, C_success 5649.35 ms, SLE 0.4108）；PPO-A=ep6000（Avg Reward 0.689196, SR 50.67%, L_success 111.08 ms, C_success 5171.17 ms, SLE 0.3800）；PPO-B=ep1000（Avg Reward 0.732240, SR 47.67%, L_success 95.82 ms, C_success 4156.55 ms, SLE 0.3739）；PPO-C=ep6000（Avg Reward 0.664375, SR 49.33%, L_success 124.97 ms, C_success 5502.79 ms, SLE 0.3546）。
- 详细 C1 报告：`reports/C1_SELECTION_REPORT.md`（副本 `dev300/C1_SELECTION_REPORT.md`）；候选全表 `dev300/dev300_all_checkpoints.csv`；选中表 `dev300/c1_selected_checkpoints.csv`；每算法明细在 `dev300/ppo_a|ppo_b|ppo_c/`。
- **Baseline 复用审计**：Original PPO ep6000 历史 C1 与 Val-Seen 结果、Min-Latency / Max-Quality-SR（正确 tie 处理）/ RAGA-SR 历史 Val-Seen 结果经 2498 task ID/顺序/环境/MEC/部署/专家/状态/奖励/history/no-sharding/latency 指标/完整唯一日志核验后复用，未重新运行；来源/路径/SHA256 见 `reports/BASELINE_REUSE_AUDIT.md`、`audit/baseline_source_manifest.csv`。
- **指标一致性审计**：任务对齐、奖励重算、history SR 重算、分母、SLE 两公式、NaN/Inf 检查均通过；详见 `audit/METRICS_CONSISTENCY_AUDIT.md`、`audit/task_alignment_audit.csv`、`audit/reward_recompute_audit.csv`。

## 3. Val-Seen 7 策略统一结果与对比

### 3.1 统一表

| Algorithm | Selected Episode | Dev-300 Avg Reward | Val-Seen Avg Reward | SR | L_success (ms) | C_success (ms) | SLE | N_success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original PPO | 6000 | 0.6907 | 0.6891 | 54.24% | 116.76 | 5883.61 | 0.3999 | 1355/2498 |
| PPO-A | 6000 | 0.6892 | 0.6923 | 48.80% | 113.48 | 5312.57 | 0.3634 | 1219/2498 |
| PPO-B | 1000 | 0.7322 | 0.7325 | 47.60% | 96.58 | 4458.29 | 0.3726 | 1189/2498 |
| PPO-C | 6000 | 0.6644 | 0.6667 | 48.72% | 124.16 | 5862.59 | 0.3511 | 1217/2498 |
| Min-Latency | N/A | N/A | 0.7450 | 48.24% | 91.03 | 4265.80 | 0.3836 | 1205/2498 |
| Max-Quality-SR | N/A | N/A | 0.5672 | 58.33% | 171.99 | 8887.21 | 0.3576 | 1457/2498 |
| RAGA-SR | N/A | N/A | 0.7449 | 49.04% | 91.07 | 4256.59 | 0.3899 | 1225/2498 |

### 3.2 A/B/C 相对 Original PPO 与 RAGA-SR 的绝对/相对差异

**vs Original PPO**

| 改进算法 | Metric | Baseline | New | Abs Diff | Rel Diff |
|---|---|---:|---:|---:|---:|
| PPO-A | Avg Reward | 0.6891 | 0.6923 | +0.0032 | +0.47% |
| PPO-A | SR | 54.24% | 48.80% | -5.44 pp | -10.04% |
| PPO-A | L_success | 116.76 ms | 113.48 ms | -3.29 ms | -2.81% |
| PPO-A | C_success | 5883.61 ms | 5312.57 ms | -571.04 ms | -9.71% |
| PPO-A | SLE | 0.3999 | 0.3634 | -0.0365 | -9.13% |
| PPO-B | Avg Reward | 0.6891 | 0.7325 | +0.0434 | +6.30% |
| PPO-B | SR | 54.24% | 47.60% | -6.65 pp | -12.25% |
| PPO-B | L_success | 116.76 ms | 96.58 ms | -20.19 ms | -17.29% |
| PPO-B | C_success | 5883.61 ms | 4458.29 ms | -1425.32 ms | -24.23% |
| PPO-B | SLE | 0.3999 | 0.3726 | -0.0274 | -6.85% |
| PPO-C | Avg Reward | 0.6891 | 0.6667 | -0.0224 | -3.25% |
| PPO-C | SR | 54.24% | 48.72% | -5.52 pp | -10.18% |
| PPO-C | L_success | 116.76 ms | 124.16 ms | +7.39 ms | +6.33% |
| PPO-C | C_success | 5883.61 ms | 5862.59 ms | -21.02 ms | -0.36% |
| PPO-C | SLE | 0.3999 | 0.3511 | -0.0488 | -12.21% |

**vs RAGA-SR**

| 改进算法 | Metric | Baseline | New | Abs Diff | Rel Diff |
|---|---|---:|---:|---:|---:|
| PPO-A | Avg Reward | 0.7449 | 0.6923 | -0.0526 | -7.06% |
| PPO-A | SR | 49.04% | 48.80% | -0.24 pp | -0.49% |
| PPO-A | L_success | 91.07 ms | 113.48 ms | +22.41 ms | +24.61% |
| PPO-A | C_success | 4256.59 ms | 5312.57 ms | +1055.98 ms | +24.81% |
| PPO-A | SLE | 0.3899 | 0.3634 | -0.0265 | -6.80% |
| PPO-B | Avg Reward | 0.7449 | 0.7325 | -0.0124 | -1.66% |
| PPO-B | SR | 49.04% | 47.60% | -1.44 pp | -2.94% |
| PPO-B | L_success | 91.07 ms | 96.58 ms | +5.51 ms | +6.05% |
| PPO-B | C_success | 4256.59 ms | 4458.29 ms | +201.70 ms | +4.74% |
| PPO-B | SLE | 0.3899 | 0.3726 | -0.0174 | -4.45% |
| PPO-C | Avg Reward | 0.7449 | 0.6667 | -0.0782 | -10.50% |
| PPO-C | SR | 49.04% | 48.72% | -0.32 pp | -0.65% |
| PPO-C | L_success | 91.07 ms | 124.16 ms | +33.09 ms | +36.33% |
| PPO-C | C_success | 4256.59 ms | 5862.59 ms | +1606.00 ms | +37.73% |
| PPO-C | SLE | 0.3899 | 0.3511 | -0.0388 | -9.96% |

注：SR 的 Abs Diff 以百分点(pp)表示；L_success/C_success 正值表示延迟增加（更差），负值表示延迟降低（更好）。完整 vs Min-Latency / Max-Quality-SR 差值在 `data/comparison_abs_rel.csv`。

### 3.3 配对 map-cluster Bootstrap（10000 reps, seed 20261222, 同一重采样任务索引）

| 对比 | Metric | Delta | 95% CI | p (two-sided) |
|---|---|---:|---|---:|
| PPO-A vs Original PPO | avg_reward | +0.0032 | [-0.0033, +0.0096] | 0.3210 |
| PPO-A vs Original PPO | sr | -5.44 pp | [-7.53 pp, -3.83 pp] | 0.0002 |
| PPO-A vs Original PPO | success_avg_single_step_latency_ms | -3.29 ms | [-6.95 ms, +0.10 ms] | 0.0558 |
| PPO-A vs Original PPO | sle_swse | -0.0365 | [-0.0513, -0.0251] | 0.0002 |
| PPO-B vs Original PPO | avg_reward | +0.0434 | [+0.0321, +0.0572] | 0.0002 |
| PPO-B vs Original PPO | sr | -6.65 pp | [-9.50 pp, -4.13 pp] | 0.0002 |
| PPO-B vs Original PPO | success_avg_single_step_latency_ms | -20.19 ms | [-26.10 ms, -15.17 ms] | 0.0002 |
| PPO-B vs Original PPO | sle_swse | -0.0274 | [-0.0497, -0.0054] | 0.0168 |
| PPO-C vs Original PPO | avg_reward | -0.0224 | [-0.0319, -0.0128] | 0.0002 |
| PPO-C vs Original PPO | sr | -5.52 pp | [-8.99 pp, -2.68 pp] | 0.0002 |
| PPO-C vs Original PPO | success_avg_single_step_latency_ms | +7.39 ms | [+2.39 ms, +12.37 ms] | 0.0044 |
| PPO-C vs Original PPO | sle_swse | -0.0488 | [-0.0738, -0.0294] | 0.0002 |
| PPO-A vs RAGA-SR | avg_reward | -0.0526 | [-0.0685, -0.0388] | 0.0002 |
| PPO-A vs RAGA-SR | sr | -0.24 pp | [-2.14 pp, +1.33 pp] | 0.7903 |
| PPO-A vs RAGA-SR | success_avg_single_step_latency_ms | +22.41 ms | [+16.16 ms, +29.79 ms] | 0.0002 |
| PPO-A vs RAGA-SR | sle_swse | -0.0265 | [-0.0454, -0.0112] | 0.0008 |
| PPO-B vs RAGA-SR | avg_reward | -0.0124 | [-0.0164, -0.0085] | 0.0002 |
| PPO-B vs RAGA-SR | sr | -1.44 pp | [-2.88 pp, -0.24 pp] | 0.0224 |
| PPO-B vs RAGA-SR | success_avg_single_step_latency_ms | +5.51 ms | [+3.85 ms, +7.20 ms] | 0.0002 |
| PPO-B vs RAGA-SR | sle_swse | -0.0174 | [-0.0295, -0.0070] | 0.0016 |
| PPO-C vs RAGA-SR | avg_reward | -0.0782 | [-0.0885, -0.0692] | 0.0002 |
| PPO-C vs RAGA-SR | sr | -0.32 pp | [-3.32 pp, +2.14 pp] | 0.7959 |
| PPO-C vs RAGA-SR | success_avg_single_step_latency_ms | +33.09 ms | [+29.85 ms, +36.88 ms] | 0.0002 |
| PPO-C vs RAGA-SR | sle_swse | -0.0388 | [-0.0639, -0.0186] | 0.0004 |

注：Bootstrap 重采样单位为 `map_id`（同一套重采样任务索引复用于所有策略对比），每次重采样重新计算成功条件延迟；p 值为双侧 percentile bootstrap，未做多重比较校正，解释时结合 CI 与效应量；仅反映任务/地图抽样不确定性，不反映训练随机种子方差。

### 3.4 共同成功任务子集延迟对比

| 对比 | n_common | L_new (ms) | L_base (ms) | Delta (ms) | 95% CI | p |
|---|---:|---:|---:|---:|---|---:|
| PPO-A vs Original PPO | 1121 | 113.08 | 116.92 | -3.84 | [-6.73, -1.23] | 0.0024 |
| PPO-A vs RAGA-SR | 1005 | 112.23 | 91.31 | +20.92 | [+14.93, +27.88] | 0.0002 |
| PPO-B vs Original PPO | 1057 | 96.71 | 115.80 | -19.09 | [-25.38, -14.06] | 0.0002 |
| PPO-B vs RAGA-SR | 1090 | 96.42 | 91.53 | +4.89 | [+3.31, +6.72] | 0.0002 |
| PPO-C vs Original PPO | 1058 | 124.40 | 116.46 | +7.94 | [+3.42, +12.41] | 0.0010 |
| PPO-C vs RAGA-SR | 972 | 123.23 | 90.95 | +32.28 | [+28.48, +36.75] | 0.0002 |

注：仅比较两策略在同一任务上均成功的子集（n_common 为任务数），避免成功率差异导致的条件延迟样本构成偏差。

### 3.5 Pareto 非支配分析（SR 越高越好，L_success 越低越好）

| 策略 | SR (%) | L_success (ms) | Avg Reward | SLE | 7 策略前沿 | 4 PPO 前沿 | 被谁支配 |
|---|---:|---:|---:|---:|---|---|---|
| Original PPO | 54.24% | 116.76 | 0.6891 | 0.3999 | YES | YES | - |
| PPO-A | 48.80% | 113.48 | 0.6923 | 0.3634 | no | YES | raga_sr |
| PPO-B | 47.60% | 96.58 | 0.7325 | 0.3726 | no | YES | min_latency;raga_sr |
| PPO-C | 48.72% | 124.16 | 0.6667 | 0.3511 | no | no | orig_ppo;A;raga_sr |
| Min-Latency | 48.24% | 91.03 | 0.7450 | 0.3836 | YES | no | - |
| Max-Quality-SR | 58.33% | 171.99 | 0.5672 | 0.3576 | YES | no | - |
| RAGA-SR | 49.04% | 91.07 | 0.7449 | 0.3899 | YES | no | - |

## 4. 行为与机制分析

### 4.1 PPO-A 物理支配统计（同专家 min-latency hit / regret / dominated selection）

| Dataset | Strategy | Decision steps | Comparable steps | Hit rate | Latency regret mean (ms) | Dominance violation rate | Dominated prob mass | Note |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Val-Seen (2498 tasks) | PPO-A | 173884 | 172794 | 0.9351 | 2.27 | 0.0645 | 0.0964 | Same-expert min-latency hit/regret conditional on comparable experts; dominance violation uses feasible dominated actions. |
| Dev-300 (300 tasks, selected C1 ep6000) | PPO-A | 17575 | 17425 | 0.9116 | 3.71 | 0.0876 | 0.1253 | Dev-300 selected PPO-A candidate aggregate extra_diag. |
| Dev-300 (300 tasks, ep6000 deterministic) | Original PPO (historical diagnostic reuse) | N/A | 19631 | 0.8699 | 5.53 | 0.1290 | 0.1517 | Historical K11-A-PPO-Diagnostic Dev-300 deterministic ep6000; same task set/checkpoint, frozen historical directory read only. NOTE: p95 regret in max_ms column for baseline, not max. |
| Val-Seen (2498 tasks) | Original PPO (historical) | N/A | N/A | N/A | N/A | N/A | N/A | Same-caliber step-level physical dominance diagnostic was NOT run for historical Val-Seen baseline; not computed, no diagnostic rerun performed. |

注：PPO-A 的辅助物理排序 loss 只在训练阶段使用；闭环推理仍仅用 Actor + 原始 feasible mask + 原始 PPO 确定性选择（无推理时强制物理替换）。历史 Original PPO 同口径数据仅 K11-A-PPO-Diagnostic Dev-300 ep6000 可用，已只读对照；历史 Val-Seen 未开展同口径 step-level 诊断，未额外补充诊断实验（标注不可用）。

### 4.2 PPO-B prior correction 行为（同访问状态与纯 RAGA-SR 比较）

| Group | n_tasks | Total steps | MEC action agreement | Expert-type agreement | Correction rate | Lower-latency rate | Higher-quality rate | Corr latency diff (ms) | Corr quality diff | All-step latency diff (ms) | All-step quality diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 2498 | 170490.0 | 0.7148 | 0.7266 | 0.2852 | 0.1133 | 0.3183 | +18.34 | -0.0418 | +5.23 | -0.0119 |
| success | 1189 | 54219.0 | 0.7168 | 0.7292 | 0.2832 | 0.1106 | 0.3441 | +18.39 | -0.0308 | +5.21 | -0.0087 |
| failure | 1309 | 116271.0 | 0.7139 | 0.7253 | 0.2861 | 0.1145 | 0.3064 | +18.32 | -0.0469 | +5.24 | -0.0134 |

PPO-B vs RAGA-SR 完整 Val-Seen 指标：Avg Reward 0.7325 vs 0.7449；SR 47.60% vs 49.04%；L_success 96.58 vs 91.07 ms；SLE 0.3726 vs 0.3899。correction 与较高质量率仅为描述性关联，不等同于性能提升，也不作因果解释；Fig.6 标注相同警示。

### 4.3 PPO-C DualCritic、成功条件与动作集中度

| 指标 | 值 |
|---|---|
| Val-Seen policy entropy (decision-step weighted) | 0.9687 |
| Success head EV / MAE / RMSE / Bias | -0.0162 / 0.4321 / 0.4769 / +0.1075 |
| Latency head EV / MAE / RMSE / Bias | 0.1900 / 0.0531 / 0.0640 / -0.0338 |
| Total/training-reported scalar head (if logged) EV / MAE | 0.2134 / 0.0558 |

- 训练报告上下文（只读引用 `k11a_ppo_improvement/data/training_full_summary.json`）：最后窗口 key=1000；
  - success_explained_variance_mean: 0.1662
  - success_explained_variance_last: 0.0896
  - latency_explained_variance_mean: 0.6674
  - latency_explained_variance_last: 0.6651
  - critic_explained_variance_mean: 0.4992
  - success_return_mae_mean: 0.2810
  - latency_return_mae_mean: 0.0307
  - entropy_mean: 0.9717
  - same_expert_min_latency_hit_rate_mean: 0.8043
- 推理仅使用 PPO-C Actor；两个 Critic value heads 仅作日志与评估分析，不参与动作重排或双目标选择。

动作集中度（Val-Seen 选中 MEC 服务步计数）：

| 策略 | 可用 | Top MEC | Top share | Normalized entropy (ln10) | HHI | Effective n MEC |
|---|---|---:|---:|---:|---:|---:|
| Original PPO | YES | 8 | 0.3790 | 0.5549 | 0.3028 | 3.303 |
| PPO-A | YES | 5 | 0.3275 | 0.6265 | 0.2659 | 3.761 |
| PPO-B | YES | 7 | 0.2594 | 0.8044 | 0.1885 | 5.306 |
| PPO-C | YES | 6 | 0.4183 | 0.6003 | 0.2875 | 3.479 |
| Min-Latency | NO（历史日志 UNAVAILABLE，未重建） | - | - | - | - | - |
| Max-Quality-SR | NO（历史日志 UNAVAILABLE，未重建） | - | - | - | - | - |
| RAGA-SR | NO（历史日志 UNAVAILABLE，未重建） | - | - | - | - | - |

## 5. 十个关键问题回答

1. **三种改进相对 Original PPO 是否提升平均奖励与 SR？** 见第 0 节第 5 项逐项差值：
   - PPO-A：Avg Reward +0.0032 (+0.47%)；SR -5.44 pp (-10.04%)。
   - PPO-B：Avg Reward +0.0434 (+6.30%)；SR -6.65 pp (-12.25%)。
   - PPO-C：Avg Reward -0.0224 (-3.25%)；SR -5.52 pp (-10.18%)。
2. **是否降低成功延迟/改善 SLE 联合指标，代价是什么？** 对比 L_success/C_success/SLE 及成功率变化见第 3 节；任何 SR 提升若伴随 L_success 上升/下降均如实列出。
3. **与三种固定策略对比如何？** 7 策略统一表与 Pareto 分析显示固定策略在各自目标上具有强基线（Min-Latency 低延迟、Max-Quality-SR 高 SR、RAGA-SR 高奖励/低延迟平衡）；PPO-A/B/C 的逐项差异与相对值见 `data/comparison_abs_rel.csv`，不做四算法平均。
4. **PPO-A 的物理支配行为是否改善？** Val-Seen PPO-A 同专家 min-latency hit rate 0.9351，平均 regret 2.27 ms，dominated selection rate 0.0645；Dev-300 选中候选 hit 0.9116、regret 3.71 ms；历史 Original PPO 诊断（Dev-300 ep6000）hit 0.8699、regret 5.53 ms、dominated rate 0.1290。同口径仅 Dev-300 历史可用，Val-Seen 历史基线无同口径诊断。
5. **PPO-B prior+residual 是否真的优于纯 prior/RAGA-SR 或仅行为变化？** 行为上 correction rate=28.52%、修正较高静态质量率=31.83%、较低延迟率=11.33%；性能上 PPO-B vs RAGA-SR Avg Reward -0.0124、SR -1.44 pp、SLE -0.0174，95% CI 见第 3.3 节；请勿将 correction 直接等同于改进。
6. **PPO-C 双 Critic 与 Actor 行为如何？** Val-Seen success head EV=-0.0162、latency head EV=0.1900；训练报告最后窗口 success/latency EV 分别为 0.1662/0.6674（只读历史训练上下文）；动作归一化熵 0.6003（动作集中度与 Original PPO=0.5549 对照）；推理未使用 value head 选动作。
7. **是否有方法同时提高 SR 并降低成功延迟？** 相对 Original PPO 在 A/B/C 中未发现同时 SR 上升且 L_success 下降的方法；详看各算法 SR/L 差值。 若相对 RAGA-SR/其他固定策略则见第 3 节对应比较。
8. **Pareto 前沿与单指标最优？** 7 策略非支配前沿：Original PPO、Min-Latency、Max-Quality-SR、RAGA-SR；4 PPO 前沿：Original PPO、PPO-A、PPO-B。单指标最优与固定策略单项最优见第 0 节第 8 项。
9. **统计显著性与稳健性如何？** 配对 map-cluster bootstrap 95% CI 见第 3.3 节；共同成功任务子集延迟对比见第 3.4 节；注意每个改进方法只有一个训练 seed（以及基线为历史结果），bootstrap 只量化任务/地图抽样不确定性，不能替代多 seed 方差估计，结论受状态依赖影响，应谨慎外推。
10. **下一阶段最值得做什么？** 见第 0 节第 10 项：优先围绕 Original PPO 的强项做多 seed/独立 Test 验证，并针对 PPO-B 的 prior-residual 机制、PPO-A 的物理支配约束、固定策略的强项设计约束/混合或 Pareto 选择；不建议在单 seed 结果上直接宣称普适优越。

## 6. 资源使用、调度、监控与异常恢复

- 三个算法各自独立流水线（Dev-300 33×300=9900 → C1 锁定 → Val-Seen 3×2498=7494），算法级并行、非任务拆分；分配到 3 张 RTX 5090（实际按空闲显存调度），每个评测进程约 8.1 GB 显存，使用 4 线程 CPU；未干扰/未终止其他用户或历史实验进程。
- ops 启动时间：2026-12-25 19:52:22；ALL_EVAL_DONE：2026-12-26 00:05:37；总运行约 4.62 小时。
- 独立 watchdog 巡检 ops 心跳、进程存活、进度停滞、重复进程、资源与 45 分钟报告；恢复日志行数 19，watchdog 异常记录 3 条。
  - `2026-12-25 21:50:07 WATCHDOG resource_available: waiting=['A'] max_free=15125MiB | action=ops will launch next check`
  - `2026-12-25 21:51:06 A Val-Seen launched pid=826742 gpu=0 ep=6000 attempts=1`
  - `2026-12-25 21:55:39 C C1 selected ep=6000 dev_reward=0.6643749225350697 sha=b287861e60d88069`
  - `2026-12-25 21:57:10 C Val-Seen launched pid=840388 gpu=2 ep=6000 attempts=1`
  - `2026-12-25 22:04:44 B C1 selected ep=1000 dev_reward=0.7322398819103241 sha=e924c384f7d5d6c0`
  - `2026-12-25 22:06:14 B Val-Seen launched pid=858441 gpu=1 ep=1000 attempts=1`
  - `2026-12-25 22:11:10 WATCHDOG autopilot_restart: autopilot heartbeat stale 355s | action=new_autopilot_pid=867958`
  - `2026-12-25 23:30:18 A Val-Seen DONE audit_pass=True`
  - `2026-12-25 23:36:16 WATCHDOG autopilot_restart: autopilot heartbeat stale 352s | action=new_autopilot_pid=1041309`
  - `2026-12-25 23:40:53 C Val-Seen DONE audit_pass=True`
  - `2026-12-26 00:05:37 B Val-Seen DONE audit_pass=True`
  - `2026-12-26 00:05:37 ALL 3 Val-Seen evaluations DONE`
- 恢复策略：从 journal 逐任务重建已完成任务、history SR、RNG 与结果；若 journal 不可恢复则归档并从该 checkpoint 的完整 300 条 Dev-300 或完整 2498 条 Val-Seen 重跑（不静默跳过，不重训）。

## 7. 局限性与解释边界

- 单训练 seed（历史/新实验固定 seed 42）；bootstrap 只覆盖任务/地图抽样不确定性，不覆盖训练种子方差；历史结果复用存在状态依赖与协议一致性前提。
- 质量/延迟/奖励等指标依赖原始冻结专家、预测器、数据顺序与历史 SR 初始化；未做奖励/权重修改。
- 历史 fixed-policy 逐任务日志未保存 selected_mec_counts（UNAVAILABLE），无法计算其动作集中度或完整动作分布；未重跑历史基线重建。
- 历史 Original PPO 的 step-level 物理支配/同专家 regret 诊断仅在 Dev-300 ep6000 有同口径数据，Val-Seen 无同口径数据，不能直接对比 Val-Seen 物理行为。
- 历史 diagnostic LCSR bug 保持冻结未修复；本报告 LCSR@120 使用正式任务均值延迟定义且不用于 C1。

## 8. 交付文件、审计与可复现性

- 可复现脚本：`scripts/abc_common.py`, `abc_eval_worker.py`, `abc_dev300_screen.py`, `abc_c1.py`, `abc_analysis.py`, `abc_plot.py`, `abc_report.py`, `abc_ops.py`, `abc_watchdog.py`, `abc_state.py`, `abc_preflight.py`, `abc_git_push.py`, `abc_finalize.py`, `abc_autopilot.py`。
- 配置：`configs/config.json`；实验 README：`README.md`。
- 审计：`reports/CHECKPOINT_INTEGRITY_AUDIT.md`, `reports/PPO_INFERENCE_CONSISTENCY_AUDIT.md`, `reports/BASELINE_REUSE_AUDIT.md`, `reports/C1_SELECTION_REPORT.md`, `audit/METRICS_CONSISTENCY_AUDIT.md`, `reports/SMOKE_TEST_REPORT.md`。
- 图：`plots/fig1..fig6`（PNG≥300dpi + PDF + `plots/source/*.csv`），清单 `plots/plots_manifest.json`。
- 完整数据表与逐任务日志：见第 0 节第 15 项列表；逐任务 CSV 含 task_id/task_index/algorithm/checkpoint episode+sha/success/termination_reason/navigation_steps/valid_service_steps/cumulative_latency_ms/avg_single_step_latency_ms/episode_reward/reward_success_component/reward_latency_component/history_sr_before/after/selected_mec_counts/selected_expert_counts/no_feasible_mec_count 等字段。
- 完成清单：`K11A_PPO_ABC_CLOSED_LOOP_COMPLETION_MANIFEST.json`。
