# K11A_B128_DDQN_DQN_CLOSED_LOOP_FINAL_REPORT

- 实验：`K11-A-B128-Closed-Loop`（补充闭环测评；目录 `k11a_batch128_ablation/b128_closed_loop`）；branch `exp/citynav-mec-fixed50m-topdown`
- 生成时间：2026-12-29 21:55:38
- 范围：仅对已训练完成的 DDQN-D3-B128 与 Standard-DQN-B128 做统一 Dev-300 C1（3500–6000六点）+ 完整 Val-Seen 2498；不重新训练、不修改DDPG（保持D2-B64）、不修改1500×4实验配置。
- 评价：K10-A reward `R_i=0.1*S_i+0.9*(1-L_i/400)` 原实现；SLE=`SR*(1−0.9*L_succ/400)`并与逐任务 `sum(S_i*R_i)/2498` 独立复核；单seed结果不作统计显著性宣称。

## 一、结论先行：重点问题回答
1. **DDQN改为Batch128后是否有所改善？** B128–B64 闭环差值：ΔAverage Reward=-0.0223，ΔSR=-4.96pp，ΔL=+9.607ms，ΔC=-295.136ms，ΔSLE=-0.0454；训练最后500轮ΔTraining Reward=+0.0034。如实判断：闭环收益与SLE并非同时改善（见差值表逐项）。
2. **DQN改为Batch128后是否有所改善？** B128–B64 闭环差值：ΔAverage Reward=+0.0233，ΔSR=-4.16pp，ΔL=-12.187ms，ΔC=-1110.756ms，ΔSLE=-0.0148；ΔTraining Reward=+0.0141。如实判断：闭环时延/效率指标改善（Latency降低或SLE提升）；SR变化=-4.16pp。
3. **哪种Batch设置更有利于双目标权衡？** 以闭环Average Reward与SLE同时不下降为双目标：DDQN→Batch64；DQN→Batch64（判据仅基于当前闭环实测，非综合平均分）。
4. **当前PPO是否仍然具有最高DRL闭环平均奖励？** 六DRL闭环平均奖励排序：PPO-LR5-Decay(0.6985) > SAC-S3(0.6973) > DDPG-D2-B64(0.6869) > Standard-DQN-B128(0.6573) > DDQN-D3-B128(0.6332) > TD3-T0(0.6082)。答案：是，PPO-LR5-Decay最高。
5. **PPO是否仍然具有最高九策略SLE？** 九策略SLE最高=PPO-LR5-Decay(0.4039)；六DRL中SLE最高=PPO-LR5-Decay（0.4039）；PPO SLE=0.4039。
6. **当前六种DRL训练奖励、闭环奖励及闭环SLE排名：**
   - 训练最后500轮Reward：SAC-S3(0.6755) > PPO-LR5-Decay(0.6736) > DDPG-D2-B64(0.6636) > Standard-DQN-B128(0.6275) > DDQN-D3-B128(0.6267) > TD3-T0(0.5995)
   - 闭环Average Reward：PPO-LR5-Decay(0.6985) > SAC-S3(0.6973) > DDPG-D2-B64(0.6869) > Standard-DQN-B128(0.6573) > DDQN-D3-B128(0.6332) > TD3-T0(0.6082)
   - 闭环SLE：PPO-LR5-Decay(0.4039) > Standard-DQN-B128(0.3630) > DDPG-D2-B64(0.3330) > SAC-S3(0.3317) > DDQN-D3-B128(0.3142) > TD3-T0(0.2816)
7. **是否存在明显动作集中或策略坍塌？** 逐算法闭环节点集中：PPO-LR5-Decay: max_node_share=0.2536, entropy=0.8376；SAC-S3: max_node_share=0.2623, entropy=0.8302；DDQN-D3-B128: max_node_share=0.3222, entropy=0.8217；DDPG-D2-B64: max_node_share=0.3350, entropy=0.7193；Standard-DQN-B128: max_node_share=0.3740, entropy=0.7598；TD3-T0: max_node_share=1.0000, entropy=-0.0000。若 max_node_share 高/熵低则提示集中（具体阈值沿用历史 0.8/0.3 风险提示口径，报告如实列出，不作调参）。
8. **是否支持继续以PPO为主要改进算法？** PPO闭环AvgReward=0.6985、SLE=0.4039、SR=54.12%，在六DRL中AvgReward排名第1、SLE排名第1。基于本次单seed闭环结果：支持继续以PPO作为主要改进算法（在DRL中保持领先/前列）；同时应保留固定策略与低集中度优势作为参照。

## 二、配置/来源核验与C1筛选
- DDQN-D3-B128 / Standard-DQN-B128：均从已完成的独立Batch128实验读取（1000×6原任务/order，fresh Ep0 seed42→6000，batch128，fixed LR1e-3，hidden256-256-256，真实Double DQN / 标准DQN target）；训练最后500轮原始奖励由history重算：DDQN-B128=0.6267411040，DQN-B128=0.6274772616。
- 候选范围严格 3500,4000,4500,5000,5500,6000；仅使用新B128 Dev-300结果，不使用B64/历史fixed1e-4/1500×4 checkpoint替代；C1=max unrounded Dev-300 AvgReward（平局规则：更高SR→更低成功单步时延→更早episode）。

| Algorithm | Batch Size | Candidate Episodes | Selected Episode | Dev-300 AvgReward | Dev-300 SR | L_success(ms) | C_success(ms) | SLE(aux) | Checkpoint SHA256 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| DDQN-D3-B128 | 128 | 3500–6000(6) | 4000 | 0.652821 | 46.67% | 127.930 | 5045.891 | 0.3323 | `2f6b51765b6a11011d509eac…` |
| Standard-DQN-B128 | 128 | 3500–6000(6) | 6000 | 0.675347 | 52.00% | 116.752 | 4986.070 | 0.3834 | `6dbb7958621496ed6a22f392…` |

完整12组候选记录：`reports/c1_selected_and_candidates.csv`（每条含300任务、SHA、AvgReward/SR/L/C/SLE、Rank、Selected、Audit）。

## 三、B64 vs B128 闭环效果对比（2498 Val-Seen）
| Algorithm | Batch Size | C1 Selected | Dev-300 AvgReward | Training Reward last500 | Val-Seen AvgReward | Val-Seen SR(%) | L_success(ms) | C_success(ms) | SLE | Max Node Share | Action Entropy |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DDQN-D3-B64 | 64 | Ep4500 | 0.669964 | 0.623365 | 0.655475 | 50.0801 | 125.305 | 6241.617 | 0.359607 | 0.2764 | 0.7493 |
| DDQN-D3-B128 | 128 | Ep4000 | 0.652821 | 0.626741 | 0.633172 | 45.1161 | 134.912 | 5946.482 | 0.314210 | 0.3222 | 0.8217 |
| Standard-DQN-B64 | 64 | Ep6000 | 0.641867 | 0.613396 | 0.634001 | 54.8038 | 138.041 | 7113.325 | 0.377822 | 0.7117 | 0.4868 |
| Standard-DQN-B128 | 128 | Ep6000 | 0.675347 | 0.627477 | 0.657274 | 50.6405 | 125.854 | 6002.570 | 0.363005 | 0.3740 | 0.7598 |

| Algorithm | ΔTraining Reward | ΔAverage Reward | ΔSR (pp) | ΔSuccessful Single-step Latency (ms) | ΔSuccessful Cumulative Latency (ms) | ΔSLE |
|---|---:|---:|---:|---:|---:|---:|
| DDQN | +0.003377 | -0.022303 | -4.964 | +9.607 | -295.136 | -0.045397 |
| DQN | +0.014081 | +0.023273 | -4.163 | -12.187 | -1110.756 | -0.014816 |

B64参考结果从原正式CSV+逐任务数据读取并独立复算一致（DDQN-B64 Ep4500、DQN-B64 Ep6000）；全部对比结果保留，不按排名删除。

## 四、正式九策略闭环汇总（六DRL + 三固定策略；历史九策略版本保留不覆盖）
| Rank(AvgReward) | Strategy | Group | Checkpoint Ep | n_tasks | Average Reward | SLE | SR (%) | L_success(ms) | C_success(ms) | Max Node Share | Action Entropy |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | PPO-LR5-Decay | DRL | 5500 | 2498.0 | 0.698502 | 0.403863 | 54.1233 | 112.804 | 5710.219 | 0.2536 | 0.8376 |
| 4 | SAC-S3 | DRL | 4000 | 2498.0 | 0.697345 | 0.331688 | 43.6749 | 106.912 | 4305.602 | 0.2623 | 0.8302 |
| 7 | DDQN-D3-B128 | DRL | 4000 | 2498.0 | 0.633172 | 0.314210 | 45.1161 | 134.912 | 5946.482 | 0.3222 | 0.8217 |
| 5 | DDPG-D2-B64 | DRL | 6000 | 2498.0 | 0.686859 | 0.333015 | 45.0761 | 116.096 | 4864.568 | 0.3350 | 0.7193 |
| 6 | Standard-DQN-B128 | DRL | 6000 | 2498.0 | 0.657274 | 0.363005 | 50.6405 | 125.854 | 6002.570 | 0.3740 | 0.7598 |
| 8 | TD3-T0 | DRL | 3500 | 2498.0 | 0.608187 | 0.281636 | 41.7934 | 144.944 | 6103.170 | 1.0000 | -0.0000 |
| 1 | Min-Latency | FIXED |  | 2498.0 | 0.745031 | 0.383583 | 48.2386 | 91.031 | 4265.802 | — | — |
| 9 | Max-Quality-SR | FIXED |  | 2498.0 | 0.567215 | 0.357556 | 58.3267 | 171.990 | 8887.207 | — | — |
| 2 | RAGA-SR | FIXED |  | 2498.0 | 0.744879 | 0.389910 | 49.0392 | 91.068 | 4256.592 | — | — |

- 六DRL为 PPO-LR5-Decay、SAC-S3、DDQN-D3-B128、DDPG-D2-B64、Standard-DQN-B128、TD3-T0；固定策略为 Min-Latency、Max-Quality-SR、RAGA-SR；DDPG仍为D2-B64；未混入1500×4结果。
- 指标口径：AvgReward=sum(R_i)/2498（含失败任务，不置零/不替换为SLE）；SR=N_success/2498；L_success=成功任务单步时延均值（仅成功任务）；C_success=成功任务累积时延均值；SLE=SR*(1-0.9*L/400)，并与逐任务 sum(S_i*R_i)/2498 复核一致。

## 五、图表与源数据
- Figure1: `fig1_dev300_c1_candidates_b64_vs_b128.png` / `fig1_dev300_c1_candidates_b64_vs_b128.pdf`；源数据 `fig1_c1_candidates_source.csv`；脚本 `fig1_dev300_c1_candidates_b64_vs_b128_source.py`
- Figure2: `fig2_batch_adjustment_closed_loop_effect.png` / `fig2_batch_adjustment_closed_loop_effect.pdf`；源数据 `fig2_batch_adjustment_closed_loop_source.csv`；脚本 `fig2_batch_adjustment_closed_loop_effect_source.py`
- Figure3: `fig3_formal_six_training_convergence_m200.png` / `fig3_formal_six_training_convergence_m200.pdf`；源数据 `fig3_formal_six_training_m200_source.csv`；脚本 `fig3_formal_six_training_convergence_m200_source.py`
- Figure4: `fig4_nine_strategy_closed_loop_combined.png` / `fig4_nine_strategy_closed_loop_combined.pdf`；源数据 `fig4_fig5_nine_strategy_closed_loop_source.csv`；脚本 `fig4_nine_strategy_closed_loop_combined_source.py`
- Figure4_left: `fig4_nine_strategy_closed_loop_{side}.png` / `fig4_nine_strategy_closed_loop_{side}.pdf`；源数据 `fig4_fig5_nine_strategy_closed_loop_source.csv`；脚本 `fig4_nine_strategy_closed_loop_{side}_source.py`
- Figure4_right: `fig4_nine_strategy_closed_loop_{side}.png` / `fig4_nine_strategy_closed_loop_{side}.pdf`；源数据 `fig4_fig5_nine_strategy_closed_loop_source.csv`；脚本 `fig4_nine_strategy_closed_loop_{side}_source.py`
- Figure5: `fig5_nine_strategy_four_metrics_horizontal.png` / `fig5_nine_strategy_four_metrics_horizontal.pdf`；源数据 `fig4_fig5_nine_strategy_closed_loop_source.csv`；脚本 `fig5_nine_strategy_four_metrics_horizontal_source.py`

## 六、验收清单（详见 `audit/CLOSED_LOOP_ACCEPTANCE_CHECKLIST.md`）
- [PASS] DDQN-B128实际配置核验通过（1000×6、6000 ep、batch128、fixed LR1e-3、hidden3×256、true Double DQN）
- [PASS] DQN-B128实际配置核验通过（1000×6、6000 ep、batch128、fixed LR1e-3、hidden3×256、Standard DQN target）
- [PASS] DDPG仍使用D2-B64（未替换为B128）
- [PASS] 未重复训练已完成的算法
- [PASS] 两算法共12组Dev-300完整记录且每组均为300条任务
- [PASS] C1候选范围严格为3500,4000,4500,5000,5500,6000六个指定点
- [PASS] 两算法均按Dev-300未四舍五入平均奖励选择checkpoint（SLE/SR仅用于平局规则且未用于主选择）
- [PASS] DDQN-B128完成2498条Val-Seen（无分片、无重复遗漏、audit_pass）
- [PASS] DQN-B128完成2498条Val-Seen（无分片、无重复遗漏、audit_pass）
- [PASS] 全部指标可从逐任务记录独立复算（B128 per-task重算与metrics一致；B64 per-task/CSV核验一致）
- [PASS] SLE两种计算方式一致（SR*(1-0.9*L/400) 与 per-task sum(S_i*R_i)/2498，误差≤1e-7）
- [PASS] 完成B64与B128闭环效果对比（ΔTrainingReward/ΔAvgReward/ΔSR/ΔL/ΔC/ΔSLE）
- [PASS] 完成正式六DRL+三固定策略九策略汇总（独立新汇总，未覆盖历史版本）
- [PASS] 所有图表（Figure1–5及Figure4左右单独高清图）及复现代码完整
- [PASS] 最终报告已生成
- [PENDING/FAIL] GitHub推送及远端验证成功（Stage1/2/3）
- [PASS] 未影响1500×4正常训练（未暂停/未修改配置，1500×4进程继续运行或按原计划完成）

## 七、限制与说明
- 单seed（42）结果；不宣称统计显著性；不修改奖励公式/测评协议/候选范围/窗口。
- 仅新增DDQN-B128/DQN-B128闭环；DDPG保持D2-B64；PPO/SAC/TD3与固定策略复用已审计历史结果；未执行Val-Unseen/Test；未暂停或修改1500×4训练配置。
- 过程透明：DDQN/DQN B128训练阶段的全部日志、checkpoint SHA、runtime batch128/LR校验见Batch128独立报告；闭环原始journal/per-task/audit保存在本地 `val_seen/`、`dev300/` 及server `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/b128_closed_loop/`。
