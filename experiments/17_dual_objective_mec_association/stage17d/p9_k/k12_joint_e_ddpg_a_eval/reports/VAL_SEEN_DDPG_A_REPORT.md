# K12-Joint-E-DDPG-A-Eval Val-Seen 完整闭环测试报告 — DDPG-A

- 生成时间：2027-01-01 12:58:14（北京时间）
- 运行状态：Val-Seen 已完成；进度：2498/2498 任务（100%）；当前阶段：Stage2 DDPG-A Val-Seen 分析完成；后续 ETA：DDPG专项/七算法对比/图/最终报告。
- 唯一 C1 入选 checkpoint：Ep5000（SHA256 `61e27ea9c817713fff0f8289113f9b71aa1239ddf910e78d0d52c41bb0126535`；来源 `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDPG-A/stage_5000.pt`）
- 单进程、不分片完成；任务集与顺序严格复用 Val-Seen manifest（SHA256 `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`，2498 唯一任务，ID/顺序校验通过）。
- 确定性部署：Actor 仅在可行 MEC 中 argmax masked-softmax；只取被选 MEC 自身 raw_u_p/raw_u_b 并用其自身条件下界映射；deploy_epsilon=0、无探索噪声、无梯度、无Replay、不用Target网络。

## 官方核心指标（K12-Joint-D 同口径）

| 指标 | 数值 |
|---|---:|
| Average Reward（2498任务实际episode reward均值） | 0.7985423353 |
| SR | 51.561249% (1288/2498) |
| 成功任务平均单步时延（等权） | 67.856127 ms |
| 成功任务平均累积时延 | 3260.756243 ms |
| SLE = SR*(1-0.9*L/400) | 0.4368906904 |
| 独立逐任务 SLE=(1/N)ΣS_i(1-0.9L_i/400) | 0.4368906904（公式误差 0.000e+00） |
| 服务步加权成功时延（补充，非官方） | 69.447933 ms |
| 成功/失败任务数 | 1288 / 1210 |

- 导航步数：均值 75.5985，中位 61.0，P90 194.0；成功均值 47.6755，失败均值 105.3215
- 有效MEC服务次数：总 188845，均值 75.5985，中位 61.0，零服务任务 0
- 终止原因分布：`{"success": 1288, "premature_stop": 123, "out_of_bounds": 847, "step_cap": 240}`

## 时延分量

| 口径 | 通信上行(ms) | MEC推理(ms) | UAV编码(ms) | 服务总时延(ms) | 上行速率(bps) |
|---|---:|---:|---:|---:|---:|
| 任务等权(all) | 55.745735 | 4.594278 | 7.664743 | 68.008406 | 89761557.443 |
| 任务等权(success) | 55.289905 | 4.897830 | 7.664743 | 67.856127 | 90505737.775 |
| 服务步加权(all) | 57.174958 | 4.604583 | 7.664743 | 69.447933 | 87663664.899 |

## 资源利用（任务等权官方口径 + 服务步加权补充 + 步级精确分布）

| 口径 | Mean P(W) | Mean B(MHz) | P10/P50/P90/P95 P(W) | P10/P50/P90/P95 B(MHz) | PowerSat95 | BwSat95 | JointSat95 | JointExactMax | 上行时延(ms) |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| 任务等权(all) | 0.194058 | 9.598040 | 0.1827/0.2000/0.2000/0.2000 | 8.6434/9.9849/10.0000/10.0000 | 92.2224% | 85.4076% | 77.8455% | 38.7345% | 55.745735 |
| 服务步加权补充 | 0.194153 | 9.659914 | — | — | 92.1539% | 87.4040% | 79.7209% | 42.7017% | 57.174958 |
| 步级精确(服务步 188845) | 0.194153 | 9.659914 | 0.1963/0.2000/0.2000/0.2000 | 9.0527/10.0000/10.0000/10.0000 | 92.1539% | 87.4040% | 79.7209% | 42.7017% | 57.174958 |

- 步级 P/B Sat90/95/99：P 93.6085%/92.1539%/88.4620%；B 90.2396%/87.4040%/81.0162%；Joint 83.8741%/79.7209%/70.9042%
- MEC节点选择（步级）：`{"0": 0, "1": 0, "2": 0, "3": 22799, "4": 0, "5": 40147, "6": 50674, "7": 30960, "8": 44265, "9": 0}`；Top1=26.8336%，Top3=71.5327%，熵(H/Hmax)=1.5739/0.6835，HHI=0.2136
- 专家选择（步级）：`{"medium": 50674, "tm": 67064, "ts": 30960, "small": 40147}`

## DDPG-A 候选MEC条件资源分配诊断（自然闭环只读记录）

- 服务决策步 188845；可行候选均值 9.961；候选功率跨节点 std/range 均值 0.031086 W / 0.082988 W；带宽 std/range 均值 0.448194 MHz / 1.331391 MHz。
- 资源输出随候选MEC变化步比例：100.0000%（188845/188845）；选中MEC为最大功率节点比例 37.2390%，为最大带宽节点比例 40.2372%（说明关联与资源并非简单独立取最大）。
- 候选资源非法计数 0；执行资源与所选节点原始输出不一致计数 0。
- 决策概率均值 0.9037；Top1-Top2 概率间隔均值 0.8193；逐节点候选资源特征见 `data/val_seen_ddpg_a_candidate_diagnostics.json` 与 Figure10。

## UAV 能耗（任务等权）

| 子集 | 平均总能耗(J) | 最大总能耗(J) | 成功均值(J) | 失败均值(J) | TX(J) | 编码(J) | 悬停(J) | 服务(J) | 运动(J) | 前进(J) | 转向(J) | TX占比 | 运动占比 | 最低剩余(J) | 平均/最大电池使用 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| all | 20223.9630 | 55335.4647 | 12516.2066 | 28428.5830 | 0.830546 | 8.6916 | 884.5991 | 894.1255 | 19329.8375 | 18661.2060 | 668.6315 | 0.0041% | 95.5789% | 304664.54 | 5.6178% / 15.3710% |
| success | 12516.2066 | 50615.1034 | 12516.2066 | 0.0000 | 0.512038 | 5.4813 | 549.4048 | 555.4008 | 11960.8058 | 11431.1350 | 529.6708 | 0.0041% | 95.5625% | 309384.90 | 3.4767% / 14.0598% |
| failure | 28428.5830 | 55335.4647 | 0.0000 | 28428.5830 | 1.169586 | 12.1089 | 1241.4010 | 1254.6853 | 27173.8977 | 26357.3478 | 816.5499 | 0.0041% | 95.5865% | 304664.54 | 7.8968% / 15.3710% |

## 约束检查（真实计数）

| 约束项 | 计数 |
|---|---:|
| power_oob_steps_step_level | 0 |
| bandwidth_oob_steps_step_level | 0 |
| power_bandwidth_oob_steps_task_sum | 0 |
| invalid_mec_action_count | 0 |
| projection_flag_steps | 11654 |
| resource_constraint_active_steps | 18867 |
| candidate_energy_infeasible_events | 0 |
| candidate_deadline_infeasible_events | 0 |
| energy_budget_violation_count | 0 |
| energy_budget_violation_tasks | 0 |
| energy_related_failure_tasks | 0 |
| deadline_violation_count | 0 |
| no_feasible_mec_count_task_sum | 0 |
| step_deadline_invalid | 0 |
| step_energy_invalid | 0 |
| step_coverage_invalid | 0 |
| step_level_projection | 11654 |
| step_level_resource_constraint_active | 18867 |
| candidate_resource_illegal_steps | 0 |
| resource_index_mismatch_steps | 0 |

- 能耗恒等式 E_initial(360000J)=E_consumed+E_remaining 最大误差 2.503e-09 J；service+motion=totals 恒等通过；奖励恒等式最大误差 3.331e-16；SLE独立复核误差 0.000e+00。
- 任务级结果：`val_seen/journal.jsonl`、`val_seen/task_results.csv`、`val_seen/evaluation_audit.json`；步级日志服务器路径：`/data/citynav_mec/runs/p9_k/k12_joint_e_ddpg_a_eval/val_seen/ddpg_a/ep5000/steps.jsonl.gz`。
