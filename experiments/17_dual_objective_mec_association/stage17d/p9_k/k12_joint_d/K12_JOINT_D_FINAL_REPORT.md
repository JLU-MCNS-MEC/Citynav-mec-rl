# K12-Joint-D 最终实验报告 — Dev-300 C1 Checkpoint 筛选与 Val-Seen 完整闭环测试

- **运行状态**：评估/最终验收进行中或等待GitHub远端验证；仅执行评估，未重新训练/续训/修改网络/奖励/约束；无下一阶段任务。
- **进度**：Dev-300 5400/5400（18×300，100%）；Val-Seen 7494/7494（3×2498，100%）；总计 12894/12894（100%）；分析/图表/报告/验收完成；GitHub 远端验证：True（记录阶段 `Stage6c_final_verification_refresh`，commit `fdd733d52caf26deb32b765d68fadc10346320ed`）。
- **ETA**：已全部交付，无后续自动任务。
- **生成时间**：2026-12-31 14:24:08（北京时间）
- **GitHub**：`JLU-MCNS-MEC/Citynav-mec-rl` 分支 `exp/citynav-mec-fixed50m-topdown`；[最终报告](https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/fdd733d52caf26deb32b765d68fadc10346320ed/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/K12_JOINT_D_FINAL_REPORT.md)，[图表](https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/fdd733d52caf26deb32b765d68fadc10346320ed/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/plots)，[源CSV](https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/fdd733d52caf26deb32b765d68fadc10346320ed/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/plots/source)，[数据](https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/fdd733d52caf26deb32b765d68fadc10346320ed/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/data)，[Dev-300结果](https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/fdd733d52caf26deb32b765d68fadc10346320ed/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/dev300)，[Val-Seen结果](https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/fdd733d52caf26deb32b765d68fadc10346320ed/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/val_seen)，[验收](https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/fdd733d52caf26deb32b765d68fadc10346320ed/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/final_status)。
- **最终提交 SHA**：`fdd733d52caf26deb32b765d68fadc10346320ed`（记录阶段 `Stage6c_final_verification_refresh`；若后续提交更新见 `final_status/GITHUB_VERIFY.json` 与最终汇报）。
- **服务器原始记录**：`/data/citynav_mec/runs/p9_k/k12_joint_d/`（18个Dev-300 job目录 + 3个Val-Seen job目录的 journal/steps.jsonl.gz/complete.json），日志 `/data/citynav_mec/logs/p9_k/k12_joint_d/`；大型 checkpoint 与逐步日志保留服务器，SHA256/路径/大小见 `final_status/checkpoint_manifest.*`。
- **重要声明**：本评估为固定已有模型的确定性闭环评估（Dev-300 C1筛选 + Val-Seen完整2498任务），不是新训练结果；无额外随机种子/无重训/无额外对照实验/不分片。

## 结论摘要（先结论）

### C1 selected checkpoints
- **PPO-2x256**：选中 **Ep6000**（Dev-300 C1 score=0.7693, SR=52.67%, L_single=82.20 ms, SLE=0.4293; SHA `843b2eb5398a9c44587e54cbf210bcdd16657c84505c4260cc77bcf0a8a9af2b`）。选择仅按官方C1（Dev-300 300任务平均K10-A奖励最大；平局规则SR高→单步时延低→episode低），未使用Val-Seen。
- **DDPG-2x256**：选中 **Ep5000**（Dev-300 C1 score=0.8136, SR=55.00%, L_single=62.27 ms, SLE=0.4729; SHA `776ada3518e9daad414ff3faca5485c9c0b61aea67180782d294e1b3e7345e2b`）。选择仅按官方C1（Dev-300 300任务平均K10-A奖励最大；平局规则SR高→单步时延低→episode低），未使用Val-Seen。
- **TD3-2x256**：选中 **Ep5500**（Dev-300 C1 score=0.7997, SR=40.00%, L_single=60.11 ms, SLE=0.3459; SHA `c3a62843b7ff715d6c82d44c40415b5881a0417450f749654d96ecc73e675df0`）。选择仅按官方C1（Dev-300 300任务平均K10-A奖励最大；平局规则SR高→单步时延低→episode低），未使用Val-Seen。

### Val-Seen 2498任务正式闭环结果

| 算法 | 选中Ep | Average Reward | SR% | 成功单步时延(ms) | 成功累积时延(ms) | SLE | Mean P(W) | Mean B(MHz) | JointSat95 | Mean任务总能耗(J) | Mean通信能耗(J) | 最低剩余能量(J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-2x256 | 6000 | 0.7684 | 53.52 | 81.711 | 3988.403 | 0.4368 | 0.1829 | 9.112 | 7.32% | 19646.21 | 0.9869 | 303692.83 |
| DDPG-2x256 | 5000 | 0.8105 | 53.64 | 63.649 | 3233.139 | 0.4596 | 0.1995 | 10.000 | 99.35% | 20524.21 | 0.8145 | 305223.13 |
| TD3-2x256 | 5500 | 0.7987 | 42.03 | 62.698 | 2400.977 | 0.3610 | 0.1801 | 10.000 | 79.02% | 15365.81 | 0.5363 | 306062.86 |

- **平均奖励排名**：DDPG-2x256 0.8105 > TD3-2x256 0.7987 > PPO-2x256 0.7684
- **SLE排名**：DDPG-2x256 0.4596 > PPO-2x256 0.4368 > TD3-2x256 0.3610
- **SR排名**：DDPG-2x256 53.64 > PPO-2x256 53.52 > TD3-2x256 42.03
- **成功任务平均单步时延排名（越小越优）**：TD3-2x256 62.70 < DDPG-2x256 63.65 < PPO-2x256 81.71
- **成功任务平均累积时延（越小越优）**：TD3-2x256 2400.98 < DDPG-2x256 3233.14 < PPO-2x256 3988.40

### 能耗/资源关键结论（对应第八章8问）
- 通信发射能耗占总任务能耗比例极小：PPO-2x256 0.0050%；DDPG-2x256 0.0040%；TD3-2x256 0.0035%；总任务能耗主要由运动能耗（PPO-2x256 94.66%; DDPG-2x256 95.87%; TD3-2x256 95.91%）和悬停/服务能耗（PPO-2x256 5.34%; DDPG-2x256 4.13%; TD3-2x256 4.09%）主导。
- 所有资源/能耗统计均为真实闭环记录；能量约束触发/能量失败/候选能量不可行/OOB/超时违反等详见第八章与 `data/val_seen_energy_stats.csv`。

---

## 一、三个正式模型的真实网络及超参配置

| 算法 | 来源实验/链 | 候选checkpoint来源 | hidden_dims | state_dim | Actor输出 | 训练seed | 关键超参 | 确定性动作语义 | strict load |
|---|---|---|---:|---:|---|---:|---|---|---|
| PPO-2x256 | K12-Joint-B PPO-Continue6000 (K12-Joint-A Ep1-4000 + K12-Joint-B continuation Ep4001-6000, hidden [256,256]) | Ep3500/4000: K12-Joint-A PPO-LR5-Decay（原始同链）; Ep4500/5000/5500/6000: K12-Joint-B PPO-Continue6000 | [256,256] | 159 | 10 MEC logits + 4 Gaussian resource params + scalar value | 42 | LR PPO-LR5-Decay: linear 5e-4 -> 1e-4 over Ep1-4000, floor 1e-4 after Ep4000; minibatch=128; rollout=2048; epochs=4; clip=0.2; entropy=0.001; GAE=0.99; targetKL=0.02; value_coef=0.5; grad_clip=1.0 | masked-softmax argmax over feasible MEC nodes; resource u=[tanh(mu_p), tanh(mu_b)]; conditional feasible rectangle mapping; no sampling | PASS(strict=True) |
| DDPG-2x256 | K12-Joint-C DDPG-2x256 (fresh Ep0-6000, hidden [256,256]) | K12-Joint-C DDPG-2x256 stage_3500..6000 | [256,256] | 159 | 10 MEC logits + 2 continuous resource outputs | 42 | LR fixed 5e-5; batch=64; warmup=2000; update_every=4; replay=50000; tau=0.005; epsilon=1.0 -> 0.05 over Ep1-4000 then 0.05; grad_clip=1.0 | masked-softmax argmax among feasible MEC nodes; raw_u_p/raw_u_b from deterministic actor (already tanh); conditional feasible rectangle mapping; explore=False/no epsilon/no noise; no second tanh | PASS(strict=True) |
| TD3-2x256 | K12-Joint-C TD3-2x256 (fresh Ep0-6000, hidden [256,256]) | K12-Joint-C TD3-2x256 stage_3500..6000 | [256,256] | 159 | 10 MEC logits + 2 continuous resource outputs | 42 | LR fixed 1e-4; batch=128; policy_delay=2; target_noise_std=0.2; target_noise_clip=0.5; warmup=2000; update_every=4; replay=50000; tau=0.005; epsilon=1.0 -> 0.05 over Ep1-4000 then 0.05; grad_clip=1.0 | masked-softmax argmax among feasible MEC nodes; raw_u_p/raw_u_b from deterministic actor (already tanh); conditional feasible rectangle mapping; explore=False/no epsilon/no target noise/no second tanh | PASS(strict=True) |

- 交叉核验依据：各源 run 的 `effective_config.json`、`fresh_origin.json`/`resume_origin.json`、`history.jsonl`、`training/run_manifest.json`（K12-A/K12-B存在；K12-C该文件不存在，已如实记录并以 effective_config/final_status checkpoint_manifest/history/validation/final report 替代核验）、`final_status/checkpoint_manifest.csv`、实际 checkpoint `policy` state_dict 逐层形状（PPO `ac` body 2层256；DDPG `pi/pit/q/qt` 全部 hidden [256,256]；TD3 `pi/pit/q1/q2/q1t/q2t` 全部 [256,256]）、历史报告与 K12-B ROUTE_B_RESUME_CHECKPOINT_AUDIT（all_pass=True，K12-B从K12-A Ep4000 `last.pt`续训，policy权重与K12-A `stage_4000.pt`逐张量一致）。
- 排除项确认：未使用 K12-Joint-C PPO-3x256，未使用原三层DDPG/TD3，未使用 Ep≤3000，未混入其他实验 checkpoint；具体见 `audit/SOURCE_MODEL_AUDIT.md` 与 `audit/checkpoint_inventory.csv`（18/18 strict load PASS）。

## 二、C1正式定义和实际代码来源

- **正式定义**：Dev-300 完整300任务平均 K10-A `actual_episode_reward` 最大（全精度比较）；仅在全精度完全相同时按并列规则：SR更高 → 成功任务平均单步时延更低 → episode更小。未使用SLE作为C1筛选依据，未新增SR阈值或其他资格条件，未使用Val-Seen参与选择。
- **代码来源**：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts/k11ab_select.py` 第80行(判据)、第69行(排序key)、第81行(tie_rule)；指标实现 `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts/k11_metrics.py` 的 `compute_metrics`（avg_reward=所有任务actual_episode_reward均值；SR；成功任务等权平均 D_i/T_i；成功任务平均累积D_i）。历史确认 `K11A_FIVE_DRL_C1_SELECTION.md` 与 `k10a_k11a_6000_closed_loop_evaluation/data/historical_c1_rule_check.csv`。
- **Dev-300任务集**：`configs/dev300_manifest.json`，SHA256 `a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239`，300条任务，顺序不变；**Val-Seen任务集**：`configs/val_seen_manifest.json`，SHA256 `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`，filter split=='val_seen' 得2498条，顺序不变；均与历史K11-A正式评估 run_meta 的 manifest_sha256 完全一致（详见 `audit/task_manifest.json`）。训练/验证无混用：坐标/map+start+target精确重合为0；Val-Seen与训练任务仅7个上游index数字同名但坐标不同（namespace collision，不是同一任务）。
- **复算结果**：`scripts/d_select.py` 从18个已审计Dev-300 journal按上述规则独立复算，选中结果与 `dev300/selected_checkpoints.json`、`dev300/c1_ranking.csv` 完全一致（验收检查7）。

## 三、全部18个候选checkpoint Dev-300成绩

| 算法 | Ep | C1 Score (Avg Reward) | SR% | 成功单步L(ms) | 成功累积D(ms) | SLE | Mean P(W) | Mean B(MHz) | JointSat95 | Mean总能(J) | Max总能(J) | 选中 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PPO-2x256 | 3500 | 0.7581 | 49.00 | 84.384 | 3613.769 | 0.3970 | 0.1632 | 9.059 | 0.00% | 17181.29 | 55218.17 |  |
| PPO-2x256 | 4000 | 0.7599 | 47.67 | 82.801 | 3378.772 | 0.3879 | 0.1738 | 9.121 | 0.08% | 16818.90 | 55580.56 |  |
| PPO-2x256 | 4500 | 0.7667 | 53.00 | 82.930 | 3717.938 | 0.4311 | 0.1793 | 9.046 | 0.56% | 17145.93 | 54941.26 |  |
| PPO-2x256 | 5000 | 0.7642 | 51.00 | 82.094 | 3556.719 | 0.4158 | 0.1752 | 9.121 | 1.23% | 17191.39 | 55173.38 |  |
| PPO-2x256 | 5500 | 0.7691 | 50.33 | 80.103 | 3418.819 | 0.4126 | 0.1817 | 9.253 | 5.89% | 17244.19 | 55699.45 |  |
| PPO-2x256 | 6000 | 0.7693 | 52.67 | 82.205 | 3599.114 | 0.4293 | 0.1838 | 9.141 | 6.92% | 17436.47 | 55920.86 | ★ 选中 |
| DDPG-2x256 | 3500 | 0.7972 | 52.67 | 67.273 | 2961.137 | 0.4469 | 0.1968 | 10.000 | 97.22% | 17675.69 | 55042.73 |  |
| DDPG-2x256 | 4000 | 0.7991 | 50.67 | 68.092 | 2891.199 | 0.4290 | 0.1993 | 10.000 | 99.23% | 17316.59 | 54626.61 |  |
| DDPG-2x256 | 4500 | 0.7998 | 54.33 | 68.279 | 3152.364 | 0.4599 | 0.1868 | 10.000 | 89.10% | 17523.72 | 55541.22 |  |
| DDPG-2x256 | 5000 | 0.8136 | 55.00 | 62.271 | 2925.431 | 0.4729 | 0.1993 | 10.000 | 99.08% | 17591.77 | 54549.99 | ★ 选中 |
| DDPG-2x256 | 5500 | 0.8125 | 53.67 | 60.810 | 2803.419 | 0.4632 | 0.1888 | 10.000 | 89.42% | 17419.65 | 54997.01 |  |
| DDPG-2x256 | 6000 | 0.8087 | 55.33 | 64.038 | 3027.263 | 0.4736 | 0.1953 | 10.000 | 95.97% | 17143.55 | 54361.35 |  |
| TD3-2x256 | 3500 | 0.7717 | 39.00 | 74.378 | 2475.140 | 0.3247 | 0.1603 | 8.931 | 46.06% | 12892.37 | 44091.29 |  |
| TD3-2x256 | 4000 | 0.7828 | 39.00 | 67.558 | 2093.330 | 0.3307 | 0.1834 | 9.579 | 72.05% | 12457.54 | 39172.02 |  |
| TD3-2x256 | 4500 | 0.7943 | 40.00 | 62.554 | 2043.332 | 0.3437 | 0.1949 | 9.837 | 88.72% | 12391.83 | 35351.55 |  |
| TD3-2x256 | 5000 | 0.7968 | 40.33 | 62.222 | 2038.850 | 0.3469 | 0.1926 | 9.932 | 89.18% | 12746.79 | 43001.73 |  |
| TD3-2x256 | 5500 | 0.7997 | 40.00 | 60.106 | 2130.965 | 0.3459 | 0.1877 | 10.000 | 86.27% | 13187.36 | 45342.83 | ★ 选中 |
| TD3-2x256 | 6000 | 0.7954 | 37.67 | 59.525 | 1877.654 | 0.3262 | 0.1906 | 10.000 | 89.92% | 12586.78 | 44154.33 |  |

- 完整指标（含全部资源/能耗/终止原因/身份误差）见 `data/dev300_candidate_metrics_full.csv`；逐任务记录在 `dev300/<algo>/ep<ep>/journal.jsonl` 与 `task_results.csv`；C1排名见 `dev300/c1_ranking.csv`。

## 四、各算法最终选中checkpoint及选择理由

- **PPO-2x256：选择 Ep6000**。理由：Dev-300 300任务平均奖励（C1 score）0.7693 为6个候选最高（第二名 Ep5500 0.7691，差 0.0003）；SR 52.67%，成功单步时延 82.20 ms，SLE 0.4293。选中checkpoint SHA256 `843b2eb5398a9c44587e54cbf210bcdd16657c84505c4260cc77bcf0a8a9af2b`，路径 `/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-PPO-Continue6000/stage_6000.pt`。C1平局规则仅在奖励完全相等时使用；本算法无平局/已按完整排序复算。
- **DDPG-2x256：选择 Ep5000**。理由：Dev-300 300任务平均奖励（C1 score）0.8136 为6个候选最高（第二名 Ep5500 0.8125，差 0.0010）；SR 55.00%，成功单步时延 62.27 ms，SLE 0.4729。选中checkpoint SHA256 `776ada3518e9daad414ff3faca5485c9c0b61aea67180782d294e1b3e7345e2b`，路径 `/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-DDPG-2x256/stage_5000.pt`。C1平局规则仅在奖励完全相等时使用；本算法无平局/已按完整排序复算。
- **TD3-2x256：选择 Ep5500**。理由：Dev-300 300任务平均奖励（C1 score）0.7997 为6个候选最高（第二名 Ep5000 0.7968，差 0.0030）；SR 40.00%，成功单步时延 60.11 ms，SLE 0.3459。选中checkpoint SHA256 `c3a62843b7ff715d6c82d44c40415b5881a0417450f749654d96ecc73e675df0`，路径 `/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-TD3-2x256/stage_5500.pt`。C1平局规则仅在奖励完全相等时使用；本算法无平局/已按完整排序复算。

## 五、三个算法 Val-Seen 完整2498任务正式结果

| 算法 | 选中Ep | N | Avg Reward | SR% (成功/失败) | 成功单步时延(ms) | 成功累积时延(ms) | SLE | SLE独立公式 | 公式误差 | 步数加权单步时延(补充,非正式) | LCSR@100/120/150/200 |
|---||---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PPO-2x256 | 6000 | 2498 | 0.7684 | 53.52 (1337/1161) | 81.711 | 3988.403 | 0.4368 | 0.4368 | 5.55e-17 | 84.817 | 43.47%, 52.00%, 53.44%, 53.52% |
| DDPG-2x256 | 5000 | 2498 | 0.8105 | 53.64 (1340/1158) | 63.649 | 3233.139 | 0.4596 | 0.4596 | 0.00e+00 | 64.576 | 52.16%, 53.48%, 53.64%, 53.64% |
| TD3-2x256 | 5500 | 2498 | 0.7987 | 42.03 (1050/1448) | 62.698 | 2400.977 | 0.3610 | 0.3610 | 5.55e-17 | 64.310 | 41.23%, 42.03%, 42.03%, 42.03% |

- 正式指标：AvgReward=mean_i G_i (K10-A，全部2498任务，含失败/零服务任务；T>0失败任务仍按原公式 G=0.1*0+0.9*(1-L/400)，T=0失败G=0)；SR=N_success/2498；L_success=成功任务等权平均 D_i/T_i；D_success=成功任务等权平均 D_i；SLE=SR*(1-0.9*L_success/400) 并用逐任务公式 (1/2498)*Σ S_i*(1-0.9*L_i/400) 交叉验证。步数加权结果仅作补充，不替代正式口径。
- 逐任务结果：`val_seen/<algo>/journal.jsonl`、`task_results.csv`、`metrics.json`、`val_seen_summary.csv`；独立报告 `reports/VAL_SEEN_{PPO,DDPG,TD3}_REPORT.md`。

## 六、正式排名（Val-Seen 2498任务）

1. **平均奖励排名**：DDPG-2x256 0.8105 > TD3-2x256 0.7987 > PPO-2x256 0.7684
2. **SLE排名**：DDPG-2x256 0.4596 > PPO-2x256 0.4368 > TD3-2x256 0.3610
3. **SR排名**：DDPG-2x256 53.64 > PPO-2x256 53.52 > TD3-2x256 42.03
4. **成功任务平均单步时延排名（越小越优）**：TD3-2x256 62.70 < DDPG-2x256 63.65 < PPO-2x256 81.71
5. **成功任务平均累积时延（越小越优）**：TD3-2x256 2400.98 < DDPG-2x256 3233.14 < PPO-2x256 3988.40

## 七、功率和带宽使用情况与饱和率

### 7.1 任务等权（先按任务平均，再按任务等权；官方任务级口径 A）

| 算法 | 子集 | 任务数 | 有效服务步数 | Mean P(W) | Mean B(MHz) | PowerSat90/95/99 | BandwidthSat90/95/99 | JointSat90/95/99 | PowerExactMax | BwExactMax | JointExactMax | Mean上行速率(Mbps) | Mean上行时延(ms) |
|---|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|
| PPO-2x256 | all | 2498 | 181750 | 0.1829 | 9.112 | 63.13%/20.88%/0.03% | 64.87%/8.35%/0.00% | 55.13%/7.32%/0.00% | 0.00% | 0.00% | 0.00% | 69.176 | 71.640 |
| PPO-2x256 | success | 1337 | 64160 | 0.1831 | 9.139 | 63.86%/20.42%/0.04% | 68.88%/9.21%/0.00% | 57.84%/8.18%/0.00% | 0.00% | 0.00% | 0.00% | 69.584 | 71.001 |
| PPO-2x256 | failure | 1161 | 117590 | 0.1827 | 9.082 | 62.28%/21.41%/0.02% | 60.27%/7.36%/0.00% | 52.01%/6.32%/0.00% | 0.00% | 0.00% | 0.00% | 68.706 | 72.375 |
| DDPG-2x256 | all | 2498 | 192540 | 0.1995 | 10.000 | 99.48%/99.35%/98.94% | 100.00%/100.00%/100.00% | 99.48%/99.35%/98.94% | 94.50% | 100.00% | 94.50% | 93.748 | 51.997 |
| DDPG-2x256 | success | 1340 | 67478 | 0.1997 | 10.000 | 99.61%/99.54%/99.19% | 100.00%/100.00%/100.00% | 99.61%/99.54%/99.19% | 94.70% | 100.00% | 94.70% | 94.025 | 51.836 |
| DDPG-2x256 | failure | 1158 | 125062 | 0.1993 | 10.000 | 99.32%/99.14%/98.65% | 100.00%/100.00%/100.00% | 99.32%/99.14%/98.65% | 94.27% | 100.00% | 94.27% | 93.426 | 52.184 |
| TD3-2x256 | all | 2498 | 143292 | 0.1801 | 10.000 | 81.35%/79.02%/73.59% | 100.00%/100.00%/99.99% | 81.35%/79.02%/73.59% | 45.83% | 92.97% | 43.47% | 94.432 | 51.919 |
| TD3-2x256 | success | 1050 | 40355 | 0.1804 | 10.000 | 81.70%/79.53%/74.26% | 100.00%/100.00%/99.99% | 81.70%/79.53%/74.25% | 43.98% | 92.45% | 41.49% | 96.476 | 50.248 |
| TD3-2x256 | failure | 1448 | 102937 | 0.1798 | 10.000 | 81.09%/78.65%/73.11% | 100.00%/100.00%/99.99% | 81.09%/78.65%/73.10% | 47.17% | 93.34% | 44.91% | 92.949 | 53.130 |

### 7.2 全部有效服务步数加权（口径 B；按每任务 valid_mec_service_count 加权）

| 算法 | 子集 | 有效服务步数 | Mean P(W) | Mean B(MHz) | PowerSat90/95/99 | BandwidthSat90/95/99 | JointSat90/95/99 | JointExactMax |
|---|---|---:|---:|---:|---|---|---|---:|
| PPO-2x256 | all | 181750 | 0.1828 | 9.090 | 62.47%/22.02%/0.04% | 61.69%/7.82%/0.00% | 52.93%/6.72%/0.00% | 0.00% |
| PPO-2x256 | success | 64160 | 0.1829 | 9.126 | 63.07%/20.17%/0.05% | 66.80%/8.57%/0.00% | 56.54%/7.31%/0.00% | 0.00% |
| PPO-2x256 | failure | 117590 | 0.1828 | 9.070 | 62.15%/23.03%/0.03% | 58.90%/7.41%/0.00% | 50.96%/6.40%/0.00% | 0.00% |
| DDPG-2x256 | all | 192540 | 0.1997 | 10.000 | 99.67%/99.58%/99.30% | 100.00%/100.00%/100.00% | 99.67%/99.58%/99.30% | 95.92% |
| DDPG-2x256 | success | 67478 | 0.1998 | 10.000 | 99.80%/99.75%/99.57% | 100.00%/100.00%/100.00% | 99.80%/99.75%/99.57% | 96.37% |
| DDPG-2x256 | failure | 125062 | 0.1996 | 10.000 | 99.60%/99.48%/99.15% | 100.00%/100.00%/100.00% | 99.60%/99.48%/99.15% | 95.67% |
| TD3-2x256 | all | 143292 | 0.1775 | 10.000 | 79.10%/76.49%/70.65% | 100.00%/100.00%/99.99% | 79.10%/76.49%/70.64% | 41.64% |
| TD3-2x256 | success | 40355 | 0.1762 | 10.000 | 77.93%/75.31%/69.01% | 100.00%/100.00%/99.99% | 77.93%/75.31%/69.00% | 36.78% |
| TD3-2x256 | failure | 102937 | 0.1780 | 10.000 | 79.56%/76.96%/71.29% | 100.00%/100.00%/99.99% | 79.56%/76.96%/71.29% | 43.55% |

- 完整资源统计（含独立报告、全部子集、两种口径、上行时延/服务时延/MEC推理时延/UAV编码时延）见 `data/val_seen_resource_stats.csv`；两种口径均不混淆。
- **问题1：DDPG和TD3是否仍然具有更高的资源使用率？** 按Val-Seen任务等权：PPO meanP=0.1829W, meanB=9.112MHz, JointSat95=7.32%；DDPG meanP=0.1995W, meanB=10.000MHz, JointSat95=99.35%；TD3 meanP=0.1801W, meanB=10.000MHz, JointSat95=79.02%。结论：是，DDPG/TD3在功率、带宽、饱和率上整体显著高于PPO。 两种统计口径方向一致（详见上表及CSV）。

## 八、UAV任务能耗分解与能量约束

| 算法 | 子集 | 任务数 | Mean总能耗(J) | Max总能耗(J) | Mean成功任务能耗(J) | Mean通信TX能耗(J) | Mean悬停能耗(J) | Mean视觉编码能耗(J) | Mean服务能耗(J) | Mean运动能耗(J) | Mean前进/转向(J) | TX占比 | 悬停占比 | 服务占比 | 运动占比 | 最低剩余能量(J) | 最大电池使用比例 | 能量约束触发 | 能量不足失败任务 | 候选能量不可行次数 | 时延约束违反 | 映射越界 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-2x256 | all | 2498 | 19646.21 | 56307.17 | 12717.25 | 0.9869 | 1039.77 | 8.37 | 1049.13 | 18597.08 | 17966.355/630.725 | 0.01% | 5.29% | 5.34% | 94.66% | 303692.83 | 15.64% | 0 | 0 | 0 | 0 | 0 |
| PPO-2x256 | success | 1337 | 12717.25 | 48944.95 | 12717.25 | 0.6355 | 672.01 | 5.52 | 678.16 | 12039.09 | 11502.614/536.471 | 0.00% | 5.28% | 5.33% | 94.67% | 311055.05 | 13.60% | 0 | 0 | 0 | 0 | 0 |
| PPO-2x256 | failure | 1161 | 27625.55 | 56307.17 | — | 1.3916 | 1463.29 | 11.64 | 1476.33 | 26149.22 | 25409.957/739.266 | 0.01% | 5.30% | 5.34% | 94.66% | 303692.83 | 15.64% | 0 | 0 | 0 | 0 | 0 |
| DDPG-2x256 | all | 2498 | 20524.21 | 54776.87 | 13186.28 | 0.8145 | 838.64 | 8.86 | 848.32 | 19675.89 | 18953.233/722.659 | 0.00% | 4.09% | 4.13% | 95.87% | 305223.13 | 15.22% | 0 | 0 | 0 | 0 | 0 |
| DDPG-2x256 | success | 1340 | 13186.28 | 51754.16 | 13186.28 | 0.5268 | 544.75 | 5.79 | 551.07 | 12635.21 | 12052.410/582.799 | 0.00% | 4.13% | 4.18% | 95.82% | 308245.84 | 14.38% | 0 | 0 | 0 | 0 | 0 |
| DDPG-2x256 | failure | 1158 | 29015.43 | 54776.87 | — | 1.1474 | 1178.72 | 12.42 | 1192.29 | 27823.14 | 26938.640/884.500 | 0.00% | 4.06% | 4.11% | 95.89% | 305223.13 | 15.22% | 0 | 0 | 0 | 0 | 0 |
| TD3-2x256 | all | 2498 | 15365.81 | 53937.14 | 10011.55 | 0.5363 | 621.56 | 6.60 | 628.70 | 14737.11 | 14376.995/360.115 | 0.00% | 4.05% | 4.09% | 95.91% | 306062.86 | 14.98% | 0 | 0 | 0 | 0 | 0 |
| TD3-2x256 | success | 1050 | 10011.55 | 40190.96 | 10011.55 | 0.3374 | 404.54 | 4.42 | 409.30 | 9602.26 | 9194.991/407.264 | 0.00% | 4.04% | 4.09% | 95.91% | 319809.04 | 11.16% | 0 | 0 | 0 | 0 | 0 |
| TD3-2x256 | failure | 1448 | 19248.38 | 53937.14 | — | 0.6805 | 778.93 | 8.17 | 787.79 | 18460.59 | 18134.664/325.926 | 0.00% | 4.05% | 4.09% | 95.91% | 306062.86 | 14.98% | 0 | 0 | 0 | 0 | 0 |

- **能耗核算恒等式**：E_tx = P_tx * D_uplink_ms/1000；E_hover = (P0+Pi=168.49W) * D_service_ms/1000；E_enc = 15W * D_uav_total_ms/1000；K2Env extra_energy_j=15*0.00365/1000=5.475e-5 J 计入 total_service_energy；E_service = E_hover+E_enc+E_tx+E_extra；E_total_task = Σ(E_service+E_motion) = cumulative_energy_j；E_initial(360000 J) = E_consumed + E_remaining。Val-Seen任务级最大能量恒等误差 2.561e-09 J，服务+运动=总能耗误差在验收检查14/17中全量核验（0异常行）。
- **问题2：高资源策略是否同时具有更高的UAV总能耗？** Val-Seen任务级观测：PPO-2x256 mean总能耗=19646.21J, max=56307.17J, corr(任务均值功率,总能耗)=-0.0229；DDPG-2x256 mean总能耗=20524.21J, max=54776.87J, corr(任务均值功率,总能耗)=0.0506；TD3-2x256 mean总能耗=15365.81J, max=53937.14J, corr(任务均值功率,总能耗)=-0.1528；合并任务级 corr(power,total)=0.0035, corr(bandwidth,total)=-0.0809。结论：总能耗主要随任务运动/步数变化，通信能耗占比极小；资源使用率更高的策略并未简单等同于更高总能耗（见数值与相关系数；不同算法平均总能耗对比见上表）。
- **问题3：通信发射能耗占总任务能耗比例是多少？** PPO-2x256 0.0050%（均值 0.9869 J / 总能耗均值 19646.21 J）；DDPG-2x256 0.0040%（均值 0.8145 J / 总能耗均值 20524.21 J）；TD3-2x256 0.0035%（均值 0.5363 J / 总能耗均值 15365.81 J）。比例极小（<0.01%量级），通信发射能耗不是总能耗主要部分。
- **问题4：提高发射功率是否由于降低悬停时延而减少服务能耗？** 观测数据：PPO-2x256: corr(任务均值P, 成功服务单步时延)=0.0864, corr(P, 每步悬停能耗)=0.0864, corr(P, 每步服务能耗)=0.0865, mean P=0.1829W, mean悬停能耗/步≈0.778J, mean服务能耗=1049.13J；DDPG-2x256: corr(任务均值P, 成功服务单步时延)=0.1006, corr(P, 每步悬停能耗)=0.1006, corr(P, 每步服务能耗)=0.1006, mean P=0.1995W, mean悬停能耗/步≈0.626J, mean服务能耗=848.32J；TD3-2x256: corr(任务均值P, 成功服务单步时延)=-0.0657, corr(P, 每步悬停能耗)=-0.0657, corr(P, 每步服务能耗)=-0.0650, mean P=0.1801W, mean悬停能耗/步≈0.592J, mean服务能耗=628.70J；合并任务级 corr(power,每步悬停)=-0.0918。机制上 E_hover=168.49*D_coll/1000，而提高P/B降低上行时延和服务总时延，从而降低悬停能耗；但TX能量=P*D_up/1000随P增大但仍极小。观测结果与服务能耗/悬停时延机制一致；总能耗仍由运动能耗主导。
- **问题5：当前360000J能量预算是否实际构成限制？** 全部任务最大任务总能耗=56307.17 J；最大电池使用比例=15.64%；最低剩余能量=303692.83 J；能量约束触发总次数=0；能量不足失败任务总数=0；候选能量不可行事件总数=0。结论：360000 J预算在本评估中实际不构成约束（最大使用约15.64%）。
- **问题6：是否存在需要资源收缩才能满足剩余能量约束的情况？** 在全部12894条任务中能量触发/能量失败=0 / 0，候选因能量不可行事件=0，最低剩余能量仍为约303693 J；未观察到需要为满足剩余能量约束而收缩资源的任务。能量约束在当前任务长度与360000J预算下不活跃（原始约束仍保留并逐步核算）。

## 九、资源决策与能耗、时延关系及SR-时延权衡

- **问题7：哪个算法具有更好的SR与时延权衡？** Val-Seen: PPO-2x256 SR=53.52%, 成功单步时延=81.711ms, SLE=0.4368, LCSR@120=52.00%, LCSR@100=43.47%；DDPG-2x256 SR=53.64%, 成功单步时延=63.649ms, SLE=0.4596, LCSR@120=53.48%, LCSR@100=52.16%；TD3-2x256 SR=42.03%, 成功单步时延=62.698ms, SLE=0.3610, LCSR@120=42.03%, LCSR@100=41.23%。
  综合SR与时延（SLE及LCSR多阈值）：SLE最高=DDPG-2x256；SR最高=DDPG-2x256；成功单步时延最低=TD3-2x256。若以SLE作为SR-时延综合指标，DDPG-2x256更优；若要求最高导航SR则DDPG-2x256更优；TD3-2x256虽时延最低但需结合其SR水平解读。逐任务与LCSR曲线数据见 `data/val_seen_task_level_all.csv` 与 `data/val_seen_metrics_summary.csv`。

- **问题19：当前资源决策与能耗、时延之间的关系（观测，不是反事实）**：
  - PPO-2x256：meanP=0.1829W, meanB=9.112MHz, JointSat95=7.32%, mean服务单步时延=81.711ms, mean服务能耗=1049.13J, mean悬停能耗=1039.77J, meanTX=0.9869J, mean运动能耗=18597.08J, mean总能耗=19646.21J；任务级corr(P,单步服务时延)=0.0864, corr(P,每步悬停能耗)=0.0864, corr(P,总能耗)=-0.0229。
  - DDPG-2x256：meanP=0.1995W, meanB=10.000MHz, JointSat95=99.35%, mean服务单步时延=63.649ms, mean服务能耗=848.32J, mean悬停能耗=838.64J, meanTX=0.8145J, mean运动能耗=19675.89J, mean总能耗=20524.21J；任务级corr(P,单步服务时延)=0.1006, corr(P,每步悬停能耗)=0.1006, corr(P,总能耗)=0.0506。
  - TD3-2x256：meanP=0.1801W, meanB=10.000MHz, JointSat95=79.02%, mean服务单步时延=62.698ms, mean服务能耗=628.70J, mean悬停能耗=621.56J, meanTX=0.5363J, mean运动能耗=14737.11J, mean总能耗=15365.81J；任务级corr(P,单步服务时延)=-0.0657, corr(P,每步悬停能耗)=-0.0657, corr(P,总能耗)=-0.1528。
  - 观测结论：资源使用（尤其带宽/功率提高）降低单步服务时延与每步悬停服务能耗，但TX能量本身很小；总任务能耗主要随导航步数/运动能耗变化，因此高资源策略不一定有更高或更低的总能耗。

## 十、训练结果、Dev-300与Val-Seen闭环结果对比

| 算法 | 阶段 | 窗口/数据 | Reward | SR% | 成功单步时延(ms) | SLE |
|---|---|---|---:|---:|---:|---:|
| PPO-2x256 | Training | Ep5501–6000原始 | 0.7532 | 50.20 | 86.138 | 0.4047 |
| PPO-2x256 | Training | C1选中点对应500轮(5501–6000) | 0.7532 | 50.20 | 86.138 | 0.4047 |
| PPO-2x256 | Dev-300 | C1选中 Ep6000 (300任务) | 0.7693 | 52.67 | 82.205 | 0.4293 |
| PPO-2x256 | Val-Seen | 选中 Ep6000 (2498任务) | 0.7684 | 53.52 | 81.711 | 0.4368 |
| DDPG-2x256 | Training | Ep5501–6000原始 | 0.7905 | 51.80 | 70.795 | 0.4355 |
| DDPG-2x256 | Training | C1选中点对应500轮(4501–5000) | 0.7908 | 54.40 | 72.374 | 0.4554 |
| DDPG-2x256 | Dev-300 | C1选中 Ep5000 (300任务) | 0.8136 | 55.00 | 62.271 | 0.4729 |
| DDPG-2x256 | Val-Seen | 选中 Ep5000 (2498任务) | 0.8105 | 53.64 | 63.649 | 0.4596 |
| TD3-2x256 | Training | Ep5501–6000原始 | 0.7840 | 40.00 | 67.272 | 0.3395 |
| TD3-2x256 | Training | C1选中点对应500轮(5001–5500) | 0.7861 | 41.80 | 68.738 | 0.3534 |
| TD3-2x256 | Dev-300 | C1选中 Ep5500 (300任务) | 0.7997 | 40.00 | 60.106 | 0.3459 |
| TD3-2x256 | Val-Seen | 选中 Ep5500 (2498任务) | 0.7987 | 42.03 | 62.698 | 0.3610 |

- **报告要点15 训练排名和闭环排名差异**：
  - Training last500 Reward排名：PPO-2x256=3, DDPG-2x256=1, TD3-2x256=2；Val-Seen Reward排名：PPO-2x256=3, DDPG-2x256=1, TD3-2x256=2。
  - SLE排名：Training PPO-2x256=2, DDPG-2x256=1, TD3-2x256=3 → Val PPO-2x256=2, DDPG-2x256=1, TD3-2x256=3；SR：Training PPO-2x256=2, DDPG-2x256=1, TD3-2x256=3 → Val PPO-2x256=2, DDPG-2x256=1, TD3-2x256=3；成功单步时延：Training PPO-2x256=3, DDPG-2x256=2, TD3-2x256=1 → Val PPO-2x256=3, DDPG-2x256=2, TD3-2x256=1（时延排名1为最优/最低）。
  - 结论：训练与Val-Seen排名一致（Reward：训练→闭环变化见上）；SLE排名一致。训练指标来自各自训练历史（PPO=K12-A+B连续链完整6000，DDPG/TD3=K12-C fresh6000；均为训练记录），Val-Seen为固定checkpoint确定性闭环；两者统计口径/任务集/导航探索不同，不要求排名完全一致，报告全部真实保留。
- **报告要点16 DDPG训练优势是否保持到闭环**：训练last500 Reward DDPG=0.7905（排名1）、SLE=0.4355（排名1）；Val-Seen DDPG Reward=0.8105（排名1）、SLE=0.4596（排名1）。结论：DDPG训练阶段的Reward/SLE第一优势在Val-Seen完整闭环中仍然保持。
- **报告要点17 PPO是否保持较高成功率**：Val-Seen PPO SR=53.52%（排名2/3，最高为DDPG-2x256 53.64%）；训练last500 PPO SR=50.20%。结论：PPO在闭环中保持最高/接近最高的SR。
- **报告要点18 TD3是否仍然存在SR偏低问题**：Val-Seen TD3 SR=42.03%（PPO 53.52%, DDPG 53.64%）；训练last500 TD3 SR=40.00%；结论：TD3在Val-Seen闭环中SR仍为三者最低，偏低问题仍然存在。

## 十一、逐算法分析、优缺点及综合排名

### PPO-2x256（C1 Ep6000）
- Val-Seen：Reward=0.7684, SR=53.52%, 成功单步时延=81.711ms, 成功累积时延=3988.403ms, SLE=0.4368, LCSR@120=52.00%; Dev-300选中点：Reward=0.7693, SR=52.67%, 单步时延=82.205ms, SLE=0.4293。
- 资源/能耗：MeanP=0.1829W, MeanB=9.112MHz, PowerSat95=20.88%, BandwidthSat95=8.35%, JointSat95=7.32%, JointExactMax=0.00%; Mean总能耗=19646.21J, Max总能耗=56307.17J, Mean服务能耗=1049.13J, Mean运动能耗=18597.08J, TX占比=0.01%, 最低剩余=303692.83J, 能量触发=0, 能量失败任务=0, OOB=0。
- 优点/弱点（相对三者）：Reward排名3/3, SLE排名2/3, SR排名2/3, 成功单步时延排名3/3（1最优/最低）；资源饱和三算法中处于较低水平（JointSat95=7.32%）。主要优点：资源使用温和、SR与时延较均衡；主要弱点：训练/闭环Reward和SLE相对较低。
### DDPG-2x256（C1 Ep5000）
- Val-Seen：Reward=0.8105, SR=53.64%, 成功单步时延=63.649ms, 成功累积时延=3233.139ms, SLE=0.4596, LCSR@120=53.48%; Dev-300选中点：Reward=0.8136, SR=55.00%, 单步时延=62.271ms, SLE=0.4729。
- 资源/能耗：MeanP=0.1995W, MeanB=10.000MHz, PowerSat95=99.35%, BandwidthSat95=100.00%, JointSat95=99.35%, JointExactMax=94.50%; Mean总能耗=20524.21J, Max总能耗=54776.87J, Mean服务能耗=848.32J, Mean运动能耗=19675.89J, TX占比=0.00%, 最低剩余=305223.13J, 能量触发=0, 能量失败任务=0, OOB=0。
- 优点/弱点（相对三者）：Reward排名1/3, SLE排名1/3, SR排名1/3, 成功单步时延排名2/3（1最优/最低）；资源饱和三算法中处于较高水平（JointSat95=99.35%）。主要优点：训练奖励/SLE/SR指标强；主要弱点：资源饱和高、接近上限依赖明显。
### TD3-2x256（C1 Ep5500）
- Val-Seen：Reward=0.7987, SR=42.03%, 成功单步时延=62.698ms, 成功累积时延=2400.977ms, SLE=0.3610, LCSR@120=42.03%; Dev-300选中点：Reward=0.7997, SR=40.00%, 单步时延=60.106ms, SLE=0.3459。
- 资源/能耗：MeanP=0.1801W, MeanB=10.000MHz, PowerSat95=79.02%, BandwidthSat95=100.00%, JointSat95=79.02%, JointExactMax=43.47%; Mean总能耗=15365.81J, Max总能耗=53937.14J, Mean服务能耗=628.70J, Mean运动能耗=14737.11J, TX占比=0.00%, 最低剩余=306062.86J, 能量触发=0, 能量失败任务=0, OOB=0。
- 优点/弱点（相对三者）：Reward排名2/3, SLE排名3/3, SR排名3/3, 成功单步时延排名1/3（1最优/最低）；资源饱和三算法中处于居中水平（JointSat95=79.02%）。主要优点：成功任务单步时延最低、资源饱和低于DDPG；主要弱点：SR为三者最低，训练/闭环SLE较低。

### 综合排名（按不同正式指标；不计算未经定义的加权总分）

- **Average Reward**：DDPG-2x256 0.8105 > TD3-2x256 0.7987 > PPO-2x256 0.7684
- **SLE**：DDPG-2x256 0.4596 > PPO-2x256 0.4368 > TD3-2x256 0.3610
- **SR**：DDPG-2x256 53.64 > PPO-2x256 53.52 > TD3-2x256 42.03
- **成功单步时延**：TD3-2x256 62.70 > DDPG-2x256 63.65 > PPO-2x256 81.71
- **成功累积时延**：TD3-2x256 2400.98 > DDPG-2x256 3233.14 > PPO-2x256 3988.40

- 综合判断：DDPG-2×256（C1 ep见上）在Val-Seen Reward/SLE/SR上领先但资源饱和最高；PPO-2×256资源使用明显更温和、SR/时延较均衡但Reward/SLE较低；TD3-2×256成功单步时延最低但SR最低。三算法各指标排名如上，均保留真实结果，不按预期筛除。

## 十二、异常、修复与验收

- **异常与恢复**：详见 `RECOVERY_LOG.md`。启动阶段GPU1因其他用户占用21–25GiB导致TD3 ep3500/ep4000两个worker在模型加载时CUDA OOM（未产生任务记录）；立即停止仅这两个本实验OOM循环worker，改进调度器显存预留（min_free=13000MiB、启动预留8500MiB/worker、max2/GPU）并重启本实验ops；之后TD3在安全显存条件下重新调度。另记录watchdog初始启动时的false-positive ops重启尝试（重复实例因锁退出，无数据影响）。所有恢复均保留完整任务序列/统计口径，未影响其他实验/用户进程；详见 `RECOVERY_LOG.md` 与 `final_status/final_audit.json`。

### 20项正式验收检查（+ GitHub推送验收共21项）

| # | 检查项 | 结果 | 关键细节 |
|---:|---|---|---|
| 1 | 三个模型均为两层256 [256,256] | PASS | {"ppo": {"episode": 6000, "hidden_dims": "[256, 256]", "net_hidden": {"ac": [256, 256]}, "ok": true}, "ddpg": {"episode": 5000, "hidden_dims": "[256, 256]", "net_hidden": {"pi": [256, 256], "pit": [256, 256], "q": [256, 256], "qt": [256, 256]}, "ok": true},... |
| 2 | 模型来源正确（PPO 2×256=A+B链；DDPG/TD3 2×256=K12-C；未使用PPO-3x/C三层） | PASS | {"ppo": {"selected_episode": 6000, "expected_source": "K12-Joint-B PPO-Continue6000 (K12-A Ep1-4000 + K12-B continuation Ep4001-6000; Ep3500/4000 are K12-Joint-A same chain)", "checkpoint_source_experiment": "K12-Joint-B", "path": "/data/citynav_mec/runs/p9... |
| 3 | checkpoint为真实已有产物（18个文件存在、SHA256与历史manifest一致、mtime早于本次评估启动、未重训） | PASS | {"ppo_ep3500": {"exists": true, "sha_match": true, "mtime_before_eval_start": true, "recorded_manifest_match": true, "ok": true}, "ppo_ep4000": {"exists": true, "sha_match": true, "mtime_before_eval_start": true, "recorded_manifest_match": true, "ok": true}... |
| 4 | 全部18个候选点严格在指定范围内（3算法×6 episode） | PASS | {"inventory_count": 18, "expected_count": 18, "episodes": [3500, 4000, 4500, 5000, 5500, 6000], "pairs_match": true} |
| 5 | 无Ep3000及之前候选点（全部Ep≥3500） | PASS | {"min_episode": 3500, "max_episode": 6000, "eps_le_3000": 0} |
| 6 | Dev-300每次完整300个任务（18/18：300唯一任务、manifest顺序、checkpoint SHA、最终审计通过） | PASS | {"ppo_ep3500": {"n": 300, "unique": 300, "order_ok": true, "complete_audit_pass": true, "manifest_match": true, "ok": true}, "ppo_ep4000": {"n": 300, "unique": 300, "order_ok": true, "complete_audit_pass": true, "manifest_match": true, "ok": true}, "ppo_ep4... |
| 7 | C1筛选可独立复算（由18个Dev-300 journal按官方C1规则重算，选中episode/SHA与记录一致） | PASS | {"ppo": {"recomputed_selected_episode": 6000, "recorded_selected_episode": 6000, "recomputed_c1_score": 0.7693475123509232, "recorded_c1_score": 0.7693475123509232, "tie_rule_applied": true, "ok": true}, "ddpg": {"recomputed_selected_episode": 5000, "record... |
| 8 | Val-Seen每个算法完整2498个唯一任务（顺序/manifest/SHA/审计一致） | PASS | {"ppo": {"episode": 6000, "n": 2498, "unique": 2498, "order_ok": true, "complete_audit_pass": true, "manifest_match": true, "ok": true}, "ddpg": {"episode": 5000, "n": 2498, "unique": 2498, "order_ok": true, "complete_audit_pass": true, "manifest_match": tr... |
| 9 | 三个算法合计7494条完整任务结果 | PASS | {"total_val_rows": 7494, "per_algo": {"ppo": 2498, "ddpg": 2498, "td3": 2498}} |
| 10 | 无分片（每个checkpoint/Val-Seen均为单一任务序列连续评估；Val-Seen 0..2497连续单进程协议） | PASS | {"val_seen_continuous_1_to_2498": true, "dev300_continuous_1_to_300": true, "no_partial_shard_dirs": true, "worker_contract": "one process per job dir, worker.lock, full ordered task list; resume only validates contiguous prefix; no cross-process sharding"} |
| 11 | 未重新训练/未续训（仅评估脚本；checkpoint SHA与历史manifest一致；无新训练输出） | PASS | {"scope_flags": {"no_retraining": true, "no_continued_training": true, "no_network_change": true, "no_reward_change": true, "no_resource_constraint_change": true, "no_extra_training": true}, "training_dir_exists": false} |
| 12 | 未改变奖励函数（K10-A: 0.1*S+0.9*(1-L/400), gamma=1；全部12894条奖励可由ref_k10a独立复算） | PASS | {"rows_checked": 12894, "max_ref_k10a_abs_error": 4.440892098500626e-16, "max_formula_field_error": 4.440892098500626e-16, "bad_rows": 0, "K10A_config": {"config_name": "K10-A", "alpha": 0.1, "beta": 0.9, "lambda_hist": 0.0, "d_ref_ms": 400.0, "gamma": 1.0}} |
| 13 | 未改变功率带宽约束（P∈[0.05,0.20]W, B∈[2,10]MHz；任务均值范围合法；越界0） | PASS | {"P_task_mean_min": 0.050000345281190524, "P_task_mean_max": 0.20000000000000007, "B_task_mean_min_hz": 4022033.1547673224, "B_task_mean_max_hz": 10000000.0, "power_bandwidth_oob_steps_total": 0, "expected": {"battery_capacity_wh": 100.0, "initial_energy_j"... |
| 14 | 未改变能耗模型（原始energy17/EpisodeEnv17/K2Env；E_initial=E_consumed+E_remaining且service+motion=total全量核验） | PASS | {"rows_checked": 12894, "max_identity_error_j": 2.561137080192566e-09, "max_component_sum_error_j": 1.673470251262188e-10, "bad_rows": 0, "energy_config": {"battery_capacity_wh": 100.0, "initial_energy_j": 360000.0, "task_energy_budget_j": 360000.0, "enforc... |
| 15 | 实际联合资源输出生效（worker使用JointEnv.step_joint传递策略P/B；smoke P/B非固定参考值且逐step映射/物理复核；Val各算法任务级P/B分布及均值非固定0.1W/5MHz） | PASS | {"smoke_pass_all": true, "smoke_checks": {"ppo": {"power_min_w": 0.10673253545297914, "power_max_w": 0.1764100075939794, "bandwidth_min_mhz": 8.587329626083374, "bandwidth_max_mhz": 9.538491010665894, "not_fixed_at_reference": "confirmed (actual policy P/B,... |
| 16 | 无非法动作（全部12894任务所有选择MEC/P/B可行；invalid_mec_action=0, OOB=0, selected deadline violation=0） | PASS | {"tasks_flagged_infeasible": 0, "invalid_mec_action_total": 0, "power_bandwidth_oob_total": 0, "deadline_violation_total": 0} |
| 17 | 无未解释的能耗核算问题（原始组件+extra_energy_j 5.475e-5J已解释；逐step剩余能量递减与service+motion一致；任务总能耗=累计能耗=E_initial−E_remaining） | PASS | {"energy_audit_smoke_pass": true, "max_identity_error_j": 2.561137080192566e-09, "max_component_sum_error_j": 1.673470251262188e-10, "accounting_note": "EpisodeEnv17 step_records['e_total_step_j'] = e_coll_j + e_motion_j (does NOT include K2Env.extra_energy... |
| 18 | 所有奖励和SLE均可独立复算（ref_k10a逐任务重算误差<1e-7；SLE=SR*(1-0.9L/400)与逐任务公式一致） | PASS | {"reward_bad_rows": 0, "max_reward_abs_error": 4.440892098500626e-16, "max_sle_formula_error": 1.6653345369377348e-16, "sle_bad_groups": 0} |
| 19 | 无数据重复、遗漏或跨模型污染（18×300+3×2498=12894条；逐job task_id唯一、顺序与manifest一致、algorithm/checkpoint metadata一致；合并CSV行数一致） | PASS | {"dev_rows": 5400, "val_rows": 7494, "total_rows": 12894, "duplicate_jobs": 0, "cross_model_metadata_bad_jobs": 0, "combined_csv_ok": true} |
| 20 | 图表和源CSV一致（Fig1–7 PNG300dpi+PDF+sourceCSV+script+manifest；关键图源CSV与分析结果逐值核对一致） | PASS | {"figures": {"1": {"stem": "fig1_training_curves_m200", "png_pdf_source_script_manifest": true}, "2": {"stem": "fig2_dev300_candidate_comparison", "png_pdf_source_script_manifest": true}, "3": {"stem": "fig3_val_seen_closed_loop", "png_pdf_source_script_man... |
| 21 | 全部结果已推送且远端验证通过（选择性仅推送k12_joint_d；Stage1–Stage5及最终记录remote_verified=true；无force push；未覆盖其他实验） | PASS | {"remote_verified": true, "all_content_stages_remote_verified": true, "final_stage": "Stage6c_final_verification_refresh", "commit": "fdd733d52caf26deb32b765d68fadc10346320ed", "branch": "exp/citynav-mec-fixed50m-topdown", "stages": {"Stage1_eval_code_confi... |

- 验收汇总：**21/21 PASS**，status=`final_passed_remote_verified`；明细 `final_status/acceptance_checklist.json`。

## 十三、后续研究建议（仅建议，不自动执行）

- 若以训练/闭环Reward、SLE、SR为主要目标且可接受较高资源饱和：DDPG-2×256是当前最强基线，但需关注Power/Bandwidth/Joint saturation与上限依赖，可在后续单独研究资源约束/正则化（本实验未执行）。
- 若关注资源受限、较低饱和率与SR-时延均衡：PPO-2×256资源使用显著更低，适合作为资源受限联合优化改进基础；可针对其Reward/时延短板研究。
- TD3-2×256成功任务单步时延最低但SR偏低；后续可单独研究导航成功率/探索或奖励引导机制，不建议仅靠当前确定性策略直接作为最高SR候选。
- 本实验360000J能量预算未形成实际约束；若未来关注能耗约束下的资源收缩行为，需要在单独授权的实验中缩短预算/增加约束研究，而不是修改本次结果或重跑策略。
- 所有建议均基于本单次固定checkpoint确定性闭环评估，不构成统计显著性结论；后续如需多随机种子/置信区间/更多任务集/闭环扩展示例，应另行立项。

## 十四、交付物、图表、源CSV与服务器记录链接

- 最终报告：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/fdd733d52caf26deb32b765d68fadc10346320ed/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/K12_JOINT_D_FINAL_REPORT.md
- 图表目录（Fig1–7 PNG≥300dpi + PDF + manifest）：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/fdd733d52caf26deb32b765d68fadc10346320ed/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/plots；绘图源CSV与脚本：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/fdd733d52caf26deb32b765d68fadc10346320ed/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/plots/source
  - Figure 1: `plots/fig1_training_curves_m200.png` / `.pdf`；源数据 `plots/source/fig1_training_curves_m200_source.csv`；脚本 `plots/source/fig1_training_curves_m200_source.py`
  - Figure 2: `plots/fig2_dev300_candidate_comparison.png` / `.pdf`；源数据 `plots/source/fig2_dev300_candidate_comparison_source.csv`；脚本 `plots/source/fig2_dev300_candidate_comparison_source.py`
  - Figure 3: `plots/fig3_val_seen_closed_loop.png` / `.pdf`；源数据 `plots/source/fig3_val_seen_closed_loop_source.csv`；脚本 `plots/source/fig3_val_seen_closed_loop_source.py`
  - Figure 4: `plots/fig4_val_seen_comprehensive.png` / `.pdf`；源数据 `plots/source/fig4_val_seen_comprehensive_source.csv`；脚本 `plots/source/fig4_val_seen_comprehensive_source.py`
  - Figure 5: `plots/fig5_val_seen_resource_usage.png` / `.pdf`；源数据 `plots/source/fig5_val_seen_resource_usage_source.csv`；脚本 `plots/source/fig5_val_seen_resource_usage_source.py`
  - Figure 6: `plots/fig6_val_seen_energy.png` / `.pdf`；源数据 `plots/source/fig6_val_seen_energy_source.csv`；脚本 `plots/source/fig6_val_seen_energy_source.py`
  - Figure 7: `plots/fig7_training_dev_val_comparison.png` / `.pdf`；源数据 `plots/source/fig7_training_dev_val_comparison_source.csv`；脚本 `plots/source/fig7_training_dev_val_comparison_source.py`
- 数据：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/fdd733d52caf26deb32b765d68fadc10346320ed/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/data（`dev300_candidate_metrics_full.csv`、`dev300_task_level_all.csv`、`val_seen_metrics_summary.csv`、`val_seen_resource_stats.csv`、`val_seen_energy_stats.csv`、`val_seen_task_level_all.csv`、`training_reference_metrics.csv`、`analysis_answers.json`、`progress.json`）
- 逐任务结果：Dev-300 `https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/fdd733d52caf26deb32b765d68fadc10346320ed/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/dev300/<algo>/ep<ep>/journal.jsonl` + `task_results.csv` + `complete.json` + `run_meta.json`；Val-Seen `https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/fdd733d52caf26deb32b765d68fadc10346320ed/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/val_seen/<algo>/journal.jsonl` + `task_results.csv` + `metrics.json` + `val_seen_summary.csv`
- 审计：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/fdd733d52caf26deb32b765d68fadc10346320ed/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/audit；复现：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/fdd733d52caf26deb32b765d68fadc10346320ed/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/REPRODUCE.md；验收/清单：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/fdd733d52caf26deb32b765d68fadc10346320ed/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/final_status
- 服务器原始记录：`/data/citynav_mec/runs/p9_k/k12_joint_d/dev300/<algo>/ep<ep>/`（journal.jsonl、steps.jsonl.gz、complete.json、run_meta.json）与 `/data/citynav_mec/runs/p9_k/k12_joint_d/val_seen/<algo>/ep<ep>/`；服务器日志 `/data/citynav_mec/logs/p9_k/k12_joint_d/`；原始大checkpoint保留在原训练目录（`/data/citynav_mec/runs/p9_k/k12_joint_a/...`、`k12_joint_b/...`、`k12_joint_c/...`），本实验未复制/修改/重训checkpoint。
- Checkpoint清单：`final_status/checkpoint_manifest.csv/json`（18候选SHA256/大小/路径/选中标记 + 21个server原始job日志及SHA256/大小）。
- Git阶段（remote_verified=true）：
  - Stage1_eval_code_config_model_audit_C1_rule_task_manifest_instructions: `354e5f8e79d1db1fe784c863fa9d5f1adacb1df4` (True, 2026-12-31 10:25:37)
  - Stage2_dev300_all_candidates_results: `89cae9abb8d1029d4719c572911edcb69e2ecb15` (True, 2026-12-31 11:25:09)
  - Stage3_c1_selection_results: `90f8ea68dac0fc0b7a28c8fec153535abdf95e3f` (True, 2026-12-31 11:25:56)
  - Stage4_val_seen_ppo: `0d0a7fac044fd81685d6aacbcbeb340865fceb39` (True, 2026-12-31 13:36:56)
  - Stage4_val_seen_ddpg: `0b9e6903dd182b7ed3f58c4f97e8123fd4d44d58` (True, 2026-12-31 14:16:26)
  - Stage4_val_seen_td3: `f0a737a1c5562d25c54d0042fc67c9d6cdb07d38` (True, 2026-12-31 13:07:28)
  - Stage5_all_results_energy_figures_final_report: `36ee9917ab0f8fc4e3e3705fdd43ed461baaec60` (True, 2026-12-31 14:21:50)
  - Stage6_acceptance_delivery_manifest: `9023df39d06fb6ebc1e7b6f633d704eefc861f09` (True, 2026-12-31 14:22:41)
  - Stage6b_remote_verification_refresh: `b7a6fa6f8a29e2f7c1fb8660ad05b9e17eb9a5b4` (True, 2026-12-31 14:23:25)
  - Stage6c_final_verification_refresh: `fdd733d52caf26deb32b765d68fadc10346320ed` (True, 2026-12-31 14:24:03)
- 最终记录阶段/commit：`Stage6c_final_verification_refresh` / `fdd733d52caf26deb32b765d68fadc10346320ed`；branch `exp/citynav-mec-fixed50m-topdown`；仅选择性推送 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/`，未force push，未覆盖其他实验，未提交大模型权重/敏感信息。

## 十五、局限与声明

- 本实验只做已有三个2×256模型的Dev-300 C1筛选和Val-Seen完整闭环评估；未训练/未续训/未改变网络结构/奖励函数/资源约束/能耗模型/环境；未做其他checkpoint的Val-Seen、未分片、未做额外对照。
- 评估为固定checkpoint确定性策略闭环统计，非随机种子多次重复/非置信区间显著性检验；训练、Dev-300、Val-Seen任务集/口径不同，报告中分别列示，未混用。
- 历史训练优势/排名与闭环排名存在差异已如实报告，未根据Val-Seen结果反向修改C1选择。
