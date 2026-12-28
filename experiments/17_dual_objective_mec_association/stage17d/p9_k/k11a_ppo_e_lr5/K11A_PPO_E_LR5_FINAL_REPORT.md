# K11-A-PPO-E-LR5 最终实验报告

- 生成时间（北京时间）：2026-12-28 08:12:30
- 实验名称：`K11-A-PPO-E-LR5`（三组 PPO 补充实验：PPO-E 物理支配动作掩码机制 + 两组 5e-4 学习率对照）
- 范围：仅三组新训练（PPO-E、PPO-LR5-Decay、PPO-LR5-Fixed），均从 Episode 0、seed=42 随机初始化至 6000 Episode；未加载历史权重/优化器/rollout buffer；历史 Original PPO、PPO-A/B/C/D1/D3、FixedLR-2/3 仅只读复用，不重训、不修改。
- 关键声明：训练收敛指标与 Val-Seen 闭环结果严格区分；训练 SLE_train 代理指标不作为闭环结果；所有未执行/未达触发条件的评估如实标注；优先给结论再给数据；不因奖励排名隐藏或删除不利结果。

## 一、结论摘要（先结论）

- **PPO-E 核心闭环结论（Val-Seen 2498 任务，C1 ep6000）**：AvgReward 新 0.6837 vs Original PPO 0.6891（-0.0054，-0.78%）；SR 48.64% vs 54.24%（-5.60 pp）；成功单步时延 118.67 ms vs 116.76 ms（+1.91 ms）；SLE 0.3565 vs 0.3999（-0.0434）。
- **PPO-E vs RAGA-SR**：Reward 0.6837 vs 0.7449（-0.0612）；SLE 0.3565 vs 0.3899（-0.0334）；SR 48.64% vs 49.04%；L 118.67 vs 91.07 ms。**PPO-E 未同时超过 RAGA-SR 的奖励与 SLE**。
- **PPO-E 同专家节点选择**：Val-Seen 非最低时延选择率 **0.0000**（历史 Original PPO Dev-300 诊断 13.01%）；最低命中率 **1.0000**；平均同专家时延遗憾 **0.000 ms**（P50 0.000 / P90 0.000 / P95 0.000）；掩码触发率（可行步）**1.0000**；平均可行动作 9.9654→5.0000；被支配动作选择数=0。
- **PPO-LR5-Decay**：6000 Episode 训练已完成；触发闭环条件=True（['last500_5501_6000:D_joint_sle_train', 'F_mid_learning_potential:2501-3000+3001-3500;3001-3500+3501-4000']）。最后500（5501–6000）Reward 0.6736 vs Original 0.6730，SR 53.60% vs 52.60%，L 123.45 vs 122.50 ms；已按规则执行 C1 与 Val-Seen。
- **PPO-LR5-Fixed**：6000 Episode 训练已完成；触发闭环条件=False（无）。最后500（5501–6000）Reward 0.6519 vs Original 0.6730，SR 42.20% vs 52.60%，L 129.52 vs 122.50 ms；按规则不进入 C1/Val-Seen，完整训练结果保留。
- **物理支配限制**：同专家节点共享同一专家模型与权重，当前节点选择只影响即时/累计时延、能耗及累计量，不影响导航转移/几何/信道（无队列/切换状态）；更低时延且能耗不高的可行节点在相同后续专家动作下即时成本占优，但本实验不宣称全局 MDP 最优性保证；时延-能耗权衡、等时延、不同专家均保留原动作。
- **局限与建议**：单随机种子；LR5 闭环触发规则是节省算力的预注册筛选，会引入选择偏差，不是统计显著性检验；详细优缺点与后续建议见第十七–二十二节。

## 二、原始 PPO 与三组新增实验完整配置对比

| 项目 | Original K11-A PPO | PPO-E | PPO-LR5-Decay | PPO-LR5-Fixed |
|---|---|---|---|---|
| 任务名 | K11-A PPO (D_ppo/K11-A-7000) | K11-A-PPO-E | K11-A-PPO-LR5-Decay | K11-A-PPO-LR5-Fixed |
| 初始化 | 历史 Original | fresh Ep0 seed42 | fresh Ep0 seed42 | fresh Ep0 seed42 |
| Hidden/网络 | ActorCritic17 [256,256] ReLU shared trunk, pi10, v1 | 同 | 同 | 同 |
| 参数量 | 109,579 | 109,579 | 109,579 | 109,579 |
| 状态/动作 | 159 / 10 MEC nodes | 同（不降为5维专家） | 同 | 同 |
| PPO rollout/minibatch/epochs | 2048 / 128 / 4 | 同 | 同 | 同 |
| clip/entropy/value/targetKL/GAE/gamma/grad clip | 0.2 / 0.001 / 0.5 / 0.02(1.5x停) / 0.99 / 1.0 / 1.0 | 同 | 同 | 同 |
| LR | 3e-4→1e-4 linear over ep1..4000, then 1e-4 | 同 Original | 5e-4→1e-4 linear over ep1..4000, then1e-4 | 固定5e-4 全程 |
| 动作掩码机制 | 原始 feasible mask | 原始 feasible ∧ 物理支配 mask_final | 原始 feasible (无新机制) | 原始 feasible (无新机制) |
| 奖励 | K10-A `G=0.1S+0.9(1-L/400)` 原始 `k11_common.make_k11_reward` | 同 | 同 | 同 |
| 环境/专家/预测器/任务顺序/seed | K2Env / stage14r冻结5专家 / 冻结2预测器 / 原始tasks+orders / 42 | 同 | 同 | 同 |
| Episodes | 6000 参考 | 6000 | 6000 | 6000 |

## 三、PPO-E 物理支配机制的数学定义

- 决策时刻 t 的原始可行集 `F_t = {i: coverage_valid_i & deadline_valid_i & energy_valid_i}`（来自原环境 masks，包含 K2Env extra_uav_ms/extra_energy_j）。
- 节点 i 拥有实际专家模型类型 `m_i`（同类型共享同一 `env.models[m_i]` 模块及权重），决策时刻合法候选服务时延 `L_i = candidate_service_latency_ms[i]`（`d_coll_ms`，与 env.step 实际时延一致）与候选能耗 `E_i = candidate_energy_cost_j[i]`（与 env.step 服务能耗一致）。
- 保守支配定义：j 被支配当且仅当存在 i 满足：(1) i,j∈F_t；(2) m_i=m_j；(3) `L_i < L_j - tol_L`（tol_L=1e-12 ms）；(4) `E_i ≤ E_j + tol_E`（tol_E=1e-12 J）；(5) 代码核查无其他节点身份相关转移差异。
- `D_t = {j∈F_t: 存在 i 支配 j}`；`mask_final = F_t \ D_t`（10维布尔动作掩码）。
- 规则：不同专家之间从不比较/删除；时延与能耗权衡（更低时延但更高能耗）保留两者；时延相同保持原始可行性不引入偏置；`F_t` 非空时至少保留一个合法动作（最小延迟可行节点不可能被严格更低延迟支配；数值异常保守回退 F_t）；`F_t` 为空完全沿用原始 K11-A 无可行处理。
- 动作空间保持原始 10维 MEC 节点编号，不改为5维专家选择；不增加网络/预测器/启发式质量权重/辅助损失；不强制全局最小延迟或最高质量专家。

## 四、物理支配条件的代码核查结果

1. **相同专家类型是否实际调用相同模型与权重**：`EpisodeEnv17.decide(node)` 取 `mtype = self.metrics()[node].node['model_type']`，调用 `self.models[mtype](batch)`；`kc.K2Env` 使用 `pool.models` 按专家类型共享同一模型对象，pool SHA 与冻结质量表校验一致；无按节点复制的模型。
2. **相同导航状态与专家输入是否产生等价导航动作分布**：decide 输入 batch 仅依赖 percept（belief/match/vis/act/pose/cur）、目标、当前位姿、landmarks 与 mtype；同状态同专家类型输入完全一致 → logits 一致 → 确定性 argmax 导航动作一致。
3. **MEC 节点选择是否影响信道/资源/队列/切换/能量/后续环境状态**：env17/env16 中信道与计算仅依赖 distance/model_type；无资源队列或节点切换状态；`transition(action)` 仅使用导航动作，`hist` 记录导航动作而非节点编号；节点选择影响累计时延、累计/剩余能量和 `model_selection` 计数（后者不进入状态）。
4. **相同专家下更低时延的节点是否同时能耗不高于另一节点**：`d_coll = D_UAV + D_up(distance) + D_inf(model_type)`，`e_coll = P_hover·d_coll + P_enc·D_UAV + P_tx·D_up (+extra)`；若 `L_i<L_j` 且 `E_i≤E_j`，则 i 的即时/累计时延与能耗不高于 j，剩余能量不低于 j，可行集不缩小。
5. **是否存在与 MEC 身份相关的额外状态转移差异**：代码核查未发现此类差异；导航轨迹与几何由导航动作决定，同专家下选择不同节点不改变下一几何/视觉状态。
6. **决策前获取的服务时延是否与环境实际执行时延对应**：`candidate_service_latency_ms` 与 `candidate_energy_cost_j` 来自 `env.masks()`/`candidate_table()`，环境 step 使用同一表；训练与评估中 reward/latency identity 检查全部通过。
7. **是否仅使用决策时刻合法可获得信息**：仅使用当前 meta 与节点 model_type；不使用未来信道、未来导航状态、真实成功标签或 Dev-300/Val-Seen 信息；不修改奖励。
8. **保守性限制**：同专家节点选择改变累计时延/能耗等状态量，而策略未来动作由学习决定；本报告声明即时成本支配与同导航后继，不宣称完整 MDP 理论最优性保证；无法确认支配时（能耗权衡/等时延/不同专家）保留原动作。

## 五、PPO-E 训练采样与策略更新一致性

- 采样：`act_p9('ppo', ag, s, mask_final, ...)` 仅从 mask_final 的 masked_softmax 采样，保存真实 `old_log_prob = log p_mask_final(a)`。
- Rollout buffer：每个 transition 保存 `m = mask_final`（以及下一状态 mask_final 供 s2 记录，terminal s2 mask=0）；环境实际执行与 buffer/策略采样为同一动作 a，无静默替换。
- PPO 更新：`M = rows[1]` 即缓冲 mask_final；`p=masked_softmax(logits, M[idx])` 重新计算 `new_log_prob`；ratio/裁剪/entropy/value loss 使用同一 mask_final，保持一致。
- 确定性推理：`pe_eval_worker` 使用相同 `compute_dominance_mask` + masked_softmax + argmax；模型 `eval()` + `torch.no_grad()`，无探索/在线更新；每步检查采样动作 ∈ mask_final 且非被支配动作。
- 单元测试 11/11 通过（`audit/unit_test_results.json`），包含严格支配、能耗权衡保留、不同专家、单/无可行、等时延、多同专家节点、buffer mask/old-new log_prob 一致性、确定性推理、LR 精确调度；配置一致性审计 all_pass=true。

## 六、三组训练的完整性检查

- **PPO-E**：history rows=6000/6000，DONE=True；运行目录 `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-E`；fresh Ep0 seed42、无历史权重；网络[256,256]；动作10；reward identity 检查 trainer 内置；检查点每100ep last + stage500..6000 + milestone1000。
- **PPO-LR5-Decay**：history rows=6000/6000，DONE=True；运行目录 `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay`；fresh Ep0 seed42、无历史权重；网络[256,256]；动作10；reward identity 检查 trainer 内置；检查点每100ep last + stage500..6000 + milestone1000。
- **PPO-LR5-Fixed**：history rows=6000/6000，DONE=True；运行目录 `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Fixed`；fresh Ep0 seed42、无历史权重；网络[256,256]；动作10；reward identity 检查 trainer 内置；检查点每100ep last + stage500..6000 + milestone1000。
- 完整逐Episode真实日志与训练导出：见各任务 `history.jsonl` 与最终导出 `ppo_e/`、`ppo_lr5_decay/`、`ppo_lr5_fixed/`；无重复 Episode / 无数据断点（训练器强制连续性与 reward/buffer identity 断言）。

## 七、四种 PPO 的训练收敛结果（8 个关键窗口，全部真实窗口数据）

说明：以下均为训练过程统计（非闭环）；SLE_train = SR*(1-0.9*L_success/400) 仅为训练辅助代理指标，不是 Val-Seen 闭环 SLE。

| 系列 | 窗口 | AvgReward | SR% | L_success ms | C_success ms | SLE_train(aux) | Reward Std | Max Node Share | Entropy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original PPO | 1-500 | 0.5494 | 47.20 | 175.09 | 7096.21 | 0.2861 | 0.0898 | 0.1399 | 0.9871 |
| Original PPO | 1001-1500 | 0.5940 | 51.80 | 155.43 | 7168.39 | 0.3369 | 0.0826 | 0.3690 | 0.8102 |
| Original PPO | 2501-3000 | 0.6237 | 48.60 | 141.29 | 6371.47 | 0.3315 | 0.0874 | 0.6045 | 0.6026 |
| Original PPO | 3501-4000 | 0.6526 | 50.80 | 129.35 | 6214.45 | 0.3602 | 0.0849 | 0.5069 | 0.6023 |
| Original PPO | 4501-5000 | 0.6717 | 55.80 | 123.88 | 5902.29 | 0.4025 | 0.0849 | 0.4142 | 0.6372 |
| Original PPO | 5001-5500 | 0.6743 | 53.40 | 122.84 | 5609.74 | 0.3864 | 0.0827 | 0.3636 | 0.6676 |
| Original PPO | 5501-6000 | 0.6730 | 52.60 | 122.50 | 5757.03 | 0.3810 | 0.0833 | 0.3419 | 0.6764 |
| Original PPO | 5001-6000 | 0.6736 | 53.00 | 122.67 | 5682.83 | 0.3837 | 0.0830 | 0.3526 | 0.6736 |
| PPO-E | 1-500 | 0.6332 | 48.00 | 139.69 | 5981.25 | 0.3291 | 0.0770 | 0.1593 | 0.9673 |
| PPO-E | 1001-1500 | 0.6525 | 49.40 | 131.55 | 5985.88 | 0.3478 | 0.0754 | 0.2022 | 0.9367 |
| PPO-E | 2501-3000 | 0.6679 | 46.80 | 123.14 | 5378.56 | 0.3383 | 0.0746 | 0.2599 | 0.8330 |
| PPO-E | 3501-4000 | 0.6705 | 45.40 | 122.32 | 5614.64 | 0.3290 | 0.0755 | 0.2865 | 0.7747 |
| PPO-E | 4501-5000 | 0.6814 | 49.20 | 117.97 | 5283.52 | 0.3614 | 0.0764 | 0.2913 | 0.7524 |
| PPO-E | 5001-5500 | 0.6825 | 49.00 | 119.46 | 5001.15 | 0.3583 | 0.0731 | 0.2747 | 0.7597 |
| PPO-E | 5501-6000 | 0.6811 | 48.00 | 119.33 | 5378.01 | 0.3511 | 0.0753 | 0.2323 | 0.7988 |
| PPO-E | 5001-6000 | 0.6818 | 48.50 | 119.39 | 5187.64 | 0.3547 | 0.0742 | 0.2431 | 0.7835 |
| PPO-LR5-Decay | 1-500 | 0.5471 | 48.80 | 176.07 | 7814.88 | 0.2947 | 0.0904 | 0.1240 | 0.9947 |
| PPO-LR5-Decay | 1001-1500 | 0.5790 | 48.40 | 161.26 | 6813.05 | 0.3084 | 0.0828 | 0.1369 | 0.9835 |
| PPO-LR5-Decay | 2501-3000 | 0.6432 | 49.20 | 133.35 | 5836.66 | 0.3444 | 0.0783 | 0.3244 | 0.8850 |
| PPO-LR5-Decay | 3501-4000 | 0.6580 | 52.40 | 129.06 | 5918.63 | 0.3718 | 0.0736 | 0.2355 | 0.9277 |
| PPO-LR5-Decay | 4501-5000 | 0.6716 | 52.60 | 124.16 | 6008.15 | 0.3791 | 0.0750 | 0.2269 | 0.8702 |
| PPO-LR5-Decay | 5001-5500 | 0.6714 | 51.20 | 124.42 | 5738.83 | 0.3687 | 0.0752 | 0.2156 | 0.8581 |
| PPO-LR5-Decay | 5501-6000 | 0.6736 | 53.60 | 123.45 | 6036.99 | 0.3871 | 0.0801 | 0.2766 | 0.8285 |
| PPO-LR5-Decay | 5001-6000 | 0.6725 | 52.40 | 123.93 | 5891.33 | 0.3779 | 0.0777 | 0.2458 | 0.8455 |
| PPO-LR5-Fixed | 1-500 | 0.5478 | 47.00 | 175.51 | 7243.14 | 0.2844 | 0.0921 | 0.1431 | 0.9803 |
| PPO-LR5-Fixed | 1001-1500 | 0.5735 | 46.60 | 164.97 | 6849.98 | 0.2930 | 0.0850 | 0.2528 | 0.9315 |
| PPO-LR5-Fixed | 2501-3000 | 0.6150 | 40.20 | 143.93 | 5974.88 | 0.2718 | 0.0802 | 0.4459 | 0.7829 |
| PPO-LR5-Fixed | 3501-4000 | 0.6344 | 46.60 | 139.70 | 5969.06 | 0.3195 | 0.0764 | 0.4462 | 0.7319 |
| PPO-LR5-Fixed | 4501-5000 | 0.6460 | 46.20 | 133.76 | 5697.17 | 0.3230 | 0.0789 | 0.5015 | 0.7016 |
| PPO-LR5-Fixed | 5001-5500 | 0.6493 | 44.60 | 132.82 | 5389.77 | 0.3127 | 0.0767 | 0.3926 | 0.7804 |
| PPO-LR5-Fixed | 5501-6000 | 0.6519 | 42.20 | 129.52 | 5270.43 | 0.2990 | 0.0764 | 0.3229 | 0.8015 |
| PPO-LR5-Fixed | 5001-6000 | 0.6506 | 43.40 | 131.21 | 5331.75 | 0.3059 | 0.0765 | 0.3572 | 0.7933 |

### 7.1 初始500轮 vs 末500轮变化（含全部升降，不隐藏不利结果）

| 系列 | 首500 Reward | 末500 Reward | ΔReward | 首500 SR% | 末500 SR% | ΔSR pp | 首500 L ms | 末500 L ms | ΔL ms | 末500 SLE_train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original PPO | 0.5494 | 0.6730 | 0.1235 | 47.20 | 52.60 | 5.40 | 175.09 | 122.50 | -52.59 | 0.3810 |
| PPO-E | 0.6332 | 0.6811 | 0.0479 | 48.00 | 48.00 | 0.00 | 139.69 | 119.33 | -20.36 | 0.3511 |
| PPO-LR5-Decay | 0.5471 | 0.6736 | 0.1265 | 48.80 | 53.60 | 4.80 | 176.07 | 123.45 | -52.61 | 0.3871 |
| PPO-LR5-Fixed | 0.5478 | 0.6519 | 0.1040 | 47.00 | 42.20 | -4.80 | 175.51 | 129.52 | -45.99 | 0.2990 |

### 7.2 末1000轮稳定性分析（5001–6000；趋势斜率基于逐Episode真实值/精确M100窗口）

| 系列 | 末1000 Reward | Reward M100斜率/ep | Reward M100 std | Reward M200 std | SR% | L_success ms | SR斜率 pp/ep | L斜率 ms/ep | 末1000 Max Node Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original PPO | 0.6736 | 0.000008 | — | — | 53.00 | 122.67 | 0.000052 | -0.003317 | 0.3526 |
| PPO-E | 0.6818 | 0.000008 | — | — | 48.50 | 119.39 | -0.002799 | 0.000805 | 0.2431 |
| PPO-LR5-Decay | 0.6725 | 0.000008 | — | — | 52.40 | 123.93 | 0.002843 | -0.000213 | 0.2458 |
| PPO-LR5-Fixed | 0.6506 | 0.000013 | — | — | 43.40 | 131.21 | -0.001708 | -0.007685 | 0.3572 |

完整 8 窗口×4 主系列全部指标（含 reward std、M100/M150/M200 std/slope、动作/专家分布）见 `data/training_window_metrics.csv`、`data/training_action_concentration.csv`、`data/training_first_last_summary.csv`、`data/training_reward_curves_m100_m150_m200.csv`。

## 八、两组 5e-4 学习率实验的闭环测试触发判断

### PPO-LR5-Decay
- 规则判断：**qualifies=True**；触发项：['last500_5501_6000:D_joint_sle_train', 'F_mid_learning_potential:2501-3000+3001-3500;3001-3500+3501-4000']；C1=执行；Val-Seen=执行。完整判断报告：`LR5_DECAY_EVALUATION_DECISION.md` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_e_lr5/LR5_DECAY_EVALUATION_DECISION.md`；窗口数据 `data/ppo_lr5_decay_lr5_decision_windows.csv`。
  - 最后500 (5501–6000)：Original Reward 0.6730 / SR 52.60% / L 122.50 ms / SLE_train 0.3810；新 Reward 0.6736 / SR 53.60% / L 123.45 ms / SLE_train 0.3871；ΔReward 0.0007，ΔSR 1.00 pp，ΔL 0.95 ms，ΔSLE_train 0.0061；A/B/C/D/E=[False, False, False, True, False]。
  - 最后1000 (5001–6000)：Original Reward 0.6736 / SR 53.00% / L 122.67 ms / SLE_train 0.3837；新 Reward 0.6725 / SR 52.40% / L 123.93 ms / SLE_train 0.3779；ΔReward -0.0011，ΔSR -0.60 pp，ΔL 1.25 ms，ΔSLE_train -0.0058；A/B/C/D/E=[False, False, False, False, False]。
  - 条件F：satisfied=True；满足窗口=['2501-3000', '3001-3500', '3501-4000', '5501-6000']；相邻满足对=[['2501-3000', '3001-3500'], ['3001-3500', '3501-4000']]。
### PPO-LR5-Fixed
- 规则判断：**qualifies=False**；触发项：无；C1=不执行；Val-Seen=不执行。完整判断报告：`LR5_FIXED_EVALUATION_DECISION.md` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_e_lr5/LR5_FIXED_EVALUATION_DECISION.md`；窗口数据 `data/ppo_lr5_fixed_lr5_decision_windows.csv`。
  - 最后500 (5501–6000)：Original Reward 0.6730 / SR 52.60% / L 122.50 ms / SLE_train 0.3810；新 Reward 0.6519 / SR 42.20% / L 129.52 ms / SLE_train 0.2990；ΔReward -0.0211，ΔSR -10.40 pp，ΔL 7.02 ms，ΔSLE_train -0.0820；A/B/C/D/E=[False, False, False, False, False]。
  - 最后1000 (5001–6000)：Original Reward 0.6736 / SR 53.00% / L 122.67 ms / SLE_train 0.3837；新 Reward 0.6506 / SR 43.40% / L 131.21 ms / SLE_train 0.3059；ΔReward -0.0230，ΔSR -9.60 pp，ΔL 8.54 ms，ΔSLE_train -0.0778；A/B/C/D/E=[False, False, False, False, False]。
  - 条件F：satisfied=False；满足窗口=[]；相邻满足对=[]。
- 说明：条件 F 要求至少两个相邻的 1001–6000 非重叠 500轮窗口同时满足 A–E；该预注册筛选仅用于节约闭环测试资源，不是统计显著性标准；两组结果均完整保留并报告。

## 九、PPO-E 对同专家节点选择的改善情况与动作集中/策略退化检查

### 9.1 Val-Seen 闭环 PPO-E 机制统计（真实逐任务/逐决策步；历史 Original Dev-300 诊断仅作参考，不混用口径）

| 指标 | PPO-E Val-Seen | 历史 Original PPO Dev-300 诊断 |
|---|---:|---:|
| 同专家非最低时延选择率 | 0.0000 | 0.1301（Dev-300 ep6000） |
| 同专家最低时延命中率 | 1.0000 | 0.8699（Dev-300 ep6000） |
| 同专家平均时延遗憾 ms | 0.0000 | 5.5332（Dev-300 ep6000） |
| 同专家时延遗憾 P50/P90/P95 ms | 0.000 / 0.000 / 0.000 | P50 0 / P90 12.044 / P95 50.654（Dev-300） |
| 掩码触发率（可行决策步） | 1.0000 | 不适用于原始 PPO（无掩码） |
| 掩码触发率（全部决策步） | 1.0000 | — |
| 平均可行动作数 before→after | 9.9654 → 5.0000 | — |
| 被删除动作总数 / 每步均值 | 869461 / 4.9654 | — |
| 被支配动作被选中次数 | 0 | 历史诊断 2554/19801 步被支配（12.90%） |
| 能耗权衡保留候选 / 等时延保留候选 | None / None | — |

### 9.2 相对 Original PPO 的成败翻转与共同成功任务时延变化

- 共同成功任务数=1008；PPO-E 新增成功=207，新增失败（仅Original成功）=347，净翻转=-140；两者均失败=936。
- 共同成功任务平均单步时延变化（PPO-E - Original）=2.1253 ms；PPO-E 更低比例=0.4187。
- 掩码前后专家类别平均可行动作保留（Val-Seen）：{"small": {"before_mean": 1.9770135291799684, "after_mean": 1.0}, "medium": {"before_mean": 1.998052574770278, "after_mean": 1.0}, "ts": {"before_mean": 1.9966533982855805, "after_mean": 1.0}, "tm": {"before_mean": 1.995494080626831, "after_mean": 1.0}, "large": {"before_mean": 1.9982124806542434, "after_mean": 1.0}}。
- 掩码前后 MEC/专家动作分布：见 `data/val_seen_action_distribution.csv`（PPO-E max_node_share=0.2590, entropy=0.7064）。

### 9.3 PPO-E 训练期机制窗口统计

| 窗口 | 掩码触发Ep数 | 触发步数/可行步 | 每ep触发率(可行) | 删除动作/ep均值 | 可行前→后 | 同专家非最低率 | 平均遗憾 ms | 最大节点占比 |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| 1-500 | 500 | 34118/34118 | 1.0000 | 4.9753 | 9.9753→5.0000 | 0.0000 | 0.000 | 0.1593 |
| 1001-1500 | 500 | 33137/33137 | 1.0000 | 4.9818 | 9.9818→5.0000 | 0.0000 | 0.000 | 0.2022 |
| 2501-3000 | 500 | 34451/34451 | 1.0000 | 4.9747 | 9.9747→5.0000 | 0.0000 | 0.000 | 0.2599 |
| 3501-4000 | 500 | 32083/32083 | 1.0000 | 4.9779 | 9.9779→5.0000 | 0.0000 | 0.000 | 0.2865 |
| 4501-5000 | 500 | 31277/31277 | 1.0000 | 4.9779 | 9.9779→5.0000 | 0.0000 | 0.000 | 0.2913 |
| 5001-5500 | 500 | 30644/30644 | 1.0000 | 4.9808 | 9.9808→5.0000 | 0.0000 | 0.000 | 0.2747 |
| 5501-6000 | 500 | 32941/32941 | 1.0000 | 4.9745 | 9.9745→5.0000 | 0.0000 | 0.000 | 0.2323 |
| 5001-6000 | 1000 | 63585/63585 | 1.0000 | 4.9777 | 9.9777→5.0000 | 0.0000 | 0.000 | 0.2431 |

### 9.4 动作集中与策略退化风险检查

| 系列 | 首500 Max Node Share | 末500 Max Node Share | 末500 熵 | 末500 高集中任务占比 | 末1000 Max Node Share | 是否达到高集中阈值(>=0.8或熵<=0.3) |
|---|---:|---:|---:|---:|---:|---|
| Original PPO | 0.1399 | 0.3419 | 0.6764 | 0.3080 | 0.3526 | False |
| PPO-E | 0.1593 | 0.2323 | 0.7988 | 0.2240 | 0.2431 | False |
| PPO-LR5-Decay | 0.1240 | 0.2766 | 0.8285 | 0.1620 | 0.2458 | False |
| PPO-LR5-Fixed | 0.1431 | 0.3229 | 0.8015 | 0.1600 | 0.3572 | False |
- 解读原则：最大节点占比较高只作为风险提示，不能单独认定策略坍塌；需结合 SR/时延/奖励同步变化及高集中任务占比综合判断（见 `data/training_first_last_summary.csv` 与闭环动作分布）。

## 十、Dev-300 C1 筛选结果

| 算法 | C1 Episode | Dev-300 AvgReward | SR% | L_success ms | C_success ms | SLE(aux) | 选中复制 SHA 一致 |
|---|---:|---:|---:|---:|---:|---:|---|
| PPO-E | 6000 | 0.6935659760 | 48.00 | 115.01 | 4736.80 | 0.3558 | True |
| PPO-LR5-Decay | 5500 | 0.7001124425 | 50.67 | 110.12 | 4733.26 | 0.3811 | True |
- 候选全部结果（11 checkpoint ×300 任务）见 `dev300/{task}_dev300_all_candidates.csv`；C1 报告 `dev300/DEV300_C1_SELECTION_REPORT_{task}.md`；C1 仅按完整精度 Dev-300 平均原始 K10-A 奖励最大选择，并列按更高SR→更低L_success→更低episode→算法固定顺序；未使用 SLE/Val-Seen 信息；PPO-E C1 使用与训练一致物理支配掩码。

## 十一、Val-Seen 完整闭环结果（真实已执行算法）

| 策略 | Group | C1/参考Ep | AvgReward | SR% | L_success ms | C_success ms | SLE | N_success | 动作计数可用 | Max Node Share |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Original PPO | historical_PPO | 6000 | 0.6891 | 54.24 | 116.76 | 5883.61 | 0.3999 | 1355/2498 | True | 0.3790 |
| PPO-A | historical_PPO | 6000 | 0.6923 | 48.80 | 113.48 | 5312.57 | 0.3634 | 1219/2498 | True | 0.3275 |
| PPO-B | historical_PPO | 1000 | 0.7325 | 47.60 | 96.58 | 4458.29 | 0.3726 | 1189/2498 | True | 0.2594 |
| PPO-C | historical_PPO | 6000 | 0.6667 | 48.72 | 124.16 | 5862.59 | 0.3511 | 1217/2498 | True | 0.4183 |
| PPO-E | new_DRL | 6000 | 0.6837 | 48.64 | 118.67 | 5605.10 | 0.3565 | 1215/2498 | True | 0.2590 |
| PPO-LR5-Decay | new_DRL | 5500 | 0.6985 | 54.12 | 112.80 | 5710.22 | 0.4039 | 1352/2498 | True | 0.2536 |
| Min-Latency | Fixed |  | 0.7450 | 48.24 | 91.03 | 4265.80 | 0.3836 | 1205/2498 | False | — |
| Max-Quality-SR | Fixed |  | 0.5672 | 58.33 | 171.99 | 8887.21 | 0.3576 | 1457/2498 | False | — |
| RAGA-SR | Fixed |  | 0.7449 | 49.04 | 91.07 | 4256.59 | 0.3899 | 1225/2498 | False | — |

- 闭环一致性/完整性审计：all_pass=True；详见 `CLOSED_LOOP_METRICS_AUDIT.md` 与 `val_seen_completeness_audit.csv`。历史7策略任务行重算与历史metrics最大差=9.095e-13。
- 历史固定策略 Min-Latency/Max-Quality-SR/RAGA-SR 的 selected_mec_counts 历史记录为 UNAVAILABLE，动作集中度仅对可用算法统计，不伪造。
- 若两组 LR5 未触发闭环规则，则本表不包含它们（无虚构数值），其完整训练结果见第七、八节及对应决策报告。


## 十二、与 Original PPO、PPO-A/B/C 及固定策略的对比

### 12.1 新执行算法 vs 历史参考（绝对差/相对变化）

| 新算法 | 参考 | ΔAvgReward | ΔRel% | ΔSR pp | ΔL_success ms | ΔRel% | ΔC_success ms | ΔSLE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PPO-E | Original PPO | -0.0054 | -0.78% | -5.60 | +1.91 | +1.63% | -278.51 | -0.0434 |
| PPO-E | PPO-A | -0.0086 | -1.24% | -0.16 | +5.19 | +4.58% | +292.53 | -0.0069 |
| PPO-E | PPO-B | -0.0488 | -6.66% | +1.04 | +22.09 | +22.87% | +1146.81 | -0.0160 |
| PPO-E | PPO-C | +0.0170 | +2.55% | -0.08 | -5.49 | -4.42% | -257.49 | +0.0054 |
| PPO-E | Min-Latency | -0.0613 | -8.23% | +0.40 | +27.64 | +30.36% | +1339.30 | -0.0271 |
| PPO-E | Max-Quality-SR | +0.1165 | +20.54% | -9.69 | -53.32 | -31.00% | -3282.11 | -0.0010 |
| PPO-E | RAGA-SR | -0.0612 | -8.21% | -0.40 | +27.60 | +30.31% | +1348.51 | -0.0334 |
| PPO-LR5-Decay | Original PPO | +0.0094 | +1.36% | -0.12 | -3.96 | -3.39% | -173.39 | +0.0039 |
| PPO-LR5-Decay | PPO-A | +0.0062 | +0.89% | +5.32 | -0.67 | -0.59% | +397.65 | +0.0405 |
| PPO-LR5-Decay | PPO-B | -0.0340 | -4.64% | +6.53 | +16.23 | +16.80% | +1251.93 | +0.0313 |
| PPO-LR5-Decay | PPO-C | +0.0318 | +4.77% | +5.40 | -11.35 | -9.14% | -152.38 | +0.0528 |
| PPO-LR5-Decay | Min-Latency | -0.0465 | -6.25% | +5.88 | +21.77 | +23.92% | +1444.42 | +0.0203 |
| PPO-LR5-Decay | Max-Quality-SR | +0.1313 | +23.15% | -4.20 | -59.19 | -34.41% | -3176.99 | +0.0463 |
| PPO-LR5-Decay | RAGA-SR | -0.0464 | -6.23% | +5.08 | +21.74 | +23.87% | +1453.63 | +0.0140 |

### 12.2 配对 map-cluster Bootstrap（10000次，seed=20261222，按 map_id 聚类；A=新算法，B=历史参考）

| A | B | Metric | Diff(A-B) | 95% CI low | 95% CI high | CI excludes 0 |
|---|---|---|---:|---:|---:|---|
| ppo_e | orig_ppo | avg_reward | -0.0054 | -0.0199 | 0.0129 | False |
| ppo_e | orig_ppo | sr | -0.0560 | -0.0809 | -0.0326 | True |
| ppo_e | orig_ppo | success_single_step_latency_ms | 1.9055 | -6.3872 | 8.8906 | False |
| ppo_e | orig_ppo | success_cumulative_latency_ms | -278.5105 | -709.3619 | 146.2791 | False |
| ppo_e | orig_ppo | sle | -0.0434 | -0.0617 | -0.0244 | True |
| ppo_e | raga_sr | avg_reward | -0.0612 | -0.0692 | -0.0514 | True |
| ppo_e | raga_sr | sr | -0.0040 | -0.0285 | 0.0164 | False |
| ppo_e | raga_sr | success_single_step_latency_ms | 27.6003 | 23.0598 | 31.5806 | True |
| ppo_e | raga_sr | success_cumulative_latency_ms | 1348.5079 | 948.2162 | 1745.9659 | True |
| ppo_e | raga_sr | sle | -0.0334 | -0.0522 | -0.0184 | True |
| ppo_lr5_decay | orig_ppo | avg_reward | 0.0094 | -0.0060 | 0.0248 | False |
| ppo_lr5_decay | orig_ppo | sr | -0.0012 | -0.0156 | 0.0161 | False |
| ppo_lr5_decay | orig_ppo | success_single_step_latency_ms | -3.9582 | -10.4180 | 2.3363 | False |
| ppo_lr5_decay | orig_ppo | success_cumulative_latency_ms | -173.3911 | -540.1024 | 197.9436 | False |
| ppo_lr5_decay | orig_ppo | sle | 0.0039 | -0.0096 | 0.0208 | False |
| ppo_lr5_decay | raga_sr | avg_reward | -0.0464 | -0.0625 | -0.0338 | True |
| ppo_lr5_decay | raga_sr | sr | 0.0508 | 0.0303 | 0.0745 | True |
| ppo_lr5_decay | raga_sr | success_single_step_latency_ms | 21.7366 | 16.0809 | 28.9513 | True |
| ppo_lr5_decay | raga_sr | success_cumulative_latency_ms | 1453.6274 | 1084.8058 | 1931.9167 | True |
| ppo_lr5_decay | raga_sr | sle | 0.0140 | -0.0029 | 0.0310 | False |

## 十三、与已有兼容四种 DRL baseline 的对比（可选，仅当此前实验已完成并经独立核查）

| 策略 | AvgReward | SR% | L_success ms | C_success ms | SLE |
|---|---:|---:|---:|---:|---:|
| ddqn_netdepth_fixedlr_c1 | 0.6801 | 51.52 | 117.98 | 5816.50 | 0.3785 |
| ddpg_netdepth_fixedlr_c1 | 0.7069 | 50.20 | 107.21 | 5061.78 | 0.3809 |
| td3_netdepth_fixedlr_c1 | 0.6082 | 41.79 | 144.94 | 6103.17 | 0.2816 |
| sac_netdepth_fixedlr_c1 | 0.7014 | 46.36 | 106.89 | 4433.76 | 0.3521 |
| PPO-E（本次） | 0.6837 | 48.64 | 118.67 | 5605.10 | 0.3565 |
| PPO-LR5-Decay（本次） | 0.6985 | 54.12 | 112.80 | 5710.22 | 0.4039 |
- 数据来源为此前 K11-A-Baseline-Final 独立实验已核查的 Val-Seen 4 算法指标文件（只读复用，未重训/重测）；若其尚未完成或未通过核查，本表不包含。

## 十四、是否同步提升及是否值得采用 PPO-E / 5e-4 学习率

### 14.1 奖励、SR、时延、SLE 是否同步提升（PPO-E vs Original PPO）

- ΔAvgReward -0.005398（下降/持平），ΔSR -5.60 pp（下降/持平），ΔL_success +1.91 ms（升高/未改善），ΔSLE -0.0434（下降/持平）。
- **判定**：未实现四项全部同步改善（按真实差值如实说明，不因单指标排名而忽略其他指标）；具体见第十二节与Pareto前沿。

### 14.2 是否值得继续采用 PPO-E

- 基于 Val-Seen（Reward ↓、SR ↓、L ↑、SLE ↓）与同专家遗憾/掩码触发统计：**当前证据下建议谨慎评估/不作为唯一替代，仅作为机制研究候选**；单 seed 与单次 C1 选择存在不确定性。

### 14.3 是否值得采用 5e-4 初始或固定学习率

- **PPO-LR5-Decay**：训练最后500 Reward 0.6736 vs Original 0.6730，SR 53.60% vs 52.60%，L 123.45 vs 122.50 ms；闭环触发条件=True（['last500_5501_6000:D_joint_sle_train', 'F_mid_learning_potential:2501-3000+3001-3500;3001-3500+3501-4000']）。值得进一步研究/保留该LR设置。
- **PPO-LR5-Fixed**：训练最后500 Reward 0.6519 vs Original 0.6730，SR 42.20% vs 52.60%，L 129.52 vs 122.50 ms；闭环触发条件=False（无）。按预注册规则未显示需进入闭环的足够改进，不建议直接替换原始学习率。

## 十五、当前实验的局限性

1. 三组训练均为单随机种子 seed=42，未做多 seed 稳定性/置信区间训练复现；结论受初始化随机性影响。
2. LR5 两组是否进入闭环由预注册训练筛选条件决定（条件 A–F），属于节省计算资源的自动筛选，可能带来选择偏差（selection bias）；未触发组没有 Val-Seen 结果，不能仅凭训练曲线断言其闭环优劣。
3. 同专家物理支配是保守即时成本支配（同专家模型/输入→同导航动作；节点选择仅改变时延/能耗/累计量）；未证明完整有限样本 MDP 全局最优性；不同专家、能耗权衡、等时延均保留原动作。
4. 训练 SLE_train 代理指标不是 Val-Seen 闭环 SLE，不能替代闭环结果；训练曲线不等于闭环泛化。
5. 历史对照（Original PPO/PPO-A/B/C/D1/D3/FixedLR/固定策略）只读复用，未重新训练/重复测试；历史固定策略部分 MEC 节点计数不可用；历史 Original PPO 缺少逐Episode同专家遗憾/掩码触发统计，仅使用历史 Dev-300 诊断摘要对比且不伪造曲线。
6. PPO-E 与训练筛选规则共同增加研究自由度；单 seed + 自动触发判断应视为机制探索与超参对照，不是最终统计显著性证明。

## 十六、下一阶段建议

- 若 PPO-E Val-Seen 显示奖励/SLE 改善且 SR 不退化、同专家非最低选择率显著下降：建议在独立新实验中用多随机种子（≥3）与独立 Test/Val-Unseen 验证，并保留物理支配保守规则与消融（无掩码、仅推理掩码、训练+推理掩码）。
- 对 5e-4 LR 两组：若未触发闭环，可分析训练前期/中期改善与后期回落机制，考虑 LR warmup/衰减形状或学习率扫描；不要依据单次筛选无限调参，需预注册多 seed 对照。
- 对物理支配规则进一步核查：若未来环境加入队列/切换/资源竞争或节点身份相关状态，需要重新证明支配条件并扩展规则；当前报告仅适用于现有 env17 静态部署/无队列实现。
- 所有后续实验应继续保留完整原始日志、失败与不利结果，不隐藏、不把未执行评估写成完成。

## 十七、图表与文件清单

- 图1 `fig1_four_ppo_m100_convergence`；图2 `fig2_reward_convergence_m100_m150_m200`（含 `_reward_ylim_0.5_1.0`）；图3 `fig3_lr_ablation_2x3`；图4 `fig4_mechanism_comparison_2x3`；图5 `fig5_ppo_e_mechanism_diagnostics`；图6 `fig6_val_seen_closed_loop_bars`；图7 `fig7_val_seen_sr_latency_pareto`。全部 PNG(320dpi)+PDF+`plots/source/fig*_source.csv`，清单 `plots/plot_manifest.json`。
- 训练/分析 CSV：`data/training_window_metrics.csv`、`training_first_last_summary.csv`、`training_reward_curves_m100_m150_m200.csv`、`training_action_concentration.csv`、`training_episode_action_curves.csv`、`ppo_e_mechanism_episodes.csv`、`ppo_e_mechanism_windows.csv`、`training_analysis_summary.json`。
- 决策：`LR5_DECAY_EVALUATION_DECISION.md`、`LR5_FIXED_EVALUATION_DECISION.md`、`data/ppo_lr5_*_lr5_decision*.json/csv`。
- 闭环：`dev300/*`、`val_seen/*`、`data/val_seen_all_metrics.csv`、`val_seen_action_distribution.csv`、`val_seen_failure_statistics.csv`、`val_seen_pareto_front.csv`、`bootstrap_val_seen_paired.csv`、`val_seen_ppo_e_same_expert_analysis.json/csv`、`val_seen_task_rows_all.csv.gz`、`CLOSED_LOOP_METRICS_AUDIT.md`、`val_seen_completeness_audit.csv`。
- 审计：`CONFIG_CONSISTENCY_AUDIT.md`、`audit/unit_test_results.json`、`audit/smoke/*`、`audit/*_training_audit.json`、`audit/lr_audit*.csv`、`audit/checkpoint_manifest.csv`、`reports/`、`logs/RECOVERY_LOG.md`。
- 服务器 checkpoint（大文件不提交 Git）：`/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/<task>/last.pt`、`stage_500.pt`…`stage_6000.pt`、`checkpoints/milestone_*.pt`。
- GitHub 推送：最后一次 stage=3_ppo_lr5_decay commit=6376259bada5389e08c4da56c01476150af0fb3d remote_verified=True；阶段记录见 `ops/push_status.json`。
- 范围声明：本次未运行 Val-Unseen/Test；未修改奖励/状态/动作/专家/预测器；未重训历史模型；未自动替换任何既有 Baseline。
