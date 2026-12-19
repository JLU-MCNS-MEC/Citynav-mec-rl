# K11-B 训练报告：Joint Macro-F1 and Closed-Loop SR Features

**实验**：Stage17D-P9-K11-B（保留 K10-A 原 159 维状态（含 [154:159] Macro-F1）并追加 [159:164] 五维冻结专家闭环导航 SR Q_SR（共 164 维；不是历史 K5 164 维 suitability 状态））  
**训练状态**：全部 3 算法 Episode 0→5000 已完成（见各训练日志与 `stats/DONE`）  
**奖励**：严格复用未修改的 K10-A 原始奖励 `K10Reward("K10-A", alpha=0.1, beta=0.9, lambda_hist=0.0, d_ref=400ms, gamma=1.0)`；`G_i=0.1*S_i+0.9*(1-L_i/400)`，`L_i=D_i/T_i`（T_i>0），T_i=0 零服务失败奖励严格 0；无成功门控、失败退款、裁剪、历史 SR 分母或其他修改。

## 1. 实验配置与一致性审计

- 训练任务/轮转顺序、seed=42、网络结构、超参数、环境、专家池（stage14r 5 专家）、冻结预测器（J1A_M/J1BC_M）与 K10-A 完全一致。
- 初始化：全部 6 个 K11 训练进程从 Episode 0 独立随机初始化，未加载 K10-A 或其他历史 DRL 权重；resume 仅接受同 K11 变体 checkpoint。
- 状态构造与切片断言：见 `K11_PRETRAIN_STATE_AND_REWARD_AUDIT.md` 与 `data/k11_pretrain_audit.json`（K11-B 前 159 维与 K10-A 完全一致、最后五维 Q_SR、Macro-F1 仍在 154:159、切片最大差异 0.0、Actor/Critic/Replay/PPO 输入维度 164 验证通过）。
- 奖励恒等性：每回合运行期断言 `sum(step_rewards)==episode_reward==ref_k10a`，单元测试与 3 条真实确定性轨迹对比 K10-A/K11-A/K11-B 奖励差 0.0；零服务边界一致。

## 2. 训练统计（首/末窗口，非仅最后 M100）

| 算法 | Episodes | First500 Reward | First500 SR | First500 L(ms) | Last500 Reward | Last500 SR | Last500 L(ms) | Last1000 Reward | Last1000 SR | ΔReward(L500-F500) | Last500 Reward Std |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DQN | 5000/5000 | 0.5474 | 48.60% | 177.18 | 0.6816 | 54.20% | 116.94 | 0.6700 | 52.80% | 0.1342 | 0.0849 |
| DDPG | 5000/5000 | 0.5447 | 47.20% | 176.75 | 0.5214 | 33.40% | 185.92 | 0.5148 | 32.40% | -0.0233 | 0.1260 |
| PPO | 5000/5000 | 0.5492 | 49.20% | 176.79 | 0.6603 | 52.00% | 127.47 | 0.6526 | 49.80% | 0.1111 | 0.0843 |

| 算法 | Last500 SR | Last1000 SR | SR episode std (Last500) | M100 SR std (Last500) | M100 SR min | M100 SR max | ΔLatency(ms,L500-F500) | ΔReward(L1000-F1000) |
|---|---|---|---|---|---|---|---|---|
| DQN | 54.20% | 52.80% | 0.4982 | 0.0795 | 0.3700 | 0.7200 | -60.24 | 0.1163 |
| DDPG | 33.40% | 32.40% | 0.4716 | 0.0459 | 0.2200 | 0.4100 | 9.17 | -0.0356 |
| PPO | 52.00% | 49.80% | 0.4996 | 0.0517 | 0.4200 | 0.6200 | -49.32 | 0.0894 |

说明：成功率与成功任务平均单步时延按成功任务条件统计；单步时延为各成功任务 `L_i=D_i/T_i` 的任务等权平均；每回合只有成功才记成功时延，失败/零服务记 null 不按 0 参与。

## 3. 与 K10-A 同算法训练窗口对照

| 算法 | K10-A Last500 Reward | K11-B Last500 Reward | ΔReward | K10-A Last500 SR | K11-B Last500 SR | K10-A Last500 L(ms) | K11-B Last500 L(ms) |
|---|---|---|---|---|---|---|---|
| DQN | 0.6868 | 0.6816 | -0.0053 | 56.20% | 54.20% | 116.54 | 116.94 |
| DDPG | 0.6899 | 0.5214 | -0.1685 | 52.00% | 33.40% | 114.92 | 185.92 |
| PPO | 0.6465 | 0.6603 | 0.0139 | 57.40% | 52.00% | 132.10 | 127.47 |

注意：K10-A 与 K11 结果来自同一 seed=42 单次训练；训练窗口差异仅作描述性比较，不构成多随机种子稳定性证明。
**训练退化标注**：检测到以下 run 末段相对首段未改善或明显退化（保留原始结果、未修改配置或挑选 seed）：DDPG（first500 reward=0.5447/SR=47.20% → last500 reward=0.5214/SR=33.40%）。其对应 checkpoint 的闭环评估仍按预先固定流程完整报告。

## 4. 日志、Checkpoint 与完整性

- 每回合训练日志字段覆盖任务要求：episode/algorithm/experiment_id/task_id/success/termination_reason/episode_reward/sum_step_rewards/navigation_steps/valid_mec_service_count/cumulative_e2e_ms/avg_single_step_latency_ms/success_single_step_latency_ms/success_cumulative_e2e_ms/no_feasible_mec_count/remaining_energy/expert_selection_counts 及原有损失/ALPHA/熵等诊断；全量原始日志位于服务器 `/data/citynav_mec/runs/p9_k/k11/K11-B/D_ppo/history.jsonl`，仓库内提交完整无损压缩副本 `k11a_sr_replace/training/<algo>/history.jsonl.gz`（及 K11-B 对应目录）与摘要/状态/checkpoint 清单。
- 完整 checkpoint（网络、优化器、episode/global_step、RNG 状态、历史 SR 窗口、Replay/PPO buffer 状态、配置与版本）原子保存于服务器 `/data/citynav_mec/runs/p9_k/k11/`，路径/Episode/SHA256/大小见各 `checkpoint_manifest.json` 与 `manifests/K11_TRAINING_ARTIFACT_MANIFEST.json`；大型 checkpoint 与 Replay 不提交普通 Git。
- 训练期奖励恒等性最大误差、零服务计数、buffer audit 见 `training/training_summary.json`；运行期 `NUMERIC_FAILURE.json` 不存在。

## 5. K11-B 常数五维特征与归一化/偏置吸收分析

- Q_SR 五维为冻结常数向量 mean=0.4873, std=0.0976；与 Macro-F1 向量 Pearson r≈0.9193。
- 预处理检查：DRL 网络输入直接为原始状态，第一层 `Linear(164,256)`，无额外输入标准化；预测器内部 NORM 仅作用于预测器自身特征（state129 等），专家质量维在预测器之后原始拼接，真实状态切片误差 0.0，信息未被归一化消除。
- 偏置吸收：对第一层线性层，常数五维贡献 `W_const @ q_SR` 是每个隐单元的固定偏置；其梯度等价于固定偏置更新，不能提供任务特定信息；但网络仍可通过下游权重编码固定的专家质量偏好（如优先选择对应高 Q_SR 专家类型的 MEC），且 K11-B 同时提供 Macro-F1 与 Q_SR 两种相关但不同的固定信号，可学习两者相对权重。该性质决定任何性能变化应解释为固定先验特征及其维度/参数化效应，而非动态任务级专家质量预测。

## 6. 结论摘要

- K11-B 3 算法均完成 5000 Episode 训练并通过奖励恒等式/零服务/审计；训练曲线与最终统计见 `K11B_SR_APPEND_TRAINING_REPORT.md` 表格、`data/k11_training_stats.json`、`plots/fig1_*`、`plots/fig2_*`。
- 本报告仅总结训练阶段；Dev-300 与 Val-Seen 闭环结果见 `K11_DEV300_CHECKPOINT_SELECTION.md` 与 `K11_VAL_SEEN_CLOSED_LOOP_REPORT.md`。
