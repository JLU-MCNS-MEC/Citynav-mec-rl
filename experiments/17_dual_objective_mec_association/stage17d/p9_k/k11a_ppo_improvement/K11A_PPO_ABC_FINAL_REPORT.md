# K11-A PPO 第一轮算法改进训练阶段最终报告（K11-A-PPO-A / B / C）

- 生成时间：2026-12-25 17:25:05
- **范围变更（用户最新指令，2026-12-25）**：本次仅需完成训练；**不开展 Dev-300 C1 筛选、Val-Seen 2498 闭环验证及任何其他闭环评测**。因此本报告**只报告真实训练日志、训练指标、诊断指标与 checkpoint**，不报告、不声称任何闭环/部署性能；原计划中的 Dev-300/Val-Seen 闭环图表与结果未生成。
- 训练协议保持原始 K11-A PPO 控制变量：三组均从 Episode 0 随机初始化（未加载原始 PPO/其他 DRL 权重），seed=42，训练至 6000 Episode；159 维状态、10 维 MEC 动作及可行性掩码、K10-A 原始奖励、冻结预测器/五专家池、任务采样/顺序、基础网络与 PPO 超参（gamma=1.0, ppo_gae_lambda=0.99, clip=0.2, rollout=2048, minibatch=128, epochs=4, lr=3e-4→1e-4 over 4000, entropy=0.001, target_kl=0.02, value_loss_coef=0.5, grad_clip=1.0, Adam）与 Episode 边界/终截断机制均不变。
- 原始 K11-A PPO 仅复用历史训练日志（<=6000 Episode）作训练曲线对照；未重训、未重新选择。三组改进严格单因素：A 仅加 Actor 物理优势排序辅助损失；B 仅改 Actor 参数化为 RAGA-SR 加性先验+残差；C 仅改 Critic 为双目标分解双头；无 A/B/C 组合、无其他 DRL 训练、无 Val-Unseen。

## 核心结论摘要

- **K11-A-PPO-A (PD-PPO)**：训练 6000 Episode 完成（stage_6000 checkpoint 已保存，SHA256 `c4f655c155e64079...`）；last50 Reward=0.6738、SR=46.00%、L_succ=119.53ms、SLE=0.3363、LCSR@120=20.00%；last1000 Reward=0.6764、SR=48.30%、L_succ=120.08ms。
- **K11-A-PPO-B (PGRPPO)**：训练 6000 Episode 完成（stage_6000 checkpoint 已保存，SHA256 `cbd5f49ed60ad312...`）；last50 Reward=0.6850、SR=40.00%、L_succ=113.64ms、SLE=0.2977、LCSR@120=26.00%；last1000 Reward=0.6928、SR=48.60%、L_succ=111.90ms。
- **K11-A-PPO-C (DC-PPO)**：训练 6000 Episode 完成（stage_6000 checkpoint 已保存，SHA256 `b287861e60d88069...`）；last50 Reward=0.6564、SR=50.00%、L_succ=124.51ms、SLE=0.3599、LCSR@120=22.00%；last1000 Reward=0.6486、SR=48.10%、L_succ=131.96ms。
- **原始 K11-A PPO（历史复用 <=6000）**：last50 Reward=0.6735、SR=46.00%、L_succ=119.53ms、SLE=0.3363；last1000 Reward=0.6736、SR=53.00%。
- 以上均为训练 episode 日志窗口指标（并非 Dev-300/Val-Seen 闭环测试指标）；未做闭环验证，不能据此宣称部署收益或统计显著提升。

## 1. 研究背景与原 PPO 诊断问题（训练侧）

- 此前 K11-A-PPO-Diagnostic 指出：标准 PPO 对同专家 MEC 节点物理优势关系利用不足、对已知通信计算及专家历史质量先验利用不足、单一标量 Critic 对成功/时延两类反馈的多目标价值近似可能不足。
- 本轮分别对应设计三个独立单因素训练改动：A（PD-PPO）物理优势排序辅助损失、B（PGRPPO）RAGA-SR 先验引导残差 Actor、C（DC-PPO）双目标分解 Critic。
- 本轮只验证训练阶段收敛与训练诊断；闭环有效性判断所需的 Dev-300/Val-Seen 验证按用户最新指令跳过。

## 2. 三种方法数学定义与实现核查

- **A**：`P_t={(i,j): i,j∈A_t, e(i)=e(j), d_i<d_j−1e−9ms, E_i≤E_j+1e−12J}`，`w_ij=(d_j−d_i)/400`，`L_phy,t=(1/|P_t|)Σ w_ij softplus(z_j,t−z_i,t)`（无对为0），`Loss_A=Loss_original_PPO+0.1 L_phy`；候选信息/pair mask与权重随 transition 存入 buffer，不在更新时从环境当前状态重算。
- **B**：`U_prior(m,t)=0.1 Q_m+0.9(1−d_m,t/400)`，`z_m,t=10.0 U_prior(m,t)+Delta_theta(s_t,m)`，残差末层权重/偏置初始化为 0（Episode 0 随机初始化 backbone/Critic，无预训练 DRL 权重）；采样、old_log_prob、new log_prob、ratio、entropy/KL/clip 全部使用融合 masked 策略；先验无梯度、无 KL 正则、无动态 beta、无双 Critic/A 损失。
- **C**：共享 body 不变，Critic 改为独立 `v_s`、`v_l` 两个 `Linear(256,1)` 头；`r_S=1{terminal success}`，`r_L=r_latency/0.9+1{terminal and T>0}`，满足 `r_original=0.1 r_S+0.9 r_L`；双头各自 GAE(gamma=1, lambda=0.99)，`A_combined=0.1A_S+0.9A_L` 后按原协议全局标准化+clamp[-10,10]；`L_V=0.5(MSE(V_S,ret_S)+MSE(V_L,ret_L))`，`Loss_C=Loss_PPO_pi+0.5 L_V`。

## 3. 与原始 PPO 控制变量核查

- 控制变量清单见 `data/controlled_variables.csv`（44 行）与 `reports/PPO_BASELINE_CONFIGURATION_AUDIT.md`；审计确认实际 PPO 使用 `ppo_gae_lambda=0.99`（通用配置中的 `gae_lambda=0.95` 未被原实现使用）、rollout=2048/minibatch=128/epochs=4、lr 调度及 episode 边界机制一致。
- 参数量：A/B `ActorCritic17` = **109,579**；C `DualCriticActorCritic17` = **109,836**（共享 body + Actor 不变，仅 Critic 双头多 257 参数）。
- 三组均从 Episode 0 全新随机初始化开始训练；未加载任何历史 DRL Actor/Critic 权重；仅冻结环境专家/预测器按原样加载。

## 4. 训练正确性与 smoker 验证

- 单元测试 7/7 PASS（`reports/UNIT_TEST_OUTPUT.txt`）：A 物理对与梯度方向；B 零残差初始化及确定性 argmax 复现 RAGA-SR；C 奖励分解恒等；A/B/C PPO update；可行 masked 概率归一与非法动作零概率；空可行掩码处理；checkpoint 结构与参数计数。
- 真实环境 smoke（独立目录，未混入正式训练）：A/B/C 各 2 Episode reward 恒等误差 ≤2.22e-16；C reward_decomposition_error=0、gae_identity_error=8.88e-16、return_identity_error=8.88e-16；B 初始 residual_logit_norm=0、KL(fused||prior)=0、确定性 argmax 与 RAGA-SR 一致率 1.0；A 辅助梯度非零（smoke aux_grad≈0.0191 vs policy_grad≈0.3550）。详见 `reports/SMOKE_AND_UNIT_TEST_REPORT.md`。

## 5. 四种 PPO 6000 Episode 训练结果

注：下表为训练 episode 日志的窗口统计（`all` 为全部 ≤6000 episode；baseline 使用历史前 6000 Episode）。`LCSR@120` 按成功 episode 平均单步时延 ≤120ms 计算；所有指标仅训练口径。

| variant | window | n | Reward mean | Reward std | SR | L_succ(ms) | C_succ(ms) | SLE/SWSE | LCSR@120 |
|---|---|---|---|---|---|---|---|---|---|
| Original PPO | first10 | 10 | 0.52644 | 0.08828 | 10.00% | 111.08 | 1999.5 | 0.07501 | 10.00% |
| Original PPO | first50 | 50 | 0.54517 | 0.09055 | 48.00% | 183.60 | 8421.1 | 0.28171 | 6.00% |
| Original PPO | first500 | 500 | 0.54944 | 0.08966 | 47.20% | 175.09 | 7096.2 | 0.28605 | 2.40% |
| Original PPO | last10 | 10 | 0.66186 | 0.05599 | 30.00% | 122.86 | 5239.2 | 0.21707 | 10.00% |
| Original PPO | last50 | 50 | 0.67346 | 0.06683 | 46.00% | 119.53 | 4351.7 | 0.33629 | 24.00% |
| Original PPO | last100 | 100 | 0.68018 | 0.07916 | 56.00% | 123.01 | 4662.4 | 0.40501 | 30.00% |
| Original PPO | last1000 | 1000 | 0.67361 | 0.08295 | 53.00% | 122.67 | 5682.8 | 0.38372 | 27.70% |
| Original PPO | all | 6000 | 0.62923 | 0.09402 | 52.13% | 140.63 | 6466.4 | 0.35637 | 16.23% |
| PPO-A | first10 | 10 | 0.52644 | 0.08828 | 10.00% | 111.08 | 1999.5 | 0.07501 | 10.00% |
| PPO-A | first50 | 50 | 0.54491 | 0.09077 | 48.00% | 183.65 | 8425.3 | 0.28166 | 6.00% |
| PPO-A | first500 | 500 | 0.55175 | 0.08784 | 49.20% | 175.44 | 8017.7 | 0.29778 | 2.20% |
| PPO-A | last10 | 10 | 0.67368 | 0.06104 | 40.00% | 122.43 | 4884.3 | 0.28981 | 10.00% |
| PPO-A | last50 | 50 | 0.67383 | 0.06982 | 46.00% | 119.53 | 4747.8 | 0.33629 | 20.00% |
| PPO-A | last100 | 100 | 0.67454 | 0.08321 | 54.00% | 126.52 | 4699.8 | 0.38628 | 28.00% |
| PPO-A | last1000 | 1000 | 0.67640 | 0.08476 | 48.30% | 120.08 | 5403.0 | 0.35250 | 28.40% |
| PPO-A | all | 6000 | 0.64339 | 0.09283 | 48.08% | 134.68 | 5967.9 | 0.33513 | 18.65% |
| PPO-B | first10 | 10 | 0.64393 | 0.04175 | 0.00% | N/A | N/A | 0.00000 | 0.00% |
| PPO-B | first50 | 50 | 0.66744 | 0.06302 | 46.00% | 130.39 | 6257.8 | 0.32504 | 18.00% |
| PPO-B | first500 | 500 | 0.66835 | 0.06641 | 45.00% | 123.86 | 5246.5 | 0.32459 | 23.40% |
| PPO-B | last10 | 10 | 0.70119 | 0.06399 | 40.00% | 103.99 | 6396.3 | 0.30641 | 40.00% |
| PPO-B | last50 | 50 | 0.68497 | 0.06029 | 40.00% | 113.64 | 5246.0 | 0.29772 | 26.00% |
| PPO-B | last100 | 100 | 0.68861 | 0.06766 | 50.00% | 119.72 | 4608.1 | 0.36531 | 30.00% |
| PPO-B | last1000 | 1000 | 0.69280 | 0.07303 | 48.60% | 111.90 | 5154.2 | 0.36364 | 34.10% |
| PPO-B | all | 6000 | 0.68619 | 0.07067 | 49.72% | 116.12 | 5239.2 | 0.36727 | 31.42% |
| PPO-C | first10 | 10 | 0.52644 | 0.08828 | 10.00% | 111.08 | 1999.5 | 0.07501 | 10.00% |
| PPO-C | first50 | 50 | 0.54585 | 0.08986 | 48.00% | 183.20 | 8422.6 | 0.28215 | 6.00% |
| PPO-C | first500 | 500 | 0.54731 | 0.08621 | 46.40% | 177.57 | 7479.2 | 0.27862 | 2.20% |
| PPO-C | last10 | 10 | 0.61272 | 0.07859 | 20.00% | 132.78 | 2785.0 | 0.14025 | 10.00% |
| PPO-C | last50 | 50 | 0.65644 | 0.07916 | 50.00% | 124.51 | 4720.9 | 0.35993 | 22.00% |
| PPO-C | last100 | 100 | 0.65182 | 0.08890 | 55.00% | 131.54 | 4836.2 | 0.38722 | 24.00% |
| PPO-C | last1000 | 1000 | 0.64861 | 0.08485 | 48.10% | 131.96 | 5617.8 | 0.33819 | 18.70% |
| PPO-C | all | 6000 | 0.61883 | 0.08908 | 48.85% | 145.15 | 6383.2 | 0.32896 | 11.33% |

## 6. 训练收敛速度与稳定性

- **Original PPO (K11-A historical reuse, <=6000 ep)**：first10/50/500 Reward=0.5264/0.5452/0.5494；last50/100/1000 Reward=0.6735/0.6802/0.6736；last1000 reward std=0.08295；last1000 SR=53.00%、L_succ=122.67ms、SLE=0.38372。
- **K11-A-PPO-A (PD-PPO)**：first10/50/500 Reward=0.5264/0.5449/0.5518；last50/100/1000 Reward=0.6738/0.6745/0.6764；last1000 reward std=0.08476；last1000 SR=48.30%、L_succ=120.08ms、SLE=0.35250。
- **K11-A-PPO-B (PGRPPO)**：first10/50/500 Reward=0.6439/0.6674/0.6683；last50/100/1000 Reward=0.6850/0.6886/0.6928；last1000 reward std=0.07303；last1000 SR=48.60%、L_succ=111.90ms、SLE=0.36364。
- **K11-A-PPO-C (DC-PPO)**：first10/50/500 Reward=0.5264/0.5458/0.5473；last50/100/1000 Reward=0.6564/0.6518/0.6486；last1000 reward std=0.08485；last1000 SR=48.10%、L_succ=131.96ms、SLE=0.33819。

- 数值与恢复稳定性：正式训练三组均完成 6000 Episode 且无 NaN/Inf 终止；训练日志中 reward identity/分解/GAE 恒等诊断误差保持在 1e-15 以下（见各 `history.jsonl` 与 `training_summary.json`）；checkpoint 每 100 Episode 保存、每 500/1000 Episode 里程碑保存，支持从合法 `last.pt` 断点恢复。

## 7. 各组方法专项训练诊断

### 7.1 PPO-A 物理优势引导（PD-PPO）

- 全训练窗口：physical_ranking_loss mean/last=0.05807/0.03847；weighted_physical_loss mean/last=0.00581/0.00385；auxiliary_gradient_norm mean/last=0.0116/0.0095；policy_gradient_norm mean/last=0.8012/0.9946；valid_pair_count mean/last=4.977/5.000。
- last1000：同专家最低时延命中率=88.33%，同专家平均时延遗憾=4.892ms，即时/窗口物理支配违反率=N/A，被支配节点概率质量=0.1116。
- 说明：上述均为训练 episode 过程中的行为统计，不是闭环测试；A 仅通过辅助损失影响 Actor，专家类型/动作空间/部署规则未改。

### 7.2 PPO-B 先验引导残差（PGRPPO）

- 全训练窗口：prior_policy_entropy mean/last=1.7498/2.1067；fused_policy_entropy mean/last=1.2825/1.3635；KL(fused||prior) mean/last=0.32789/0.62990；KL(prior||fused) mean/last=0.55321/1.01367。
- 残差与先验修正：residual_logit_norm mean/last=4.3635/5.6954；centered_residual_logit_norm mean/last=4.2059/5.4298；residual_logit_mean/std last=-0.5423/1.7171；prior_logit_range mean=3.8745。
- 先验一致/修正：sampled action 与 RAGA-SR agreement mean=42.35%，expert agreement mean=46.06%，prior_correction_rate mean=57.65%；修正时 latency diff mean=45.503ms，quality diff mean=-0.0055；last1000 agreement=45.20%、correction=54.80%、residual_norm=7.7566。
- 说明：初始化时残差为 0，确定性策略严格复现 RAGA-SR；随训练残差/修正率/KL 非零，表明策略已学习到对先验的偏离（未停留在初始化固定先验）；训练日志中的 agreement 为采样动作与先验的匹配统计，不是闭环性能指标。

### 7.3 PPO-C 双目标分解 Critic（DC-PPO）

- 全训练窗口：success_value_loss mean/last=0.09475/0.04873；latency_value_loss mean/last=0.00189/0.00097；combined_value_loss mean/last=0.04832/0.02485。
- 价值解释度：success EV mean/last=0.1030/0.0896；latency EV mean/last=0.5953/0.6651；combined EV mean/last=0.4144/0.3007；last1000 combined EV=0.4992。
- 分解与恒等诊断：reward_decomposition_error mean/max≈0.000/0.000000；gae_identity_error mean/last≈0.000000/0.000000；V_S_mean/V_L_mean/V_total_mean last=0.2969/0.9983/0.9281。
- 说明：Critic 训练 EV 仅反映训练数据上对回报的拟合，不等于闭环性能；C 的闭环效果未做验证。

## 8. Checkpoints 与可复现信息

| variant | episode | checkpoint | path | SHA256 | source |
|---|---|---|---|---|---|
| Original PPO (K11-A historical reuse, <=6000 ep) | 6000 | stage_6000.pt | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/stage_6000.pt | 2a195f1a4f3db90651be1378b08a6344f2262b48bc8bba9b25359021c719ad35 | historical_reuse |
| K11-A-PPO-A (PD-PPO) | 6000 | stage_6000.pt | /data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/A/stage_6000.pt | c4f655c155e64079bb0812b36732c330defd1999b3066d0130b42f2c6dfa3b3b | new_training |
| K11-A-PPO-B (PGRPPO) | 6000 | stage_6000.pt | /data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/B/stage_6000.pt | cbd5f49ed60ad3127789984d466e7ce40d567331fdd86b5b71323fe1066e4b43 | new_training |
| K11-A-PPO-C (DC-PPO) | 6000 | stage_6000.pt | /data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/C/stage_6000.pt | b287861e60d88069a420177eb2a7ba771ed14abc57c0f991ae4e68e236d4c46b | new_training |

- 三组训练目录（服务器，含完整 history/PPO updates/milestone checkpoints）：`/data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/{A,B,C}`；轻量导出在仓库 `ppo_a/`、`ppo_b/`、`ppo_c/`，含 `training_summary.json`、`effective_config.json`、`checkpoints_manifest.csv`、`history_m100.csv`。
- 大型 checkpoint 二进制未上传 GitHub，路径与 SHA256 已记录；训练配置见 `configs/config.json` 与各 `ppo_*/effective_config.json`；单元/ smoke 证据见 `reports/UNIT_TEST_OUTPUT.txt`、`reports/SMOKE_AND_UNIT_TEST_REPORT.md`。

## 9. 图表与数据文件

- 训练-only 图（PNG 320dpi + PDF + 源 CSV + manifest）：`plots/fig1_four_ppo_training_curves.*`（四种 PPO M100 reward/SR/L_succ 训练曲线，1×3）、`plots/fig2_four_ppo_grouped_training_curves.*`（3×4 分组 M10 reward/SR 与 M100 成功时延，组内共享 y 轴）、`plots/fig6_method_specific_diagnostics.*`（A 物理损失与支配违反、B 残差/一致率/熵、C 双价值损失与 EV，2×3）。
- 源数据：`data/training_full_summary.json`、`data/training_full_stats.csv`、`data/training_m100_curves.csv`、`data/training_m10_curves.csv`、`data/ppo_updates_{a,b,c}.jsonl.gz`、各 `ppo_*/training_summary.json` 与 `checkpoints_manifest.csv`。
- **未生成（按用户指令跳过）**：Dev-300 11 候选 C1 筛选、Val-Seen 2498 闭环、13 策略对比、固定混合边界/Pareto 闭环图、闭环机制诊断与闭环 bootstrap；因此原计划的 8 图/13 策略表/15 节闭环报告不再适用，本报告不包含任何闭环指标。

## 10. 限制与下一阶段说明

- 本轮没有 Dev-300/Val-Seen 闭环验证，因此不能从训练曲线单独推出部署性能、SR/时延权衡或统计显著性；任何闭环收益声称都需要后续按原 pre-registered C1/Val-Seen 协议补做。
- 每组仅训练 seed=42 一次；训练波动存在（见 first/last 窗口及 M100/M10 曲线），未做多 seed 训练方差评估；未因训练暂时波动重启或修改算法。
- 若后续恢复闭环验证，应直接使用本轮已保存的 11 个候选 checkpoint（1000..6000 step 500）按原 C1 规则与 Val-Seen 2498 协议执行；本轮未提前选择或使用任何 Dev-300/Val-Seen 结果调参。
- 原始 K11-A PPO 历史训练日志与 checkpoint 仅作为对照复用；未修改历史 K11-A、历史诊断目录或 SWGA。

## 11. 验收状态

- 训练完成：A/B/C 均 6000 Episode，DONE 标记与 stage_6000 checkpoint 已生成；训练日志/配置/checkpoint 路径与 SHA 已归档。
- 用户最新范围：仅训练完成即可，闭环验证跳过（Dev-300 C1、Val-Seen 2498 未执行；无 PPO-SEML Val-Seen、无 Val-Unseen）。完整验收检查见 `final_status/acceptance_checklist.json` 与 `final_status/FINAL_STATUS.md`。
