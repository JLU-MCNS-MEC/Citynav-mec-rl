# K11-A PPO 第一轮算法改进：实现、单因素控制与历史核查审计

- 生成时间：2026-12-25（CST）
- 历史诊断参考提交：`0e388b9dec2e7f9129770354d4580b2c30edb73b`（K11-A-PPO-Diagnostic）
- 历史 K11-A 6000 Episode 评估参考提交：`3684842259cc51de4b4c054333909c3f79333f69`（K10-A/K11-A 6000 闭环评估）
- 本实验目录：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/`
- 命名：`K11-A-PPO-A`（PD-PPO）、`K11-A-PPO-B`（PGRPPO）、`K11-A-PPO-C`（DC-PPO）；未使用 K13 命名。

## 1. 历史代码与结果核查（只读复用）

已核查并只读复用（未修改任何历史文件/实验目录）：
- `k11_expert_quality_prior/scripts/train_p9k11.py`：K11-A 训练主循环、159 维状态、K10-A reward、task/order 采样、PPO 更新触发、保存/恢复逻辑。
- `k11_expert_quality_prior/scripts/k11_common.py`：K11-A state `s_t=[129 env/history, 20 predictor probs, 5 agreement/disagreement, 5 frozen expert Q_SR]`，K10-A reward 构造，stage14r 专家池加载；与 `k10_common.py` 的 `K10Reward`、`ref_k10a` 完全一致。
- `k10_additive_single_step_latency/scripts/k10_ext_common.py`：PPO rollout buffer 与 episode 执行循环（含无可行 MEC、终止合并等特殊语义）。
- `stage17d/p9/scripts/updates_p9.py` 与 `stage17c/train17c.py` / `stage17d/p7/train_p7.py`：PPO 网络/动作/GAE/裁剪更新；实际 `ppo_gae_lambda=0.99`（checkpoint 内通用 `gae_lambda=0.95` 未被 PPO 使用）。
- `stage17c/nets17.py::ActorCritic17`：159-d→256→256→pi(10)/v(1)，109,579 参数。
- `k10a_k11a_6000_closed_loop_evaluation/scripts/co_common.py`、`co_eval_worker.py`：正式 6000 Episode 闭环评估、K10-A reward 恒等式、`compute_extended_metrics`（`SLE/SWSE = mean_i S_i*R_i = SR*(1-0.9*L_succ/400)`，`LCSR@120 = (# success tasks with task mean step latency ≤120ms)/N`）。
- 历史 K11-A PPO C1 行（`data/c1_selected_checkpoints.csv`）：selected episode=6000，checkpoint `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/stage_6000.pt`，SHA256 `2a195f1a4f3db90651be1378b08a6344f2262b48bc8bba9b25359021c719ad35`；Dev-300 avg reward 0.6906692179480423，SR 0.5533333333333333，L_succ 114.5069677164069ms。历史 Val-Seen 2498 完整闭环指标复用：R_avg 0.6890989199595631，SR 54.2434%，L_succ 116.7625ms，C_succ 5833.6ms，SLE/SWSE 0.399928，LCSR@120 0.337870。
- K11-A-PPO-Diagnostic 最终结论（仅作为改进动机，不作为本实验数据）：奖励分解精确但成功信号仅约 0.84% 步非零；同状态 MC 反事实在严格阈值下未检出稳健双目标优势冲突（受每动作 3 次 CRN 重复低统计功效限制）；单 Critic EV≈0.385、MAE≈0.048，在成功/失败条件偏差方向相反；PPO 同专家最低时延命中率 86.99%、即时支配违反率 12.90%，PPO-SEML Dev-300 Reward +0.01396、L_succ −4.847ms（95%CI 排除 0）。
- K11-E 历史 SEML 报告：原始 K11-A PPO Dev-300 Reward 0.681548、SR 53.3333%、L_succ 115.93ms；SEML 0.698687、54.0000%、109.66ms（该历史 Dev-300 与本次 ep6000 C1 不同；仅作背景）。
- K12-A（统一时延状态）与 K12-B（专家级动作空间）：历史报告显示状态/动作空间改动未普遍提升且出现退化/权衡，提示本实验应保持状态/动作空间不变、只做 PPO 内部单因素机制修改。
- 诊断目录中的 LCSR 计算错误**未修改**，本实验一律使用 `co_common.compute_extended_metrics` 正式公式；新实验目录独立，不覆盖任何历史结果。

## 2. 三组单因素实现定义

### A. K11-A-PPO-A（Physical-Dominance-Guided PPO，PD-PPO）
- 仅修改 Actor 训练损失，不改变网络结构、Critic、GAE、环境奖励、动作执行；不做部署阶段 SEML/强制替换。
- 在每次决策状态，使用原始环境动作选择前候选表（`env.candidate_table()`，含 K2Env `extra_uav_ms=0.00365`/`extra_energy_j=5.475e-5`）：
  对可行节点 `i,j`，仅当 `e(i)=e(j)`、`d_i < d_j - 1e-9 ms` 且 `E_i <= E_j + 1e-12 J` 时构成优势对 `(i,j)`（i 支配 j），权重 `w_ij=(d_j-d_i)/400`。
- `L_phy,t = (1/|P_t|) Σ_{(i,j)∈P_t} w_ij * softplus(z_j,t - z_i,t)`，`z` 为 Actor 原始 logits；`|P_t|=0` 时 `L_phy,t=0`；minibatch 内对全部 transition 取平均 `L_phy = mean_t L_phy,t`。
- 总损失 `Loss_A = Loss_original_PPO + eta_phy*L_phy`，`eta_phy=0.1`（预设固定，不搜索/不根据结果调整）；辅助损失梯度通过 Actor logits 反传到共享 body 与 pi head（不直接作用于 Critic value head）。
- 每个 rollout transition 保存该状态原始的 candidate latency/energy/expert mapping/feasibility 及 pair_valid/pair_weight（90 个有序对），PPO 多轮 minibatch 更新时只使用 buffer 内历史信息，绝不在更新时读取环境当前状态。
- 额外保存日志：`physical_ranking_loss`（原始 L_phy）、`weighted_physical_loss`（eta_phy*L_phy）、`valid_pair_count`、`dominance_violation_rate`/`instantaneous_dominance_violation_rate`、`same_expert_min_latency_hit_rate`、`same_expert_latency_regret`、`dominated_probability_mass`、`auxiliary_gradient_norm`、`policy_gradient_norm`。

### B. K11-A-PPO-B（Prior-Guided Residual PPO，PGRPPO）
- 仅修改 Actor 策略参数化：
  `U_prior(m,t)=0.1*Q_m+0.9*(1-d_m,t/400)`，`Q_m` 为冻结 K11-A 使用 K7D-SR 专家历史闭环 SR（float32 表，范围 0–1），`d_m,t` 为动作前候选 `d_coll_ms`；不做 Min-Max 归一化，不使用未来/SWGA/动态质量。
  `z_m,t = beta_prior * U_prior(m,t) + Delta_theta(s_t,m)`，`beta_prior=10.0`（预设固定，不调参）。数值稳定上对可行节点减去最大可行 `U_prior`（Softmax 数学等价）。
- 共享 backbone 与 Critic 按原始随机初始化，残差 Actor 末层 `pi.weight=0, pi.bias=0`；从 Episode 0 训练，不加载任何历史 DRL 权重。
- 采样、`old_log_prob`、PPO 更新中的 `new_log_prob`、entropy/KL/clip fraction、确定性评估全部使用同一完整融合掩码策略 `MaskedSoftmax(beta_prior*U_prior + Delta_theta(s))`。buffer 保存每条 transition 的 `prior_logits`（float32）、`prior_u`、prior action 与原始候选信息；PPO update 只用存储的 `prior_logits` 与当前 residual logits 重建融合策略，基础先验不参与梯度。
- 额外保存日志：`prior_policy_entropy`、`fused_policy_entropy`、`residual_logit_mean/std/norm`、`centered_residual_logit_norm`、`prior_logit_range`、`ppo_raga_action_agreement_rate`、`ppo_raga_expert_agreement_rate`（训练采样动作 vs RAGA-SR 确定性 argmax；另记录 deterministic fused argmax 一致率）、`prior_correction_rate`、`correction_latency_diff_ms_mean`、`correction_quality_diff_mean`、`kl_fused_prior`、`kl_prior_fused`。不增加 KL 正则、不引入双 Critic/辅助排序。

### C. K11-A-PPO-C（Dual-Critic PPO，DC-PPO）
- 仅修改 Critic 与对应优势估计：保留共享 body、Actor `pi`；单 Critic 头替换为两个独立 `Linear(256,1)` 头 `v_s`、`v_l`（增加 257 参数，总量 109,836），全部随机初始化。
- 严格奖励分解（不改环境奖励）：对每条实际 transition，`r_S=1{terminal success}`；`r_L = r_latency/0.9 + 1{terminal and T>0}`（非终止 `r_L=r_latency/0.9`；T=0 零服务终态 `r_S=r_L=0`）；验证 `r_original = 0.1*r_S + 0.9*r_L`（smoke 最大误差 1.1e-16）。
- 两个价值头各自 GAE：`gamma=1.0, lambda=0.99`（相同 λ）；对 terminal chunk 不 bootstrap，对非 terminal chunk 末端用 `s2` 对应头值 bootstrap；`A_S=GAE(r_S,V_S)`，`A_L=GAE(r_L,V_L)`；`A_combined=0.1*A_S+0.9*A_L` 后与原 PPO 相同进行全局 buffer 标准化并 clamp[-10,10]；价值回归目标 `ret_S=A_S+V_S`，`ret_L=A_L+V_L`；`V_total=0.1*V_S+0.9*V_L`。
- 损失：`L_VS=MSE(V_S,ret_S)`，`L_VL=MSE(V_L,ret_L)`，`L_V=0.5*(L_VS+L_VL)`；`Loss_C = Loss_PPO_pi + value_loss_coef(0.5)*L_V`（等价于每个 Critic MSE 权重 0.25；保留原始 value loss 总缩放，报告明确记录）。Actor 权重与 0.1/0.9 双目标权重不变。
- 保存日志：`V_S_mean`, `V_L_mean`, `V_total_mean`, `success_value_loss`, `latency_value_loss`, `combined_value_loss`, `success_advantage_mean/std`, `latency_advantage_mean/std`, `combined_advantage_mean/std`, `success_explained_variance`, `latency_explained_variance`, `combined_explained_variance`, `success_return_mae`, `latency_return_mae`, `combined_return_mae`, `reward_decomposition_error`, `gae_identity_error`, `return_identity_error`；并验证线性等价性 `GAE(original, V_total) ≈ 0.1*GAE(r_S,V_S)+0.9*GAE(r_L,V_L)`。

## 3. 控制变量与差异

详见 `data/controlled_variables.csv`（44 行）与 `reports/PPO_BASELINE_CONFIGURATION_AUDIT.md`：
- 完全一致：训练任务/采样顺序、seed=42、Episode 0→6000、159 维状态（含两个冻结预测器与冻结 Q_SR）、10 维动作/可行性掩码、K10-A 原始奖励及 0.1/0.9/400/gamma、五专家池 stage14r、环境 max_steps=200、共享 backbone 与 hidden=256、PPO 基础参数（gamma=1、ppo_gae_lambda=.99、clip=.2、rollout=2048、minibatch=128、epochs=4、lr=3e-4→1e-4 线性至 ep4000、entropy=.001、target_kl=.02、value_coef=.5、grad clip=1.0、Adam、advantage 全局标准化+clamp[-10,10]、episode 边界/终止截断处理）、Dev-300、C1 候选列表与 C1 规则、Val-Seen 2498、正式闭环评估指标公式。
- 单因素差异：A 仅 Actor 辅助损失；B 仅 Actor 参数化（残差+先验 logits，零初始化末层）；C 仅 Critic 头/严格分解 GAE/组合优势/双价值损失。
- 禁止组合 A/B/C；禁止其他 DRL 训练；禁止 Val-Unseen；禁止 PPO-SEML Val-Seen；不加载历史 DRL 权重初始化；不修改预测器/专家/状态/奖励/动作空间；不修改历史诊断目录（包括其 LCSR 错误）。

## 4. 单元测试与正确性验证

`tests/test_improvement.py` 覆盖 7 项（全部通过，日志 `reports/UNIT_TEST_OUTPUT.txt`）：
1. 物理优势对构造：仅同专家、严格时延更低且能耗不高于、权重正；梯度下降提高支配节点相对 logits（`test_physical_pairs_and_loss_direction`）。
2. B 零残差初始化：pi 权重/偏置为 0、body 随机非零；初始确定性 argmax 精确复现 RAGA-SR；融合概率与先验概率一致（`test_prior_B_zero_residual_init_and_deterministic_policy`）。
3. C 奖励严格分解恒等式与 buffer 审计（`test_reward_decomposition_identity_and_buffer`，最大分解误差 1.11e-16）。
4. A/B/C PPO update CPU 端到端：损失/梯度有限，A 记录物理损失与辅助/策略梯度范数，B 融合策略含先验 LOGP，C `gae_identity_error/return_identity_error/reward_decomposition_error` ≤1e-15（`test_ppo_update_variants_cpu`）。
5. A/B/C 策略可行性：可行动作概率和=1、不可行动作概率=0、无 NaN/溢出；采样/确定性动作均在可行集（`test_all_variants_policy_probabilities_and_feasibility`）。
6. 空可行掩码返回 None（`test_empty_mask_returns_none`）。
7. 检查点：A/B 参数 109,579、C 参数 109,836；C state dict 含 `v_s`/`v_l`；保存/加载一致（`test_checkpoint_dual_critic_keys_and_restore`）。

此外正式启动前在服务器独立 smoke 目录（`/data/citynav_mec/runs/p9_k/k11a_ppo_improvement/smoke/`，不进正式结果）完成：
- A/B/C 各 2 Episode 真实训练（独立随机种子重置，GPU1/2）成功；reward 恒等误差 A=1.11e-16、B=2.22e-16、C=1.11e-16；C `reward_decomposition_error=0`、`gae_identity_error=8.88e-16`、`return_identity_error=8.88e-16`；B Episode1 `residual_logit_norm=0`、`deterministic_fused_prior_action_agreement_rate=1.0`、`kl_fused_prior=0`；A 辅助梯度范数 0.0191 vs PPO 策略梯度范数 0.355（系数 eta=.1 下加权辅助损失 .0150，产生有效非零梯度）。
- C 2 任务 Dev-300 评估 smoke 成功（audit PASS，指标/诊断字段完整，含 policy entropy、同专家命中最优率/regret、支配违反率、Critic MAE/EV）；B 2 任务评估 smoke 验证先验一致率/修正率与融合策略（见 `reports/SMOKE_AND_UNIT_TEST_REPORT.md`）。
- 正式训练将使用全新空目录与重新设定随机种子，不使用 smoke 更新结果初始化。
