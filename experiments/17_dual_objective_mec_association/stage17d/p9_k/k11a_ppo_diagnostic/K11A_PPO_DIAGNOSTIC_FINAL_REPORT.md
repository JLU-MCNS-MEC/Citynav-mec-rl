# K11-A-PPO-Diagnostic 最终诊断报告

- 生成时间：2026-12-25 11:06:12
- 实验：K11-A-PPO-Diagnostic（仅诊断分析；不训练、不重新筛选 DRL、不修改奖励/状态/动作/评价协议、不更新参数、不覆盖历史实验）。
- 主诊断 checkpoint：K11-A PPO Episode 6000，SHA256 `2a195f1a4f3db90651be1378b08a6344f2262b48bc8bba9b25359021c719ad35`（C1 CSV/历史元数据核查一致）。
- 数据范围：Dev-300 300 任务×冻结确定性/随机策略/SEML，历史真实 PPO rollout buffer，Val-Seen 原始逐任务结果仅离线一致性核查；未执行 Val-Unseen 或其他算法新闭环。

## 1. 实验背景及研究动机

- K11-A 已使用 159 维增强状态（129 环境/历史 + 20 专家导航动作概率预测 + 5 专家一致性/分歧 + 5 冻结专家历史闭环 SR）与 10 维 MEC 节点动作空间；本实验不重复/不改造预测器，不新增预测器，冻结全部模型，仅分析 PPO 在双目标奖励（成功 S_i 与时延 L_i）、单标量 Critic、单一 GAE 及已知 MEC 时延规律上的算法层不足。
- 三个研究问题：RQ1 两类反馈时间尺度/数值尺度与优势信用分配；RQ2 单标量 Critic 条件价值估计误差；RQ3 已知候选 MEC 时延/能耗物理规律的利用程度。以上假设均通过本次冻结诊断实验检验，不预设改进算法有效。
- 历史资料核查：已核对 K11-A PPO 原始训练/续训(5000→7000)日志、K10-A/K11-A 6000 C1 重筛、K11-E 决策行为/SEML/双时延/状态敏感性、K12-A 统一时延状态、K12-B 专家级动作空间报告；关键文件路径与 SHA256 记录于 reports/PPO_IMPLEMENTATION_AUDIT.md 与 data/historical_reuse_audit.json。仅使用 ≤6000 checkpoint/训练记录。

## 2. 当前 K11-A PPO 实现审计

- 网络：`nets17.ActorCritic17`，共享 body 两层 `Linear(159,256)-ReLU-Linear(256,256)-ReLU`；Actor 头 `Linear(256,10)`，Critic 头 `Linear(256,1)`；参数量 109579。
- 参数（以 checkpoint config + 源码核实）：gamma=1.0，实际使用 `ppo_gae_lambda=0.99`（通用字段 gae_lambda=0.95 未使用），PPO clip=0.2，rollout 阈值 2048，minibatch=128，epochs=4，lr_actor=3e-4，entropy=0.001，target_kl=0.02，value loss coef=0.5，grad clip=1.0；advantage 全局 buffer 归一化后 clamp[-10,10]，return=raw GAE+V；只有 `len(ppo_buf)>=2048` 且 episode 边界触发更新，optimizer=Adam(ac.parameters())。
- 可行性掩码：masked_softmax 将不可行动作 logits 置 NEG_INF；全不可行返回无动作并执行 env.step(None)。
- 详细实现审计、源代码 SHA、网络状态形状与特殊终止规则见 `reports/PPO_IMPLEMENTATION_AUDIT.md` 与 `data/ppo_implementation_audit.json`。

## 3. 原始奖励函数及逐步奖励分解

- 原始 K10-A 奖励保持不变：`G_i=0.1*S_i+0.9*(1-L_i/400)`（T_i>0）；`L_i=D_i/T_i`；零服务失败 T_i=0 时 G_i=0且无除以零；步奖励 `c_t=C_t/(T_t*400)`，`r_lat,t=-0.9(c_t-c_{t-1})`，非终止 `r_t=r_lat,t`，终止且 T>0 加 `0.9+0.1*S_i`；终止零服务 T=0 返回 0。
- 离线拆分：`r_S,t=1{terminal success}`，`r_L,t=r_lat,t/0.9 + 1{terminal and T>0}`；满足 `r_t=0.1*r_S,t+0.9*r_L,t`；`G_S=Σr_S=S_i`，`G_L=Σr_L=1-L_i/400`（T>0）或 0（T=0 zero-service）。
- 无可行 MEC/后动作无可行/能耗耗尽/step_cap 等特殊条件的实际代码语义已逐项审计：后动作无可行时 env.step(None) 的 terminal 补偿与上一有效 transition 合并，本诊断按该实际 transition 对齐进行拆分，不新增奖励规则。

| 一致性检查 | n | max |err| | anomalies | pass |
|---|---|---|---|---|
| fresh_step_reward_identity_all_jobs | 199994 | 0.000 | 0 | True |
| fresh_step_decomp_weighted_identity_all_jobs | 199994 | 0.000 | 0 | True |
| fresh_executed_service_latency_vs_candidate_latency | 199994 | 0.000 | 0 | True |
| fresh_episode_reward_identity_all_jobs | 3000 | 0.000 | 0 | True |
| fresh_episode_step_sum_identity | 3000 | 0.000 | 0 | True |
| fresh_episode_decomposition_identity | 3000 | 0.000 | 0 | True |
| fresh_ep6000_deterministic_vs_historical_task_journal | 300 | 0.000 | 0 | True |
| historical_buffer_step_identity_ep1000 | 963 | 0.000 | 0 | True |
| historical_buffer_decomp_identity_ep1000 | 963 | 0.000 | 0 | True |
| historical_buffer_step_identity_ep2000 | 1414 | 0.000 | 0 | True |
| historical_buffer_decomp_identity_ep2000 | 1414 | 0.000 | 0 | True |
| historical_buffer_step_identity_ep3000 | 1780 | 0.000 | 0 | True |
| historical_buffer_decomp_identity_ep3000 | 1780 | 0.000 | 0 | True |
| historical_buffer_step_identity_ep4000 | 12 | 0.000 | 0 | True |
| historical_buffer_decomp_identity_ep4000 | 12 | 0.000 | 0 | True |
| historical_buffer_step_identity_ep6000 | 2042 | 0.000 | 0 | True |
| historical_buffer_decomp_identity_ep6000 | 2042 | 0.000 | 0 | True |

- 结论：逐步/任务级/剩余回报/历史 buffer 奖励恒等式与执行时延一致，最大误差约 1e-16；新鲜 ep6000 确定性 Dev-300 与历史 ep6000 journal 任务级指标逐任务完全复现（最大奖励差 0.0）。

## 4. 双目标回报数值和时间尺度分析

0.1/0.9 奖励下，成功子目标单步奖励 r_S 仅在终止成功步为 1（ep6000 确定性整段中 0/1 二值，非零比例仅 0.84%），其余步全为 0；时延子目标单步奖励 r_L 几乎每步非零、连续取值（mean=0.0107, std=0.1287, P5=-0.0039, P95=0.0041, positive=0.5146, negative=0.4568）。剩余回报 G_S∈{0,1}（mean=0.4012, std=0.4901），G_L 连续（mean=0.9910, std=0.0727）；未加权 G_S 与 G_L 的 Pearson=-0.0338 / Spearman=-0.0093；0.1×E[G_S]=0.0401 vs 0.9×E[G_L]=0.8919。成功信号稀疏且只在终止出现，时延信号逐步稠密；r_L 并非恒负（约半数步为正），因为 c_t=C_t/(T_t*400) 是运行平均时延，当前服务改善运行平均时 c_t<c_{t-1} 会产生正奖励。两者时间尺度/数值分布明显不同。

| progress | r_S nonzero% | mean |r_L| | G_S mean/var | G_L mean/var | G_total mean/var | Critic MAE/bias |
|---|---|---|---|---|---|---|
| 0-20% | 0.02 | 0.0266 | 0.407/0.241 | 0.979/0.016 | 0.922/0.015 | 0.0630/0.0156 |
| 20-40% | 0.00 | 0.0021 | 0.401/0.240 | 0.992/0.006 | 0.933/0.007 | 0.0518/0.0069 |
| 40-60% | 0.00 | 0.0017 | 0.402/0.240 | 0.994/0.003 | 0.935/0.004 | 0.0459/-0.0029 |
| 60-80% | 0.03 | 0.0016 | 0.401/0.240 | 0.994/0.001 | 0.935/0.003 | 0.0462/-0.0128 |
| 80-100% | 4.26 | 0.0779 | 0.395/0.239 | 0.997/0.000 | 0.937/0.003 | 0.0463/-0.0231 |

- 任务长度四分位（ep6000 deterministic）：{"Q1_short": {"n_tasks": 76, "mean_task_decision_steps": 19.817034700315457, "mean_G_S_remaining": 0.6522082018927445, "mean_G_L_remaining": 0.9790610173509776, "var_G_S_remaining": 0.22683266327657753, "var_G_L_remaining": 0.006137603536616911, "mean_remaining_return": 0.9463757358051543, "var_remaining_return": 0.00670073948860091}, "Q2": {"n_tasks": 77, "mean_task_decision_steps": 40.5843472541927, "mean_G_S_remaining": 0.6527458073002302, "mean_G_L_remaining": 0.9903431531890028, "var_G_S_remaining": 0.22666871835220098, "var_G_L_remaining": 0.0044463473556179715, "mean_remaining_return": 0.9565834186001256, "var_remaining_return": 0.006289573814858393}, "Q3": {"n_tasks": 72, "mean_task_decision_steps": 66.47092651757188, "mean_G_S_remaining": 0.5904153354632588, "mean_G_L_remaining": 0.9986034981127706, "var_G_S_remaining": 0.2418250671130664, "var_G_L_remaining": 0.005592624961631946, "mean_remaining_return": 0.9577846818478195, "var_remaining_return": 0.006300318988603051}, "Q4_long": {"n_tasks": 75, "mean_task_decision_steps": 157.39492451606927, "mean_G_S_remaining": 0.21867185329258126, "mean_G_L_remaining": 0.9893443555563222, "var_G_S_remaining": 0.17085447387016908, "var_G_L_remaining": 0.005248054260677943, "mean_remaining_return": 0.912277105329948, "var_remaining_return": 0.0056932687587073275}}

## 5. PPO 原始 GAE 特性

- 严格按 `updates_p9.ppo_update_p9` 代码复算原始 GAE（gamma=1, lambda=cfg['ppo_gae_lambda']=0.99；按 terminal chunk 切分、不 bootstrap terminal、nonterminal chunk 末端用 s2 或下一行 V）。
- 冻结轨迹逐步 GAE 与重算最大误差=0.0；历史 Rollout Buffer 严格复算奖励/分解最大误差约 1e-16，stored val/logp 与 checkpoint 神经网络前向一致（误差<1e-5）。
- 历史 buffer 汇总（含 ep1000–6000）：
  - ep1000: rows=963, complete_episodes=17, decomp max err=0.000, GAE raw std=0.0364, MC critic MAE=0.0493/EV=0.7218
  - ep2000: rows=1414, complete_episodes=17, decomp max err=0.000, GAE raw std=0.0488, MC critic MAE=0.0536/EV=0.5098
  - ep3000: rows=1780, complete_episodes=15, decomp max err=0.000, GAE raw std=0.0399, MC critic MAE=0.0393/EV=0.3481
  - ep4000: rows=12, complete_episodes=1, decomp max err=0.000, GAE raw std=0.0055, MC critic MAE=0.0050/EV=-143.1100
  - ep5000: rows=0, complete_episodes=0, decomp max err=N/A, GAE raw std=N/A, MC critic MAE=N/A/EV=N/A（buffer empty）
  - ep6000: rows=2042, complete_episodes=23, decomp max err=0.000, GAE raw std=0.0362, MC critic MAE=0.0381/EV=0.4579

- 按导航阶段 GAE/TD residual 均值与方差见 data/original_gae_statistics.csv；未保存历史 GAE 的检查点均按原代码从真实保存的 reward/val/terminal 严格复算。

## 6. 同状态反事实优势估计

在 100 个同状态共 999 个可行动作的 Monte Carlo 反事实优势估计中：类型 I(both improve) 计数占比 0.00%，类型 II(SR+ 但时延代价) 0.00%，类型 III(时延+ 但 SR 损失) 0.00%，类型 IV(两者均恶化) 0.00%，近零/重复符号不确定分别 99.20%（991 个）/ 0.80%（8 个）。A_S 与 A_L 的 Pearson=-0.0207，Spearman=0.0376；严格阈值下冲突动作 0 个；全部动作抵消指标 |0.1A_S+0.9A_L|/(|0.1A_S|+|0.9A_L|) 均值=0.9924、P90=1.0000。PPO 确定性选中动作中类型 III 占 0.00%，类型 III 选择富集比=0.000；存在严格分类 Type I 且总回报更高的未选中动作的状态数=0。按原始符号（不设近零阈值，仅作敏感性）计数：I=2, II=12, III=1, IV=5, 含零分量=979。结论：在严格近零/重复不确定性阈值下未检测到稳健的双目标优势冲突（四类明确冲突为 0，99.20% 为 near_zero_or_uncertain、0.80% 为 repeat_uncertain）；仅按点估计符号有少量 II/III/IV 方向差异，但幅度小且与重复噪声不可区分。需特别说明统计功效限制：同状态分支 within-action 重复方差=0.000274，between-action 条件价值方差=0.000011，重复噪声约为动作间信号的 24 倍（方差比），每动作仅 3 次 CRN 重复不足以分辨小幅双目标差异。因此“未检测到冲突”不能解读为“确认不存在冲突”。以上为 MC 反事实估计，非双 Critic 输出，不能将其强制视为显著优势冲突。

- 方法：冻结 ep6000 PPO；从确定性 Dev-300 轨迹抽取 10 state smoke 验证后正式 100 个共同初始状态（5 进度层各20，100 个不同任务、22 地图、覆盖可行节点数/熵），前缀重放精确恢复完整环境状态、奖励历史、能量、累计时延、有效服务次数、belief/历史/视觉特征与神经状态向量（state 最大误差 0.0、candidate latency 最大误差 0.0 ms）。
- 每状态枚举全部可行动作（共 999 actions），每动作3次后续随机策略 Rollout 至终止（同一 repeat 跨动作采用相同随机数流 CRN），共 2997 条分支。
- 分支奖励分解/恒等式最大误差 1e-16；Q_S/Q_L 为剩余回报；A_S/A_L 为 MC 反事实策略优势（明确非已有双 Critic 输出）。
- 分类占比：I_both_improve=0.00%; II_success_gain_latency_cost=0.00%; III_latency_gain_success_loss=0.00%; IV_both_worse=0.00%; near_zero_or_uncertain=99.20%; repeat_uncertain=0.80%
- 结果：PPO 实际确定性选择动作类型 III 占 0.00%；存在更优 Type I 未选动作的状态数 0/100；详见 reports/DUAL_OBJECTIVE_ADVANTAGE_DIAGNOSTIC.md。

## 7. 双目标梯度冲突分析

冻结策略全可行动作期望动作梯度代理下，n_states=100；逐状态诊断显示 98/100 状态的 ||g_S||≈0（Q_S 在可行动作间无差异），g_L 在全部 100 状态非零；因此仅在 2 个状态可定义 cos(g_S,g_L)（其余 98 个 zero-norm 标志源于 g_S=0，不是 g_L=0）。这 2 个状态的 cos 分别为负/正（均值=-0.0369，冲突 cos<0 比例=50.00%，样本仅 2 个）。全部 100 状态聚合梯度范数 ||g_S||=0.01802, ||g_L||=0.00376，加权分量 0.1||g_S||=0.00180 vs 0.9||g_L||=0.00338，加权比 0.9||g_L||/0.1||g_S||=1.877；聚合 cos(g_S,g_L)=0.2348（夹角 76.42°），加权合成范数=0.00419。结论：在 98/100 状态，成功目标对动作概率的梯度代理为零，更新方向完全由时延分量提供；但在 2 个成功优势有动作差异的状态，g_S 幅度远大于 g_L，使全样本聚合 g_S 范数反而大于 g_L 范数，且 2 个状态方向一负一正。因此梯度层面只能支持“成功信号在绝大多数状态无法区分动作、时延分量在多数状态主导更新方向”，不能断言全局广泛冲突或全局时延梯度主导；证据统计功效极低。该结论是冻结策略 proxy，非历史真实 PPO-Clip 更新。

- 逐状态 cos(g_S,g_L) 均值=-0.0369，中位=-0.0369，冲突比例=50.00%（仅 2 个状态可定义，其余 98 状态 g_S≈0 而 g_L 非零；全状态聚合 cos=0.2348）；所有层/共享body/Actor头/10状态minibatch/全100状态聚合结果分别见 `objective_gradient_conflict.csv`, `objective_gradient_layer_summary.csv`, `objective_gradient_minibatch.csv`。
- 明确限制：这是冻结策略下全可行动作概率加权的目标梯度代理诊断，不等于历史训练中全部真实 PPO-Clip 更新过程；禁止将同一采样动作两标量优势符号差异直接解释为独立网络梯度冲突证据。

## 8. Critic 价值估计误差分析

ep6000 随机策略 3 种子 Dev-300 逐步评估（N=60389 步）上：Critic V 对 MC return 的 EV=0.3848，MAE=0.0480，RMSE=0.0603，Mean Bias(V-G)=0.0054，Pearson=0.6290，Spearman=0.5231，G_total 标准差=0.0766。成功任务条件 bias=-0.0478/MAE=0.0564/EV=0.5549，失败任务条件 bias=0.0358/MAE=0.0431/EV=0.4129；确定性 ep6000（N=19801）EV=0.3675/MAE=0.0507/bias=-0.0030；历史真实 on-policy buffer ep6000（N=2042）MAE=0.0381/EV=0.4579。同状态分支 MC 条件均值 V_total_hat 与 V(s) 比较：MAE=0.0584，bias=0.0001，RMSE=0.0696，within-action repeat var=0.000274，between-action var=0.000011。判断：Critic 总体均值偏差较小（+0.0054），但 EV≈0.38（中等偏低）、MAE≈0.048（约为 G_total 标准差 0.077 的 62%），且成功/失败条件偏差方向相反且量级约 0.04–0.05，存在明显的条件系统性失准；不过单次 MC 回报包含环境/策略随机波动，分支重复内方差远大于动作间方差，因此不能把全部误差归因于 Critic 学习不足。

按导航进度（随机3种子合并）：0-20% MAE=0.0622 / RMSE=0.0758 / bias=0.0254 / EV=0.6258；80-100% MAE=0.0403 / RMSE=0.0521 / bias=-0.0161 / EV=-0.0310；全表见 data/critic_error_by_progress.csv（早期绝对误差与正偏差更大，晚期绝对 MAE 更低但对剩余小方差 G 出现负偏差/EV 接近0或负）。按任务长度四分位：Q1_short MAE=0.0594/EV=0.2965，Q2 MAE=0.0613/EV=0.1802，Q3 MAE=0.0499/EV=0.4277，Q4_long MAE=0.0425/EV=0.3724/bias=0.0183。结论：误差在早期阶段与短/中任务更明显（短任务 Q1/Q2 MAE≈0.059–0.061），长任务绝对 MAE 较低（Q4≈0.043）但出现正偏差；晚期 EV 不稳定/为负与剩余回报方差很小有关，报告不作过度因果解释。

| outcome | n_steps | MAE | RMSE | Bias(V-G) | EV | Pearson | mean V / mean G |
|---|---|---|---|---|---|---|---|
| stoch all | 60389 | 0.04795 | 0.06031 | 0.00539 | 0.3848 | 0.6290 | 0.9342/0.9288 |
| stoch success | 21985 | 0.05639 | 0.06488 | -0.04779 | 0.5549 | 0.7545 | 0.9415/0.9893 |
| stoch failure | 38404 | 0.04312 | 0.05753 | 0.03584 | 0.4129 | 0.6881 | 0.9300/0.8942 |
| det ep6000 | 19801 | 0.05075 | 0.06404 | -0.00305 | 0.3675 | 0.6194 | 0.9290/0.9321 |

Critic 误差/校准与双目标构成证据：EV=0.3848, MAE=0.0480, bias=0.0054；按 V 十分位校准（10 个十分位，每箱约 n=6039），实际成功率范围 22.93%–46.80%，mean G_S 范围 0.2293–0.4680，mean G_L 范围 0.9168–1.0807；同一 V 区间内实际目标构成与成功率仍存在明显异质性，且成功/失败条件偏差方向相反（-0.0478 vs 0.0358）。同状态分支 within-action repeat var=0.000274 vs between-action var=0.000011，重复噪声远大于动作间条件价值差异，因此只能区分出噪声主导，不能精细估计动作条件差异。结论：单标量 Critic 在成功/失败条件与不同目标构成下存在系统性条件失准，可作为引入双目标分解 Critic 的动机；但即使相同总价值对应不同目标构成，也不等于单 Critic 数学上错误；本实验未训练双 Critic，不能证明其必然更优。

详细校准表/分组误差表/分支条件均值对照见 `data/critic_calibration.csv`, `data/critic_error_by_progress.csv`, `data/critic_error_by_groups.csv`, `data/critic_error_by_checkpoint.csv`, `data/critic_branch_conditional_expectation.csv` 与 reports/CRITIC_VALUE_ERROR_DIAGNOSTIC.md。

## 9. GAE 参数敏感性分析

lambda∈{0.90,0.95,0.97,0.99,1.00} 在冻结 ep6000 轨迹离线复算，stochastic 3 seeds 各 lambda (sign_consistency_vs_0.99, GAE_std, MC_MAE) = [(0.9, 0.7632, 0.0214, 0.0388), (0.95, 0.8552, 0.0285, 0.0321), (0.97, 0.9136, 0.0345, 0.026), (0.99, 1.0, 0.0466, 0.0131), (1.0, 0.942, 0.0601, 0.0)]；deterministic ep6000 = [(0.9, 0.7668, 0.023, 0.041), (0.95, 0.8595, 0.0307, 0.0339), (0.97, 0.9131, 0.0371, 0.0274), (0.99, 1.0, 0.0499, 0.0139), (1.0, 0.9337, 0.064, 0.0)]。解释：lambda=0.99 为现用值；lambda=1.0 的 MC 参考误差恒为 0（因 gamma=1 时 GAE 等于 G-V 的 MC 优势，属于定义恒等），但 GAE 标准差最大（stoch .0601 / det .0640）；lambda=0.90 标准差最低（.0214/.0230）但相对 MC 参考 MAE 升至 .0388/.0410、符号一致率降至 .763/.767；lambda=0.99 以 .0466/.0499 的标准差换得 .0131/.0139 的 MC 参考 MAE 与最高符号一致率。这量化了偏差-方差权衡，但未构造/未训练双 Critic 的差异化 GAE，不能声称差异化 GAE 已经改善性能；当前 lambda 敏感性证据不足以优先实施差异化 GAE。

| scope | lambda | n | GAE mean/std | extreme |A|>=10 | sign consistency vs .99 | MC MAE/bias |
|---|---|---|---|---|---|---|
| det_ep6000 | 0.9 | 19801 | -0.0003/0.0230 | 0.00% | 76.68% | 0.0410/-0.0033 |
| det_ep6000 | 0.95 | 19801 | -0.0001/0.0307 | 0.00% | 85.95% | 0.0339/-0.0032 |
| det_ep6000 | 0.97 | 19801 | 0.0001/0.0371 | 0.00% | 91.31% | 0.0274/-0.0030 |
| det_ep6000 | 0.99 | 19801 | 0.0010/0.0499 | 0.00% | 100.00% | 0.0139/-0.0020 |
| det_ep6000 | 1.0 | 19801 | 0.0030/0.0640 | 0.00% | 93.37% | 0.0000/-0.0000 |
| stoch_ep6000 | 0.9 | 60389 | -0.0011/0.0214 | 0.00% | 76.32% | 0.0388/0.0043 |
| stoch_ep6000 | 0.95 | 60389 | -0.0017/0.0285 | 0.00% | 85.52% | 0.0321/0.0037 |
| stoch_ep6000 | 0.97 | 60389 | -0.0024/0.0345 | 0.00% | 91.36% | 0.0260/0.0030 |
| stoch_ep6000 | 0.99 | 60389 | -0.0039/0.0466 | 0.00% | 100.00% | 0.0131/0.0015 |
| stoch_ep6000 | 1.0 | 60389 | -0.0054/0.0601 | 0.00% | 94.20% | 0.0000/0.0000 |

- 不同导航阶段的 lambda 偏差/波动见 `gae_lambda_sensitivity.csv`；未构造/未训练双 Critic 的差异化 GAE，不伪造其实验效果。

## 10. 同专家节点额外时延分析

Episode 6000 确定性 Dev-300 中，同专家至少两可行节点可比步数=19631，最低时延节点命中率=86.99%，非最低比例=13.01%，平均同专家时延遗憾=5.533 ms，P50=0.000 ms，P90=12.044 ms，P95=50.654 ms，P99=94.531 ms，max=151.375 ms；单任务累计额外时延 mean=362.08 ms，P95=2620.78 ms，max=4807.39 ms。PPO-SEML 配对修正共 2588 次、涉及 155/300 个任务（51.67%）；修正后 L_succ 从 114.507ms 降至 109.660ms（Δ=-4.847ms，map-cluster 95%CI [-10.223, -1.166]ms，CI excl 0=True），C_succ 变化=-268.12ms（95%CI [-475.26, -105.48]），共同成功任务平均 Δlatency=-4.862ms（95%CI [-10.375, -1.293]，164 tasks）；平均奖励 Δ=0.0140（95%CI [0.0044, 0.0301]），SR 变化=0.000pp，SLE 变化=0.00603（CI excludes 0: False；95%CI [-0.00695, 0.02449]），LCSR@120 不变=0.003333。成败翻转：both_success=164, only_baseline=2, only_seml=2, both_fail=132。结论：截至 Ep6000 同专家节点间的非最小时延开销仍真实存在（13.01% 可比步未选最低时延），PPO-SEML 在不改变专家类型、网络参数和奖励的前提下显著降低 L_succ/C_succ 并提高平均奖励，且不损 SR（净翻转 0），但 SLE/LCSR 无显著改善。

- 最低命中率=86.99%，平均遗憾=5.533 ms，P95=50.654 ms；单任务累计额外时延均值=362.08 ms；逐专家/进度/长度/checkpoint 分组见 `same_expert_regret_by_group.csv` 及图5。

## 11. 已知物理成本规律利用分析

已知服务时延规律利用是部分而非充分的。离线同步扰动候选节点时延（24000 条有效扰动、2000 个状态，来自 19631 个 eligible）：动作变化率=2.04%（95%CI [1.57%, 2.62%]），期望方向率=89.94%（95%CI [86.79%, 92.75%]），单调性违反率=10.04%（95%CI [7.22%, 13.20%]）；扰动当前选中节点时方向符合率=100.00%/违反率=0.00%，扰动非选中同专家节点时为 79.88% / 20.08%；节点顺序翻转测试（n=482）动作变化率=2.28%、切换到目标节点率=0.62%、期望方向率=86.93%。局部概率敏感性均值=-0.00138/ms（中位=-0.00040；方向违反比例=10.03%）。即时物理支配违反率=12.90%（2554/19801 步），被支配节点策略概率质量均值=0.1517，违反导致额外时延总计=108623.2ms（平均 42.53ms/次）、额外能耗总计=18312.8J。结论：PPO 对当前选中节点时延扰动 100% 方向正确，说明已有一定成本敏感性；但对非选中同专家节点动作变化仅约 1.2%，20.1% 扰动方向违反单调性，仍有 12.9% 步选择被即时支配节点，说明跨节点时延/支配物理规律利用不充分，存在可避免的即时成本。注意离线扰动是冻结前向代理，不包含真实导航动作改变后的长期状态/成功变化；不能将其直接等同于重训收益或长期最优性证明。

- 离线时延扰动结论（同步更新所有相关状态字段、保持可行性/预测器/专家质量不变）：{"aggregate_rates": {"action_change_rate": 0.020416666666666666, "prob_changed_rate": 0.9997916666666666, "expected_direction_rate": 0.899375, "monotonicity_violation_rate": 0.10041666666666667}, "order_flip": {"condition": "order_flip_to_5ms_faster", "stratum": "all", "stratum_value": "all", "n_perturbations": 482, "action_change_rate": 0.022821576763485476, "expert_change_rate": 0.016597510373443983, "prob_changed_rate": 1.0, "expected_direction_rate": 0.8692946058091287, "monotonicity_violation_rate": 0.13070539419087138, "mean_prob_delta_target": 0.02342776240448751, "mean_abs_prob_delta_target": 0.023432708702065323, "switched_to_target_rate": 0.006224066390041493, "mean_base_prob_target": 0.18356406061879532, "mean_new_prob_target": 0.20699182302328287}, "local_sensitivity": {"n_pairs": 4000, "mean_dprob_dms": -0.0013755973471414305, "median_dprob_dms": -0.00039620697498321533, "share_nonpositive_sensitivity_violation": 0.10025, "note": "local sensitivity = (p(prob at +5ms) - p(prob at -5ms))/10ms; positive expected when lowering latency raises probability; violation if > +1e-11 (prob higher for higher latency)."}}
- 即时支配违反与概率质量：{"job_kind": "det_ep6000", "stratum": "all", "stratum_value": "all", "n_steps": "19801", "n_multi_same_expert_steps": "19631", "n_steps_with_dominated_actions": "19801", "dominated_action_state_rate": "1.0", "n_selected_dominated": "2554", "selected_dominated_rate": "0.12898338467754153", "selected_dominated_rate_given_dominated_exists": "0.12898338467754153", "mean_policy_prob_mass_on_dominated_per_state": "0.15169491731813478", "mean_policy_prob_mass_on_dominated_given_exists": "0.15169491731813478", "total_extra_latency_ms_from_violations": "108623.22541833205", "mean_extra_latency_ms_per_violation": "42.53062858979328", "total_extra_energy_j_from_violations": "18312.789573276616", "mean_extra_energy_j_per_violation": "7.170238673953256"}
- 注意：隐藏长期状态（累计时延/能耗、可行性能量、belief/历史与未来动作）可能使即时支配在长期收益上不完全等价，报告仅量化即时可避免成本，不将其直接等同于长期最优性证明。

## 12. Episode 6000 PPO-SEML 诊断

- 规则：原始确定性 PPO 选 MEC→保持所选专家类型→在全部可行同专家节点选最小 d_coll_ms（tie 1e-9ms 保留原节点）→执行修正节点真实导航推理→以真实更新后状态继续下一步 PPO；不修改网络参数/专家类型/奖励/不改为全局Min-Latency。
- Ep6000 原始 PPO Dev-300（新鲜重跑与历史逐任务完全一致）：R_avg=0.690669, SR=55.33%, L_succ=114.507ms, C_succ=5649.35ms, SLE=0.410772, LCSR@120=0.33%。
- PPO-SEML：R_avg=0.704632, SR=55.33%, L_succ=109.660ms, C_succ=5381.23ms, SLE=0.416807, LCSR@120=0.33%。
- 修正次数=2588（任务 155，比例 51.67%）；成败变化：both_success=164, only_base=2, only_seml=2, both_fail=132。
- 配对 map-cluster bootstrap（10000, seed20261222）结果表：
| metric | baseline | SEML | Δ(SEML-PPO) | 95%CI | CI excl 0 |
|---|---|---|---|---|---|
| avg_reward | 0.69067 | 0.70463 | 0.01396 | [0.00436, 0.03015] | True |
| sr | 0.55333 | 0.55333 | 0.00000 | [-0.01409, 0.01724] | False |
| success_single_step_latency_ms | 114.50697 | 109.65993 | -4.84704 | [-10.22251, -1.16625] | True |
| success_cumulative_latency_ms | 5649.34940 | 5381.23130 | -268.11811 | [-475.26035, -105.47527] | True |
| sle | 0.41077 | 0.41681 | 0.00603 | [-0.00695, 0.02449] | False |
| lcsr_120ms | 0.00333 | 0.00333 | 0.00000 | [0.00000, 0.00000] | False |
| avg_decision_steps | 66.00333 | 66.45000 | 0.44667 | [-0.65543, 1.75536] | False |
| energy_j | 18025.66571 | 18090.31451 | 64.64881 | [-252.64270, 425.35911] | False |

- 共同成功任务配对 ΔL_succ=-4.862ms，95%CI [-10.375, -1.293]；历史 K11-E Ep5000 对照：baseline SR=53.33%, L_succ=115.93ms；SEML SR=54.00%, L_succ=109.66ms。

## 13. 系统先验与 PPO 决策关系

ep6000 确定性 Dev-300 全部 19801 步中，PPO 与先验 A/B 的动作一致率分别为 34.82% / 35.96%，专家类型一致率 38.43% / 40.21%；PPO 所选平均服务时延 120.90ms vs 先验 A 91.30ms / 先验 B 91.73ms，而所选专家平均 Q_SR 为 PPO 0.5161 vs 先验 A 0.4893 / 先验 B 0.5094（PPO 用时延换取了略高质量专家）。同状态分支反事实（100 states）中 PPO 偏离先验 A/B 的比例=67.00% (67) / 64.00% (64)；偏离状态中 ΔQ_S 全部为 0（3 次 CRN 分支下 PPO 动作与先验动作的成功结果均未变化），按严格规则（|A_S|≤0.05 或 |A_L|≤0.01 即 near_zero/uncertain）四类严格分类 100% 为 uncertain_or_near_zero（100.00% / 100.00%；其中 A/B 各 4 个偏离状态 |ΔQ_L|>0.01，说明部分偏离在时延点估计上并非近零，但因成功分量 ΔQ_S=0 无法进入严格双目标四类）；按 ΔQ_total 点估计符号，偏离中净有害(ΔQ_total<0)为 100.00% / 96.88%、净有益为 0.00% / 3.12%；偏离状态 ΔQ_L 均值=-0.00401 / -0.00410，ΔQ_total 均值=-0.00361 / -0.00369，最终成功单步平均时延变化均值=1.60ms / 1.64ms（PPO−先验，正值表示 PPO 时延更高）。结论：PPO 与先验动作一致率仅约 35%–36%，且 PPO 选择明显更高时延（约 +29ms）但 Q_SR 仅略高（+0.0067–0.0268）；分支点估计显示多数偏离没有带来总价值收益且平均时延略增（+1.60/+1.64ms）。这支持将系统先验（尤其与训练奖励尺度一致、用 Q_SR 作质量代理的先验 B）作为残差 Actor 的参考锚点候选；但严格四类修正比例受 ΔQ_S=0、3次重复与近零阈值限制，且本实验未执行先验 A/B 的闭环测试，不能声称先验优于 PPO 或残差 Actor 已有效。

- 先验 A: U_A=1-D_m/400；先验 B: U_B=0.1Q_m+0.9(1-D_m/400)，Q_m 使用冻结 K11-A 历史闭环 SR；argmax 并列首可行。
- 全状态一致率（ep6000 det）: {"job_kind": "det_ep6000", "stratum": "all", "stratum_value": "all", "n_steps": "19801", "action_agreement_prior_A": "0.3482147366294632", "action_agreement_prior_B": "0.35957779910105553", "expert_agreement_prior_A": "0.3842735215393162", "expert_agreement_prior_B": "0.40210090399474774", "latency_diff_ppo_minus_A_mean_ms": "29.60027395249554", "latency_diff_ppo_minus_A_std_ms": "35.61739123502783", "latency_diff_ppo_minus_A_median_ms": "17.227673912564967", "latency_diff_ppo_minus_B_mean_ms": "29.17601517478501", "latency_diff_ppo_minus_B_std_ms": "35.67359755096255", "latency_diff_ppo_minus_B_median_ms": "16.752255942493903", "qsr_diff_ppo_minus_A_mean": "0.02682322599353119", "qsr_diff_ppo_minus_B_mean": "0.006720367463681019", "ppo_selected_latency_mean_ms": "120.90130159989762", "prior_A_selected_latency_mean_ms": "91.30102764740207", "prior_B_selected_latency_mean_ms": "91.7252864251126", "ppo_selected_qsr_mean": "0.5161160287845136", "prior_A_selected_qsr_mean": "0.48929280279098236", "prior_B_selected_qsr_mean": "0.5093956613208325"}
- 同状态分支反事实四类（PPO 确定性动作 vs 先验动作）: {"A": {"prior_kind": "A", "n_states": 100, "n_deviated": 67, "deviation_rate": 0.67, "agreement_rate": 0.32999999999999996, "expert_agreement_rate": 0.35, "delta_Q_S_mean": 0.0, "delta_Q_L_mean": -0.002686692254296015, "delta_Q_total_mean": -0.0024180230288663993, "delta_Q_S_mean_dev_states": 0.0, "delta_Q_L_mean_dev_states": -0.004009988439247783, "delta_Q_total_mean_dev_states": -0.0036089895953229844, "delta_branch_remaining_latency_ms_mean_dev_states": -88.43674193565474, "delta_branch_final_avg_single_step_latency_ms_mean_dev_states": 1.6039953756991114, "class_counts_among_all_states": {"A_improve_success_and_latency": 0, "B_success_gain_latency_cost": 0, "C_success_loss_latency_gain": 0, "D_both_worse": 0, "uncertain_or_near_zero": 100}, "class_counts": {"A_improve_success_and_latency": 0, "B_success_gain_latency_cost": 0, "C_success_loss_latency_gain": 0, "D_both_worse": 0, "uncertain_or_near_zero": 67}, "sign_case_counts_among_deviated": {"A_sign_both_improve": 0, "B_sign_success_gain_latency_cost": 0, "C_sign_success_loss_latency_gain": 0, "D_sign_both_worse": 0, "zero_component": 67}, "deviation_share_A_improve_success_and_latency": 0.0, "all_state_share_A_improve_success_and_latency": 0.0, "deviation_share_B_success_gain_latency_cost": 0.0, "all_state_share_B_success_gain_latency_cost": 0.0, "deviation_share_C_success_loss_latency_gain": 0.0, "all_state_share_C_success_loss_latency_gain": 0.0, "deviation_share_D_both_worse": 0.0, "all_state_share_D_both_worse": 0.0, "deviation_share_uncertain_or_near_zero": 1.0, "all_state_share_uncertain_or_near_zero": 0.67, "sign_share_of_all_deviations_A_sign_both_improve": 0.0, "sign_share_of_all_deviations_B_sign_success_gain_latency_cost": 0.0, "sign_share_of_all_deviations_C_sign_success_loss_latency_gain": 0.0, "sign_share_of_all_deviations_D_sign_both_worse": 0.0, "sign_share_of_all_deviations_zero_component": 1.0, "effective_strict_share_of_all_deviations": 0.0, "ineffective_share_of_all_deviations": 0.0, "net_total_beneficial_share_of_deviations": 0.0, "net_total_harmful_share_of_deviations": 1.0}, "B": {"prior_kind": "B", "n_states": 100, "n_deviated": 64, "deviation_rate": 0.64, "agreement_rate": 0.36, "expert_agreement_rate": 0.38, "delta_Q_S_mean": 0.0, "delta_Q_L_mean": -0.0026211122964053214, "delta_Q_total_mean": -0.002359001066764781, "delta_Q_S_mean_dev_states": 0.0, "delta_Q_L_mean_dev_states": -0.0040954879631333145, "delta_Q_total_mean_dev_states": -0.0036859391668199702, "delta_branch_remaining_latency_ms_mean_dev_states": -93.56106954167099, "delta_branch_final_avg_single_step_latency_ms_mean_dev_states": 1.638195185253331, "class_counts_among_all_states": {"A_improve_success_and_latency": 0, "B_success_gain_latency_cost": 0, "C_success_loss_latency_gain": 0, "D_both_worse": 0, "uncertain_or_near_zero": 100}, "class_counts": {"A_improve_success_and_latency": 0, "B_success_gain_latency_cost": 0, "C_success_loss_latency_gain": 0, "D_both_worse": 0, "uncertain_or_near_zero": 64}, "sign_case_counts_among_deviated": {"A_sign_both_improve": 0, "B_sign_success_gain_latency_cost": 0, "C_sign_success_loss_latency_gain": 0, "D_sign_both_worse": 0, "zero_component": 64}, "deviation_share_A_improve_success_and_latency": 0.0, "all_state_share_A_improve_success_and_latency": 0.0, "deviation_share_B_success_gain_latency_cost": 0.0, "all_state_share_B_success_gain_latency_cost": 0.0, "deviation_share_C_success_loss_latency_gain": 0.0, "all_state_share_C_success_loss_latency_gain": 0.0, "deviation_share_D_both_worse": 0.0, "all_state_share_D_both_worse": 0.0, "deviation_share_uncertain_or_near_zero": 1.0, "all_state_share_uncertain_or_near_zero": 0.64, "sign_share_of_all_deviations_A_sign_both_improve": 0.0, "sign_share_of_all_deviations_B_sign_success_gain_latency_cost": 0.0, "sign_share_of_all_deviations_C_sign_success_loss_latency_gain": 0.0, "sign_share_of_all_deviations_D_sign_both_worse": 0.0, "sign_share_of_all_deviations_zero_component": 1.0, "effective_strict_share_of_all_deviations": 0.0, "ineffective_share_of_all_deviations": 0.0, "net_total_beneficial_share_of_deviations": 0.03125, "net_total_harmful_share_of_deviations": 0.96875}}
- 对缺少反事实结果的状态，不将动作差异解释为收益改善；先验 B 的加性双目标效用与训练奖励形式一致，是较有依据的候选先验基础。

## 14. 统计可靠性与实验局限性

- 统计方法：Bootstrap 10000 次，seed=20261222，配对按任务/状态；map-cluster（map_id）为主，任务集/状态数/分支数/重复数实际值：Dev-300 300 tasks/22 maps（历史 Val-Seen 2498 tasks 仅离线核查）；分支 100 states/22 maps/2997 branches/3 repeats per action；ep6000 stochastic 3 seeds×300 tasks。
- 局限：冻结策略评估非重新训练；MC 每动作仅 3 次 CRN 重复，within-action 重复方差(0.000274)约为 between-action 条件价值方差(1.14e-5)的 24 倍，统计功效低，严格分类 near-zero/uncertain 占比高不能被解读为确认无冲突；离线梯度为全可行动作目标梯度代理，非历史真实 PPO-Clip 更新，且仅 2/100 状态 g_S 非零使梯度冲突证据极弱；Critic 单次 MC return 含环境/策略随机波动；离线时延扰动为冻结前向代理，未执行真实反事实对照闭环；其他 checkpoint 的随机策略仅用历史真实 rollout buffers + 确定性 Dev-300（其中 ep5000 buffer 为空、ep4000 仅12行）；Val-Seen 未重跑、无 Val-Unseen、无新 DRL 训练；未训练双 Critic/残差 Actor，不能宣称其性能已优。
- 硬件/资源：GPU0 可用；GPU1/GPU2 有其他用户 VLLM 任务（约22GB显存），本实验仅在确认剩余显存足够时执行低内存冻结推理且未触碰其他用户进程；CPU 96核/94GB内存充足。

## 15. 后续 PPO 改进方向建议

### 15.1 对研究问题的详细回答（Q1–Q12）

**Q1**：0.1/0.9 奖励下，成功子目标单步奖励 r_S 仅在终止成功步为 1（ep6000 确定性整段中 0/1 二值，非零比例仅 0.84%），其余步全为 0；时延子目标单步奖励 r_L 几乎每步非零、连续取值（mean=0.0107, std=0.1287, P5=-0.0039, P95=0.0041, positive=0.5146, negative=0.4568）。剩余回报 G_S∈{0,1}（mean=0.4012, std=0.4901），G_L 连续（mean=0.9910, std=0.0727）；未加权 G_S 与 G_L 的 Pearson=-0.0338 / Spearman=-0.0093；0.1×E[G_S]=0.0401 vs 0.9×E[G_L]=0.8919。成功信号稀疏且只在终止出现，时延信号逐步稠密；r_L 并非恒负（约半数步为正），因为 c_t=C_t/(T_t*400) 是运行平均时延，当前服务改善运行平均时 c_t<c_{t-1} 会产生正奖励。两者时间尺度/数值分布明显不同。

**Q2**：在 100 个同状态共 999 个可行动作的 Monte Carlo 反事实优势估计中：类型 I(both improve) 计数占比 0.00%，类型 II(SR+ 但时延代价) 0.00%，类型 III(时延+ 但 SR 损失) 0.00%，类型 IV(两者均恶化) 0.00%，近零/重复符号不确定分别 99.20%（991 个）/ 0.80%（8 个）。A_S 与 A_L 的 Pearson=-0.0207，Spearman=0.0376；严格阈值下冲突动作 0 个；全部动作抵消指标 |0.1A_S+0.9A_L|/(|0.1A_S|+|0.9A_L|) 均值=0.9924、P90=1.0000。PPO 确定性选中动作中类型 III 占 0.00%，类型 III 选择富集比=0.000；存在严格分类 Type I 且总回报更高的未选中动作的状态数=0。按原始符号（不设近零阈值，仅作敏感性）计数：I=2, II=12, III=1, IV=5, 含零分量=979。结论：在严格近零/重复不确定性阈值下未检测到稳健的双目标优势冲突（四类明确冲突为 0，99.20% 为 near_zero_or_uncertain、0.80% 为 repeat_uncertain）；仅按点估计符号有少量 II/III/IV 方向差异，但幅度小且与重复噪声不可区分。需特别说明统计功效限制：同状态分支 within-action 重复方差=0.000274，between-action 条件价值方差=0.000011，重复噪声约为动作间信号的 24 倍（方差比），每动作仅 3 次 CRN 重复不足以分辨小幅双目标差异。因此“未检测到冲突”不能解读为“确认不存在冲突”。以上为 MC 反事实估计，非双 Critic 输出，不能将其强制视为显著优势冲突。

**Q3**：冻结策略全可行动作期望动作梯度代理下，n_states=100；逐状态诊断显示 98/100 状态的 ||g_S||≈0（Q_S 在可行动作间无差异），g_L 在全部 100 状态非零；因此仅在 2 个状态可定义 cos(g_S,g_L)（其余 98 个 zero-norm 标志源于 g_S=0，不是 g_L=0）。这 2 个状态的 cos 分别为负/正（均值=-0.0369，冲突 cos<0 比例=50.00%，样本仅 2 个）。全部 100 状态聚合梯度范数 ||g_S||=0.01802, ||g_L||=0.00376，加权分量 0.1||g_S||=0.00180 vs 0.9||g_L||=0.00338，加权比 0.9||g_L||/0.1||g_S||=1.877；聚合 cos(g_S,g_L)=0.2348（夹角 76.42°），加权合成范数=0.00419。结论：在 98/100 状态，成功目标对动作概率的梯度代理为零，更新方向完全由时延分量提供；但在 2 个成功优势有动作差异的状态，g_S 幅度远大于 g_L，使全样本聚合 g_S 范数反而大于 g_L 范数，且 2 个状态方向一负一正。因此梯度层面只能支持“成功信号在绝大多数状态无法区分动作、时延分量在多数状态主导更新方向”，不能断言全局广泛冲突或全局时延梯度主导；证据统计功效极低。该结论是冻结策略 proxy，非历史真实 PPO-Clip 更新。

**Q4**：数值尺度上时延项主导：ep6000 确定性 Dev-300 全步平均加权剩余回报 0.1E[G_S]=0.0401 vs 0.9E[G_L]=0.8919，时延项占加权总回报的 95.70%；r_S 仅 0.84% 步非零而 r_L 连续稠密；98/100 分支状态中 Q_S 不随动作变化（g_S=0）。但“时延项是否压制高成功收益动作”的直接反事实证据较弱：严格阈值下 Type II/III 均 0 个、无稳健统计证据；仅按原始符号有 II=12 个（1.20%）/ III=1 个（0.10%），严格概率加权 Type II=0.00%。严格阈值下存在同时改善两目标且总回报更高的未选中动作的状态数=0/100。结论：从奖励/回报尺度与绝大多数状态的梯度方向看，时延项主导数值更新信号；但现有 MC 反事实统计不能证明时延项显著压制高成功收益动作（Type II/III 严格为 0、符号级仅少量且与噪声不可分），需更高重复数或双 Critic 才能进一步验证。

**Q5**：ep6000 随机策略 3 种子 Dev-300 逐步评估（N=60389 步）上：Critic V 对 MC return 的 EV=0.3848，MAE=0.0480，RMSE=0.0603，Mean Bias(V-G)=0.0054，Pearson=0.6290，Spearman=0.5231，G_total 标准差=0.0766。成功任务条件 bias=-0.0478/MAE=0.0564/EV=0.5549，失败任务条件 bias=0.0358/MAE=0.0431/EV=0.4129；确定性 ep6000（N=19801）EV=0.3675/MAE=0.0507/bias=-0.0030；历史真实 on-policy buffer ep6000（N=2042）MAE=0.0381/EV=0.4579。同状态分支 MC 条件均值 V_total_hat 与 V(s) 比较：MAE=0.0584，bias=0.0001，RMSE=0.0696，within-action repeat var=0.000274，between-action var=0.000011。判断：Critic 总体均值偏差较小（+0.0054），但 EV≈0.38（中等偏低）、MAE≈0.048（约为 G_total 标准差 0.077 的 62%），且成功/失败条件偏差方向相反且量级约 0.04–0.05，存在明显的条件系统性失准；不过单次 MC 回报包含环境/策略随机波动，分支重复内方差远大于动作间方差，因此不能把全部误差归因于 Critic 学习不足。

**Q6**：按导航进度（随机3种子合并）：0-20% MAE=0.0622 / RMSE=0.0758 / bias=0.0254 / EV=0.6258；80-100% MAE=0.0403 / RMSE=0.0521 / bias=-0.0161 / EV=-0.0310；全表见 data/critic_error_by_progress.csv（早期绝对误差与正偏差更大，晚期绝对 MAE 更低但对剩余小方差 G 出现负偏差/EV 接近0或负）。按任务长度四分位：Q1_short MAE=0.0594/EV=0.2965，Q2 MAE=0.0613/EV=0.1802，Q3 MAE=0.0499/EV=0.4277，Q4_long MAE=0.0425/EV=0.3724/bias=0.0183。结论：误差在早期阶段与短/中任务更明显（短任务 Q1/Q2 MAE≈0.059–0.061），长任务绝对 MAE 较低（Q4≈0.043）但出现正偏差；晚期 EV 不稳定/为负与剩余回报方差很小有关，报告不作过度因果解释。

**Q7**：Critic 误差/校准与双目标构成证据：EV=0.3848, MAE=0.0480, bias=0.0054；按 V 十分位校准（10 个十分位，每箱约 n=6039），实际成功率范围 22.93%–46.80%，mean G_S 范围 0.2293–0.4680，mean G_L 范围 0.9168–1.0807；同一 V 区间内实际目标构成与成功率仍存在明显异质性，且成功/失败条件偏差方向相反（-0.0478 vs 0.0358）。同状态分支 within-action repeat var=0.000274 vs between-action var=0.000011，重复噪声远大于动作间条件价值差异，因此只能区分出噪声主导，不能精细估计动作条件差异。结论：单标量 Critic 在成功/失败条件与不同目标构成下存在系统性条件失准，可作为引入双目标分解 Critic 的动机；但即使相同总价值对应不同目标构成，也不等于单 Critic 数学上错误；本实验未训练双 Critic，不能证明其必然更优。

**Q8**：lambda∈{0.90,0.95,0.97,0.99,1.00} 在冻结 ep6000 轨迹离线复算，stochastic 3 seeds 各 lambda (sign_consistency_vs_0.99, GAE_std, MC_MAE) = [(0.9, 0.7632, 0.0214, 0.0388), (0.95, 0.8552, 0.0285, 0.0321), (0.97, 0.9136, 0.0345, 0.026), (0.99, 1.0, 0.0466, 0.0131), (1.0, 0.942, 0.0601, 0.0)]；deterministic ep6000 = [(0.9, 0.7668, 0.023, 0.041), (0.95, 0.8595, 0.0307, 0.0339), (0.97, 0.9131, 0.0371, 0.0274), (0.99, 1.0, 0.0499, 0.0139), (1.0, 0.9337, 0.064, 0.0)]。解释：lambda=0.99 为现用值；lambda=1.0 的 MC 参考误差恒为 0（因 gamma=1 时 GAE 等于 G-V 的 MC 优势，属于定义恒等），但 GAE 标准差最大（stoch .0601 / det .0640）；lambda=0.90 标准差最低（.0214/.0230）但相对 MC 参考 MAE 升至 .0388/.0410、符号一致率降至 .763/.767；lambda=0.99 以 .0466/.0499 的标准差换得 .0131/.0139 的 MC 参考 MAE 与最高符号一致率。这量化了偏差-方差权衡，但未构造/未训练双 Critic 的差异化 GAE，不能声称差异化 GAE 已经改善性能；当前 lambda 敏感性证据不足以优先实施差异化 GAE。

**Q9**：Episode 6000 确定性 Dev-300 中，同专家至少两可行节点可比步数=19631，最低时延节点命中率=86.99%，非最低比例=13.01%，平均同专家时延遗憾=5.533 ms，P50=0.000 ms，P90=12.044 ms，P95=50.654 ms，P99=94.531 ms，max=151.375 ms；单任务累计额外时延 mean=362.08 ms，P95=2620.78 ms，max=4807.39 ms。PPO-SEML 配对修正共 2588 次、涉及 155/300 个任务（51.67%）；修正后 L_succ 从 114.507ms 降至 109.660ms（Δ=-4.847ms，map-cluster 95%CI [-10.223, -1.166]ms，CI excl 0=True），C_succ 变化=-268.12ms（95%CI [-475.26, -105.48]），共同成功任务平均 Δlatency=-4.862ms（95%CI [-10.375, -1.293]，164 tasks）；平均奖励 Δ=0.0140（95%CI [0.0044, 0.0301]），SR 变化=0.000pp，SLE 变化=0.00603（CI excludes 0: False；95%CI [-0.00695, 0.02449]），LCSR@120 不变=0.003333。成败翻转：both_success=164, only_baseline=2, only_seml=2, both_fail=132。结论：截至 Ep6000 同专家节点间的非最小时延开销仍真实存在（13.01% 可比步未选最低时延），PPO-SEML 在不改变专家类型、网络参数和奖励的前提下显著降低 L_succ/C_succ 并提高平均奖励，且不损 SR（净翻转 0），但 SLE/LCSR 无显著改善。

**Q10**：已知服务时延规律利用是部分而非充分的。离线同步扰动候选节点时延（24000 条有效扰动、2000 个状态，来自 19631 个 eligible）：动作变化率=2.04%（95%CI [1.57%, 2.62%]），期望方向率=89.94%（95%CI [86.79%, 92.75%]），单调性违反率=10.04%（95%CI [7.22%, 13.20%]）；扰动当前选中节点时方向符合率=100.00%/违反率=0.00%，扰动非选中同专家节点时为 79.88% / 20.08%；节点顺序翻转测试（n=482）动作变化率=2.28%、切换到目标节点率=0.62%、期望方向率=86.93%。局部概率敏感性均值=-0.00138/ms（中位=-0.00040；方向违反比例=10.03%）。即时物理支配违反率=12.90%（2554/19801 步），被支配节点策略概率质量均值=0.1517，违反导致额外时延总计=108623.2ms（平均 42.53ms/次）、额外能耗总计=18312.8J。结论：PPO 对当前选中节点时延扰动 100% 方向正确，说明已有一定成本敏感性；但对非选中同专家节点动作变化仅约 1.2%，20.1% 扰动方向违反单调性，仍有 12.9% 步选择被即时支配节点，说明跨节点时延/支配物理规律利用不充分，存在可避免的即时成本。注意离线扰动是冻结前向代理，不包含真实导航动作改变后的长期状态/成功变化；不能将其直接等同于重训收益或长期最优性证明。

**Q11**：ep6000 确定性 Dev-300 全部 19801 步中，PPO 与先验 A/B 的动作一致率分别为 34.82% / 35.96%，专家类型一致率 38.43% / 40.21%；PPO 所选平均服务时延 120.90ms vs 先验 A 91.30ms / 先验 B 91.73ms，而所选专家平均 Q_SR 为 PPO 0.5161 vs 先验 A 0.4893 / 先验 B 0.5094（PPO 用时延换取了略高质量专家）。同状态分支反事实（100 states）中 PPO 偏离先验 A/B 的比例=67.00% (67) / 64.00% (64)；偏离状态中 ΔQ_S 全部为 0（3 次 CRN 分支下 PPO 动作与先验动作的成功结果均未变化），按严格规则（|A_S|≤0.05 或 |A_L|≤0.01 即 near_zero/uncertain）四类严格分类 100% 为 uncertain_or_near_zero（100.00% / 100.00%；其中 A/B 各 4 个偏离状态 |ΔQ_L|>0.01，说明部分偏离在时延点估计上并非近零，但因成功分量 ΔQ_S=0 无法进入严格双目标四类）；按 ΔQ_total 点估计符号，偏离中净有害(ΔQ_total<0)为 100.00% / 96.88%、净有益为 0.00% / 3.12%；偏离状态 ΔQ_L 均值=-0.00401 / -0.00410，ΔQ_total 均值=-0.00361 / -0.00369，最终成功单步平均时延变化均值=1.60ms / 1.64ms（PPO−先验，正值表示 PPO 时延更高）。结论：PPO 与先验动作一致率仅约 35%–36%，且 PPO 选择明显更高时延（约 +29ms）但 Q_SR 仅略高（+0.0067–0.0268）；分支点估计显示多数偏离没有带来总价值收益且平均时延略增（+1.60/+1.64ms）。这支持将系统先验（尤其与训练奖励尺度一致、用 Q_SR 作质量代理的先验 B）作为残差 Actor 的参考锚点候选；但严格四类修正比例受 ΔQ_S=0、3次重复与近零阈值限制，且本实验未执行先验 A/B 的闭环测试，不能声称先验优于 PPO 或残差 Actor 已有效。

**Q12**：若只能优先做一项，最推荐【E. 同专家节点辅助排序约束（物理先验/PPO-SEML 同类机制）】：它直接针对已观测到的同专家最低时延命中率仅 86.99%、13.01% 可比步非最低、12.90% 步选择即时被支配节点的可避免成本，且闭环配对 Dev-300 已验证 Reward Δ=+0.0140、L_succ Δ=-4.847ms、C_succ Δ=-268.12ms（95%CI 均排除0），SR 保持不变，风险最低、归因最直接。其次才考虑分阶段小规模验证 B. 先验引导残差 Actor（先验 B 作为锚点有动机，但当前仅 35.96% 动作一致率，且点估计偏离多为净有害，严格反事实 100% 落入近零/不确定）与 C. 双目标分解 Critic（Critic EV=0.3848、MAE=0.0480、成功/失败条件 bias 反向，但梯度冲突仅 2 个状态可定义且未训练双 Critic）。D. 差异化 GAE 目前只有离线 lambda 偏差-方差敏感性，缺少直接训练/双 Critic 证据，暂缓；F. 组合方案复杂度最高，应在 B/C/E 单因素验证后再考虑。以上排序未把未训练过的双 Critic/残差 Actor 当作已有效，具体证据与风险见第15节候选方法表。

### 15.2 候选方法证据汇总表

| 候选方法 | 对应研究挑战 | 当前实验支持证据 | 证据充分程度 | 预期改善指标 | 潜在风险 | 推荐优先级 |
|---|---|---|---|---|---|---|
| A. 原始 PPO（基准） | 标量 Critic + 单一 GAE+clip；无显式已知成本约束 | 同专家最低时延命中率=86.99%，平均遗憾=5.53ms；支配违反率=12.90%；Critic EV=0.385/MAE=0.048；SEML 可降 L_succ 4.85ms | 证据充分（基线待改进） | 维持现有评估指标与协议 | 作为对照/基线保留 | 基准（不推荐直接替换） |
| B. 系统先验引导残差 Actor | 以先验 A/B 作参考动作，学习残差；需要可靠反事实评估修正收益 | 先验 B 动作一致率=35.96%（专家一致=40.21%）；PPO 时延比先验 B 高 29.18ms；分支偏离率=64.00%，严格四类 100% uncertain/near_zero，点估计偏离净有害=96.88%，Δfinal step latency=1.64ms | 中等：先验 B 与奖励形式一致且偏离点估计偏害，但反事实受3次CRN/ΔQ_S=0限制，未做闭环先验测试 | Reward/SLE/L_succ | 先验源与状态分布偏移；残差可能放大无效修正；需防先验锁定 | P2（小规模验证） |
| C. 双目标分解 Critic | 分别学习成功/时延价值并处理双目标 credit assignment | Critic EV=0.385, MAE=0.048, 总体bias=0.005；成功/失败条件 bias=-0.048/0.036；严格分类冲突 II+III=0.00%（梯度 cos 仅2状态可定义）；repeat var=0.00027 >> between var=0.00001 | 中等：存在条件失准与校准异质性证据，但未训练双 Critic，梯度冲突证据统计功效极低 | Critic误差、样本效率、SLE/SR | 增加参数量/方差、双Critic协同困难、归因难 | P2/P3（小规模单因素验证） |
| D. 差异化 GAE | 对成功/时延目标使用不同 lambda 以匹配反馈尺度 | 离线 λ 敏感性：λ=.99 MC参考MAE=0.0139/std=0.0499；λ=.90 std=0.0230 但 MC MAE=0.0410、符号一致率=0.767；未构造双Critic双GAE | 有限：只有离线偏差-方差权衡，缺少真实双Critic/训练验证 | GAE方差/偏差 | 可能增大方差、偏离单 Critic 训练分布、实施复杂 | P3（暂缓） |
| E. 同专家节点辅助排序约束（PPO-SEML） | 利用已知同专家节点时延/能耗支配结构，约束或辅助动作选择（不改专家类型） | PPO-SEML 配对 Dev-300：Reward Δ=0.0140 (95%CI [0.0044,0.0301])，L_succ Δ=-4.85ms (CI [-10.22,-1.17])，C_succ Δ=-268.1ms，SR Δ=0.00pp；修正 2588 次/155 任务 | 强：配对闭环显著且与物理规律/支配分析一致，不改专家类型与网络参数 | L_succ、C_succ、Reward；保持SR | 需处理真实切换/能耗/长期状态效应；作为学习辅助时需防过度贪心 | P1（最高优先，可直接小规模闭环验证） |
| F. 先验残差 Actor + 双 Critic | 结合先验指导与双目标价值分解 | 证据来自 B+C 组合；目前 B/C 各自的直接训练证据均不足，且双 Critic/残差 Actor 均未训练验证 | 间接/中等：组件证据存在但组合收益未知 | Reward/SR/L_succ/SLE | 实现复杂度最高，归因困难，训练不稳定风险 | P4（在B/C/E单因素验证后） |

### 15.3 建议摘要

- 优先级 P1：同专家节点辅助排序约束（E，PPO-SEML 同类机制）——配对闭环 Reward Δ=+.01396、L_succ Δ=-4.847ms、C_succ Δ=-268.1ms（95%CI 均排除 0），SR 不变，证据最直接且风险最低；可作为下一阶段先小规模验证的改进。
- 优先级 P2：先验引导残差 Actor（B，以先验 B 为锚点）与双目标分解 Critic（C）分阶段单因素小规模验证；二者有动机证据（先验一致率仅35.96%、偏离点估计偏害；Critic EV=.385、成功/失败条件偏差反向），但均未训练验证，不能声称已有效。
- 优先级 P3/P4：差异化 GAE（D）目前只有离线 λ 敏感性，缺少双 Critic/训练证据，暂缓；组合方案（F）应在 B/C/E 单因素验证后再考虑。
- 后续训练建议保持原始奖励与评价协议、分别做单因素消融、报告多 seed 与配对地图聚类置信区间，不把未训练过的双 Critic/残差 Actor 当作已有效。


## 附录：GitHub提交与最终链接

- 结果提交（stage4）：`cfad117b9ccad7fc859860b26adc6cab3a2600ca`
- 报告固定链接：`https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/cfad117b9ccad7fc859860b26adc6cab3a2600ca/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/K11A_PPO_DIAGNOSTIC_FINAL_REPORT.md`
- 图表目录：`https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/cfad117b9ccad7fc859860b26adc6cab3a2600ca/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/plots`
- 源数据目录：`https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/cfad117b9ccad7fc859860b26adc6cab3a2600ca/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/data`
- 指标Bootstrap/诊断表：`https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/cfad117b9ccad7fc859860b26adc6cab3a2600ca/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/data`

注：metadata 核验提交随后记录最终远端核验与验收清单；最终汇报使用 metadata 提交固定链接。
