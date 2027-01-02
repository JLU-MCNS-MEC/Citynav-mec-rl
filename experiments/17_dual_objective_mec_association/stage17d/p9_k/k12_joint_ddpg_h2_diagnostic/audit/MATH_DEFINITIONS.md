# 离线诊断数学定义与统一口径 — K12-Joint-DDPG-H2-Diagnostic

- 生成时间：2027-01-02 10:02:57
- 本文件冻结诊断1–6的数学定义；所有统计同时区分 A 历史实际执行动作、B 冻结checkpoint确定性Actor、C Critic候选Q排序，三者不混合。

## 0. 固定资源同专家候选集

对状态 s_t 与锚点动作 a_anchor=(m,P,B)（A协议=历史实际执行动作；B协议=冻结checkpoint确定性Actor映射动作；独立标注）：
- `E(m) = expert(m)`（节点0..9对应 small,medium,ts,tm,large,small,medium,ts,tm,large）。
- `C_t^expert(m_anchor; P,B) = { i in {0..9} | E(i)=E(m_anchor), coverage(d_i)<=500m, L_t(i,P,B)<=400ms, E_service_t(i,P,B)<=remaining_energy_j }`；其中 L 与 E_service 使用原 JointPhysics 真实公式在当前固定物理 P,B 下计算，不使用状态参考资源时延。
- 主统计仅纳入 `m_anchor∈C` 的有效状态；主分母限定 `|C|>=2`；`|C|=1` 单列报告，不计入主命中率夸大。
- 数值容差：时延排序并列容差 `latency_tie_tol_ms=1e-5 ms`；Q值并列容差 `q_tie_tol=1e-6`；浮点物理重算容差 `numerical_tol_ms=1e-4 ms`。容差仅吸收 float32 state 量化，不作为策略错误。

## 1. 诊断一：同专家最低时延选择率

- `L_min,t = min_{i∈C_t} L_t(i,P_t,B_t)`; `m_t* ∈ argmin`。
- `Hit_t = 1[L_t(m_t,P_t,B_t) <= L_min,t + tol]`（并列最优均记为命中）。
- `P_min_expert = Σ Hit_t / N_valid`（微平均，主口径）；额外报告按任务/ episode 宏平均（每任务/每episode平均后再平均）。
- 随机选择命中参考：`p_rand,t = (#argmin_tied) / |C_t|`；汇总 `mean(p_rand,t)`（不使用固定50%假设；n_eff>=2且无并列时=0.5）。
- 时延差分组：对 `|C_t|>=2` 按同专家候选最大-最小时延差 `range_t = max L - min L` 划分 [0,1),(1,3),(3,5),(5,10),(10,20),(20,50),>=50 ms，报告每组状态数、占比、命中率。

## 2. 诊断二：同专家时延遗憾

- `Regret_t = L_t(m_t,P_t,B_t) - L_min,t >=0`（ms）。
- 报告 mean/median/std/P75/P90/P95/P99/max；分别对全部有效、`|C|>=2`、错误状态(Regret>tol)、成功任务/失败任务、各专家/各MEC/各阶段/checkpoint/地图/导航进度；同时微平均与任务宏平均（先每任务平均再平均成功任务）。
- 阈值比例与贡献比例：Regret>1,3,5,10,20,50 ms 的状态比例，及其遗憾总和占总遗憾比例。
- 最后500轮任务级离线反事实：对每个任务保持导航动作、成功标签、服务次数T、任务轨迹与奖励公式不变，将每个有效服务步时延替换为 `L_min,t`（同专家固定实际P/B），重算 `D_new=ΣL_min,t`、`L_task_new=D_new/T`、`R_new=0.1S+0.9(1-L_new/400)`（T>0；零服务0），SR不变；`SLE_new=SR*(1-0.9*mean_success(L_new)/400)`；报告实际成功任务单步时延、参考时延、可降低时延及比例、ΔReward/ΔSLE_train/Δ通信时延/ΔMEC推理时延/ΔUAV服务能耗。该结果标注为离线反事实参考，非闭环增益，不如同完整MDP最优上界；若替换改变剩余能量/未来可行性需额外记录。

## 3. 诊断三：H2 Critic Q 值排序

- H2 Critic真实动作编码：`a_vec = onehot_10(m) ⊕ pn ⊕ bn`，`pn=(P-0.05)/0.15`，`bn=(B-2e6)/8e6`，全局归一化（与训练 `make_action_vector_onehot` 完全一致）；Q 使用 online `q` 与 target `qt` eval 前向。
- 候选集主口径：基于历史实际动作锚定 `E(m_t)` 与固定历史 `P_t,B_t` 的 `C_t^expert`；每个候选计算物理时延 `L_t(i,P_t,B_t)`、Q_online、Q_target；另对确定性Actor协议B的专家/资源计算 Actor-Critic 一致性（明确标注）。
- 一致性：`m_Q=argmax_{i∈C}Q_i`，`m_L∈argmin L_i`（容差内并列集合）；`P_Qmin=P(m_Q∈argmin set)`；Pairwise ranking agreement = `mean[sign(Q_i-Q_j)=sign(L_j-L_i)]` 在可比较非并列候选对上；分组按 `|L_i-L_j|`>1,3,5,10,20 ms；时延近似相等（<tol）或Q近似相等单独统计。
- Actor-Critic一致：`P_ActorQ=P(m_actor∈argmax Q set)`；`Q_regret=max Q - Q(m_actor)`；错误类型 A/B/C/D 定义按任务书：A=Critic最优为最低时延且Actor也选最低时延；B=Critic最优为最低时延但Actor选其他；C=Critic最优非最低时延且Actor跟随Critic；D=Critic最优非最低时延但Actor选最低时延；并列/单候选/资源不一致/无法判断单列。
- 定量关系：同状态同专家候选的 Q 差与物理时延差；由于每专家仅2节点，逐状态Pearson/Spearman/Kendall（N=2退化为±1）不作主要依据；报告全体可比较候选对的排序一致率、配对Q差/时延差Spearman/Pearson、按门限的排序正确率、正确vs错误排序的Q间隔、各checkpoint变化及资源饱和分层。明确Q是长期累计收益，不把即时低时延当成长期价值绝对真值。

## 4. 诊断四：跨专家动作等价

- 使用原环境确定性重放历史已记录动作序列，在相同历史状态获得多模态 percept；调用冻结 stage14r 五专家真实模型前向得到 `a_small,a_medium,a_TS,a_TM,a_large`（不是预测器预测，不是新策略轨迹）。
- 相同导航动作集合 `C_t^action={i | E(i)的专家动作 = E(m_t)的专家动作, i在相同P_t,B_t下可行}`；计算同动作遗憾、动作一致矩阵、可替代专家数、各导航动作/进度差异；明确真实专家动作只有在完成专家推理后才可获得，不能作为在线关联输入而不引入Oracle泄漏。

## 5. 诊断五：同专家反事实经验构造

- 原转移 `(s_t,a_t,r_t,s_{t+1},done)`；反事实动作 `a_t'=(m_j,P_t,B_t)`，`E(m_j)=E(m_t),m_j≠m_t` 且固定资源下可行。
- 自一致性：原始动作重算服务时延/能耗/奖励/累积量/下一时刻可行集合与历史记录核对；仅通过才进入反事实诊断。
- 反事实重算：即时服务时延、通信/MEC推理/UAV服务能耗、总s步能量、剩余电量、K10-A step reward；完整下一状态需原环境内部隐藏量（视觉/历史/belief/predictor特征等）才可重建；按 A（可完整构造可信反事实MDP转移）、B（可准确算即时奖励和服务代价但不能完整恢复下一状态）、C（仅相对排序）、D（缺失/不可行/不可靠）分类，绝不简单复制原 s_{t+1}。

## 6. 诊断六：DDPG-D 早期坍塌

- 同一H2冻结历史状态集，关闭探索，确定性Actor前向；分析 logits/top1-top2 gap/masked softmax概率/动作集中度/节点3/Transformer-M比例/raw_u_p,b分布/tanh饱和/bounds附近/映射前后动作/隐藏层激活/输出层参数变化/Critic对资源敏感性；固定状态与MEC扫描合法P/B网格比较Q_nav/Q_lat/Q_joint与真实物理时延；检查梯度投影代码符号、参数组、autograd.grad、写回、clip、Adam方向、target更新、Ep299恢复记录；区分直接证据、相关现象与推测；不因缺少同超参无投影对照而断言投影是唯一原因。

## 7. 统计可靠性

- 固定 bootstrap seed=42，n=1000，按 task_id 聚类重采样（1000×6重复任务考虑同一task_id相关性），95% CI；配对比较使用相同冻结状态/相同 (episode,step) 对齐；不同窗口/口径明确标注；单训练seed结果不表述为跨seed统计显著性。
