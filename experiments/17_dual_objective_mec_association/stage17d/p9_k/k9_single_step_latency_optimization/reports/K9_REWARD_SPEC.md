# K9 奖励规范（成功任务平均单步端边协同服务时延优化）

生成时间：2026-12-18 11:19:34。实现：`scripts/k9_common.py`、`scripts/train_p9k9.py`。

## 1. 基本定义
- S_i∈{0,1}：第 i 条任务成功标志。
- T_i：第 i 条任务实际完成的有效 MEC 服务次数，定义为 `env.completed_inference_count`（有效可行 MEC 服务/推理完成次数；`env.step(None)` 不构造虚假 MEC 服务；单步服务次数与实际 MEC 服务次数完全一致）。
- d_i,t：第 t 次有效 MEC 服务的端边协同服务时延（ms，非 DRL 动作选择计算耗时）。
- D_i=Σ d_i,t（`env.cumulative_coll_latency_ms`，ms）；L_i=D_i/T_i（ms）；D_ref=400 ms。
- c_i=L_i/D_ref=D_i/(T_i×400)；T_i=0 时规定 c_i=0（不发生除零，e.g. 初始无可用 MEC 任务失败）。
- 环境单步约束检查：`env500.json` `d_max_ms=400.0`，`candidate_service_latency_ms`/`cumulative_coll_latency_ms` 单位 ms；`c_t=C_t/(t×D_ref)` 中 D_ref=400ms 与该约束物理含义/单位一致。额外 UAV 计算时延 `EXTRA_UAV_MS=0.00365ms` 已计入候选时延；无教师轨迹分母。
- 步级归一化平均时延：C_t 为截至第 t 次有效服务的累积时延，c_0=0，c_t=C_t/(t×D_ref)，t=有效 MEC 服务次数（仅有效服务步递增；无可用 MEC 的终止步不递增 t/C）。

## 2. K9-A（无 SR 最低约束）
任务级：R_i=S_i×[α+β(1−c_i)]，α=0.3，β=0.7，即成功 R_i=1−0.7c_i，失败 R_i=0。
步级：r_latency,t=−0.7(c_t−c_{t−1})；成功终止 +1 恰好一次；失败终止 +0.7c_T 恰好一次。
- 成功总和：−0.7c_T+1=1−0.7c_T。
- 失败总和：−0.7c_T+0.7c_T=0。
- 该奖励为 SR 与成功任务平均单步时延的联合标量化设计，不应错误描述为两个总体优化目标的严格线性加权等价形式；不设最低 SR 约束，50% 线仅评价参考（不是训练约束），不使用历史 SR 分母，不以累积时延为直接目标。

## 3. K9-B（整体 SR≥0.5 约束的分式 + 动态拉格朗日）
p=E[S_i]，q=E[S_i c_i]，目标 min q/p，约束 p≥0.5；成功任务平均单步时延为条件期望 E[c_i|S_i=1]，不能以所有任务时延平均替代。
完整拉格朗日任务级：R_i^full=S_i(ρ−c_i)+λ(S_i−0.5)，λ≥0。
每局内 ρ、λ 固定；去掉每局 -0.5λ 常数项的等价训练奖励：
R_i=S_i(ρ+λ−c_i)；失败 R_i=0。
步级：r_latency,t=−(c_t−c_{t−1})；成功终止 +(ρ+λ) 恰好一次；失败终止 +c_T 恰好一次。
- 成功训练奖励总和：−c_T+ρ+λ=ρ+λ−c_T；完整拉格朗日=ρ+λ−c_T−0.5λ=ρ−c_T+λ(S−0.5)。
- 失败训练奖励总和：−c_T+c_T=0；完整拉格朗日失败值=−0.5λ（单独记录，不进入失败训练奖励）。
- 成功率约束通过动态 λ 处理，不代表每 M100 窗口严格满足 50%；成功训练奖励在 c_T>ρ+λ 时可为负，须检查 λ 能否纠正 SR 下降并如实报告。
- 参数更新（每 100 episode，用最近 100 条完整任务）：
  * ρ_hat=mean(c_i | S_i=1，最近100任务)；若窗口无成功任务 ρ 保持不变；
  * ρ_new=0.9ρ_old+0.1ρ_hat；
  * λ_new=max(0, λ_old+0.1(0.5−SR_M100))。
  * 初始 ρ=0.5，λ=1.0；不做额外参数搜索。
- ρ、λ 仅用于分式目标与 SR 约束求解；历史 SR 仅作为 159 维状态通道，不作为时延归一化分母。

## 4. Replay Buffer 与动态参数一致性
- K9-A：固定奖励 Replay 保存原始分量（r_latency、terminal_comp、failure_comp、success_term、done、reward、d_cum_ms、T_i）；DQN n-step=5 保留每步原始分量并正确合并终止后缀。
- K9-B：Replay 保存原始奖励分量、任务成功标志、终止时延信息（failure_comp=c_T、d_cum_ms、T_i）、采集时奖励与采集时 ρ/λ；`sample()` 按当前 ρ/λ 重算 `r_train = r_latency + (ρ_current+λ_current)·success_term + failure_comp`；每次更新前 `replay.set_params(active_rho, active_lambda)`，保证同一更新目标不混用不同历史 ρ/λ；DQN n-step 保存每步 raw r_latency/success/failure_comp/ρ_collected/λ_collected，在采样时同样按当前 ρ/λ 重算后缀 return；K9-A 固定存储奖励直接采样。
- 校验：写入时强制 reward=r_latency+terminal_comp、非终止 terminal_comp/failure_comp=0、成功终止对 K9-A=1/K9-B=ρ+λ、失败终止=K9-A βc_T/K9-B c_T；最终缓冲区审计通过。

## 5. 统一评价参考奖励
每条任务按统一公式记录（仅评价，不用于 K9-B 训练，也不改变 K9-A 实际训练奖励）：
`R_ref = S_i × (1 − 0.7 × c_i)`，c_i=D_i/(T_i×400)。
K9-A 实际训练奖励与 R_ref 恒等；K9-B 实际训练奖励受动态 ρ/λ 影响，不得仅据其上升判断策略改善；策略性能以 SR、成功任务平均单步时延（任务等权）、成功平均累积时延、导航步数、统一 R_ref 与快速失败指标综合判断。

## 6. 159维状态与当前奖励实现的适配性
状态包含 step_idx/200 进度、当前每任务运行平均服务时延（state index 3，mean(episode_e2e)/100，比例于 L_i）、累计时延/10000（索引127）、历史SR通道（索引128）、能量、候选时延及可行mask、预测器特征；不显式包含有效服务次数 T_i 或显式 c_i=L_i/400，也不显式包含目标距离/剩余导航长度。潜在影响：策略需通过进度/运行平均时延/累计时延间接估计 c_t 与 T_i；本阶段按指令不扩充状态空间，在分析中记录该限制。
