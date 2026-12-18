# K9-C 奖励函数规范

生成时间：2026-12-18 15:54:29。

## 1. 定义与单位

- `S_i∈{0,1}`：任务成功标志。
- `T_i`：第 i 条任务实际完成的有效 MEC 服务次数（`env.completed_inference_count`；与 `effective_mec_service_count`/`service_count` 一致）。
- `d_i,t`：第 t 次有效 MEC 服务的端边协同服务时延（ms）。
- `D_i=Σ d_i,t`：累积端边协同服务时延（ms）。
- `L_i=D_i/T_i`：任务平均单步服务时延（ms）；`T_i=0` 时不做除法，`L_i` 记为 null，`c_i=0`。
- `D_ref=400 ms`（与现有环境 `env500.json` 的 `d_max_ms=400.0` 单步时延约束一致，单位 ms）。
- `c_i=L_i/D_ref=D_i/(T_i*400)`。

## 2. K9-C 任务级奖励

- 成功：`R_i=S_i*(1-c_i)=1-L_i/400`。
- 失败：`R_i=0`，严格为 0（浮点误差容限内）。
- 完全移除 K9-A 的 0.3 固定成功奖励项；时延权重为 1；不设置 SR 约束、不使用动态拉格朗日、不使用历史 SR 分母、不以累积时延为直接目标、不引入任务难度分类或参考导航轨迹。
- 注意：整体平均奖励 `Mean(R_i)=SR*[1-Mean(L_i|S_i=1)/400]`，因此该奖励仍受成功率影响，不能表述为与 SR 完全无关；SR 保持能力通过实验验证。
- 统一评价参考：`R_ref_C=S_i*(1-c_i)`（必须等于 K9-C 实际训练奖励）；`R_ref_A=S_i*(1-0.7*c_i)`（仅用于与 K9-A 对比）。K9-A 历史逐任务日志按 K9-C 公式离线重算 `R_ref_C` 用于公平对比；禁止直接比较不同奖励函数尺度的原始奖励数值判断优劣。
- 成功条件时延奖励（仅成功任务）：`R_latency_success=1-c_i=1-L_i/400`；与成功单步时延线性等价，不作为独立改善证据。

## 3. 步级奖励（γ=1）

- 定义 `C_t` 为截至第 t 次有效 MEC 服务的累积时延，`c_t=C_t/(400*t)`，`c_0=0`。
- 每次有效 MEC 服务后：`r_latency,t=-(c_t-c_{t-1})`。步级平均时延下降时 `r_latency,t` 可为正，属正常数学结果。
- 成功终止：额外一次 `r_terminal=+1`；失败终止：额外一次补偿 `r_terminal=+c_T`。
- 恒等式：成功 `Σr_latency,t+1=1-c_T`；失败 `Σr_latency,t+c_T=0`；任务阶跃总和严格等于任务级奖励。

## 4. 终止与零服务处理

- 沿用 K9-A 已验证的终止机制：越界、提前停止、最大步数、碰撞、能量不足、无可用 MEC（初始无可用或动作后无可用）均仅通过一次终止结算记录；无可用 MEC 调用 `env.step(None)`，不构造虚假 MEC 动作，不增加有效服务次数或时延；初始无可用 MEC 时 `T=0, D=0, c=0, L=null, reward=0`，不发生除零。
- 无任何有效服务的任务不计入成功单步时延统计；无成功窗口的成功指标记 NaN，不填 0。

## 5. 日志与审计字段

逐任务记录 episode、task_id、success、failure/termination_reason、nav_steps、T_i、D_i、L_i、c_i、training_reward、step_latency_feedback_sum、success_terminal_reward、failure_terminal_compensation、terminal_compensation、terminal_events、k9c_reference_reward、k9a_reference_reward、success_conditional_latency_reward、fixed_success_reward(=0)、energy_j、no_feasible_*、expert_selection、model_selection、lr、epsilon、sac_alpha、episode_time_sec、buffer_reward_matches_log、beta(=1.0)、d_ref_ms(=400.0)、reward_mechanism 等；训练前/后校验奖励恒等、步和、失败零、终止一次、有效服务次数一致、Replay实际训练奖励一致、DQN n-step 包含真实终态转移。
