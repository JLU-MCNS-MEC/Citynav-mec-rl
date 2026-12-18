# K10 奖励函数规范

生成时间：2026-12-18 20:48:05。

## 1. 统一数学定义

- `S_i∈{0,1}`：任务 i 是否导航成功。
- `T_i`：任务实际完成的有效 MEC 服务次数（`env.completed_inference_count`，与 `valid_service_count`/`completed_inference_count` 一致；无可用 MEC 的 None 终止不增加有效服务次数）。
- `d_i,t`：第 t 次有效 MEC 服务的端边协同服务时延（ms，沿用 K9 已核验口径：`d_coll_ms = d_uav_total_ms + d_up_ms + d_inf_ms + d_down_ms`）。
- `D_i=Σ_{t=1}^{T_i} d_i,t`（`env.cumulative_coll_latency_ms`，ms）；`L_i=D_i/T_i`（ms）；`D_ref=400 ms`。
- 历史 SR 窗口（六个 run 独立维护，最多最近 100 个已完成任务；先验均值 0.5、先验权重 20）：
  `H_raw = (sum(previous_success_flags) + 10) / (n + 20)`，`n=min(100, 已完成任务数)`，无历史时为 0.5。
  `H_i = clip(H_raw, 0.2, 1.0)` 仅在 K10-B 奖励分母中使用；当前 Episode 开始时确定，执行期间固定；任务终止结算后才把当前 S_i 加入窗口。
- 159 维状态中的历史 SR 特征严格沿用 K9-A 原口径：`reward.sr_base = H_raw`（未截断）；K10-B 分母单独使用截断后的 H_i，不改变状态空间。

## 2. K10-A：固定分母加性单步时延奖励

- 名称：`K10-A-Fixed-Additive-Single-Step-Latency`；`alpha=0.1, beta=0.9, lambda_hist=0, D_ref=400 ms, gamma=1.0`。
- `T_i>0`：`G_i = 0.1*S_i + 0.9*(1 - L_i/400) = 0.1*S_i + 0.9*(1 - D_i/(400*T_i))`。
  成功：`1 - 0.9*L_i/400`；失败：`0.9*(1 - L_i/400)`（失败但有有效服务也参与时延奖励，可为负/正，不裁剪）。
- `T_i=0`（任意零服务终止）：`S_i=0, L_i=null, G_i=0`，不除以零、不虚构服务、不获得 0.9 奖励。
- 无成功门控、无历史 SR 分母、无 SR 约束、无拉格朗日乘子、无额外失败惩罚/导航进展/路径奖励、无奖励裁剪或非线性变换。

## 3. K10-B：弱化历史 SR 分母加性单步时延奖励

- 名称：`K10-B-Moderated-Historical-SR-Additive-Single-Step-Latency`；`alpha=0.1, beta=0.9, lambda_hist=0.5, D_ref=400 ms, gamma=1.0`。
- `H_eff = (1-lambda_hist) + lambda_hist*H_i = 0.5 + 0.5*H_i`；`B_i = 400*H_eff = 200*(1+H_i)`（H_i=0.2→240 ms, 0.3→260, 0.4→280, 0.5→300, 0.6→320, 0.8→360, 1.0→400 ms）。
- `T_i>0`：`G_i = 0.1*S_i + 0.9*(1 - L_i/B_i) = 0.1*S_i + 0.9*(1 - L_i/(200*(1+H_i)))`；成功 `1-0.9*L/B`，失败 `0.9*(1-L/B)`；允许自然负奖励，不 clip。
- 每任务执行期间 `B_i` 固定；不使用 400*H_i 直接分母、不动态学习 lambda_hist、不使用其他历史 SR 预测值、不设置最低 SR 约束、不加入额外历史 SR 奖励项；除奖励分母外配置与 K10-A 一致。
- `T_i=0`：同 K10-A，`G_i=0`，`L_i=null`。

## 4. 逐步奖励（γ=1，参考 K9-A/K9-C 逐步平均时延差分实现）

- 任务开始确定 `B_i`（K10-A=400，K10-B=200*(1+H_i)）；`C_t` 为截至当前累计有效服务时延，`N_t` 为截至当前有效服务次数；`c_0=0`；`N_t>0` 时 `c_t=C_t/(N_t*B_i)`。
- 每步：`r_latency,t = -0.9*(c_t - c_{t-1})`；非终止步 `r_t = r_latency,t`；具有至少一次有效服务的终止步 `r_t = r_latency,t + 0.9 + 0.1*S_i`。
- 若某步没有产生有效 MEC 服务：不更新 N_t，不增加服务时延，c_t 不变，本步时延差分 0；若是终止步，T=0 时终止奖励为 0（不发放 0.9）；T>0 时按终止规则结算。
- 恒等式（T>0）：`Σr_t = -0.9*c_T + 0.9 + 0.1*S_i = 0.1*S_i + 0.9*(1 - L_i/B_i)`。T=0：`Σr_t=0`。
- 不允许沿用 K9-A 失败退款机制、不允许失败时抵消已累计时延奖励、终止奖励仅一次、不允许用最终任务长度提前计算当前奖励、不允许用下一条更新的 H_i 重算上一条奖励、Replay Buffer 保存实际训练奖励（不重算）、不允许仅日志计算新奖励而训练用旧奖励。

## 5. 统一参考奖励（仅离线评价，不参与训练/不进 Replay）

对 T>0：`R_ref_A = 0.1*S + 0.9*(1 - L/400)`；`R_ref_9A = S*[0.3+0.7*(1-L/400)]`；`R_ref_9C = S*(1-L/400)`。对 T=0 失败任务三者均为 0。`R_ref_A` 对 T>0 的成功与失败任务同样计算（加性固定分母口径）。

## 6. 零有效服务任务规则

初始无可用 MEC、初始能量/覆盖不满足、或其他零有效服务终止：`S_i=0, L_i=null, G_i=0`；独立记录数量/比例/终止原因；纳入总体 SR 和总体平均奖励统计；不纳入有定义的平均单步时延统计（分子分母均不含）；两组实验完全相同规则；禁止把 L_i=0 代入正常公式（否则失败会得 0.9 错误高奖励）。

## 7. 日志口径

逐 Episode 原始日志记录基础/时延/奖励/训练信息与专家选择计数和比例（见 `train_p9k10.py`）：`actual_episode_reward`、`sum_step_rewards`、`formula_episode_reward`、`reward_consistency_error`、`success_reward_component`、`latency_reward_component`、`terminal_reward`、`history_sr_raw/clipped/effective`、`latency_denominator_ms`、`alpha/beta/lambda_hist`、`learning_rate/exploration_rate/critic_loss/actor_loss/entropy/temperature/replay_size/update_count/elapsed_time/gpu`、`expert_selection/expert_selection_ratio`、`communication_latency_ms/inference_latency_ms/uav_compute_latency_ms`、`zero_service_task/zero_service_reason` 等。

