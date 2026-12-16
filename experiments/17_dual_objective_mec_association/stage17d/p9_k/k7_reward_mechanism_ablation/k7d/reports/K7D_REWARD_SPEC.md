# K7-D 奖励规范

日期：2026-12-16。

## 1. 公式

K7-D继承K7-A的固定分母线性奖励机制，仅将权重由0.1/0.9改为0.3/0.7：

- 完整Episode奖励（无任何截断/门控/拉格朗日/新进展项）：
  `G_i = 0.3*S_i + 0.7*(1 - D_i/80000)`，`D_upper=80000 ms`，`gamma=1`。
- 每非终止决策步：`r_t = -0.7 * d_t / 80000`。
- 任务终止时额外：`0.7 + 0.3 * S_i`。
- 因此整条任务逐步奖励之和严格等于 `G_i`（单元测试与smoke验证误差<1e-15）。
- 奖励不包含历史SR分母；分母恒为80000，不使用`80000*SR_est`或`80000*0.5`。

## 2. 159维状态与历史SR保留

- 状态空间保持159维不变（state17 127 + cum_latency/10000 + reward.sr_base + 预测器30维）。
- 历史SR仍按原动态窗口机制更新：空窗口0.5；任务开始前 `sr_base=(sum(hist)+10)/(len(hist)+20)`，窗口长度100；任务内部不变；任务结束后把本任务成功标志加入窗口。
- 历史SR只进入159维状态通道（索引128 `reward.sr_base`），不进入K7-D奖励分母；`SR_est`仅作为日志/状态历史估计保留，不参与奖励。
- 训练任务/顺序/专家池/预测器/部署/成功判定/最大步数等与K6/K7历史一致（train1000，round_orders循环，Seed=42，mu_eta=0）。

## 3. 日志字段

每Episode记录：`actual_reward`、`actual_learning_reward`、`success_sub_reward=0.3S`、`delay_sub_reward=delay_budget_reward=0.7*(1-D/80000)`、`terminal_reward`、`reference_reward`（K7-D公式）、`reference_reward_b=0.1S+0.9(1-D/80000)`、`sr_hist_base`、`r_lat_sum`、`r_success_sum`、`buffered_reward_sum`、`n_learning_transitions`、`n_buffer_terminal`、`buffer_reward_matches_log`、`reward_identity_diff`、`failure`、`steps`、`d_sum_ms`、`energy_j`、`episode_time_sec`、`expert_selection`、`model_selection`、`feasible_mean/min`、`latency_regret_mean`等。

## 4. 保持不变的约束

不引入成功门控、拉格朗日SR惩罚、导航进展奖励、新失败惩罚、奖励截断、K7-B/C奖励机制或164维状态；不修改专家/部署/通信计算能耗/成功判定/网络架构与核心超参数/任务采样。
