# K7-D 终止奖励与学习缓冲区修复报告

日期：2026-12-16。对象：`train_p9k7.py`（历史K7训练器）与K7-D新训练器 `k7d/scripts/train_p9k7d.py` + `k7d/scripts/k7d_utils.py`。

## 1. 问题确认（源码审计）

历史 `train_p9k7.py`（以及同构K6训练器）在无可行MEC/无动作分支：

1. `act_p9` 在 `feasible_mec_mask` 全0时返回 `a=None`；
2. 训练循环进入 `if a is None:` 分支，调用 `env.step(None)` 使任务以 `no_feasible_mec` 终止；
3. 调用 `reward.step(env.cumulative_coll_latency_ms, True, env.success)` 计算并累加终止奖励到 Episode 日志（`ep_r`、`terminal_sum`）；
4. 但该分支直接 `break`，没有向 `NStepK`（DQN）、`ReplayK`（SAC/TD3/DDPG）或 `PPOBuffer`（PPO）传递任何 transition。

后果（代码层面）：
- 若“上一次有效MEC动作后的下一状态无可行MEC”：上一条已入缓冲的transition仍为 `done=False`，奖励只含该步时延项，终止奖励（K7-D中为 `0.7+0.3*S`）未合并，bootstrap/done/terminal mask错误；DQN n-step return少终止项；PPO最后一行terminal=False可能使GAE跨Episode边界。
- 若任务初始状态即无可行MEC：没有真实动作，不应编造transition；但终止奖励应计入Episode日志（原代码已计入），不得重复或丢失。

## 2. K7-D 修复实现

新实现位于 `k7d/scripts/k7d_utils.py::run_episode` 与 `buffer_add_transition`，并由 `train_p9k7d.py` 唯一调用：

1. 有效动作执行后若环境已终止（success/premature_stop/out_of_bounds/step_cap/collision/energy/invalid）：计算含终止项的奖励并写入单条 `done=True` transition，`s2=0`、`m2=0`、success按真实标志；同时执行一次更新回调。
2. 有效动作执行后环境未终止，先构建下一状态并检查 `feasible_mec_mask`：
   - 若下一状态有可行MEC：写入普通非终止transition（`done=False`），然后继续。
   - 若下一状态无可行MEC：立即调用 `env.step(None)` 正确标记 `no_feasible_mec` 终止；调用 `reward.step(..., True, env.success)` 结算终止奖励；将本步时延奖励与终止奖励合并为单条真实有效动作的 `done=True` transition（`s2=0,m2=0,success=0`），只写入一次；不再为该任务编造任何动作或过渡。
3. 若任务初始状态即无可行MEC：`a=None` 分支调用 `env.step(None)` 并结算完整终止奖励到Episode日志，但缓冲区不写入任何transition（不编造学习动作）。
4. 各算法缓冲区：
   - DQN：`NStepK.add(..., terminal=True, success=...)`，由n-step flush把终止奖励正确并入n-step return，所有窗口`done=1`、bootstrap为0、仅最后成功标志正确。
   - SAC/TD3/DDPG：`ReplayK.add_k(..., r_total, d=1, succ=0/1)`，Replay记录含合并后的终止奖励，done/terminal mask=1，bootstrap关闭。
   - PPO：`PPOBuffer.add(..., r_total, terminal=True, trunc=False, logp, val, s2=0,m2=0)`；GAE的chunk边界由terminal行确定，不会跨越Episode；初始无可行MEC的Episode不产生行，前一Episode的terminal行已提供边界。
5. 不重复计算终止奖励：`reward.step(done=True)` 在每次任务终止时仅调用一次；合并分支两次 `reward.step` 分别为非终止时延项和一次终止项，Episode日志总额与理论奖励一致；终止奖励同时计入学习缓冲区仅一次。
6. 不修改环境候选/可行性/专家/成功判定；不构造不存在的MEC动作。

## 3. 奖励日志字段修复

- 历史K6日志中 `delay_budget_reward` = `b*(1 - D/(80000*SR_est))`（含历史SR分母），`delay_sub_reward` = `b*(1-D/80000)`（固定分母），二者不同；历史日志不覆盖。
- K7-D训练器按K7-D公式明确记录：
  - `actual_reward` / `actual_learning_reward`：实际Episode奖励（mu=0时一致）；
  - `success_sub_reward` = `0.3*S`；
  - `delay_sub_reward` = `delay_budget_reward` = `0.7*(1-D/80000)`（K7-D无历史SR分母）；
  - `terminal_reward`：终止步结算总额（`0.7+0.3*S`）；
  - `reference_reward` = 同K7-D公式（`0.3S+0.7(1-D/80000)`），另记录 `reference_reward_b = 0.1S+0.9(1-D/80000)` 供跨配置参考；
  - `sr_hist_base`：任务开始前动态历史SR（仅用于159维状态，不进入K7-D奖励）；
  - `buffered_reward_sum`、`n_learning_transitions`、`n_buffer_terminal`、`buffer_reward_matches_log`、`reward_identity_diff`、`no_feasible_initial`、`no_feasible_after_action`、`energy_j`、`episode_time_sec`：用于验证学习缓冲奖励/终止标志/能量/耗时记录正确。
- 训练器在每Episode检验 `|g_base - (0.3S+0.7(1-D/80000))| <= 1e-5`，不一致则终止训练；五算法集成smoke中 `reward_identity_diff` 量级 ≤1.1e-16，`buffer_reward_matches_log=True`。

## 4. 历史影响

历史统计（见 `K7D_HISTORICAL_TRAINING_AUDIT.md` / `K7D_NO_FEASIBLE_MEC_STATISTICS.csv`）：K5/K6-B/K6-D/K7-A/B/C 共21个Run、110,000 Episode记录中 `no_feasible_mec=0`、`invalid_mec_action=0`、`energy_budget_exhausted=0`；因此历史实际遗漏终止奖励总量为0，该缺陷未在历史训练中触发，不能作为历史DRL表现不佳的原因。修复为面向K7-D及后续实验的防御性正确性修复。
