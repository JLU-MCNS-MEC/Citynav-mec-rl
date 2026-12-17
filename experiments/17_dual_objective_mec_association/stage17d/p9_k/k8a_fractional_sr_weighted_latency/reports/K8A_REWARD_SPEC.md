# K8-A 奖励规范（Fractional SR-Weighted Latency）

生成时间：2026-12-17 14:52:33（北京时间 UTC+8）。

## 1. 原始目标与分式形式

- 原始优化目标：`min J(pi) = E[D_i]/E[S_i] = D_avg / SR`，其中 SR 为 0–1 比例。
- 不使用 `D_avg × SR`、不将成功任务时延作为分子、不将逐任务 0/1 成功标志直接作为时延分母。
- 采用分阶段近似 Dinkelbach 形式：最大化 `E[eta*S_i - D_i]`，其中 `eta = D_avg/SR`（单位 ms）。

## 2. 任务奖励与逐步奖励

- 最终任务奖励：`G_i = (eta * S_i - D_i) / D_upper`，`D_upper = 80000 ms`。
- 成功任务：`G_i = (eta - D_i)/80000`；失败任务：`G_i = -D_i/80000`。
- 每个有效 MEC 服务决策步：`r_t = -d_t / 80000`；任务终止时成功额外 `+eta/80000` 一次，失败 `+0`；gamma=1。
- 严格恒等式：`sum_t r_t = (eta*S_i - D_i)/80000`。
- 不使用 0.3/0.7 固定权重、不增加固定成功奖励/额外失败惩罚/拉格朗日乘子/历史 SR 时延分母/势函数奖励。历史 SR 仅作为原有 159 维状态通道（与 K7-D 相同更新方式）。

## 3. eta 更新机制

- 初始化：三算法统一 `eta_0 = 25000 ms`；不使用 Val-Seen/Val-Unseen 初始化。
- 更新周期：每 500 个完整 Episode。Episode 1–500 使用 eta_0；501–1000 使用第1阶段统计得到的 eta_1；依此类推。
- 第 k 个 500-Episode 区间结束时（仅用已结束的当前算法本阶段 500 个 Episode）：
  `D_avg,k = sum(D_i)/500`，`SR_k = sum(S_i)/500`，`eta_(k+1) = D_avg,k / SR_k`。
- η 在 500 Episode 阶段内固定；三算法分别独立更新；不用当前 Episode 未来结果；SR=0 时不除零，保留上一阶段有限 η 并立即记录/汇报异常；不加入截断、指数平滑或其他机制。
- Episode 5000 完成后仍计算并记录最终估计 η（写入 `K8A_ETA_UPDATE_HISTORY.csv` 与训练 summary），但不回改任何历史训练奖励。
- **理论限制声明**：这是基于有限训练样本和阶段性策略更新的近似 Dinkelbach 机制，不是对每个分式优化子问题严格求解到收敛后再更新，不能声称满足理论全局收敛条件；eta 跨阶段变化仍可能造成学习目标非平稳，见 Replay 审计与后续分析。

## 4. 经验回放重算

- Buffer 保存原始 `delay_ms`（transition 内有效服务时延之和）、`terminal_success`（仅终止且成功=1）、`eta_collected`、`r_collected`；训练采样时按当前训练阶段 η 重算：
  `r_train = -delay_ms/80000 + eta_current * success_terminal / 80000`。
- 历史 Episode 实际奖励日志不被修改；`r_collected` 仅作审计。训练日志同时记录 `reward`（实际训练奖励）与固定参考 `K7-D ref`、`K8-A fixed-eta=25000 ref`。
- 不重置 replay buffer / 网络 / 优化器；从本次 K8-A 自身 checkpoint 恢复时恢复 replay 全部字段（含 delay_ms/succ_term/eta_collected/r_collected）、η 状态、随机状态、历史 SR 窗口和优化器。

## 5. 统一参考奖励

- Reference-K7D：`0.3*S_i + 0.7*(1 - D_i/80000)`。
- Reference-K8A：`(25000*S_i - D_i)/80000`（固定 η=25000 ms，用于跨实验/算法/阶段公平比较与正式闭环比较）。
- 不能用动态 η 的实际训练奖励绝对值直接判断 K8-A 优于 K7-D。

