# K8-C 奖励规范（指数型成功门控奖励）

生成时间：2026-12-17 22:31:11。实现文件：`scripts/k8c_common.py`；训练入口：`scripts/train_p9k8c.py`。

## 1. 任务级奖励
`G_i = S_i × [α + β × exp(−D_i / D_ref)]`，其中 α+β=1，D_ref=10000 ms，γ=1。
- 成功 S_i=1：`G_i = α + β exp(−D_i/10000)`（= SR 子奖励 α + 指数时延子奖励 β exp(−D_i/10000)）。
- 失败 S_i=0：`G_i = 0`，与步数/时延/失败类型（premature/OOB/step cap/collision/energy/no feasible MEC）无关。
- K8-C1：α=0.3，β=0.7；K8-C2：α=0.2，β=0.8。

## 2. 步级等价实现（γ=1）
记 C_t 为第 t 个有效 MEC 服务步后的累计时延，C_0=0，D_i=C_T：
`r_latency,t = β × [exp(−C_t/D_ref) − exp(−C_{t−1}/D_ref)] ≤ 0`
- 成功终止奖励：`r_terminal = +1`（整局恰好一次）；
- 失败终止补偿：`r_terminal = β × [1 − exp(−D_i/D_ref)]`（整局恰好一次）。
求和恒等：
- 成功：`Σ r_latency,t + 1 = β(exp(−D_i/D_ref) − 1) + 1 = α + β exp(−D_i/D_ref) = G_i`；
- 失败：`Σ r_latency,t + β(1 − exp(−D_i/D_ref)) = 0 = G_i`。
失败终止补偿仅抵消已累计的时延惩罚，不产生额外奖励。

## 3. 无可行 MEC / 合入最后真实转移（沿用 K7-D 机制）
- 若动作后下一状态无可行 MEC：终止，并将第二段步进与终止奖励/补偿合入最后一个真实有效动作的转移（不虚构 MEC 动作）。
- 若初始状态无可行 MEC：不构造任何转移，直接按终止失败记账，奖励仍严格 0（终止补偿按总 D 计算，若 D=0 补偿为 0）。
- 任何算法均不产生虚构动作或额外终止事件；每局 terminal_events=1、终止补偿作用一次。

## 4. 平均奖励正确公式（禁止错误近似）
`G_avg = mean_i G_i = SR × [α + β × E(exp(−D_i/D_ref) | S_i=1)]`。
禁止用 `SR × [α + β × exp(−D_avg_success/D_ref)]`（exp 非线性，Jensen 不等式导致偏差）；统计报告中同时给出实际每局奖励均值与上述正确公式值及差值检查。

## 5. Replay / PPO Rollout 一致性
- 固定奖励 Replay：每转移保存 s,m,a,s2,m2,done,delay_ms,r_latency,terminal_comp,success_term,reward,d_cum_ms；采样 reward 为存储的实际奖励，不做 eta 重算；DQN 使用 n-step=5 前端。
- PPO Rollout Buffer：保存每行原始奖励分量；`rows` 提供给 `ppo_update_p9`；终止行 terminal_comp 恰好一次；跨 episode/跨 rollout 边界按终止行切分 GAE，最后不足一个 rollout 的片段在更新时用 V(s2) bootstrap，终止后不 bootstrap。
- 每步写入时校验 `reward = r_latency + terminal_comp`、非终止行 terminal_comp=0、成功终止行 terminal_comp=1、失败终止行 `terminal_comp = β(1−exp(−D/d_ref))`。

## 6. 离线统一参考（每局日志均保存）
- Reference-C1 = `S_i[0.3 + 0.7 exp(−D_i/10000)]`
- Reference-C2 = `S_i[0.2 + 0.8 exp(−D_i/10000)]`
- Reference-K8B = `S_i(1 − D_i/80000)`
- 历史参考：K7-D = `0.3S + 0.7(1−D/80000)`；K8-A fixed = `(25000S − D)/80000`
用于同日志跨配置/历史统一比较，不将不同奖励量纲直接混用。
