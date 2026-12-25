# K11-A PPO 实现与参数审计（PPO_IMPLEMENTATION_AUDIT）

- 生成时间：2026-12-25 09:54:51
- 主要诊断 checkpoint：K11-A PPO Episode **6000**
- checkpoint 路径：`/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/stage_6000.pt`
- checkpoint SHA256：`2a195f1a4f3db90651be1378b08a6344f2262b48bc8bba9b25359021c719ad35`（与 C1 CSV/预期一致：True / True）
- 本实验仅冻结诊断，不调用 optimizer.step()，不更新任何参数，不覆盖 checkpoint。

## 1. 实际网络结构

- 实际调用类：`nets17.ActorCritic17`（由 `p7/train_p7.py: make_agents` 实例化；`updates_p9.make_agents_p9` 调用）。
- 输入状态维度：**159**；隐藏层 256；动作输出维度 10。
- 网络层：`Linear(159,256) → ReLU → Linear(256,256) → ReLU`（共享 body）；Actor 头 `pi: Linear(256,10)`；Critic 头 `v: Linear(256,1)`。
- Actor 与 Critic **共享** 两层 body 编码；Actor 专属参数 `pi.weight, pi.bias`；Critic 专属参数 `v.weight, v.bias`。参数量：109579。
- 动作选择：`masked_softmax` 将不可行动作 logits 置 NEG_INF；确定性评估取 argmax；随机策略按 masked softmax 类别分布采样。全不可行时返回 None 并执行 `env.step(None)`。

## 2. 实际配置与算法参数（从 checkpoint config 与源代码核实）

| 参数 | 实际值 | 核实依据 |
|---|---|---|
| gamma | 1.0 | checkpoint config / updates_p9.py / train17c.py |
| gae_lambda_used_by_ppo | 0.99 | checkpoint config / updates_p9.py / train17c.py |
| ppo_clip | 0.2 | checkpoint config / updates_p9.py / train17c.py |
| ppo_rollout_buffer_threshold | 2048 | checkpoint config / updates_p9.py / train17c.py |
| ppo_minibatch | 128 | checkpoint config / updates_p9.py / train17c.py |
| ppo_epochs | 4 | checkpoint config / updates_p9.py / train17c.py |
| lr_actor | 0.0003 | checkpoint config / updates_p9.py / train17c.py |
| ppo_entropy | 0.001 | checkpoint config / updates_p9.py / train17c.py |
| ppo_target_kl | 0.02 | checkpoint config / updates_p9.py / train17c.py |
| value_loss_coefficient | 0.5 | checkpoint config / updates_p9.py / train17c.py |
| gradient_clipping | 1.0 | checkpoint config / updates_p9.py / train17c.py |
| hidden | 256 | checkpoint config / updates_p9.py / train17c.py |
| state_dim | 159 | checkpoint config / updates_p9.py / train17c.py |
| action_dim | 10 | checkpoint config / updates_p9.py / train17c.py |

- **GAE lambda 实际使用值 = 0.99**（`cfg['ppo_gae_lambda']`）；config 中另一个 `gae_lambda=0.95` 是通用字段，实际 PPO 未使用。
- 学习率：`Adam(ac.parameters(), lr=3e-4)`；优化器只在整个 `ac.parameters()` 上更新，共享 body 与 pi/v 同时受 PPO loss 更新。
- 值损失系数：0.5；总 loss = `loss_pi + 0.5 * loss_v`；梯度裁剪 max_norm=1.0。
- 优势归一化：整个 rollout buffer 内全局 `(adv - mean)/(std(unbiased=False)+1e-8)`，随后 clamp 到 `[-10, 10]`；Return 构造：`returns = 未归一化 adv + 存储 VAL`。
- KL early stopping：每个 epoch 后若 `mean_kl > 1.5 * 0.02 = 0.03` 则停止后续 epoch。
- Rollout Buffer：`K10PpoBuffer` 保存 `(s,m,a,reward,terminal,success,r_latency,terminal_comp,delay_ms,d_cum_ms,n_service,denominator,logp,val,s2,m2)`；仅当 `len(buffer) >= 2048` 在 episode 边界触发 PPO 更新。

## 3. Terminal / Truncation 与 GAE 复算规则

- `ppo_update_p9()` 按 episode 的 terminal 标志切分 chunk：`if rows[i-1][4] or rows[i-1][5]: chunk boundary`。每个 chunk 逆序计算：
  - `delta_t = r_t + gamma*(1-done_t)*V(s_{t+1}) - V(s_t)`；terminal 行 `V(s_{t+1})=0`；
  - `A_t = delta_t + gamma*lambda*(1-done_t)*A_{t+1}`；
  - 非 terminal chunk 末端行通过 Critic 对保存的 `s2` 前向得到 `V(s2)` 作为 bootstrap（`chunk` 处理逻辑）。
- `step_cap` 由环境设为 `done=True, failure='step_cap'`，在 buffer 中 terminal=True；PPO/奖励按 terminal 处理（不 bootstrap），本诊断逐步数据中额外标记 `truncation=True`。
- `terminal` 与 `truncation` 在本实验逐步数据中均显式记录；终止原因包括 success / premature_stop / collision / out_of_bounds / step_cap / no_feasible_mec / invalid_mec_action / energy_budget_exhausted。

## 4. 原始奖励代码及特殊条件核查

- 实现：`k10_common.K10Reward.step()`；K10-A 固定 `alpha=0.1, beta=0.9, d_ref=400, lambda_hist=0, gamma=1`。
- 端到端公式：`G_i=0.1*S_i+0.9*(1-L_i/400)`（`T_i>0`）；零有效服务失败 `T_i=0 => G_i=0`。
- 步奖励：`c_t=C_t/(T_t*400)`；`r_latency,t=-0.9*(c_t-c_{t-1})`；非终止 `r_t=r_latency,t`；终止且 `T>0` 加 `terminal_comp=0.9+0.1*S_i`。
- 特殊条件实际语义：
  - **no_feasible_initial**：env.step(None), T=0 -> r=0,r_lat=0,term=0; no transition appended to PPO buffer
  - **no_feasible_after_action**：second env.step(None) terminates; if T>0 reward step adds terminal_comp=0.9+0.1*S (S=0) and both step rewards are merged into the previous transition row in PPO buffer
  - **energy_budget_exhausted**：env terminates with failure; reward.step(done=True,T>0,success=False) applies r_latency and terminal_comp=0.9
  - **step_cap**：env.done=True failure='step_cap'; treated as terminal by PPO buffer/reward (no bootstrap); marked truncation in diagnostic rows
  - **zero_service_terminal**：r=0,r_lat=0,term=0; decomposition r_S=0,r_L=0
  - **success**：env.success=True only nav action stop within STOP_RADIUS; terminal_comp=1.0 (0.9+0.1)
- 无可用 MEC 后动作场景：第二次 `env.step(None)` 产生的终止补偿与上一有效 transition 合并（`run_episode_k10_ext` 中 `r_trans=r+r2`），本诊断按实际 transition 对齐进行离线拆分。

## 5. 源码核查结论

- uses_gamma_bootstrap: **True**
- uses_gae_lambda: **True**
- advantage_mean_zero_std_one: **True**
- advantage_clip_10: **True**
- returns_equal_adv_plus_val: **True**
- value_loss_weight_0_5: **True**
- grad_clip_1: **True**
- early_stop_1_5x_target_kl: **True**
- chunk_split_at_terminal: **True**
- actor_critic_shared_body: **True**
- zero_service_reward_0: **True**
- terminal_comp_0_9_plus_0_1S: **True**
- ppo_buffer_adds_terminal_comp_to_last_transition: **True**
- deterministic_argmax_eval: **True**

## 6. Shallow 备注

- Config has both gae_lambda=0.95 (generic field) and ppo_gae_lambda=0.99; trainer and ppo_update_p9 actually pass cfg['ppo_gae_lambda'], so PPO lambda=0.99.
- PPO update is invoked only when len(ppo_buf)>=2048 at episode boundary in trainer; residual buffer updated at training end.
- ActorCritic17 has a shared body for pi and v heads; actor and critic are NOT separate networks.
- No parameter update is performed in this diagnostic experiment; all analysis uses frozen checkpoints.

源代码文件清单及 SHA256 见 `data/ppo_implementation_audit.json` 的 `source_files` 字段。
