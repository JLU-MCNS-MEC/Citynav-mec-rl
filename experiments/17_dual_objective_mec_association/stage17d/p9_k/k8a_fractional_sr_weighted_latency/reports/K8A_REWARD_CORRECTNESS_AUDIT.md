# K8-A 奖励/Buffer/η 正确性审计

生成时间：2026-12-17 18:22:16（北京时间 UTC+8）。数据：`/data/citynav_mec/runs/p9_k/k8a/D_<algo>/history.jsonl` 与 `eta_updates.jsonl`（DQN/SAC/TD3/DDPG/PPO）。

| 算法 | Episodes | 最大|奖励恒等式误差| | Buffer奖励不一致行 | 成功终端奖励次数错误 | 非有限字段 | η更新次数(期望10) | 最大η公式重算误差 | 最大奖励参考公式误差 | 完成 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DQN | 5000 | 5.551e-16 | 0 | 0 | 0 | 10 | 2.910e-11 | 0.000e+00 | True |
| SAC | 5000 | 5.551e-16 | 0 | 0 | 0 | 10 | 2.183e-11 | 0.000e+00 | True |
| TD3 | 5000 | 3.886e-16 | 0 | 0 | 0 | 10 | 2.910e-11 | 0.000e+00 | True |
| DDPG | 5000 | 4.441e-16 | 0 | 0 | 0 | 10 | 2.547e-11 | 0.000e+00 | True |
| PPO | 5000 | 5.551e-16 | 0 | 0 | 0 | 10 | 2.547e-11 | 0.000e+00 | True |

## 最终 checkpoint Replay 原始数组审计（stage_5000.pt）

| 算法 | replay size | 最大采集时重算误差 | 非终止 succ_term 非零数 | succ_term取值异常 | delay<0/非有限 | η采集/当前值(ms) | 当前η成功终端重采样最大变化 | 校验 |
|---|---:|---:|---:|---:|---:|---|---:|---|
| DQN | 50000 | 5.551e-17 | 0 | 0 | 0 | 19659.8 / 19964.8 | 0.023129 | True |
| SAC | 50000 | 0.000e+00 | 0 | 0 | 0 | 17756.6 / 15674.9 | 0.033303 | True |
| TD3 | 50000 | 0.000e+00 | 0 | 0 | 0 | 19261.7 / 17260.6 | 0.025013 | True |
| DDPG | 50000 | 0.000e+00 | 0 | 0 | 0 | 17965.4 / 17061.4 | 0.035729 | True |
| PPO (empty after final residual update; verified per-episode history + residual file) | 0 | 0.000e+00 | 0 | 0 | 0 | 21335.3 / 21335.3 | 0.000000 | True |

- Replay 中仅保存原始逐时延与 `succ_term`/采集时 η 及采集时实际奖励；采样时按当前 η 重算 `r_train = -delay_ms/80000 + eta_current*succ_term/80000`；非终止 transition 的 succ_term 全为 0，成功终端奖励仅在成功终止 transition 生效一次。

## 每 Episode 训练日志字段完整性审计

| 算法 | 行数 | 核心字段缺失/空值数(行×字段) | 学习率/探索率/优化器状态说明 |
|---|---:|---:|---|
| DQN | 5000 | 0 | lr/epsilon(或alpha)/effective_updates/critic_updates/loss/grad 等字段逐局记录（DQN: epsilon+loss_q/grad_q；SAC: alpha+loss_q/loss_pi/grad_q/grad_pi；TD3: epsilon+loss_q/grad_q/actor_updates；DDPG: epsilon+loss_q/loss_pi/grad_q/grad_pi；PPO: loss_pi/loss_v/grad_pi/approx_kl/policy_entropy） |
| SAC | 5000 | 0 | lr/epsilon(或alpha)/effective_updates/critic_updates/loss/grad 等字段逐局记录（DQN: epsilon+loss_q/grad_q；SAC: alpha+loss_q/loss_pi/grad_q/grad_pi；TD3: epsilon+loss_q/grad_q/actor_updates；DDPG: epsilon+loss_q/loss_pi/grad_q/grad_pi；PPO: loss_pi/loss_v/grad_pi/approx_kl/policy_entropy） |
| TD3 | 5000 | 0 | lr/epsilon(或alpha)/effective_updates/critic_updates/loss/grad 等字段逐局记录（DQN: epsilon+loss_q/grad_q；SAC: alpha+loss_q/loss_pi/grad_q/grad_pi；TD3: epsilon+loss_q/grad_q/actor_updates；DDPG: epsilon+loss_q/loss_pi/grad_q/grad_pi；PPO: loss_pi/loss_v/grad_pi/approx_kl/policy_entropy） |
| DDPG | 5000 | 0 | lr/epsilon(或alpha)/effective_updates/critic_updates/loss/grad 等字段逐局记录（DQN: epsilon+loss_q/grad_q；SAC: alpha+loss_q/loss_pi/grad_q/grad_pi；TD3: epsilon+loss_q/grad_q/actor_updates；DDPG: epsilon+loss_q/loss_pi/grad_q/grad_pi；PPO: loss_pi/loss_v/grad_pi/approx_kl/policy_entropy） |
| PPO | 5000 | 0 | lr/epsilon(或alpha)/effective_updates/critic_updates/loss/grad 等字段逐局记录（DQN: epsilon+loss_q/grad_q；SAC: alpha+loss_q/loss_pi/grad_q/grad_pi；TD3: epsilon+loss_q/grad_q/actor_updates；DDPG: epsilon+loss_q/loss_pi/grad_q/grad_pi；PPO: loss_pi/loss_v/grad_pi/approx_kl/policy_entropy） |

- 奖励恒等式：每 Episode `reward_actual == (eta_used*S_i - D_i)/80000`；逐步奖励 `r_t=-d_t/80000`，成功终止仅一次 `+eta/80000`，失败无成功终端奖励。
- Buffer 一致性：有 transition 的 Episode 中 buffer reward sum 等于 Episode 奖励；无可行 MEC 初始状态的 Episode 不伪造动作/transition，奖励仍满足恒等式。
- η 更新：每 500 完整 Episode 用本算法已结束 Episode 统计；独立从 history 重算 D_avg/SR 与 eta_updates 记录一致；无截断/平滑；SR=0 保护（如有）日志记录 warning。
- 参考奖励：`K7D_ref=0.3S+0.7(1-D/80000)`；`K8A_ref=(25000S-D)/80000`。
- 审计结论：**PASS**（PASS要求五算法均5000 Episodes且全部校验通过）。

