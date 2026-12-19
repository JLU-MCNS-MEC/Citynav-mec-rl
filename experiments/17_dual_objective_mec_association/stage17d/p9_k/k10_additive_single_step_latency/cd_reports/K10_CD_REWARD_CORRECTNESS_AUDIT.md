# K10-C / K10-D 奖励正确性审计（最终）

生成时间：2026-12-19 15:18:12。

基础：30000/30000 Episode（K10-C/D 6 Run × 5000 = 30,000）；扩展：10000/10000 Episode（K10-C TD3/SAC 2 Run × 5000 = 10,000）；新增合计 8 Run/40,000；历史 K10-A/B 10 Run = 50,000；累计 K10-A/B/C/D 18 Run = 90,000（基础累计16 Run/80,000 + 扩展2 Run/10,000）；all_tasks_complete=True；base_audit_pass=True；extension_audit_pass=True；audit_pass=True。

## 1. 逐局审计（K10-C/D 6 Run）

| 配置 | 算法 | 局数 | 连续 | 字段完整 | 最大奖励恒等误差 | 最大步和误差 | 历史SR无泄漏bad | 零服务规则bad | Buffer不一致 | 审计 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| K10-C | DQN | 5000 | True | True | 7.216e-16 | 2.220e-16 | 0 | 0 | 0 | PASS |
| K10-C | PPO | 5000 | True | True | 7.772e-16 | 2.220e-16 | 0 | 0 | 0 | PASS |
| K10-C | DDPG | 5000 | True | True | 1.499e-15 | 2.220e-16 | 0 | 0 | 0 | PASS |
| K10-D | DQN | 5000 | True | True | 7.216e-16 | 2.220e-16 | 0 | 0 | 0 | PASS |
| K10-D | PPO | 5000 | True | True | 8.882e-16 | 2.220e-16 | 0 | 0 | 0 | PASS |
| K10-D | DDPG | 5000 | True | True | 8.327e-16 | 2.220e-16 | 0 | 0 | 0 | PASS |

### 1b. K10-C 扩展 TD3/SAC 逐局审计

| 配置 | 算法 | 局数 | 连续 | 字段完整 | 最大奖励恒等误差 | 最大步和误差 | 历史SR无泄漏bad | 零服务规则bad | Buffer不一致 | 审计 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| K10-C | TD3 | 5000 | True | True | 7.216e-16 | 2.220e-16 | 0 | 0 | 0 | PASS |
| K10-C | SAC | 5000 | True | True | 7.772e-16 | 2.220e-16 | 0 | 0 | 0 | PASS |

## 2. Checkpoint / Replay / PPO Rollout 审计

| 配置 | 算法 | last.pt字节 | episode | k10_cd/config/alpha_beta/lambda | hist_sr窗口一致 | Buffer行数 | Buffer审计 | 文件齐全 | 通过 |
|---|---|---:|---:|---|---|---:|---|---|---|
| K10-C | DQN | 96104061 | 5000 | True/True/True/True | True | 50000 (logged_trans=-) | True | True | PASS |
| K10-C | PPO | 1346103 | 5000 | True/True/True/True | True | 0 (logged_trans=356446) | True | True | PASS |
| K10-C | DDPG | 98368599 | 5000 | True/True/True/True | True | 50000 (logged_trans=-) | True | True | PASS |
| K10-D | DQN | 96094141 | 5000 | True/True/True/True | True | 50000 (logged_trans=-) | True | True | PASS |
| K10-D | PPO | 1346103 | 5000 | True/True/True/True | True | 0 (logged_trans=356361) | True | True | PASS |
| K10-D | DDPG | 98409431 | 5000 | True/True/True/True | True | 50000 (logged_trans=-) | True | True | PASS |

## 3. 口径检查

- 环境/状态/任务/超参数严格沿用 K10-A（159 维状态、10 MEC 节点、500m 覆盖、env500 d_max_ms=400、UAV能量、冻结预测器与五专家、task/order SHA、seed=42）；DQN/PPO/DDPG 网络/学习率调度/探索/Replay/batch/PPO rollout 配置与 K10-A 相同（smoke effective_config diff 仅 episodes=1 与奖励权重差异）。
- K10-C: `G_i=0.2*S_i+0.8*(1-L_i/400)`，逐步 `r_lat=-0.8*(c_t-c_{t-1})`，终止(T>0) `+0.8+0.2*S_i`；K10-D: `G_i=0.3*S_i+0.7*(1-L_i/400)`，逐步 `r_lat=-0.7*(c_t-c_{t-1})`，终止(T>0) `+0.7+0.3*S_i`；λ_hist=0，分母固定400ms，无成功门控/失败退款/裁剪/辅助奖励。
- T_i=0 失败：L_i=null、G_i=0，不除零、不虚构服务；参与 SR/均值奖励，排除成功单步统计。
- 实际训练奖励=日志=Replay/PPO rollout；参考奖励 R_ref_10A/10C/10D/9A/9C 仅离线计算，不进入训练/Replay。
- PPO 在每个 rollout 更新后清空 rollout buffer；最终 last.pt 的 ppo_buf 可能为 0 行（最终残余更新后清空）。审计因此同时核对：若 checkpoint 含行则逐行核查恒等/终止补偿/零服务；并汇总 5000 局日志的 n_learning_transitions>0、逐局 buffer_reward_matches_log 全部一致、final_buffer_audit.json pass；单元测试与真实环境 smoke 另行验证 PPO rollout 逐行审计。
- 历史 SR 仅作状态特征 `reward.sr_base=H_raw`（窗口100，Beta先验权重20，初始0.5，每任务结束更新，每 Run 独立），逐行无泄漏核对 0 错误；不参与奖励分母。
- K10-D 与 K9-A 0.3/0.7 名义权重对照：成功任务奖励相同；K10-D 失败任务保留 `0.7*(1-L/400)` 时延奖励，K9-A 失败任务奖励严格0（成功门控/失败退款）。

- 结论：基础 K10-C/D 6 Run 审计 PASS；扩展 K10-C TD3/SAC 2 Run 审计 PASS；总体 PASS。
