# K10 训练总结与十 Run 实际配置（5 DRL × 2 配置）

生成时间：2026-12-19 07:42:27；阶段：Stage 17D-P9-K10（奖励函数改进：K10-A/K10-B，基础 DQN/DDPG/SAC 6 Run + 扩展 TD3/PPO 4 Run，五算法各 5000 Episode 从 Episode 0 随机初始化，总计 50,000 Episode）。

- 完成状态：all_tasks_complete=True；十 run（5算法×2配置）全部 DONE=True；总 Episode=50000。
- 阶段时间：基础 6 Run（DQN/DDPG/SAC）完成时间 2026-12-18 23:16:05 → 2026-12-19 00:06:08；扩展 4 Run（TD3/PPO，基础 6 Run 完成后自动启动）完成时间 2026-12-19 03:05:11 → 2026-12-19 06:20:50。
- 奖励与 Replay 审计：audit_pass=True；详见 reports/K10_REWARD_CORRECTNESS_AUDIT.md。
- 历史隔离：未加载任何 K9/K8/K7 历史权重、优化器、Replay、探索状态或历史 SR 窗口；每个 run 从空目录随机初始化；未覆盖历史结果。

## 1. 十 Run 实际配置与审计（含 TD3/PPO 扩展）

| 配置 | 算法 | Seed | 目标/已完成Episode | 末Episode | alpha | beta | lambda_hist | 更新数 | 最大奖励恒等误差 | 审计 | last500 SR | last500 实际奖励 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K10-A | DQN | 42 | 5000 | 5000 | 0.1 | 0.9 | 0.0 | 86008 | 1.2212453270876722e-15 | PASS | 56.20% | 0.6868 |
| K10-A | DDPG | 42 | 5000 | 5000 | 0.1 | 0.9 | 0.0 | 86514 | 9.43689570931383e-16 | PASS | 52.00% | 0.6899 |
| K10-A | SAC | 42 | 5000 | 5000 | 0.1 | 0.9 | 0.0 | 67046 | 6.661338147750939e-16 | PASS | 39.80% | 0.6963 |
| K10-A | TD3 | 42 | 5000 | 5000 | 0.1 | 0.9 | 0.0 | 71048 | 6.106226635438361e-16 | PASS | 39.00% | 0.6774 |
| K10-A | PPO | 42 | 5000 | 5000 | 0.1 | 0.9 | 0.0 | 172 | 1.1657341758564144e-15 | PASS | 57.40% | 0.6465 |
| K10-B | DQN | 42 | 5000 | 5000 | 0.1 | 0.9 | 0.5 | 84830 | 1.3877787807814457e-15 | PASS | 52.00% | 0.6022 |
| K10-B | DDPG | 42 | 5000 | 5000 | 0.1 | 0.9 | 0.5 | 82569 | 1.3877787807814457e-15 | PASS | 53.00% | 0.5735 |
| K10-B | SAC | 42 | 5000 | 5000 | 0.1 | 0.9 | 0.5 | 72833 | 1.2212453270876722e-15 | PASS | 41.40% | 0.4752 |
| K10-B | TD3 | 42 | 5000 | 5000 | 0.1 | 0.9 | 0.5 | 71459 | 1.27675647831893e-15 | PASS | 40.20% | 0.5718 |
| K10-B | PPO | 42 | 5000 | 5000 | 0.1 | 0.9 | 0.5 | 161 | 1.1102230246251565e-15 | PASS | 48.40% | 0.5686 |

K10-A: `G_i=0.1*S_i+0.9*(1-L_i/400)` (T_i>0; T=0→0)；K10-B: `G_i=0.1*S_i+0.9*(1-L_i/B_i)`, `B_i=200*(1+H_i)`；逐步奖励 `r_lat=-0.9*Δc`；终止奖励 `+0.9+0.1S`（T>0 一次）；失败无抵消/退款；无裁剪 [0,1]。

环境/状态/超参数：159维状态（含 reward.sr_base=H_raw 未截断）；10 MEC 节点；冻结预测器与五专家；env500.json d_max_ms=400.0、max_steps=200、UAV能量360000J；seed=42 同一任务集与轮次顺序；DQN/DDPG/SAC 网络/Replay/batch/lr schedule/探索/warmup/target/更新频率/SAC alpha/DDPG noise 与已验证 K9-A 配置一致；扩展 TD3/PPO 复用 K8-C/K9 已验证网络/更新/PPO rollout 设置（PPO rollout=2048, minibatch=128, epochs=4, clip=0.2, entropy=0.001, target_kl=0.02, gae_lambda=0.99；TD3 policy_delay=2, tau=0.005, target_sync_steps=200；两者 lr 3e-4→1e-4）且奖励/状态/环境/任务/seed 与基础 3 算法完全一致（详见 each run effective_config.json）。

## 2. 训练吞吐与产物

- 基础阶段 2026-12-18 20:48:21 北京时间启动：GPU0 K10-A/B-DQN、GPU1 K10-A/B-DDPG、GPU2 K10-A/B-SAC（每卡2进程，全局6）；基础 6 Run 全部完成后按用户指令自动启动扩展 TD3/PPO 4 Run（三卡并行：GPU0 K10-A-TD3 + K10-B-TD3，GPU1 K10-A-PPO，GPU2 K10-B-PPO；每 run 5000 Episode 从零随机初始化，不加载基础阶段权重/Replay/优化器）。
- 分析审计：74.5 s；逐局 CSV 50000 行；M100 源数据 K10 10×4901 + K9 6×4901 行；完整原始逐局日志保留于 `/data/citynav_mec/runs/p9_k/k10/{K10-A,K10-B}/D_{dqn,ddpg,sac,td3,ppo}/history.jsonl`，并压缩副本 `K10-A/{dqn,ddpg,sac,td3,ppo}/history.jsonl.gz`、`K10-B/{dqn,ddpg,sac,td3,ppo}/history.jsonl.gz`；checkpoint 保留服务器并记录 SHA256 于 manifests/K10_CHECKPOINT_MANIFEST.json。
- 每个 run 保留 last.pt、prev.pt、stage_500..5000.pt、checkpoints/milestone_1000..5000.pt、stage_stats_ep1000..5000.json、final_buffer_audit.json、training_summary.json、effective_config.json、training_state.json、DONE。

## 3. 关键结果（全部明细见 CSV/报告）

| 实验 | 算法 | last500 SR | last500 实际奖励 | last500 成功单步时延 ms | last500 成功累积D ms | last500 R_ref_9A | last500 R_ref_9C |
|---|---|---|---|---|---|---|---|
| K10-A | DQN | 56.20% | 0.6868 | 116.5 | 5393.4 | 0.4474 | 0.3983 |
| K10-A | DDPG | 52.00% | 0.6899 | 114.9 | 5290.9 | 0.4154 | 0.3706 |
| K10-A | SAC | 39.80% | 0.6963 | 104.5 | 3940.1 | 0.3252 | 0.2940 |
| K10-A | TD3 | 39.00% | 0.6774 | 114.5 | 3756.6 | 0.3118 | 0.2783 |
| K10-A | PPO | 57.40% | 0.6465 | 132.1 | 6406.0 | 0.4413 | 0.3844 |
| K10-B | DQN | 52.00% | 0.6022 | 115.8 | 5300.5 | 0.4146 | 0.3694 |
| K10-B | DDPG | 53.00% | 0.5735 | 126.0 | 5477.4 | 0.4131 | 0.3630 |
| K10-B | SAC | 41.40% | 0.4752 | 142.7 | 5870.4 | 0.3106 | 0.2663 |
| K10-B | TD3 | 40.20% | 0.5718 | 113.5 | 3983.5 | 0.3222 | 0.2880 |
| K10-B | PPO | 48.40% | 0.5686 | 121.6 | 5256.0 | 0.3810 | 0.3369 |

## 4. 链接（最终阶段固定到下文的 content commit / report commit）

- 最终报告：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/reports/K10_FINAL_REPORT.md
- 全部图（PNG≥300dpi+PDF+源CSV）：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/plots
- CSV/源数据：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/data
- Manifest：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/d409e9153f0454c93ba4ffed913876dc3f2c88e2/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/manifests

