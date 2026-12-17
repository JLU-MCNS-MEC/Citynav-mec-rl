# K8-A 五算法扩展说明（DDPG / PPO 接入）

生成时间：2026-12-17（北京时间 UTC+8）。依据用户后续指令，K8-A 算法范围由原任务书三项（DQN/SAC/TD3）扩展为五种 DRL：DQN、SAC、TD3、DDPG、PPO；并按用户更新指令**取消 Dev-300 checkpoint 测试与正式 Val-Seen/Val-Unseen 闭环评测**，仅保留 5000 Episodes 训练与奖励/SR/累积时延三张 M100 汇总图。

## 1. 扩展实现（保持 K8-A 奖励/η 规则不变）

- **DDPG**：复用 K7-D/P9 的 DDPG 网络与 `base.update_offpolicy("ddpg", ...)`；状态 159 维、预测器/专家、部署、成功判定、网络/优化器/lr schedule/探索（epsilon）/gamma=1/任务顺序/seed=42 与 K7-D 完全一致；经验回放使用 `K8AReplay`（保存 raw `delay_ms`、`succ_term`、`eta_collected`、`r_collected`，采样时按当前 η 重算 `r_train=-delay_ms/80000+eta_current*succ_term/80000`）。每局逐步奖励 `-d_t/80000`，成功终止一次性 `+η/80000`，失败 +0。
- **PPO**：复用 P9 `ActorCritic17` 与 `ppo_update_p9`，`ppo_rollout=2048`，PPO 配置（minibatch=128、entropy=0.001、target_kl=0.02、gae_lambda=0.99）与 K7-D 一致；新增 `K8APpoBuffer`（`scripts/k8a_common.py`）保存 raw `delay_ms`、`succ_term=done&success`、`done`、`logp/value`、`eta_collected`、`r_collected`；在每次 rollout 更新时按其属性 `rows` 用**当前 η**重算 `r=-delay_ms/80000+eta_current*succ_term/80000`（仅成功终端行受 η 变化影响；非终止行 succ_term 恒为 0），然后交给 `ppo_update_p9` 计算 GAE/更新；每 500 Episodes η 更新后同步 `ppo_buf.set_eta(new_eta)`。ep5000 后若缓冲区非空执行最终 residual PPO 更新并保存 checkpoint。
- **η 更新（五算法相同）**：初值 25000 ms；每 500 完整 Episodes 用本算法已结束 500 局块的 `D_avg,k/SR_k` 更新；SR=0 保持原 η 并记录 warning；无裁剪/平滑；ep5000 计算并记录终态 η 估计但回改训练奖励；各算法独立。
- **日志与审计**：五算法均记录 episode、task_id、success、D、steps、service_count、mean_step_latency_ms、eta_used、实际奖励、成功终端奖励、时延惩罚和、reward_identity_diff、failure、历史 SR、expert_selection、latency_regret、lr/epsilon 或 alpha/更新指标等；`k8a_analysis.py` 已扩展至五算法并生成统计、η 历史、Shapley 分解、快速失败与正确性审计。

## 2. 真实环境 smoke 验证（独立临时目录，非正式结果）

- DDPG：2 Episodes（smoke 参数 `eta-update-every=2, warmup=20, batch=16, save-every=1`），effective_updates 25→48，`max|reward_identity_diff|=1.11e-16`，`buffer_reward_matches_log=True`；SR=0 测试分支保留 η=25000 并告警。
- PPO：2 Episodes（`ppo-rollout=20` smoke 参数），effective_updates 5→10（另有 ep2 后 final residual update），`max|reward_identity_diff|=2.78e-17`，`buffer_reward_matches_log=True`，残差更新写入 `final_residual_update.json`。
- 单元测试 `tests/test_k8a_five_algos.py` 覆盖 `K8APpoBuffer` 终端成功一次性 bonus、η 改变仅影响成功终端行、非终止 succ_term 拒绝、原始数组审计与状态保存/恢复。

## 3. 正式五算法训练与并行 GPU 资源

- 全部五算法从随机初始化训练 5000 Episodes（seed=42，无历史权重 warm-start；支持从各自 checkpoint 断点恢复）。
- GPU 分配：GPU0 DQN；GPU1 SAC + DDPG；GPU2 TD3 + PPO（三卡并行、两张卡双算法并行以充分利用空闲显存；其他用户进程未触碰）。
- 已按用户指示停止原 `k8a_queue`（Dev-300/Val 队列）、旧 `k8a_watchdog` 与旧 `k8a_stage_daemon`，杜绝自动评测；训练保持运行。
