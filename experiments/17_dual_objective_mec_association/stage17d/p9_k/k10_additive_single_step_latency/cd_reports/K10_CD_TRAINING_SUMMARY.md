# K10-C / K10-D 训练总结（基础6 Run 30,000 + K10-C扩展 TD3/SAC 2 Run 10,000 = 新增8 Run/40,000 Episode）

生成时间：2026-12-19 15:19:52。
- 本次新增：基础 K10-C/K10-D × DQN/PPO/DDPG = **6 Run × 5000 = 30,000 Episode**；用户追加 K10-C × TD3/SAC 扩展 = **2 Run × 5000 = 10,000 Episode**；新增合计 **8 Run/40,000 Episode**（全部从 Episode 0 随机初始化，独立训练，seed=42）。
- 历史 K10-A/B：**10 Run × 5000 = 50,000 Episode**；累计 K10-A/B/C/D：**18 Run × 5000 = 90,000 Episode**（基础累计16 Run/80,000 + 扩展2 Run/10,000）。

## 1. 八 Run 配置与真实审计（基础6 + 扩展2）

| 配置 | 算法 | Seed | 已完成Episode | 审计 | alpha | beta | lambda_hist | D_ref | gamma | 最大奖励恒等误差 | 零服务数 | DONE时间 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K10-C | DQN | 42 | 5000 | PASS | 0.2 | 0.8 | 0.0 | 400.0 | 1.0 | 7.22e-16 | 0 | 2026-12-19 11:09:10 |
| K10-C | PPO | 42 | 5000 | PASS | 0.2 | 0.8 | 0.0 | 400.0 | 1.0 | 7.77e-16 | 0 | 2026-12-19 10:52:52 |
| K10-C | DDPG | 42 | 5000 | PASS | 0.2 | 0.8 | 0.0 | 400.0 | 1.0 | 1.50e-15 | 0 | 2026-12-19 10:44:16 |
| K10-D | DQN | 42 | 5000 | PASS | 0.3 | 0.7 | 0.0 | 400.0 | 1.0 | 7.22e-16 | 0 | 2026-12-19 11:16:38 |
| K10-D | PPO | 42 | 5000 | PASS | 0.3 | 0.7 | 0.0 | 400.0 | 1.0 | 8.88e-16 | 0 | 2026-12-19 14:35:01 |
| K10-D | DDPG | 42 | 5000 | PASS | 0.3 | 0.7 | 0.0 | 400.0 | 1.0 | 8.33e-16 | 0 | 2026-12-19 14:26:05 |
| K10-C | TD3（扩展） | 42 | 5000 | PASS | 0.2 | 0.8 | 0.0 | 400.0 | 1.0 | 7.22e-16 | 0 | 2026-12-19 15:17:42 |
| K10-C | SAC（扩展） | 42 | 5000 | PASS | 0.2 | 0.8 | 0.0 | 400.0 | 1.0 | 7.77e-16 | 0 | 2026-12-19 14:29:40 |

## 2. 与 K10-A 一致的有效配置
- 159维状态（含历史SR特征 reward.sr_base=H_raw）；10 MEC候选节点；500m覆盖；env500 d_max_ms=400ms、max_steps=200、UAV能量360000J；同一冻结预测器与五专家；同一训练任务集与轮次顺序（tasks/orders SHA256 与 K10-A 相同）；seed=42；schedule=4000。
- DQN/DDPG/PPO 网络结构、优化器、学习率调度、探索/噪声、Replay/PPO rollout、batch/minibatch、GAE/clip/entropy、warmup、target sync 等超参数严格与 K10-A 对应算法一致（详见各run effective_config.json 与 K10_CD_EFFECTIVE_CONFIG_MATRIX.md）。
- 历史SR仅作为状态特征：window=100, prior_mean=0.5, prior_weight=20, 初始0.5, 每任务结束更新，当前任务期间固定，各Run独立；λ_hist=0，不参与奖励分母。
- 未加载 K10-A/B/K9/K8/K7 历史权重/优化器/Replay/探索/学习率/历史SR窗口；checkpoint 拒绝非 K10-CD 恢复。
- 数据/产物：逐局 history.jsonl 30,000 行（每 Run 5000，连续无重复/缺失）；每100局保存 last.pt，每500局 stage_500..5000.pt，每1000局 milestone_1000..5000.pt 与 stage_stats_ep1000..5000.json，结束保存 final_buffer_audit.json、training_summary.json、effective_config.json、training_state.json、DONE；checkpoint 本地保留并记录路径/SHA256于 cd_manifests/K10_CD_CHECKPOINT_MANIFEST.json。
- 审计：基础 K10-C/D 6/6 Run audit_pass=True；扩展 K10-C TD3/SAC 2/2 Run audit_pass=True；详见 cd_reports/K10_CD_REWARD_CORRECTNESS_AUDIT.md 与 cd_reports/K10_C_EXT_TD3_SAC_REPORT.md。

