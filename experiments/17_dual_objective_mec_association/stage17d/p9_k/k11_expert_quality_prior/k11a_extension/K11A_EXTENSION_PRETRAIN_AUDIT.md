# K11-A Extension Pretrain & Reuse Audit

**实验**：Stage17D-P9-K11-A Extension — Five-DRL Completion and Reward-Aligned Greedy Association Evaluation  
**审计时间**：2026-12-20 08:28:22 CST；**Git 分支/HEAD**：`exp/citynav-mec-fixed50m-topdown` / `01d5433d453d0c4cf2c0714cac6efdffa3990b12`  
**审计脚本**：`k11a_extension/scripts/ext_audit_pretrain.py`；结果文件：`data/k11a_ext_pretrain_audit.json`。  
**总体结果**：PASS（20/20 项检查全部通过，errors=[]）。

## 1. K11-A 159维状态空间核查
- 状态维度 159 = base154 + q_SR(5)。Layout 核查 `expert_closed_loop_sr_5` 位于索引 [154:159]（dim=5）；`assemble_state_k11` 输出 [0:154] 与 base154 逐元素完全一致，[154:159] 与冻结 q_SR 逐元素相等；K10-A 与 K11-A 仅在 [154:159] 不同（K10-A 为 Macro-F1），K11-A 中不包含 Macro-F1 五维。
- 冻结专家闭环 SR 先验读取自 `K7D_EXPERT_SR_PRIOR.json`（SHA256 `a6e3f1ec39b6d79d6c11c410dfc07f9c1ba3b3eac8ec6a86f674cc353228f914`，`frozen=true`, `no_val_seen_or_val_unseen_used=true`），专家顺序 `small, medium, ts, tm, large`；原始数值（未手工录入）：{'small': 0.46333334, 'medium': 0.31666666, 'ts': 0.60333335, 'tm': 0.5, 'large': 0.55333334}；成功计数核查 139/300、95/300、181/300、150/300、166/300 全部一致。质量表为静态冻结常数，不随当前 DRL 任务成功与否改变，不使用 Val-Seen/Test-Unseen 结果，不读取未来成功信息。
- 冻结预测器 SHA256 一致：J1A_M `a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe`；J1BC_M `2da1286a09a91d38ff1813bcbc4dfa7f8fa9a604321575553f1aa387d8670bf6`。冻结专家池 5 个 checkpoint SHA256 全部与历史 K11-A 一致（small `7c683276568610e8beb1119655ce368d95ba888ac4e6d6707e3df07f2a214c7b`，medium `ed025abc40ebc56f8a35fa182073373fc4feed7143c3072da680bd54a4e9c2a9`，ts `92f7e9caf135ee8c2a5cc19b219b19ec3e619730abb3a764b85dde88eb37e938`，tm `2adda2fd88f3eb4c79d27acc7ae2c5410be4a6bbf2bf26d1f8c5446f3b292fe9`，large `3296183d2426ba16a6d037fd69e17c3b06190140ceb54ebd8507d80805a38d0b`）。
- 变量区分：专家独立闭环 SR（状态特征与 RAGA Q_m）≠ DRL 历史任务 SR（`reward.sr_base`，索引 128）≠ 当前任务成功标志（只用于 K10-A 最终奖励/指标）。

## 2. K10-A 原始奖励一致性
- K11-A Extension 训练/评估/RAGA 均调用未修改的 `K10Reward("K10-A", alpha=0.1, beta=0.9, lambda_hist=0.0, d_ref=400ms, gamma=1)` 与 `ref_k10a`；`make_k11_reward()` 参数与 K10-A 完全一致。
- 确定性轨迹恒等式测试（成功/失败/零服务/单步）验证：`sum(step_rewards) = actual_episode_reward`，`G_i = 0.1*S_i + 0.9*(1 - L_i/400)`，`L_i = D_i/T_i`；零服务边界 `T=0 failure -> G=0` 严格成立，最大误差 `1.11e-16`。无成功门控/失败惩罚/零服务奖励/历史 SR 分母/奖励裁剪/额外导航奖励等新增项。

## 3. 历史 K11-A 三算法复用核查（不重新训练）
- 训练日志：K11-A DQN/DDPG/PPO 原始 `history.jsonl` 各 5000 行连续 Episode 1..5000；全部 `state_dim=159`，每行 `expert_quality_vector` 与冻结 q_SR 一致，`success_single_step_latency_ms` 仅在成功任务非 null（失败为 null），最大奖励恒等误差 <1e-8，必需日志字段齐全。
- Dev-300：每算法 9 个候选 checkpoint（1000..5000）×300 条 journal 独立审计全部 PASS；C1（Dev-300 K10-A 平均奖励最大）均选中 Episode 5000，checkpoint SHA256 与 selection JSON 一致。
- Val-Seen 2498 条：DQN/DDPG/PPO journal 独立审计全部 PASS 且与任务清单/checkpoint SHA 一致，指标与历史正式结果一致：
  - DQN：avg_reward 0.690177, SR 51.64%, 成功单步时延 113.92 ms, 成功累积 5.506 s
  - DDPG：avg_reward 0.700394, SR 51.40%, 成功单步时延 111.19 ms, 成功累积 5.339 s
  - PPO：avg_reward 0.682687, SR 54.00%, 成功单步时延 119.35 ms, 成功累积 6.054 s
- 历史结果文件保持只读，未修改或覆盖；直接复用于本次五算法对比、配对与 Pareto 分析。K10-A 五算法历史结果与 K11-D 11 个 alpha 结果同样以原始 journal 只读复用。

## 4. SAC / TD3 配置与初始化
- K10-A SAC 与 TD3 的 effective_config 配置字典（网络 hidden=256、batch=128、warmup=2000、replay_cap=50000、lr_actor=3e-4 线性衰减至 1e-4 over 4000、tau=0.005、target_sync_steps=200、update_every=4；SAC alpha_init=3e-4 α∈[1e-5,1e-3], sac_eta=0.5, auto_alpha；TD3 policy_delay=2）与 Extension 训练配置逐键比对一致（除 K11 专属元数据字段与输出目录）。
- 训练协议：K11-A 159维状态（q_SR 替换 Macro-F1）、K10-A 奖励、每任务调度与 1000 train tasks/4 round orders 一致、seed=42、从 Episode 0 随机初始化；训练脚本 `load_ckpt` 强制 `k11a_extension=True` 且同 variant/algorithm/dim，禁止加载任何历史 K10-A/K11 权重或 Replay Buffer；fresh run 拒绝非空输出目录。
- RAGA 单元测试 10/10 PASS（见 `RAGA_IMPLEMENTATION_AUDIT.md`），包含解析阈值 ΔD=8.888...ms 验证与 RAGA vs Weighted01 同状态反事实差异测试。
