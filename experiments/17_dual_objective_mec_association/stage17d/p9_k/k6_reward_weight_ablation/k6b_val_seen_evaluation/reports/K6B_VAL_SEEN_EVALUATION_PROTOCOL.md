# K6-B Dev-300 / Val-Seen 闭环评测协议

日期：2026-12-14。适用于五种 DRL 算法（DQN、SAC、PPO、TD3、DDPG）和三种
固定策略（min_latency、max_quality、weighted05）。

## 1. 环境与策略

- 环境：`kc.K2Env` + `env500.json`（500 m 覆盖）+ `stage14r` 五专家池 +
  stage14-retrain 归一化 + `state_e2e_from_pool=True`；extra_uav_ms=0.00365。
- 状态：159 维 `build_state(..., "pred")`，预测器 J1A_M/J1BC_M 冻结。
- 确定性：DQN greedy；SAC/PPO/TD3/DDPG 使用 `act_p9 explore=False` 确定
  动作；无探索噪声、无参数/优化器/Replay 更新。
- 固定策略规则（与 P9-G `eval_p9g_revised.py` 相同）：
  - `min_latency`：可行节点中 `d_coll_ms` 最小；
  - `max_quality`：可行节点中 `pool.quality[model_type]` 最大，平局取
    `d_coll_ms` 最小；
  - `weighted05`：可行节点内 min-max 归一化，`0.5·q_norm + 0.5·(1−d_norm)`
    最大。
- 任务：Dev-300 `dev300_manifest.json`（SHA `a1477d25…c1e239`，300 条，
  排除 train1000/Val-Seen/K4-A/K4-B）；Val-Seen 为
  `06_closed_loop_success_rate/results/seed42/manifest.json` 的 2498 条
  `split=val_seen`（SHA `2da37816…123446`），保持 manifest 原始顺序。

## 2. 双片区

沿用 P9-G 的确定性交错两分片：`tasks[shard::2]`。
Dev-300 每片 150 条，Val-Seen 每片 1249 条；两片覆盖全部任务、无重复。
合并按 `episode_id` 去重并按原始 manifest 顺序重排；校验：
总数=2498、唯一=2498、重复=0、缺失=0，平均指标在完整 2498 条上重新计算，
不对两片平均值做简单平均。

## 3. 历史 SR 状态与 K6-B 平均奖励

159 维状态的第 129 维包含历史 SR（`reward.sr_base`），策略输入依赖它；
并行分片无法维护一致的跨分片顺序状态。因此统一协议为：

1. **策略状态上下文**：所有方法、所有任务的 `sr_base` 固定为共同先验
   0.5（不继承任何 Run 的训练历史窗口，避免不公平初始条件）；同一协议
   对 DRL 与固定策略一致，且对分片不变。
2. **K6-B 平均奖励（离线顺序重算）**：合并完整任务并按原始顺序遍历，
   维护最近 100 个已完成任务的 SR 窗口 + Beta 先验（均值 0.5、权重 20），
   `SR_est=clip((sum+10)/(len+20),0.2,1.0)`；对每条任务计算
   `G=0.1·S+0.9·(1−D/(80000·SR_est))`，之后把该任务成功标志写入窗口。
   所有方法与固定策略使用相同初始化（空窗口）与相同任务顺序。
3. **Fixed Reference Reward（辅助）**：`0.1S+0.9(1−D/80000)`，与顺序
   无关，用于跨权重/辅助分析。主要平均奖励仍为 K6-B 顺序奖励。
4. `SR 加权平均累积 E2E = 平均累积 E2E / SR`（SR 为 0–1 小数；SR=0 记
   N/A；全任务平均 E2E 包含失败任务）。

Dev-300 checkpoint 选择使用同一协议（300 条按 dev manifest 顺序）。

## 4. Checkpoint 选择规则（预注册）

候选：Episode 1000、2000、3000、4000、4500、5000（每种算法 6 个）。
统一按 Dev-300 的 K6-B 平均奖励选：先取平均奖励最高者；若候选与最高值
相差 < 0.005，则依次比较 SR 加权平均累积 E2E 更低、SR 更高、episode 更小。
不得使用 Val-Seen 反向选择。
