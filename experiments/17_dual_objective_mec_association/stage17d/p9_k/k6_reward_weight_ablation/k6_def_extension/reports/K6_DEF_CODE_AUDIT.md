# P9-K6 拓展代码审计

日期：2026-12-14。

## 1. 奖励函数（未修改）

实际训练入口 `k6_reward_weight_ablation/scripts/train_p9k6.py` 调用
`p9_k/scripts/k_common.py` 的 `SRWeightedReward`：

- `begin_episode`：`sr_base=(sum(hist)+0.5×20)/(len(hist)+20)`，
  `sr_est=clip(sr_base,0.2,1.0)`，`scale=80000×sr_est`，Episode 内固定。
- `step(d_new,done,success)`：`F(d)=b(1−d/scale)`；
  `r_lat=F(D_t)−F(D_{t−1})`；终止 `+b+a·S`；返回
  `(r_lat+term, r_lat, a·S, term)`。逐步和严格等于
  `aS+b(1−D/(80000·SR_est))`。
- `end_episode(success)` 在 Episode 结束后写入最近 100 窗口。
- 每 Run 独立初始化 `hist`；`mu_eta=0` 时 mu 恒为 0，无 SR≥50% 约束。
- 单元测试 `k6_def_extension/tests/test_k6_def_rewards.py` 覆盖 0.30/0.40/
  0.50 三组权重、SR 截断 [0.2,1.0]、先验权重 20、窗口更新、逐步求和
  恒等式、Episode 内固定与终止处理，全部通过。

## 2. 状态与环境

- 状态：`kc.build_state(..., mode="pred")` 159 维 = 129 基础 + 20 动作概率
  + 4 一致率 + 1 分歧 + 5 质量先验；不加载 CondNet，无 164 维特征。
- 环境：`kc.K2Env` + `env500.json` + `stage14r` 专家池 +
  normalization_statistics_stage14_retrain；extra_uav_ms=0.00365。
- 当前文件 SHA 与 K6 effective_config 完全一致：
  small `7c683276…`、medium `ed025abc…`、ts `92f7e9ca…`、tm `2adda2fd…`、
  large `3296183d…`；J1A_M `a924ca37…`、J1BC_M `2da1286a…`。
- 任务/顺序：train1000 `651d9eab…`、round_orders `83701280…`，与 K6 相同。

## 3. 算法与初始化

- 五个算法均由 `make_agents_p9` 新建网络/优化器；TD3/DDPG/PPO 超参数与
  K5 effective_config 逐项一致（warmup 2000、batch 128、gamma 1.0、
  replay 50000、target_sync 200、update_every 4、lr 调度 3e-4→1e-4 over
  4000 episodes；PPO rollout 2048、minibatch 128、entropy 0.001、
  target_kl 0.02、gae_lambda 0.99）。
- DQN 使用 N-step(5) replay；SAC 自动温度 3e-4 (1e-5–1e-3, eta 0.5)；
  TD3/DDPG 使用 `base.update_offpolicy`；PPO 使用 `ppo_update_p9` 与
  `PPOBuffer`，5000 Episode 末尾 `--no-final-residual` 默认 False，会做
  最终残余 rollout 更新。
- 新 Run 均从 Episode 1 开始（Episode 0 随机初始化），不加载 K1/K2/K5/K6
  权重或 Replay；`--resume` 仅用于本 Run 断点恢复（同状态模式/权重/mu/
  预测器 SHA 校验）。
- checkpoint：每 100 Episode 保存 `last.pt`（完整 policy/optimizer/replay/
  PPO rows/RNG/任务顺序/历史SR），每 500 复制 `stage_*.pt`；沿用 K6 保存
  协议。

## 4. Smoke 结果

六个 2-Episode Smoke 均正常 `DONE`，state_dim=159，reward 恒等式
`reward=r_lat_sum+terminal_reward` 全部零误差，D/E/F 权重正确写入
effective_config；TD3/DDPG/PPO 均执行了参数更新（loss 字段有限）。
PPO Smoke 使用 `--ppo-rollout 64` 触发更新路径。

## 5. 评测器与协议

`k6b_val_seen_evaluation/scripts/k6b_eval.py`：五算法 159 维冻结策略
（DQN greedy，SAC/PPO/TD3/DDPG 使用确定动作，`explore=False`），固定状态
历史SR 通道为共同先验 0.5；三种固定策略使用同一 K2Env 与 `candidate_table`。
双片区为历史 P9-G 的 `tasks[shard::2]` 交错切分；合并后 2498 唯一任务。
K6-B 平均奖励按原始任务顺序离线顺序计算（见评测协议文档）。CPU Smoke：
fixed_weighted05 与 DQN 各完成 1 条任务，字段完整。
