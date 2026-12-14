# P9-K7 代码审计

日期：2026-12-14。审计对象：K7 训练入口、奖励类、状态构建、调度与评测入口。

## 1. 环境与依赖

- 训练入口：`scripts/train_p9k7.py`，以 K6 的 `train_p9k6.py` 为基线，
  仅替换奖励类与奖励日志字段；算法更新仍调用 `updates_p9.py` 的
  `dqn_update_p9` / `sac_update_p9`。
- 环境：`kc.K2Env` + `Pool("stage14r")` + `env500.json`，
  1000 个训练任务、4 轮 order（5000 Episode），Seed=42。
- 预测器：J1A_M `a924ca37…8cffe`，J1BC_M `2da1286a…670bf6`，与 K6 一致。
- 任务 SHA：`651d9eabb519…d4af`；order SHA：`83701280e8fe…1a41d`，
  与 K6 effective_config 完全一致。
- 额外 UAV 感知开销：0.00365 ms / 5.475e-5 J，与 K6 相同。

## 2. 状态

`build_state(..., mode="pred")`：129 维基础状态 + 20 动作概率 + 4 一致率
+ 1 分歧 + 5 专家质量先验 = 159。K7 不加载 CondNet，不追加 5 维适用性。
注意 129 维基础状态本身含 `reward.sr_base`（历史成功率的 Beta 平滑）；
这是 K2/K6 既有定义，K7 原样保留，用于状态与日志。三个 K7 奖励类的数值
均不依赖该值（单元测试覆盖）。

## 3. 奖励类

`scripts/rewards_k7.py` 独立实现 `FixedScaleReward`、`SuccessTerminalReward`、
`SuccessGatedReward`，共享仅用于状态/日志的 `_Base` SR 跟踪器。K5/K6 原有
`kc.SRWeightedReward` 未被修改，K6-B 仍作为历史对照。

训练日志新增：`reward_mechanism`、`ref_reward`（0.1S+0.9(1−D/80000)）、
`sr_ref_reward`（0.1S+0.9(1−D/(80000·SR_est))）、
`success_sub_reward`、`delay_sub_reward`、`delay_budget_reward`。
`reward` 始终是该 Run 真实训练奖励。

## 4. 初始化与 checkpoint

- `make_agents_p9` 新建 Policy/Critic/Target/Optimizer；Replay 为空；
  SAC `log_alpha` 初始化为 3e-4；Episode=1，global_step=0。
- 每 100 Episode 原子式写入 `last.pt`（torch.save 到同目录临时路径由
  torch 自身覆盖；本实现沿用 K6 的直接写入，异常窗口与 K6 相同），
  每 500 Episode 复制 `stage_*.pt`；checkpoint 含 policy、optimizer、
  replay、RNG、perm/ptr、mu、reward.hist、mechanism、config、predictor SHA。
- `--resume` 仅允许同 Run、同机制、同状态模式、同预测器 SHA；检查
  `reward_mechanism` 与 `p9k.mechanism`。恢复后 history 由 episode 续写，
  queue 不会对已完成 Episode 重复启动。

## 5. 确定性评测

K6 诊断与 K7 最终评测调用 `act_p9(..., explore=False)`：DQN 为 masked
argmax；SAC 为现有离散 SAC actor 的确定性动作（`act_policy` explore=False）。
评测期间不调用任何 update、不写 replay、不更新 optimizer/mu。历史 SR 状态
上下文按被评测 checkpoint 之前最近 100 个训练 Episode 固定，评测结果不回写。

## 6. 已知差异与限制

- K7-A/B/C 是三个不同目标，不只是“权重不同”；B/C 改变了失败终止项。
- K7-C 只有终端奖励，训练前 1000 Episode 的 MA100 Reward 会长期为 0，
  直到出现成功样本；这是预期行为，不是日志错误。
- 关闭了 SR≥50% 约束（mu_eta=0），未使用拉格朗日乘子。
- OSR/SPL/nDTW 在现有闭环评测器中无可用的最优路径/参考轨迹接口，
  诊断报告不输出这三项，仅输出 SR、NE、步数、时延与失败原因。
