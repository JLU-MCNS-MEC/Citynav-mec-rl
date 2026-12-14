# P9-K6 代码与口径审计

## 奖励实现
- 使用 `k_common.SRWeightedReward`：`F(D)=b(1−D/(80000·SR_est))`；
  非终止 `r=F(D_t)−F(D_{t−1})`；终止 `+b+a·S`。逐步和严格等于
  `a·S + b(1−D/(80000·SR_est))`。
- 单元测试覆盖三组权重、成功/失败、0/1234.5/20000/40000 ms：
  `tests/test_k6_reward.py` 全部通过。
- SR_est：最近 100 Episode 成功率，Beta 先验 0.5/权重 20，限 [0.2,1.0]，
  Episode 内固定；无 mu、无乘子更新。

## K5 日志口径核查
- 对 K5 DQN/SAC 全部 6000 条 history 检查：
  `reward == r_lat_sum + terminal_reward` **0 条不一致**。
- `success_sub_reward` 在非终止步为 0，成功项只出现在终止补偿；
  未发现重复累计。
- `sr_hist_base` 范围 DQN 0.292–0.658、SAC 0.258–0.517，符合平滑 SR 估计。
- 结论：K5 实际训练 Reward 与逐步奖励之和一致；此前报告数值可直接使用。
  K6 另记录“统一参考 Reward”（固定 0.01/0.99 重算）用于跨权重比较。

## 状态与预测器
- 159 维由 `k_common.build_state(..., mode="pred")` 生成：
  129 + 20 + 4 + 1 + 5。K6 不使用 CondNet，不构建 164 维。
- J1A_M/J1BC_M SHA 与 K2 一致，冻结；五种专家冻结。

## 训练配置
- 继承 K5：warmup 2000、batch 128、update_every 4、replay 50000、
  target_sync 200、gamma 1、SAC alpha 3e-4（1e-5–1e-3、自动温度）、
  schedule 4000、seed 42；K6 总长 5000。
