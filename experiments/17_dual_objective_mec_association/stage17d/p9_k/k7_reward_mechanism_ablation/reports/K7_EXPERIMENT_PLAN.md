# P9-K7 实验计划：奖励机制对比

## 1. 目标

在固定 159 维状态、0.10/0.90 名义权重、无 SR 约束的条件下，比较三种奖励
机制对 DQN/SAC 的 SR、累积 E2E、Regret 与失败模式的影响，并用 K6-B 作为
历史 SR 加权基线。

## 2. 六个新训练

| Run | 机制 | 算法 | Episode |
|---|---|---|---:|
| K7-A-DQN / K7-A-SAC | 固定尺度 `0.1S+0.9(1−D/80000)` | DQN/SAC | 5000 |
| K7-B-DQN / K7-B-SAC | 成功终止 `S−0.9D/80000` | DQN/SAC | 5000 |
| K7-C-DQN / K7-C-SAC | 纯成功门控 `S(0.1+0.9max(0,1−D/80000))` | DQN/SAC | 5000 |

K6-B（DQN/SAC，历史 SR 加权、0.10/0.90、159 维）不重训，作为对照组。
全部 Run 随机初始化；不加载 K1/K2/K5/K6 权重、Replay 或 Optimizer。

## 3. 固定条件

- 1000 训练任务 ×5 轮 = 5000 Episode；任务与 order SHA 与 K6 相同。
- 五专家 stage14r、J1A_M/J1BC_M 预测器冻结，SHA 与 K6 相同。
- 超参数：warmup 2000、batch 128、replay 50000、update_every 4、
  target_sync 200、gamma 1.0、schedule 4000、seed 42；SAC alpha 3e-4
  (1e-5–1e-3，自动调节，eta 0.5)。
- 无 SR≥50% 约束，`mu_eta=0`，mu 恒为 0。
- 三卡：A→GPU0、B→GPU1、C→GPU2，每卡 DQN+SAC。

## 4. 诊断与评测

- Dev-300：新构建的固定开发集，排除 DRL train1000、Val-Seen、K4-A dev300、
  K4-B train500；按地图×起终点距离四分位分层；manifest SHA 固定。
- K6 补充诊断：K6-A/B × DQN/SAC × Episode 1000/2000/3000/4000/4500/5000，
  冻结策略跑同一 Dev-300，输出 SR、E2E、步数、Regret、专家选择与失败原因。
- K7 最终评测：六个 Run 的 4500/5000 checkpoint 在 Dev-300 上评测；据结果
  与训练稳定性选择方案，再跑 Val-Seen 2498 条正式闭环。
- 训练曲线与评测分离；评测数据不进入训练。

## 5. 汇报与交付

- 每 30 分钟简洁文字汇报（每卡任务、Episode、近 30 分钟增量、MA100、
  显存/利用率、ETA、异常）。
- 每 500 Episode 生成趋势报告，比较 K6-B 与 K7-A/B/C 的共同区间。
- 最终交付：九面板、K6-B/K7 十二面板、按算法对比图、指标 CSV、
  checkpoint SHA、历史对比、失败机制分析与下一阶段建议。

## 6. 边界

不启动 K8；不训练 PPO/DDPG/TD3；不增加状态维度；不重训预测器/专家；
不引入导航进展奖励、势函数或额外权重扫描。
