# 奖励统计口径审计与更正

日期：2026-12-14。审计 K5/K6 报告中 Actual Reward 与 Reference Reward 的
差异，并确定 K7 的统一口径。

## 1. 三种指标

1. **Actual Training Reward（实际训练奖励）**：该 Run 真实用于参数更新的
   逐步奖励之和。K6-A 为 `0.01S+0.99(1−D/(80000·SR_est))`；K6-B 为
   `0.10S+0.90(1−D/(80000·SR_est))`；K7-A/B/C 按各自机制。
2. **Fixed Reference Reward（统一参考奖励）**：
   `G_ref = 0.1S + 0.9(1 − D/80000)`，与机制无关，用于跨实验比较。
3. **Historical-SR Reference Reward**：
   `G_sr_ref = 0.1S + 0.9(1 − D/(80000·SR_est))`，仅辅助分析，仍受各 Run
   历史 SR 影响，不作为唯一公平依据。

K5/K6 原历史对比表使用的参考式是 `0.01S+0.99(1−D/80000)`，与 K6-A 的
Actual Reward 形式不同；而 K6 最终指标表的 `reward` 是 Actual Reward。
两者不是同一指标，原报告没有把 Actual 误记为 Reference，但命名与并列
容易混淆。本次新增本说明，不覆盖原报告。

## 2. 更正后的 K6-A 示例（Episodes 4501–5000）

K6-A-DQN：

- Actual（0.01/0.99 + 历史 SR）：0.8018
- 旧历史表 Reference（0.01/0.99 固定尺度）：0.9152
- 新统一 Fixed Reference（0.10/0.90）：0.8683
- Historical-SR Reference（0.10/0.90）：0.7655

差异来源：SR_est≈0.45 时，历史 SR 分母放大了时延惩罚；而旧参考式使用
0.01/0.99 权重，与 K6-A 实际训练权重一致但去掉了 SR 分母，所以数值高。

## 3. 更正后的共同区间结果（last 500，4501–5000）

| Run | SR | E2E ms | Actual | Fixed Ref 0.1/0.9 | SR Ref 0.1/0.9 |
|---|---:|---:|---:|---:|---:|
| K6-A DQN | 40.2% | 6388 | 0.8018 | 0.8683 | 0.7655 |
| K6-A SAC | 40.0% | 5785 | 0.8187 | 0.8749 | 0.7806 |
| K6-B DQN | 44.0% | 7216 | 0.7594 | 0.8628 | 0.7594 |
| K6-B SAC | 37.2% | 5392 | 0.7803 | 0.8765 | 0.7803 |
| K5 DQN | 39.0% | 6643 | 0.7943 | 0.8643 | 0.7575 |
| K5 SAC | 39.4% | 5713 | 0.8216 | 0.8751 | 0.7827 |

（K5 为前 5000 Episode 的同区间；K5 实际奖励为 0.01/0.99 + 历史 SR。）

## 4. K7 执行口径

K7 每个 Run 的 history 同时记录：

- `reward`：Actual；
- `ref_reward`：Fixed Reference（0.1/0.9）；
- `sr_ref_reward`：Historical-SR Reference（0.1/0.9）。

最终表同时列 Actual 与 Fixed Ref；跨机制比较只使用 Fixed Ref、SR、E2E、
Regret，不用 Actual 的绝对值判断优劣。三种参考奖励均不参与训练。
