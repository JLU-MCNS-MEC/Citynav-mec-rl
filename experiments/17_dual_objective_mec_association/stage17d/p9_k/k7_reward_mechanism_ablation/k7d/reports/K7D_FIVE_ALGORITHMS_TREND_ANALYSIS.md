# K7-D 五算法训练趋势分析（每500 Episode）

配置：159维状态，K7-D固定分母奖励 G=0.3S+0.7(1-D/80000)（无历史SR分母），Seed=42，5000 Episodes。
Actual Reward为各自训练实际奖励；Reference Reward为统一K7-D公式从成功/累积时延离线重算，可跨配置比较。

## K7-D-DQN
当前已记录 591/5000 Episodes。

| 区间 | 平均Actual Reward | 统一Reference Reward | SR | 平均累积E2E ms | Regret ms |
|---|---:|---:|---:|---:|---:|
| 1–500 | 0.7415 | 0.7415 | 49.2% | 12129 | 87.1 |
| 501–591 | 0.7946 | 0.7946 | 61.5% | 10288 | 85.7 |

- 末500相对首500：Actual +0.0531，Reference +0.0531，SR +12.3 pp，E2E -1841 ms，Regret -1.3 ms。
- 末500相对前500：Actual +0.0531，SR +12.3 pp，E2E -1841 ms。
- 后期波动：末500 Reward std 0.1928，SR std 0.4865，E2E std 8824 ms。

## K7-D-SAC
当前已记录 507/5000 Episodes。

| 区间 | 平均Actual Reward | 统一Reference Reward | SR | 平均累积E2E ms | Regret ms |
|---|---:|---:|---:|---:|---:|
| 1–500 | 0.7319 | 0.7319 | 45.2% | 11846 | 79.3 |
| 501–507 | 0.8965 | 0.8965 | 85.7% | 6932 | 74.9 |

- 末500相对首500：Actual +0.1645，Reference +0.1645，SR +40.5 pp，E2E -4914 ms，Regret -4.4 ms。
- 末500相对前500：Actual +0.1645，SR +40.5 pp，E2E -4914 ms。
- 后期波动：末500 Reward std 0.1262，SR std 0.3499，E2E std 5856 ms。

## K7-D-TD3
当前已记录 591/5000 Episodes。

| 区间 | 平均Actual Reward | 统一Reference Reward | SR | 平均累积E2E ms | Regret ms |
|---|---:|---:|---:|---:|---:|
| 1–500 | 0.7411 | 0.7411 | 49.0% | 12103 | 87.2 |
| 501–591 | 0.7829 | 0.7829 | 59.3% | 10871 | 87.2 |

- 末500相对首500：Actual +0.0418，Reference +0.0418，SR +10.3 pp，E2E -1232 ms，Regret -0.0 ms。
- 末500相对前500：Actual +0.0418，SR +10.3 pp，E2E -1232 ms。
- 后期波动：末500 Reward std 0.2035，SR std 0.4912，E2E std 10186 ms。

## K7-D-DDPG
当前已记录 573/5000 Episodes。

| 区间 | 平均Actual Reward | 统一Reference Reward | SR | 平均累积E2E ms | Regret ms |
|---|---:|---:|---:|---:|---:|
| 1–500 | 0.7333 | 0.7333 | 47.0% | 12314 | 87.1 |
| 501–573 | 0.7757 | 0.7757 | 56.2% | 10606 | 79.5 |

- 末500相对首500：Actual +0.0424，Reference +0.0424，SR +9.2 pp，E2E -1707 ms，Regret -7.6 ms。
- 末500相对前500：Actual +0.0424，SR +9.2 pp，E2E -1707 ms。
- 后期波动：末500 Reward std 0.2009，SR std 0.4962，E2E std 9041 ms。

## K7-D-PPO
当前已记录 580/5000 Episodes。

| 区间 | 平均Actual Reward | 统一Reference Reward | SR | 平均累积E2E ms | Regret ms |
|---|---:|---:|---:|---:|---:|
| 1–500 | 0.7306 | 0.7306 | 48.2% | 13031 | 88.9 |
| 501–580 | 0.7862 | 0.7862 | 63.7% | 12002 | 91.7 |

- 末500相对首500：Actual +0.0557，Reference +0.0557，SR +15.5 pp，E2E -1029 ms，Regret +2.9 ms。
- 末500相对前500：Actual +0.0557，SR +15.5 pp，E2E -1029 ms。
- 后期波动：末500 Reward std 0.2073，SR std 0.4807，E2E std 10149 ms。

