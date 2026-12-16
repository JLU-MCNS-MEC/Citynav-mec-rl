# K7-D 五算法训练趋势分析（每500 Episode）

配置：159维状态，K7-D固定分母奖励 G=0.3S+0.7(1-D/80000)（无历史SR分母），Seed=42，5000 Episodes。
Actual Reward为各自训练实际奖励；Reference Reward为统一K7-D公式从成功/累积时延离线重算，可跨配置比较。

## K7-D-DQN
当前已记录 82/5000 Episodes。

| 区间 | 平均Actual Reward | 统一Reference Reward | SR | 平均累积E2E ms | Regret ms |
|---|---:|---:|---:|---:|---:|
| 1–82 | 0.7186 | 0.7186 | 46.3% | 13765 | 89.2 |

- 末500相对首500：Actual +0.0000，Reference +0.0000，SR +0.0 pp，E2E +0 ms，Regret +0.0 ms。
- 后期波动：末500 Reward std 0.2070，SR std 0.4987，E2E std 10581 ms。

## K7-D-SAC
当前已记录 105/5000 Episodes。

| 区间 | 平均Actual Reward | 统一Reference Reward | SR | 平均累积E2E ms | Regret ms |
|---|---:|---:|---:|---:|---:|
| 1–105 | 0.7400 | 0.7400 | 41.0% | 9464 | 64.2 |

- 末500相对首500：Actual +0.0000，Reference +0.0000，SR +0.0 pp，E2E +0 ms，Regret +0.0 ms。
- 后期波动：末500 Reward std 0.1798，SR std 0.4917，E2E std 7253 ms。

## K7-D-TD3
当前已记录 78/5000 Episodes。

| 区间 | 平均Actual Reward | 统一Reference Reward | SR | 平均累积E2E ms | Regret ms |
|---|---:|---:|---:|---:|---:|
| 1–78 | 0.7105 | 0.7105 | 43.6% | 13746 | 89.0 |

- 末500相对首500：Actual +0.0000，Reference +0.0000，SR +0.0 pp，E2E +0 ms，Regret +0.0 ms。
- 后期波动：末500 Reward std 0.2002，SR std 0.4959，E2E std 10247 ms。

## K7-D-DDPG
当前已记录 79/5000 Episodes。

| 区间 | 平均Actual Reward | 统一Reference Reward | SR | 平均累积E2E ms | Regret ms |
|---|---:|---:|---:|---:|---:|
| 1–79 | 0.7137 | 0.7137 | 44.3% | 13630 | 89.3 |

- 末500相对首500：Actual +0.0000，Reference +0.0000，SR +0.0 pp，E2E +0 ms，Regret +0.0 ms。
- 后期波动：末500 Reward std 0.2005，SR std 0.4967，E2E std 10194 ms。

## K7-D-PPO
当前已记录 95/5000 Episodes。

| 区间 | 平均Actual Reward | 统一Reference Reward | SR | 平均累积E2E ms | Regret ms |
|---|---:|---:|---:|---:|---:|
| 1–95 | 0.7503 | 0.7503 | 51.6% | 11937 | 87.1 |

- 末500相对首500：Actual +0.0000，Reference +0.0000，SR +0.0 pp，E2E +0 ms，Regret +0.0 ms。
- 后期波动：末500 Reward std 0.1893，SR std 0.4998，E2E std 8628 ms。

