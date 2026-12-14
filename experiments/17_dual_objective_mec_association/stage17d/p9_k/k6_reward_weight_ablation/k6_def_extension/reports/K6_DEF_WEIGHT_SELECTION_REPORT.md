# K6-D/E/F 权重筛选报告

K6-B-DQN 训练基准 last500：SR 44.0%，E2E 7216 ms，Fixed Ref 0.8628。

| 配置 | 权重 | last500 SR | last500 E2E | last500 Ref | first500 Ref | first500 E2E | Dev300 SR | Dev300 E2E | 合格 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| K6-D | 0.30/0.70 | 51.8% | 8915 | 0.8515 | 0.8132 | 12075 | 50.0% | 8186 | 否 |
| K6-E | 0.40/0.60 | 51.2% | 10219 | 0.8362 | 0.8020 | 12802 | 52.3% | 8629 | 否 |
| K6-F | 0.50/0.50 | 54.0% | 11882 | 0.8203 | 0.8063 | 12668 | 52.3% | 9948 | 否 |

## 判定条件

- Reward 学习提升：last500 Fixed Ref ≥ first500 Fixed Ref
- 后期稳定：last500 Fixed Ref ≥ last1000 Fixed Ref − 0.01
- E2E 下降：last500 平均累积 E2E ≤ first500
- SR 相比 K6-B 改善：last500 SR ≥ K6-B + 1pp
- 后期 SR 未明显退化：last500 SR ≥ last1000 SR − 2pp
- 时延未严重恶化：last500 E2E ≤ 1.25×K6-B last500 E2E
- Dev-300 冻结表现支持：选中 checkpoint SR ≥ K6-B 基准且 E2E ≤ 1.25×基准

- K6-D: 未通过：dev300_delay_ok
- K6-E: 未通过：delay_not_severe, dev300_delay_ok
- K6-F: 未通过：delay_not_severe, dev300_delay_ok

**筛选结果**：未选出。D/E/F 均未同时满足 SR 改善、时延学习与 Dev-300 支持条件，跳过 SAC 训练。

