# K6 拓展阶段最终报告

日期：2026-12-15。范围：K6-D/E/F 权重拓展（DQN）、K6-B 五算法补全（新增 TD3/DDPG/PPO）、Dev-300 checkpoint 选择、Val-Seen 2498 条八方法闭环评测。未启动 K8。

## 1. 训练结果（last 500 Episodes）

- K6-D-DQN：SR 51.8%，Fixed Ref 0.8515，E2E 8915 ms，Regret 55.2 ms。
- K6-E-DQN：SR 51.2%，Fixed Ref 0.8362，E2E 10219 ms，Regret 57.4 ms。
- K6-F-DQN：SR 54.0%，Fixed Ref 0.8203，E2E 11882 ms，Regret 74.0 ms。
- K6-B-DQN：DQN SR 44.0%，Ref 0.8628，E2E 7216 ms，Regret 48.5 ms。
- K6-B-SAC：SAC SR 37.2%，Ref 0.8765，E2E 5392 ms，Regret 21.1 ms。
- K6-B-TD3：TD3 SR 37.0%，Ref 0.8648，E2E 6420 ms，Regret 36.7 ms。
- K6-B-DDPG：DDPG SR 38.2%，Ref 0.8590，E2E 7036 ms，Regret 39.9 ms。
- K6-B-PPO：PPO SR 34.4%，Ref 0.8500，E2E 7501 ms，Regret 63.6 ms。

## 2. Dev-300 checkpoint 选择

- DQN：ep4500，K6-B Reward 0.8022，SR 48.0%，E2E 6383 ms。
- SAC：ep4500，K6-B Reward 0.8047，SR 41.7%，E2E 5198 ms。
- TD3：ep1000，K6-B Reward 0.7933，SR 43.3%，E2E 6102 ms。
- DDPG：ep4500，K6-B Reward 0.7795，SR 40.3%，E2E 6123 ms。
- PPO：ep4500，K6-B Reward 0.7230，SR 31.7%，E2E 6445 ms。

## 3. Val-Seen 2498 条最终闭环结果（八方法）

| 方法 | 类型 | Ckpt | 平均奖励 | SR | 成功数 | 平均累积E2E ms | SR加权E2E ms |
|---|---|---:|---:|---:|---:|---:|---:|
| DQN | DRL | ep4500 | 0.7129 | 41.39% | 1034/2498 | 7763 | 18754 |
| SAC | DRL | ep4500 | 0.7507 | 38.55% | 963/2498 | 5929 | 15381 |
| TD3 | DRL | ep1000 | 0.7314 | 40.99% | 1024/2498 | 7158 | 17462 |
| DDPG | DRL | ep4500 | 0.7215 | 39.51% | 987/2498 | 6939 | 17563 |
| PPO | DRL | ep4500 | 0.6544 | 35.43% | 885/2498 | 7859 | 22182 |
| min_latency | Fixed | 固定 | 0.7902 | 48.24% | 1205/2498 | 6429 | 13327 |
| max_quality | Fixed | 固定 | 0.7303 | 58.33% | 1457/2498 | 11115 | 19056 |
| weighted05 | Fixed | 固定 | 0.7811 | 57.25% | 1430/2498 | 8441 | 14746 |

最优：平均奖励 min_latency；SR max_quality；平均累积E2E SAC；SR加权E2E min_latency。

## 4. 关键问题回答

1. K6-D/E/F 中最均衡的是 K6-D（SR 51.8%、Ref 0.8515、E2E 8915 ms；E/F SR 更高但 E2E 更大），但按预注册规则仍因 Dev-300 E2E 超限未通过。
2. 提高 SR 权重确实在 D/E/F 上提升了 SR（last500 51.2%–54.0% vs K6-B-DQN 44.0%），训练过程中 E2E 从首500局大幅下降（12.1–12.8 s → 8.9–11.9 s），时延学习未消失，但相对 K6-B 的绝对时延更高、Fixed Ref 略低。
3. 相比 K6-B-DQN，D/E/F 的 Fixed Ref 学习仍上升（0.80–0.81 → 0.82–0.85），但后期 SR 波动明显（E/F 及 D 的末100局回落），未表现出更稳定的联合优化。
4. 无权重满足预注册全部条件，未启动追加 SAC；若后续放宽时延上限，K6-D 是最接近均衡的候选。
5. 追加 SAC 未启动，无法验证是否复现 DQN 改善。
6. K6-B 五算法均完成5000并表现出学习：DQN/SAC 的 Fixed Ref 最高且 SR 相对较好；TD3/DDPG/PPO 的 E2E 与 Regret 明显下降但末段 SR 偏低。last500：DQN SR 44.0%，Ref 0.8628，E2E 7216 ms，Regret 48.5 ms；SAC SR 37.2%，Ref 0.8765，E2E 5392 ms，Regret 21.1 ms；TD3 SR 37.0%，Ref 0.8648，E2E 6420 ms，Regret 36.7 ms；DDPG SR 38.2%，Ref 0.8590，E2E 7036 ms，Regret 39.9 ms；PPO SR 34.4%，Ref 0.8500，E2E 7501 ms，Regret 63.6 ms。
7. Val-Seen 真实闭环见上表；五算法平均奖励 DQN 0.7129, SAC 0.7507, TD3 0.7314, DDPG 0.7215, PPO 0.6544。
8. 五 DRL 与固定策略对比：DRL 最高平均奖励为 SAC (0.7507)，低于固定策略最高的 min_latency (0.7902) 与 weighted05 (0.7811)，仅高于 max_quality (0.7303)。全 DRL 的 SR 最高为 DQN 41.39%，低于三种固定策略（min_latency 48.24%、weighted05 57.25%、max_quality 58.33%）。SAC 的平均累积 E2E 5929 ms 为八方法最低（略优于 min_latency 6429 ms），但 SR 加权 E2E 15381 ms 仍高于 min_latency 13327 ms 与 weighted05 14746 ms；DRL 学到了较低时延，但未能同时取得高 SR。
9. 平均奖励最高：min_latency（0.7902）。
10. SR 最高：max_quality（58.33%）。
11. 平均累积 E2E 最低：SAC（5929 ms）。
12. SR 加权平均累积 E2E 最低：min_latency（13327 ms）。
13. 不建议继续向更高 SR 权重扫描：0.30–0.50 已显示 SR 上升伴随 E2E/Regret 上升且 Ref 下降，应先解决 SR-时延权衡与末段稳定性。
14. 暂不恢复 164 维消融：K5(164) 相对 K6(159) 未显示稳定收益，本次无相反证据。
15. 局限性：仅 Seed=42；评测状态历史SR通道固定为共同先验0.5、K6-B 奖励按原始任务顺序离线重算（策略不依赖该顺序，但与训练期动态 sr_base 输入略有差异）；组间百分点差异未做统计显著性检验，不夸大细小差异。
