# K10 真实环境 Smoke Test 报告

生成时间：2026-12-18 20:48:05。

- Smoke 标签：k10_smoke30_v2；episodes=30；gpu_map={'dqn': 1, 'ddpg': 2, 'sac': 0}；结果 6/6 通过；all_pass=True；输出根目录：`/data/citynav_mec/runs/p9_k/k10_smoke_k10_smoke30_v2`（与正式训练输出根目录独立，不污染正式状态）。

| 配置 | 算法 | GPU | Episodes | 行数 | rc | 最大奖励恒等误差 | 最大步和误差 | Buffer一致 | 终止一次 | 公式/参考 | 历史SR | 零服务规则 | 字段 | 更新次数 | 最终Buffer审计 | 通过 | 耗时s |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|---:|---|---|---:|---:|
| K10-A | DQN | 1 | 30 | 30 | 0 | 3.3306690738754696e-16 | 1.1102230246251565e-16 | True | True | True/True | True | True | True | 555 | True | True | 489.22 |
| K10-B | DQN | 1 | 30 | 30 | 0 | 5.551115123125783e-16 | 1.1102230246251565e-16 | True | True | True/True | True | True | True | 555 | True | True | 489.21 |
| K10-A | DDPG | 2 | 30 | 30 | 0 | 4.440892098500626e-16 | 1.1102230246251565e-16 | True | True | True/True | True | True | True | 556 | True | True | 489.81 |
| K10-B | DDPG | 2 | 30 | 30 | 0 | 5.551115123125783e-16 | 1.1102230246251565e-16 | True | True | True/True | True | True | True | 556 | True | True | 489.7 |
| K10-A | SAC | 0 | 30 | 30 | 0 | 3.3306690738754696e-16 | 1.1102230246251565e-16 | True | True | True/True | True | True | True | 541 | True | True | 490.25 |
| K10-B | SAC | 0 | 30 | 30 | 0 | 8.049116928532385e-16 | 1.1102230246251565e-16 | True | True | True/True | True | True | True | 541 | True | True | 490.16 |

- 验证：所有必需日志字段存在；零服务任务处理、历史SR窗口/clip/effective/分母、R_ref_A/9A/9C 公式、expert_selection_ratio 归一、Replay 与最终审计、DONE/training_summary 全部检查。
