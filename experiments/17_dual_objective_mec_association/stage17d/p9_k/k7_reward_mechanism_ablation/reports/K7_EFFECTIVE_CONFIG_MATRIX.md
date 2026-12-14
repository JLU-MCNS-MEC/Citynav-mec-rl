# P9-K7 有效配置矩阵（来自运行中的 effective_config.json）

| 项 | K7-A DQN/SAC | K7-B DQN/SAC | K7-C DQN/SAC |
|---|---|---|---|
| 机制 | 固定尺度 | 成功终止+逐步时延 | 纯成功门控 |
| 状态 | 159 (pred) | 159 (pred) | 159 (pred) |
| reward_a/b | 0.10/0.90 | 0.10/0.90 | 0.10/0.90 |
| D_ref | 80000 ms | 80000 ms | 80000 ms |
| Episode | 5000 | 5000 | 5000 |
| schedule | 4000 | 4000 | 4000 |
| seed | 42 | 42 | 42 |
| warmup | 2000 | 2000 | 2000 |
| batch | 128 | 128 | 128 |
| replay_cap | 50000 | 50000 | 50000 |
| update_every | 4 | 4 | 4 |
| target_sync | 200 | 200 | 200 |
| gamma | 1.0 | 1.0 | 1.0 |
| SAC alpha | 3e-4 init, 1e-5–1e-3, eta 0.5 | 同左 | 同左 |
| mu_eta | 0 | 0 | 0 |
| 约束 | 无 | 无 | 无 |
| 任务 SHA | 651d9eabb519… | 同左 | 同左 |
| order SHA | 83701280e8fe… | 同左 | 同左 |
| 预测器 SHA | J1A a924ca… / J1BC 2da128… | 同左 | 同左 |

六个 Run 由同一 `train_p9k7.py` 启动，仅 `--mechanism` 与 `--algorithm`
不同；检查点保存策略、任务顺序与评测上下文完全一致。K6-B 的有效配置为
159 维、历史 SR 加权奖励、0.10/0.90、无约束，仅作对照。
