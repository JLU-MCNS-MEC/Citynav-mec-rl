# K11-A-FixedLR 配置一致性报告

原始 K11-A effective_config 与 FixedLR 仅 Actor/Critic 学习率及训练长度（均 5000）相关项不同：

| 参数 | 原始 K11-A | FixedLR | 是否修改 |
|---|---|---|---|
| Actor LR | 3e-4→1e-4 over 4000 ep | 1e-4 全程固定 | 是（唯一核心变量） |
| Critic LR | 3e-4→1e-4 over 4000 ep | 1e-4 全程固定 | 是（唯一核心变量） |
| SAC alpha optimizer LR | 3e-4 | 3e-4 | 否 |
| SAC alpha init/min/max/eta/auto | 3e-4/1e-5/1e-3/0.5/True | 同左 | 否 |
| state/action dims | 159 / 10 | 159 / 10 | 否 |
| hidden / activation / optimizer | [256,256] ReLU Adam | 同左 | 否 |
| gamma / batch / replay_cap / warmup / update_every | 1.0/128/50000/2000/4 | 同左 | 否 |
| grad_clip / tau / seed / episodes | 1.0/0.005/42/5000 | 同左 | 否 |
| epsilon (DDPG/TD3) | 1.0→0.05 over 4000 ep | 同左 | 否 |
| TD3 policy_delay | 2 | 2 | 否 |

详细逐项见 `data/config_consistency_audit.csv`。
