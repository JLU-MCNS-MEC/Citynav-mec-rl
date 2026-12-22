# DEV300_C1_RERESCREEN_REPORT — 七种DRL统一候选重筛选

生成时间：2026-12-22 23:17:49

候选范围严格限定 Episode 1000–6000（每500一个，共11个候选/算法/组）；禁止使用>6000检查点或训练数据选择。
C1准则：全精度 Dev-300 平均原始 K10-A reward J_C1；统一 tie rule 见 `ALGORITHM_MAPPING_AND_C1_RULE.md`。

| 实验组 | 算法 | 旧C1 Ep | 新C1 Ep | 改变 | 新C1 Dev-300 avg reward | SR | L_succ(ms) | Val-Seen模式 |
|---|---|---:|---:|---|---:|---:|---:|---|
| K10-A | DQN | N/A | 5500 | True | 0.699029909825 | 53.6667% | 108.6137 | new_full_val_seen_required |
| K10-A | DDQN | 4000 | 4000 | False | 0.700594661745 | 56.6667% | 109.7731 | historical_reuse |
| K10-A | Dueling DQN | N/A | 6000 | True | 0.690192628011 | 53.3333% | 115.1342 | new_full_val_seen_required |
| K10-A | PPO | 5000 | 5500 | True | 0.665012694930 | 54.0000% | 126.4870 | new_full_val_seen_required |
| K10-A | SAC | 5000 | 6000 | True | 0.716338031808 | 45.6667% | 97.9488 | new_full_val_seen_required |
| K10-A | TD3 | 3000 | 6000 | True | 0.686909837804 | 38.6667% | 109.4507 | new_full_val_seen_required |
| K10-A | DDPG | 1500 | 6000 | True | 0.712243669658 | 54.3333% | 105.0997 | new_full_val_seen_required |
| K11-A | DQN | N/A | 5500 | True | 0.695048062797 | 52.6667% | 112.7231 | new_full_val_seen_required |
| K11-A | DDQN | 5000 | 5000 | False | 0.694524953683 | 53.0000% | 113.7575 | historical_reuse |
| K11-A | Dueling DQN | N/A | 6000 | True | 0.691055257471 | 54.0000% | 112.9521 | new_full_val_seen_required |
| K11-A | PPO | 5000 | 6000 | True | 0.690669217948 | 55.3333% | 114.5070 | new_full_val_seen_required |
| K11-A | SAC | 5000 | 5000 | False | 0.716207737636 | 42.6667% | 98.2676 | historical_reuse |
| K11-A | TD3 | 4000 | 5500 | True | 0.691070164945 | 42.3333% | 112.4295 | new_full_val_seen_required |
| K11-A | DDPG | 5000 | 5000 | False | 0.705688417437 | 52.0000% | 107.9008 | historical_reuse |

- 全部候选数：154（154）；历史复用 Dev-300：90；新评估：64。

