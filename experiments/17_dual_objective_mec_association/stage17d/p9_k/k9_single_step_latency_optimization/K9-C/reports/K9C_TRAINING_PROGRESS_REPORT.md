# K9-C 训练进展报告

生成时间：2026-12-18 19:14:44。

## 1. 训练完成与耗时

| 算法 | GPU | Episodes | 开始 | 完成 | 耗时h | 启动后wall h | 最近100局平均ep秒 |
|---|---:|---:|---|---|---:|---:|---:|
| DQN | GPU1 | 5000/5000 | 2026-12-18 15:54:35 | 2026-12-18 18:44:03 | 2.82 | 2.82 | 2.16 |
| DDPG | GPU2 | 5000/5000 | 2026-12-18 15:54:35 | 2026-12-18 18:56:09 | 3.03 | 3.03 | 2.31 |
| SAC | GPU0 | 5000/5000 | 2026-12-18 15:54:35 | 2026-12-18 18:42:17 | 2.80 | 2.80 | 1.82 |

- 总训练 wall-clock：3.03 小时；共 15000 Episode。

## 2. 每 1000 局阶段统计（last500）

| Episode | 算法 | SR | 实际奖励 | 统一R_ref_C | 成功条件时延奖励 | 成功单步(任务等权ms) | 成功累积Dms | 阶段审计 |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1000 | DQN | 53.4% | 0.3032 | 0.3032 | 0.5679 | 172.8 | 7995.5 | True |
| 2000 | DQN | 52.4% | 0.2955 | 0.2955 | 0.5640 | 174.4 | 8070.0 | True |
| 3000 | DQN | 50.6% | 0.2862 | 0.2862 | 0.5655 | 173.8 | 8184.3 | True |
| 4000 | DQN | 51.8% | 0.2979 | 0.2979 | 0.5751 | 169.9 | 7846.6 | True |
| 5000 | DQN | 55.6% | 0.3333 | 0.3333 | 0.5995 | 160.2 | 7308.3 | True |
| 1000 | DDPG | 56.8% | 0.3258 | 0.3258 | 0.5737 | 170.5 | 7909.3 | True |
| 2000 | DDPG | 51.4% | 0.2914 | 0.2914 | 0.5670 | 173.2 | 8445.6 | True |
| 3000 | DDPG | 47.8% | 0.2682 | 0.2682 | 0.5611 | 175.6 | 7704.3 | True |
| 4000 | DDPG | 52.2% | 0.3439 | 0.3439 | 0.6588 | 136.5 | 6851.6 | True |
| 5000 | DDPG | 57.8% | 0.3787 | 0.3787 | 0.6552 | 137.9 | 6320.5 | True |
| 1000 | SAC | 48.4% | 0.3178 | 0.3178 | 0.6565 | 137.4 | 5810.7 | True |
| 2000 | SAC | 44.2% | 0.2978 | 0.2978 | 0.6738 | 130.5 | 5881.1 | True |
| 3000 | SAC | 45.8% | 0.3074 | 0.3074 | 0.6711 | 131.6 | 5483.7 | True |
| 4000 | SAC | 44.6% | 0.3010 | 0.3010 | 0.6748 | 130.1 | 5254.5 | True |
| 5000 | SAC | 46.6% | 0.3208 | 0.3208 | 0.6884 | 124.6 | 5295.4 | True |

## 3. Checkpoint 落盘（服务器）

- DQN：`/data/citynav_mec/runs/p9_k/k9c/D_dqn`；last.pt=True；stage checkpoints=stage_500.pt,stage_1000.pt,stage_1500.pt,stage_2000.pt,stage_2500.pt,stage_3000.pt,stage_3500.pt,stage_4000.pt,stage_4500.pt,stage_5000.pt；milestones=milestone_1000.pt,milestone_2000.pt,milestone_3000.pt,milestone_4000.pt,milestone_5000.pt；DONE=True；stage_stats=stage_stats_ep1000.json,stage_stats_ep2000.json,stage_stats_ep3000.json,stage_stats_ep4000.json,stage_stats_ep5000.json。
- DDPG：`/data/citynav_mec/runs/p9_k/k9c/D_ddpg`；last.pt=True；stage checkpoints=stage_500.pt,stage_1000.pt,stage_1500.pt,stage_2000.pt,stage_2500.pt,stage_3000.pt,stage_3500.pt,stage_4000.pt,stage_4500.pt,stage_5000.pt；milestones=milestone_1000.pt,milestone_2000.pt,milestone_3000.pt,milestone_4000.pt,milestone_5000.pt；DONE=True；stage_stats=stage_stats_ep1000.json,stage_stats_ep2000.json,stage_stats_ep3000.json,stage_stats_ep4000.json,stage_stats_ep5000.json。
- SAC：`/data/citynav_mec/runs/p9_k/k9c/D_sac`；last.pt=True；stage checkpoints=stage_500.pt,stage_1000.pt,stage_1500.pt,stage_2000.pt,stage_2500.pt,stage_3000.pt,stage_3500.pt,stage_4000.pt,stage_4500.pt,stage_5000.pt；milestones=milestone_1000.pt,milestone_2000.pt,milestone_3000.pt,milestone_4000.pt,milestone_5000.pt；DONE=True；stage_stats=stage_stats_ep1000.json,stage_stats_ep2000.json,stage_stats_ep3000.json,stage_stats_ep4000.json,stage_stats_ep5000.json。

- 训练期间每100局 last.pt、每500局 stage/prev、每1000局 milestone+stage_stats 均自动落盘；最终审计见 `K9C_REWARD_CORRECTNESS_AUDIT.md`。
