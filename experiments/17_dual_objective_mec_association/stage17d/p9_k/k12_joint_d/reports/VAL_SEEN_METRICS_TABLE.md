# K12-Joint-D Val-Seen Official Metrics (3 algorithms, 2498 tasks each)

Note: the Stage4_val_seen_ddpg commit message contained draft placeholder numbers; this file is the authoritative summary of exported metrics.json/report values.

| Algorithm | C1 Episode | Val Tasks | AvgReward (all 2498) | SR | Success Single-Step Latency (ms) | Success Cumulative Latency (ms) | SLE |
|---|---:|---:|---:|---:|---:|---:|---:|
| PPO | 6000 | 2498 | 0.768383 | 53.52% | 81.71 | 3988.40 | 0.43683 |
| DDPG | 5000 | 2498 | 0.810532 | 53.64% | 63.65 | 3233.14 | 0.45961 |
| TD3 | 5500 | 2498 | 0.798665 | 42.03% | 62.70 | 2400.98 | 0.36104 |
