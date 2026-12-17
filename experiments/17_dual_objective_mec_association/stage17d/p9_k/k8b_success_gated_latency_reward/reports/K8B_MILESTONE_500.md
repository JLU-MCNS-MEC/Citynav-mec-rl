# K8-B 500-Episode Milestone Report (2026-12-17 19:20 UTC+8)

Three algorithms training on GPU0/1/2 (DQN/SAC/TD3), 5000 episodes each, success-gated reward. All three completed block 1 (E1-500). Reward/correctness checks across all logged episodes to date: max |reward identity| <= 7.8e-16; failure reward max |reward| <= 7.8e-16; buffer_reward_matches_log mismatches 0; terminal_compensation == success_terminal_reward + failure_terminal_compensation error 0; failure compensation vs D_i/80000 error 0.

## Block 1 (E1-500) K8-B core metrics and comparison with K8-A / K7-D (same metric definitions recomputed)

| Algo | Stage | SR | K8-B ref reward mean | D_all_avg ms | Success D / single-step ms | SR-weighted success D ms | Success/failure steps | Failure types (OOB/premat/stepcap/other) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| DQN | K8-B | 49.0% | 0.4421 | 12486 | 7812 / 178.4 | 15943 | 43.8 / 92.1 | 169/46/40/0 |
| DQN | K8-A | 46.2% | 0.4164 | 12928 | 7894 / 179.7 | 17086 | 43.9 / 93.8 | 195/32/42/0 |
| DQN | K7-D | 49.2% | 0.4458 | 12129 | 7508 / 178.5 | 15261 | 42.1 / 89.8 | 180/38/36/0 |
| SAC | K8-B | 43.2% | 0.3920 | 11692 | 7405 / 178.2 | 17141 | 41.6 / 82.0 | 227/31/25/1 |
| SAC | K8-A | 41.6% | 0.3827 | 11266 | 6402 / 166.8 | 15390 | 38.4 / 83.5 | 235/34/23/0 |
| SAC | K7-D | 45.2% | 0.4098 | 11846 | 7463 / 167.8 | 16510 | 44.5 / 87.4 | 193/43/37/1 |
| TD3 | K8-B | 46.0% | 0.4166 | 12329 | 7543 / 178.6 | 16397 | 42.2 / 89.6 | 186/46/38/0 |
| TD3 | K8-A | 46.6% | 0.4220 | 12292 | 7546 / 178.3 | 16192 | 42.3 / 90.7 | 181/47/39/0 |
| TD3 | K7-D | 49.0% | 0.4402 | 12103 | 8125 / 177.9 | 16581 | 45.7 / 87.1 | 188/38/29/0 |

- K8-B average reward equals SR*(1-D_success_avg/80000) by construction (identity verified in stats); failure tasks have zero total reward while their delay penalties are compensated at termination.
- Early fast-failure observation (block 1): OOB dominates failures for all three; failure steps ~82-92 similar to historical early blocks; full first500-vs-last500 comparison will be final.
