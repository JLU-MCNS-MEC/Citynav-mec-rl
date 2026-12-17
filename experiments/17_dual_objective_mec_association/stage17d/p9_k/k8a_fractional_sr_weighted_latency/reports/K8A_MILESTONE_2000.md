# K8-A 2000-Episode Milestone Report (2026-12-17 16:00 UTC+8)

Five algorithms training concurrently (GPU0 DQN; GPU1 SAC+DDPG; GPU2 TD3+PPO). DQN/SAC/TD3 completed 4 blocks / 4 eta updates (latest update at ep2000); DDPG/PPO completed their first 500-episode block and first eta update at ep500.

## DQN/SAC/TD3: block1 (1-500) -> block4 (1501-2000)

| Algo | SR b1->b4 | D_avg ms b1->b4 | SR-weighted E2E ms | success D/single-step ms | failure D/single-step ms | failure mean steps | failure types (b4) | K8-A fixed ref reward (b4) | eta_before(ep2000) -> eta_next |
|---|---|---|---|---|---|---|---|---|---|
| DQN | 46.2% -> 52.0% | 12928 -> 12416 | 27983 -> 23877 | 7894/179.7 -> 7605/173.3 | 17251/183.9 -> 17628/180.7 | 93.8 -> 97.6 | OOB170/stepcap39/premat31 | 0.0073 | 23165.6 -> 23877.2 |
| SAC | 41.6% -> 44.0% | 11266 -> 7929 | 27081 -> 18021 | 6402/166.8 -> 5221/137.5 | 14730/176.4 -> 10057/143.8 | 83.5 -> 69.9 | OOB244/premat33/stepcap3 | 0.0384 | 16955.3 -> 18021.5 |
| TD3 | 46.6% -> 45.4% | 12292 -> 10248 | 26379 -> 22573 | 7546/178.3 -> 6684/163.0 | 16435/181.3 -> 13211/171.4 | 90.7 -> 77.1 | OOB230/premat33/stepcap10 | 0.0138 | 21021.4 -> 22572.8 |

## DDPG/PPO: first block (1-500)

| Algo | SR | D_avg ms | SR-weighted E2E ms | success D/single-step ms | failure D/single-step ms | failure mean steps | failure types | K8-A fixed ref reward | eta_next |
|---|---|---|---|---|---|---|---|---|---|
| DDPG | 47.6% | 12119 | 25459 | 7820 / 179.8 | 16024 / 182.8 | 87.7 | OOB191/premat36/stepcap34/collision1 | -0.0027 | 25459.3 |
| PPO | 45.2% | 12245 | 27092 | 7286 / 179.9 | 16336 / 181.7 | 89.9 | OOB198/premat43/stepcap33 | -0.0118 | 27091.8 |

- All eta updates satisfy eta_next = D_avg_k / SR_k exactly; no SR=0 warnings, no clipping/smoothing.
- Fast-failure observation at 2000: OOB remains the dominant failure reason for all; SAC/TD3 failure steps shortened from block1 to block4 (SAC 83.5->69.9, TD3 90.7->77.1) while success D/single-step latency also declined; DQN failure steps slightly increased (93.8->97.6) with SR maintained >50%. Full first500 vs last500 and K7-D comparison will be computed at 5000 episodes.
