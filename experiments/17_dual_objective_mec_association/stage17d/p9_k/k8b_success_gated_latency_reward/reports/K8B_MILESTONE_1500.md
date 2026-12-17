# K8-B 1500-Episode Milestone Report (2026-12-17 19:50 UTC+8)

DQN/SAC/TD3 training on GPU0/1/2. All completed block 3 (E1001-1500) and are in phase 4. Correctness across all logged episodes: max |reward identity| <= 7.8e-16; failure reward max |reward| <= 7.8e-16; buffer_reward_matches_log mismatch 0; failure compensation vs D_i/80000 error 0; terminal events all 1.

## Block1 (1-500) -> Block3 (1001-1500) vs K8-A and K7-D at the same block (unified Reference-K8B recomputed)

| Algo | Exp | SR b1->b3 | K8-B ref reward (b3) | D_all_avg b3 ms | Success D / single-step b3 ms | SR-weighted success D b3 ms | Success/failure steps b3 | Failure types b3 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| DQN | K8-B | 49.0% -> 52.8% | 0.4779 | 12277 | 7594 / 176.0 | 14382 | 43.1 / 97.6 | OOB152/stepcap46/premat38 |
| DQN | K8-A | 46.2% -> 51.0% | 0.4634 | 11814 | 7317 / 172.8 | 14346 | 42.4 / 91.7 | OOB171/premat39/stepcap35 |
| DQN | K7-D | 49.2% -> 52.2% | 0.4725 | 12166 | 7593 / 171.5 | 14547 | 44.3 / 94.6 | OOB154/stepcap42/premat43 |
| SAC | K8-B | 43.2% -> 52.4% | 0.4784 | 10892 | 6960 / 160.2 | 13283 | 43.4 / 89.6 | OOB157/premat48/stepcap33 |
| SAC | K8-A | 41.6% -> 50.6% | 0.4701 | 8579 | 5675 / 138.7 | 11215 | 40.9 / 79.2 | OOB187/premat46/stepcap14 |
| SAC | K7-D | 45.2% -> 42.8% | 0.4005 | 8147 | 5141 / 141.4 | 12012 | 36.4 / 69.5 | OOB245/stepcap5/premat36 |
| TD3 | K8-B | 46.0% -> 49.4% | 0.4515 | 10575 | 6884 / 164.9 | 13936 | 41.7 / 82.4 | OOB207/premat26/stepcap20 |
| TD3 | K8-A | 46.6% -> 47.8% | 0.4397 | 10048 | 6402 / 165.8 | 13393 | 38.6 / 78.3 | OOB205/stepcap19/premat37 |
| TD3 | K7-D | 49.0% -> 49.6% | 0.4537 | 10250 | 6816 / 164.7 | 13742 | 41.4 / 79.4 | OOB190/stepcap16/premat46 |

- K8-B average reward == SR*(1-D_success_avg/80000) identity holds; all failure complete rewards are exactly 0.
- Early trend: K8-B SR rose from block1 to block3 in all three (DQN +3.8pp, SAC +9.2pp, TD3 +3.4pp); K8-B SAC/TD3 SR at block3 higher than K8-A/K7-D, while K8-B SAC success-latency remains higher (6960 ms) than K8-A (5675) / K7-D (5141). Failure steps did not shorten in K8-B block3 for SAC/TD3 (SAC 82.0->89.6; TD3 89.6->82.4; DQN 92.1->97.6), unlike K7-D/K8-A fast-failure shortening; final first500-vs-last500 diagnosis pending.
