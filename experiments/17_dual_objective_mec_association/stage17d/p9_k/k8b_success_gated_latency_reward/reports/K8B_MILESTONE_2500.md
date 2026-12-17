# K8-B 2500-Episode Milestone Report (2026-12-17 20:23 UTC+8)

DQN/SAC/TD3 completed block 5 (E2001-2500) and are in phase 6. Correctness across logged episodes: max |reward identity| <= 7.8e-16; failure reward max |reward| <= 7.8e-16; buffer mismatch 0; failure terminal compensation vs D_i/80000 error 0; terminal_events all 1.

## Block1 -> Block5 vs K8-A/K7-D at same blocks (unified Reference-K8B recomputed)

| Algo | Exp | SR b1->b5 | K8-B ref reward b5 | D_all_avg b5 ms | Success D / single-step b5 ms | SR-weighted success D b5 ms | Success/failure steps b5 | Failure types b5 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| DQN | K8-B | 49.0% -> 53.0% | 0.4759 | 12736 | 8170 / 177.1 | 15415 | 44.0 / 96.5 | OOB153/stepcap45/premat37 |
| DQN | K8-A | 46.2% -> 50.8% | 0.4625 | 11521 | 7170 / 171.4 | 14115 | 41.9 / 89.9 | OOB176/stepcap31/premat39 |
| DQN | K7-D | 49.2% -> 52.4% | 0.4735 | 11718 | 7711 / 168.7 | 14715 | 44.2 / 88.7 | OOB169/stepcap29/premat40 |
| SAC | K8-B | 43.2% -> 55.0% | 0.5030 | 11272 | 6843 / 149.9 | 12442 | 40.4 / 99.8 | OOB142/stepcap46/premat37 |
| SAC | K8-A | 41.6% -> 45.6% | 0.4262 | 7647 | 5227 / 136.0 | 11462 | 37.4 / 68.9 | OOB241/premat28/stepcap3 |
| SAC | K7-D | 45.2% -> 41.6% | 0.3903 | 7198 | 4939 / 134.6 | 11872 | 32.4 / 61.7 | OOB255/premat36/stepcap1 |
| TD3 | K8-B | 46.0% -> 46.8% | 0.4332 | 8962 | 5942 / 146.8 | 12696 | 36.7 / 74.8 | OOB220/premat35/stepcap11 |
| TD3 | K8-A | 46.6% -> 43.4% | 0.4004 | 9097 | 6200 / 158.3 | 14286 | 37.7 / 70.8 | OOB239/premat35/stepcap9 |
| TD3 | K7-D | 49.0% -> 46.8% | 0.4350 | 8285 | 5644 / 150.8 | 12061 | 38.1 / 70.4 | OOB227/premat29/stepcap10 |

- Early trend: K8-B block5 SR: DQN 53.0%, SAC 55.0%, TD3 46.8%; K8-B SAC/TD3 failure steps not collapsing like K7-D/K8-A (SAC 82.0->99.8 vs K7-D 61.7; TD3 74.8 vs K7-D 70.4), OOB counts lower in K8-B SAC (142 vs K7-D 255/K8-A 241) but DQN/TD3 OOB still dominant. Success latency in K8-B block5 is higher than K7-D/K8-A for DQN/SAC, similar/lower for TD3. Final first500-vs-last500 diagnosis pending.
