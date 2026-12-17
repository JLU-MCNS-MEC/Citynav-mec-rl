# K8-B 3000-Episode Milestone Report (2026-12-17 20:50 UTC+8)

DQN/SAC/TD3 completed block 6 (E2501-3000). Correctness across all logged episodes: max |reward identity| <= 7.8e-16; failure reward max |reward| <= 7.8e-16; buffer mismatch 0; failure compensation vs D_i/80000 error 0; terminal_events all 1.

## Block6 (2501-3000): K8-B vs K8-A/K7-D at same block (unified Reference-K8B recomputed)

| Algo | Exp | SR | K8-B ref reward | D_all_avg ms | Success D / single-step ms | SR-weighted success D ms | Failure steps | Failure D ms | Failure types |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| DQN | K8-B | 50.8% | 0.4541 | 13736 | 8481 / 182.4 | 16694 | 104.1 | 19163 | OOB162/stepcap54/premat30 |
| DQN | K8-A | 49.0% | 0.4452 | 12039 | 7308 / 170.6 | 14914 | 94.3 | 16584 | OOB179/premat38/stepcap38 |
| DQN | K7-D | 48.8% | 0.4447 | 12236 | 7099 / 170.3 | 14548 | 94.1 | 17131 | OOB185/premat36/stepcap35 |
| SAC | K8-B | 52.4% | 0.4774 | 12373 | 7111 / 154.2 | 13571 | 106.1 | 18165 | OOB151/stepcap49/premat38 |
| SAC | K8-A | 41.2% | 0.3864 | 7785 | 4970 / 137.5 | 12063 | 71.3 | 9758 | OOB257/stepcap5/premat32 |
| SAC | K7-D | 38.2% | 0.3596 | 7422 | 4690 / 132.7 | 12276 | 64.8 | 9111 | OOB276/premat30/stepcap3 |
| TD3 | K8-B | 42.6% | 0.3957 | 8541 | 5691 / 143.8 | 13359 | 73.1 | 10656 | OOB239/stepcap11/premat37 |
| TD3 | K8-A | 37.0% | 0.3461 | 8241 | 5168 / 142.6 | 13968 | 65.6 | 10046 | OOB275/premat38/stepcap2 |
| TD3 | K7-D | 40.6% | 0.3800 | 8417 | 5120 / 141.7 | 12612 | 73.0 | 10671 | OOB261/premat29/stepcap7 |

- Fast-failure trend at block6: K8-B SAC failure steps 106.1 (vs K8-A 71.3 / K7-D 64.8) and DQN 104.1 (vs 94.3/94.1), TD3 73.1 (~same as K7-D 73.0); K8-B failure D remains higher and step_cap counts higher for DQN/SAC; K8-B OOB counts slightly lower for DQN/SAC but failure durations are longer — early evidence that failure early-termination incentive is weakened, while success-latency in K8-B is higher than K8-A/K7-D for DQN/SAC (SR higher for DQN/SAC/TD3 vs K8-A/K7-D in this block).
