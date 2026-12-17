# K8-B 4000-Episode Milestone Report + TD3 Completion (2026-12-17 21:20 UTC+8)

TD3 completed 5000 episodes (DONE at ~21:17); DQN/SAC in block 9/phase 9. Correctness for all 3 algorithms to date: max |reward identity| <= 7.8e-16; failure reward max |reward| <= 7.8e-16; buffer mismatch 0; terminal events all 1; failure compensation vs D_i/80000 error 0.

## Block8 (3501-4000) K8-B vs K8-A/K7-D (unified Reference-K8B)

| Algo | Exp | SR | K8-B ref reward | D_all_avg ms | Success D / single-step ms | SR-weighted success D ms | Failure steps | Failure D ms | Failure types |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| DQN | K8-B | 53.0% | 0.4736 | 12999 | 8516 / 180.6 | 16067 | 101.8 | 18055 | OOB149/stepcap46/premat40 |
| DQN | K8-A | 52.2% | 0.4800 | 10262 | 6430 / 159.9 | 12317 | 87.0 | 14448 | OOB202/premat25/stepcap12 |
| DQN | K7-D | 52.8% | 0.4775 | 11836 | 7653 / 166.8 | 14493 | 97.1 | 16515 | OOB175/stepcap29/premat32 |
| SAC | K8-B | 55.6% | 0.5076 | 10852 | 6958 / 147.4 | 12515 | 94.7 | 15727 | OOB158/stepcap30/premat34 |
| SAC | K8-A | 41.4% | 0.3886 | 7351 | 4916 / 134.3 | 11875 | 66.5 | 9072 | OOB266/premat27/stepcap0 |
| SAC | K7-D | 40.2% | 0.3791 | 6895 | 4550 / 126.7 | 11318 | 63.9 | 8472 | OOB268/premat31/stepcap0 |
| TD3 | K8-B | 46.2% | 0.4329 | 7247 | 5041 / 126.9 | 10911 | 69.3 | 9142 | OOB240/premat28/stepcap1 |
| TD3 | K8-A | 37.4% | 0.3535 | 7204 | 4376 / 132.7 | 11702 | 65.4 | 8893 | OOB286/premat26/stepcap1 |
| TD3 | K7-D | 38.2% | 0.3611 | 6613 | 4372 / 130.6 | 11446 | 62.5 | 7999 | OOB285/premat23/stepcap1 |

## TD3 completed 5000 episodes (all / last500) vs K8-A/K7-D

| Algo | Exp | All5000 SR / K8-B ref / delay | Last500 SR / K8-B ref / success D / success step / SRw / failure steps |
|---|---|---|---|
| TD3 | K8-B | 45.3% / 0.4194 / D_avg 9216 | 42.2% / 0.3968 / 4771 ms / 122.0 ms / 11305 ms / 63.5 |
| TD3 | K8-A | 42.6% / 0.3950 / D_avg 8938 | 37.6% / 0.3570 / 4048 ms / 121.7 ms / 10766 ms / 60.5 |
| TD3 | K7-D | 43.7% / 0.4056 / D_avg 8684 | 39.0% / 0.3707 / 3951 ms / 121.9 ms / 10131 ms / 61.6 |

- TD3 K8-B last500 SR higher than K8-A/K7-D (+4.6pp/+3.2pp), but success D higher (4771 vs 4048/3951 ms) and failure steps slightly higher (63.5 vs 60.5/61.6); OOB still dominant (248/331 failures last500). Final fast-failure and decomposition analysis after all three complete.
