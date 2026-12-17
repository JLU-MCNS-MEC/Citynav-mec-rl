# K8-A 500-Episode Milestone Report (2026-12-17 15:10:10 UTC+8)

All three algorithms completed their first 500-episode block and applied the first eta update (eta_0=25000 ms; update uses own completed 500-episode block; no SR=0 warning).

| Algo | Eps at check | Block1 SR | Block1 D_avg ms | Block1 SR-weighted E2E ms | Block1 success D / single-step ms | Block1 failure D / single-step ms | Block1 success/failure steps | Block1 failure types | eta_next ms |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| DQN | 504 | 46.2% | 12928 | 27983 | 7894 / 179.7 | 17251 / 183.9 | 43.9 / 93.8 | OOB 195, premat 32, stepcap 42 | 27982.8 |
| SAC | 535 | 41.6% | 11266 | 27081 | 6402 / 166.8 | 14730 / 176.4 | 38.4 / 83.5 | OOB 235, premat 34, stepcap 23 | 27081.2 |
| TD3 | 512 | 46.6% | 12292 | 26379 | 7546 / 178.3 | 16435 / 181.3 | 42.3 / 90.7 | OOB 181, premat 47, stepcap 39 | 26378.6 |

- Eta update formula verified: eta_next = D_avg_k / SR_k exactly; values finite, positive, no clipping/smoothing.
- Fast-failure observation at block1: failure steps ~83-94, dominated by out_of_bounds (181-235 of 267-292 failures); early failure pattern is present already in training block 1 (formal fast-failure comparison first500 vs last500 and vs K7-D will be completed at 5000 episodes).
- Reward identity/buffer checks: max |reward identity diff| <= 5.6e-16; all buffer_reward_matches_log true; no NaN/Inf.
- Current M100 (monitor): DQN SR 45.0% D_avg 13398 ms SRw 29774 ms; SAC SR 47.0% D_avg 10082 ms SRw 21451 ms; TD3 SR 41.0% D_avg 12060 ms SRw 29415 ms (trailing 100 episodes, still largely phase 1/early phase 2).
- Progress: DQN 504/5000, SAC 535/5000, TD3 512/5000; GPU0/1/2 ~13.7-14.4 GB each; no anomalies; pipeline normal.
