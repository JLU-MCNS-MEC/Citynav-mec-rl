# K8-A 1000-Episode Milestone Report (2026-12-17 15:33 UTC+8)

Five algorithms are training concurrently (DQN GPU0; SAC+DDPG GPU1; TD3+PPO GPU2). DQN/SAC/TD3 completed 1000 episodes and two eta updates each; DDPG/PPO are in phase 1 (eta=25000 ms, <100 episodes at check time).

## DQN/SAC/TD3: block1 (E1-500) -> block2 (E501-1000)

| Algo | SR b1->b2 | D_avg ms b1->b2 | SR-weighted E2E ms b1->b2 | success D ms | success single-step ms | failure D ms | failure single-step ms | failure mean steps | eta after b1 -> after b2 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| DQN | 46.2% -> 53.2% | 12928 -> 12105 | 27983 -> 22754 | 7894 -> 8043 | 179.7 -> 174.0 | 17251 -> 16723 | 183.9 -> 184.1 | 93.8 -> 90.8 | 27982.8 -> 22754.0 |
| SAC | 41.6% -> 49.0% | 11266 -> 9468 | 27081 -> 19323 | 6402 -> 6256 | 166.8 -> 150.0 | 14730 -> 12554 | 176.4 -> 154.1 | 83.5 -> 81.5 | 27081.2 -> 19322.9 |
| TD3 | 46.6% -> 55.0% | 12292 -> 11808 | 26379 -> 21469 | 7546 -> 7635 | 178.3 -> 170.3 | 16435 -> 16908 | 181.3 -> 176.9 | 90.7 -> 95.6 | 26378.6 -> 21468.6 |

- eta update at ep1000 uses block2 own completed episodes: eta_next = D_avg_k / SR_k exactly (no clipping/smoothing/warnings).
- Failure type counts b2: DQN OOB149/premature48/stepcap37; SAC OOB209/premature33/stepcap13; TD3 OOB158/premature32/stepcap35. Out-of-bounds remains dominant; failure steps are roughly flat (DQN/SAC slightly down, TD3 slightly up); success single-step latency decreased for all three. Full first500 vs last500 fast-failure diagnosis will be produced at 5000 episodes.
- DDPG/PPO current (phase 1, eta=25000): M100 check at 15:33 shows DDPG SR 47.0%, D_avg 13374 ms, SRw 28463 ms, failure steps 93.8; PPO SR 50.5%, D_avg 12274 ms, SRw 24282 ms, failure steps 92.9. First eta update will occur at episode 500.
