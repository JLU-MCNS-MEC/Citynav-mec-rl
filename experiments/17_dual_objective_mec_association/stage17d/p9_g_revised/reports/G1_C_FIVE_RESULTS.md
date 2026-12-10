# P9-G revised — G1-C (a=0.01, b=0.99) five algorithms

1000 Train tasks × 4 rounds = 4000 episodes; five frozen stage14r experts
(TS ep19 best, SHA 92f7e9ca…); no 2498-task closed-loop evaluation for C.

## Final MA100 (last 100 episodes)

| run | reward MA100 | SR MA100 | E2E MA100 (ms) | Regret MA100 (ms) | unified g_ref |
|---|---:|---:|---:|---:|---:|
| C-DQN | 0.907 | 49.0% | 7122.0 | 51.0 | 0.8268 |
| C-SAC | 0.915 | 46.0% | 6461.0 | 26.4 | **0.8274** |
| C-PPO | 0.878 | 42.0% | 9384.0 | 83.0 | 0.7902 |
| C-TD3 | 0.917 | 41.0% | **6201.0** | 23.5 | 0.8200 |
| C-DDPG | 0.915 | 39.0% | 6368.0 | **21.6** | 0.8143 |

## 1000-episode milestones (SR / cumulative E2E)

| run | 1000 | 2000 | 3000 | 4000 |
|---|---|---|---|---|
| C-DQN | 48% / 11.7s | 50% / 10.3s | 38% / 10.5s | 49% / 7.1s |
| C-SAC | 45% / 8.9s | 49% / 6.9s | 44% / 7.1s | 46% / 6.5s |
| C-PPO | 40% / 11.6s | 52% / 10.7s | 41% / 10.7s | 42% / 9.4s |
| C-TD3 | 43% / 12.6s | 48% / 9.6s | 41% / 8.1s | 41% / 6.2s |
| C-DDPG | 41% / 11.1s | 49% / 9.5s | 41% / 8.2s | 39% / 6.4s |

## Degeneration watch

- TD3 and DDPG peak at 48–49% SR around 2000 episodes, then SR falls to
  41% / 39% while cumulative E2E keeps dropping to 6.2 / 6.4 s.  This is the
  "delay-only improvement" pattern the protocol warns about; their lower SR
  is not compensated by the (already small) delay gain over SAC.
- SAC keeps the best joint profile: 46% SR with 6.5 s E2E and 26 ms regret;
  DQN has the highest SR in C (49%) at 7.1 s.
- PPO is the weakest on delay (9.4 s, regret 83 ms) and SR 42%.
- On the unified g_ref, SAC (0.8274) is best, followed by DQN (0.8268) and
  TD3 (0.8200); PPO is lowest (0.7902).

## Figures

- `reports/plots/g1_c_five/G1-C_summary_3panel.png` (reward / SR / E2E)
- `G1-C_reward_ma100.png`, `G1-C_sr_ma100.png`, `G1-C_e2e_ms_ma100.png`,
  `G1-C_regret_ma100.png`, `G1-C_gref_ma100.png`
- Colors: DQN blue, SAC orange, PPO green, TD3 purple, DDPG brown.
