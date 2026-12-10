# P9-G revised — G1-C results (a=0.01, b=0.99; DQN/SAC/PPO)

Reward: `a*S + b*(1 - D/D_upper)`, a=0.01, b=0.99, D_upper=80000 ms,
gamma=1, 1000 Train tasks × 4 rounds, five frozen stage14r experts.
No 2498-task closed-loop evaluation for G1-C (per user instruction).

## Final MA100 (last 100 episodes)

| run | reward MA100 | SR MA100 | E2E MA100 (ms) | Regret MA100 (ms) | unified g_ref |
|---|---:|---:|---:|---:|---:|
| G1-C-DQN | 0.907 | 49.0% | 7122.0 | 51.0 | 0.8268 |
| G1-C-SAC | 0.915 | 46.0% | **6461.0** | **26.4** | **0.8274** |
| G1-C-PPO | 0.878 | 42.0% | 9384.0 | 83.0 | 0.7902 |

## MA100 at 500-episode milestones (SR / cumulative E2E)

| run | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 | 4000 |
|---|---|---|---|---|---|---|---|---|
| C-DQN | 43% / 12.8s | 48% / 11.7s | 50% / 10.1s | 50% / 10.3s | 60% / 8.2s | 38% / 10.5s | 40% / 9.2s | 49% / 7.1s |
| C-SAC | 33% / 10.8s | 45% / 8.9s | 49% / 6.8s | 49% / 6.9s | 51% / 5.9s | 44% / 7.1s | 48% / 7.0s | 46% / 6.5s |
| C-PPO | 45% / 10.8s | 40% / 11.6s | 40% / 9.3s | 52% / 10.7s | 52% / 8.6s | 41% / 10.7s | 38% / 10.5s | 42% / 9.4s |

## Observations

- C-SAC delivers the lowest cumulative E2E of all G1 experiments
  (6461 ms) and the lowest latency regret (26.4 ms), with the best unified
  reference reward (0.8274); its final SR is 46.0%.
- C-DQN reaches a similar E2E (7122 ms) with a higher final SR (49.0%).
- C-PPO is weaker on both: SR 42.0%, E2E 9384 ms, regret 83.0 ms.
- The b=0.99 group did not collapse into early-failure behaviour: SR stayed
  in the 42–49% range while E2E fell to 6.5–7.1 s (vs 8.4–12.2 s in A/B),
  though it remains below A-PPO's 61% SR.
- All curves still oscillate strongly; C-SAC is the most delay-stable.

## Figures

- `reports/plots/g1_c/G1-C_summary_3panel.png` (reward / SR / E2E)
- `reports/plots/g1_c/G1-C_reward_ma100.png`, `G1-C_sr_ma100.png`,
  `G1-C_e2e_ms_ma100.png`, `G1-C_regret_ma100.png`, `G1-C_gref_ma100.png`
- Colors: DQN blue, SAC orange, PPO green.
