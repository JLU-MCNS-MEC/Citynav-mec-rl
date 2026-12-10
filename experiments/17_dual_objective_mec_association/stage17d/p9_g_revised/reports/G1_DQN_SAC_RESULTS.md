# P9-G revised — G1 results (DQN / SAC / PPO, 4000 episodes)

Reward: `a*S + b*(1 - D/D_upper)`, `D_upper = 200*400 = 80000 ms`, gamma=1,
stepwise budget difference + terminal `b + a*S`; 1000 Train tasks × 4 rounds;
five frozen 2026-12 Stage-14 retrain experts (pool `stage14r`).

| group | a | b |
|---|---:|---:|
| G1-A | 0.200 | 0.800 |
| G1-B | 0.364 | 0.636 |

## Final MA100 (last 100 episodes)

| run | reward MA100 | SR MA100 | E2E MA100 (ms) | Regret MA100 (ms) | unified g_ref |
|---|---:|---:|---:|---:|---:|
| G1-A-DQN | 0.800 | 48.0% | 9618.8 | 69.9 | 0.7998 |
| G1-A-SAC | 0.812 | 48.0% | 8351.3 | 37.8 | 0.8125 |
| G1-A-PPO | 0.820 | **61.0%** | 10179.0 | 74.9 | **0.8202** |
| G1-B-DQN | 0.724 | 47.0% | 10505.8 | 66.4 | 0.7889 |
| G1-B-SAC | 0.755 | 52.0% | 8825.0 | 56.1 | 0.8158 |
| G1-B-PPO | 0.729 | 52.0% | 12172.0 | 91.6 | 0.7823 |

`g_ref = 0.2*S + 0.8*(1 - D/80000)` is the unified reference (logging only).

## MA100 at 500-episode milestones (SR / cumulative E2E)

| run | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 | 4000 |
|---|---|---|---|---|---|---|---|---|
| A-DQN | 42% / 12.8s | 46% / 13.9s | 47% / 10.8s | 47% / 11.3s | 58% / 8.7s | 43% / 13.0s | 41% / 11.9s | 48% / 9.6s |
| A-SAC | 37% / 11.2s | 47% / 10.7s | 50% / 8.6s | 48% / 9.3s | 51% / 8.6s | 38% / 10.1s | 48% / 9.3s | 48% / 8.4s |
| A-PPO | 47% / 13.9s | 48% / 13.9s | 57% / 13.3s | 53% / 12.6s | 64% / 10.8s | 50% / 13.5s | 50% / 13.0s | 61% / 10.2s |
| B-DQN | 42% / 12.3s | 38% / 12.9s | 48% / 11.5s | 54% / 11.2s | 57% / 10.5s | 45% / 11.4s | 48% / 12.8s | 47% / 10.5s |
| B-SAC | 39% / 12.5s | 39% / 10.9s | 51% / 8.9s | 57% / 9.8s | 54% / 9.6s | 38% / 11.4s | 46% / 10.5s | 52% / 8.8s |
| B-PPO | 47% / 13.1s | 41% / 12.7s | 55% / 11.7s | 51% / 11.8s | 58% / 10.3s | 55% / 14.8s | 55% / 12.7s | 52% / 12.2s |

## Closed-loop evaluation (2498 Val-Seen tasks)

Only SAC was evaluated, per user instruction 2026-12-10 (no further DRL
closed-loop tests; DQN/PPO evals intentionally not run).

| run | SR | OSR | SPL | NE (m) | E2E mean (ms) | Latency regret (ms) |
|---|---:|---:|---:|---:|---:|---:|
| G1-A-SAC | 45.72% | 47.64% | 42.16% | 85.06 | 8466.5 | 33.72 |
| G1-B-SAC | 47.12% | 48.88% | 43.32% | 84.15 | 10013.2 | 58.08 |

## Observations

- A-PPO ends with the best SR (61.0%) and best unified reference (0.8202),
  with a late surge after 3500 episodes; its E2E (10179 ms) is comparable to
  A-DQN but above A-SAC.
- A-SAC keeps the lowest cumulative E2E (8351 ms) and lowest latency regret
  (37.8 ms), with the same final SR as A-DQN.
- B-SAC is the best balanced B run (SR 52.0%, E2E 8825 ms, g_ref 0.8158);
  B-PPO/B-DQN lag on the unified metric.
- All curves oscillate strongly; the late-window gains (e.g. A-PPO
  50%→61%) are real but not yet a stable convergence pattern.
- Closed-loop SR is lower than train MA100 (A-SAC 45.72% vs 48.0%,
  B-SAC 47.12% vs 52.0%), consistent with the train/Val-Seen distribution
  gap; the SAC closed-loop E2E stays in the 8.5–10.0 s range.

## Figures

Per-group three-panel (reward / SR / E2E) and per-metric MA100:
`reports/plots/g1_dqn_sac/G1-A_summary_3panel.png`,
`G1-A_reward_ma100.png`, `G1-A_sr_ma100.png`, `G1-A_e2e_ms_ma100.png`,
`G1-A_regret_ma100.png`, `G1-A_gref_ma100.png`; same for `G1-B_`.
Cross-group: `cross_reward_ma100.png`, `cross_sr_ma100.png`,
`cross_e2e_ms_ma100.png`, `cross_regret_ma100.png`, `cross_gref_ma100.png`.
Colors: DQN blue, SAC orange, PPO green; G1-A solid, G1-B dashed.

## Status

- G1-A/B DQN/SAC/PPO all complete (4000 episodes).
- G1-C (a=0.01, b=0.99) running on GPU0 (DQN+PPO) and GPU2 (SAC);
  no closed-loop evaluation will be run for G1-C.
