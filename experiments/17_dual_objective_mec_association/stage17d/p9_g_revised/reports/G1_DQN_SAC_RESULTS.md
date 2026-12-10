# P9-G revised — G1 DQN/SAC results (4000 episodes)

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
| G1-B-DQN | 0.724 | 47.0% | 10505.8 | 66.4 | 0.7889 |
| G1-B-SAC | 0.755 | 52.0% | 8825.0 | 56.1 | 0.8158 |

`g_ref = 0.2*S + 0.8*(1 - D/80000)` is the unified reference (logging only).

## MA100 at 500-episode milestones (SR / cumulative E2E)

| run | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 | 4000 |
|---|---|---|---|---|---|---|---|---|
| A-DQN | 42% / 12.8s | 46% / 13.9s | 47% / 10.8s | 47% / 11.3s | 58% / 8.7s | 43% / 13.0s | 41% / 11.9s | 48% / 9.6s |
| A-SAC | 37% / 11.2s | 47% / 10.7s | 50% / 8.6s | 48% / 9.3s | 51% / 8.6s | 38% / 10.1s | 48% / 9.3s | 48% / 8.4s |
| B-DQN | 42% / 12.3s | 38% / 12.9s | 48% / 11.5s | 54% / 11.2s | 57% / 10.5s | 45% / 11.4s | 48% / 12.8s | 47% / 10.5s |
| B-SAC | 39% / 12.5s | 39% / 10.9s | 51% / 8.9s | 57% / 9.8s | 54% / 9.6s | 38% / 11.4s | 46% / 10.5s | 52% / 8.8s |

## Observations

- Relative to the first 500 episodes, all four runs improved both SR and
  cumulative E2E by the end (joint improvement), but the curves oscillate
  strongly (e.g. B-SAC 57% at 2000 → 38% at 3000 → 52% at 4000); there is no
  stable convergence yet.
- SAC consistently achieves much lower E2E and latency regret than DQN at
  comparable SR; SAC is the better delay-side learner in both groups.
- G1-B-SAC has the best unified reference reward (0.8158) and the highest
  final SR (52.0%); G1-A-SAC has the lowest E2E (8351 ms) and regret (37.8 ms).
- G1-B-DQN is the weakest on the unified metric (0.7889) with the highest E2E
  (10506 ms).
- The A group (b=0.8) leans toward delay, the B group (b=0.636) toward
  success — consistent with the weight design, but neither group shows a
  clean, sustained joint improvement across all milestones yet.

## Figures

- G1-A (DQN blue, SAC orange): `reports/plots/g1_dqn_sac/G1-A_summary_3panel.png`,
  `G1-A_reward_ma100.png`, `G1-A_sr_ma100.png`, `G1-A_e2e_ms_ma100.png`,
  `G1-A_regret_ma100.png`, `G1-A_gref_ma100.png`
- G1-B: same filenames with `G1-B_` prefix.
- Cross-group: `cross_reward_ma100.png`, `cross_sr_ma100.png`,
  `cross_e2e_ms_ma100.png`, `cross_regret_ma100.png`, `cross_gref_ma100.png`.

## Status

- PPO runs (A/B) are still training and are not included in this report.
- 2498-task closed-loop eval: A-SAC and B-SAC are running; DQN/PPO evals are
  intentionally not executed (per user instruction 2026-12-10).
