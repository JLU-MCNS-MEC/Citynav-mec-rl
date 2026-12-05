# P9-D vs P9-E MA100 comparison

Figure: `figures/p9de_ma100.png`
Data: `reports/p9de_ma100.csv` (100-episode rolling means; no reset at round
boundaries; vertical dotted lines at episodes 1000/2000/3000).

| Experiment | Final Reward MA100 | G_ref | SR | E2E | Regret | Step latency |
|---|---:|---:|---:|---:|---:|---:|
| P9-D DQN (500m) | −8.42 | 2.15 | 57% | 10.23 s | 55.2 ms | 147.1 ms |
| P9-D SAC-fix (500m) | −8.17 | 2.33 | 52% | **8.71 s** | 46.1 ms | 136.1 ms |
| P9-E DQN (300m) | −8.44 | 2.14 | 56% | 9.37 s | 48.8 ms | 140.5 ms |
| P9-E SAC (300m) | −8.31 | 2.18 | 52% | 9.46 s | 54.6 ms | 145.0 ms |

Observations:
- 300m DQN has lower E2E/Regret than 500m DQN but slightly lower SR/Reward.
- 500m SAC-fix has the best E2E/Regret; 300m does not improve SAC.
- Curves remain volatile across all four rounds; no stable joint SR+latency
  improvement in either coverage setting. Round-4 paired analysis shows
  latency improvement but success-count losses for DQN and no consistent
  paired gain for SAC.
- All four runs are 4000/4000; no NaN/OOM/strategy collapse (SAC uses the
  corrected alpha schedule).
