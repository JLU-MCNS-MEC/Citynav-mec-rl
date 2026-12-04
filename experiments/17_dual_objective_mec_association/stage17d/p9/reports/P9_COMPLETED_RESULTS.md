# P9 completed experiments — MA100 curves

Completed runs included: P9-A DQN/PPO/SAC (linear 0.3), C1-DQN
(success-gated inverse), C2-DQN (ungated inverse). C3-SAC has now completed and is included; C3-DQN/PPO are also
completed but the requested aggregate adds the C3-SAC curve only.

Figure: `figures/p9_completed_ma100.png`; data: `reports/completed_ma100.csv`
(100-episode rolling means).

| Experiment | Last500 reward | Δ vs first500 | Last500 SR | Last500 E2E | Last500 Regret | Dev4000 reward | Dev4000 SR |
|---|---:|---:|---:|---:|---:|---:|---:|
| P9-A DQN | 0.1972 | +3.8% | 54.4% | 11.56 s | 73.8 ms | 0.3713 | 58.0% |
| P9-A PPO | 0.1880 | +0.2% | 58.4% | 13.20 s | 89.8 ms | 0.3497 | 61.0% |
| P9-A SAC | 0.2291 | −2.8% | 51.4% | 9.50 s | 53.1 ms | 0.2648 | 55.0% |
| C1-DQN | 0.8629 | −0.8% | 54.2% | 13.00 s | 85.8 ms | 0.9331 | 62.0% |
| C2-DQN | 0.9566 | −3.6% | 51.2% | 13.19 s | 79.5 ms | 0.9876 | 56.7% |
| C3-SAC | −2.4557 | +1.3% | 53.8% | 10.68 s | 38.5 ms | −8.147 (G_ref 2.363) | 60.3% |

Reward scales differ across reward designs (P9-A linear 0.3 vs C1/C2 inverse):
reward panels are separated; cross-experiment comparisons should use SR,
cumulative E2E, step latency, and Latency Regret. All curves are unsmoothed raw
history aggregated by a 100-episode rolling mean.

Key observations:
- P9-A SAC has the lowest E2E/step latency/Regret but its SR falls to 51.4% in
  the last block (Dev 55.0%), so latency gains are not a clean joint
  SR+latency improvement.
- P9-A DQN and PPO do not improve E2E or Regret materially; PPO's deterministic
  Dev was locked to node2/TS.
- C1/C2 DQN lower latency somewhat relative to their first blocks but SR falls
  and paired Dev successful-task delays remain >1 s slower than Fixed-Large
  (C1 +1.55 s, C2 +1.15 s).
- C3-SAC final Dev-4000: SR 60.3%, E2E 10.35 s, paired delay **−723 ms vs
  Fixed-Large and −313 ms vs Max-Quality** (faster), but its SR is slightly
  below both fixed references (62.7%/61.7%). It is the first near-joint
  trade-off but does not dominate the fixed baselines; the C3 reward includes
  a fixed −10 offset, so its reward is not comparable to C1/C2.
