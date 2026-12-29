# Route C Batch128 Training Stage Report — Episode 2000

Generated: 2026-12-29 11:02:53

- All three Batch128 runs reached >= 2000 episodes; partial stage metrics (training-stage only; final report uses full 6000 rows and raw Ep5501–6000).

| Algorithm | Rows | Last500 Reward | Last500 Reward Std | Last500 SR | Last500 L(ms) | Last500 Training SLE | Total Env Steps | Total Updates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ddqn_b128 | 2000 | 0.566901 | 0.094153 | 50.00% | 164.767 | 0.314637 | 135234 | 33308 |
| dqn_b128 | 2000 | 0.561637 | 0.096435 | 48.20% | 168.473 | 0.299291 | 135630 | 33407 |
| ddpg_b128 | 2000 | 0.582020 | 0.087506 | 47.40% | 159.879 | 0.303489 | 131674 | 32419 |

Stage metrics/windows/reward curves are under `stages/route_c_ep2000/`.
