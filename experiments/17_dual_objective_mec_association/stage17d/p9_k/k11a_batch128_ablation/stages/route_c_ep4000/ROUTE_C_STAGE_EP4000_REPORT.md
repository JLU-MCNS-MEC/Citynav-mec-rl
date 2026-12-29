# Route C Batch128 Training Stage Report — Episode 4000

Generated: 2026-12-29 12:15:32

- All three Batch128 runs reached >= 4000 episodes; partial stage metrics (training-stage only; final report uses full 6000 rows and raw Ep5501–6000).

| Algorithm | Rows | Last500 Reward | Last500 Reward Std | Last500 SR | Last500 L(ms) | Last500 Training SLE | Total Env Steps | Total Updates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ddqn_b128 | 4000 | 0.616968 | 0.090940 | 50.40% | 145.472 | 0.339034 | 267041 | 66260 |
| dqn_b128 | 4000 | 0.588488 | 0.106524 | 52.40% | 157.706 | 0.338065 | 271108 | 67277 |
| ddpg_b128 | 4000 | 0.653512 | 0.089915 | 49.80% | 132.913 | 0.349071 | 268253 | 66564 |

Stage metrics/windows/reward curves are under `stages/route_c_ep4000/`.
