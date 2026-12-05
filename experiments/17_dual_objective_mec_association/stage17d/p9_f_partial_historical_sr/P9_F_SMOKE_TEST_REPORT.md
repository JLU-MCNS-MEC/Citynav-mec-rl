# P9-F smoke test report

40 episodes each, beta=0.5, weight1.0, 300m, no Dev:

| Algorithm | Updates | Mean Reward | Latency term | Success term | G_ref | NaN |
|---|---:|---:|---:|---:|---:|---:|
| DQN | 178 | -8.350 | -8.649 | +0.299 | 1.851 | 0 |
| SAC | 181 | -8.404 | -8.689 | +0.284 | 1.886 | 0 |

The success term is ~0.3, substantially larger than P9-E's ~0.0, confirming
beta=0.5 takes effect. No NaN/Inf/OOM.
