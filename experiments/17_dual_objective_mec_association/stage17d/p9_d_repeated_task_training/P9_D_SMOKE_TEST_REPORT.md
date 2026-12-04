# P9-D smoke test report

40 episodes each with explicit `--delay-weight 1.0`:

| Algorithm | Updates | Mean reward | Mean latency term | Mean success term | History SR end | NaN |
|---|---:|---:|---:|---:|---:|---:|
| DQN | 206 | -8.704 | -8.808 | +0.104 | 0.590 | 0 |
| SAC | 107 | -8.585 | -8.584 | -0.001 | 0.462 | 0 |

Reward magnitude confirms the intended 1.0 latency weight (not C3's 0.3).
No NaN/Inf/OOM; history SR updated across episodes.
