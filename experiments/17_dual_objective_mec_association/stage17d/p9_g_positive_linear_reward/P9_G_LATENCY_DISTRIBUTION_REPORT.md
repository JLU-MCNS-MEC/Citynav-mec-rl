# P9-G latency distribution and Dref

Source: all real P9-D DQN/SAC, P9-E DQN/SAC and partial P9-F histories
(18,294 episodes; no Val-Seen).

| Set | n | mean | P25 | P50 | P75 | P90 | P95 | P99 | max | >20s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 18,294 | — | 3631 | 7387 | 13502 | 25379 | 31612 | 36785 | 48256 | 13.96% |
| Success | 9,584 | 6882 | — | — | — | — | 17775 | — | — | 2.94% |
| Failure | 8,710 | 13961 | — | — | — | — | 33952 | — | — | 26.08% |

More than 5% exceed 20s, so the instruction's fallback applies: P95=31,612 ms
rounded up to the next 5 s multiple = **35,000 ms**. Both DQN and SAC use this
fixed scale; it is not changed during training.

Reference rewards at Dref=35s:

| D | success | failure |
|---:|---:|---:|
| 0 s | 3.000 | 2.000 |
| 3 s | 2.829 | 1.829 |
| 6 s | 2.657 | 1.657 |
| 10 s | 2.429 | 1.429 |
| 15 s | 2.143 | 1.143 |
| 20 s | 1.857 | 0.857 |
| 25 s | 1.571 | 0.571 |
| 30 s | 1.286 | 0.286 |
| 35 s | 1.000 | 0.000 |

Note: a short failure can still outscore a long success (e.g. 3s failure 1.829
vs 30s success 1.286); this known limitation is monitored via SR, failure
lengths and failure reasons.
