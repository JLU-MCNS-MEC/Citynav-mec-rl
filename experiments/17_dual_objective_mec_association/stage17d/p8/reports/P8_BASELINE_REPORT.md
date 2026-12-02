# P8 Dev-300 fixed-policy baselines (new reward)

Dev-300: order[4060:4360], 300 tasks; reward `S - 0.2*D_sum/10000`; greedy
association policies.

| Policy | Reward | SR | Cumulative delay | Mean steps |
|---|---:|---:|---:|---:|
| **Fixed-Large** | **0.419** | **62.7%** | 10.38 s | 71.2 |
| Max-Quality | 0.394 | 61.7% | 11.12 s | 76.6 |
| Fixed-TS | 0.394 | 61.7% | 11.12 s | 76.6 |
| Max-Rate | 0.388 | 52.3% | 6.75 s | 71.7 |
| Min-Latency | 0.367 | 49.0% | 6.16 s | 66.6 |
| Random | 0.304 | 55.7% | 12.65 s | 69.4 |

Max-Quality and Fixed-TS are identical. Under the new 10,000-ms reward scale,
Fixed-Large is the strongest fixed policy, ahead of Max-Quality/TS; this
differs from the old P7 80,000-ms scale and is the correct P8 reference.
