# P9 Dev-300 fixed-policy baselines

Recomputed from P8 per-task Dev-300 records with the P9 reward
`SR - 0.3*D_sum/10000`:

| Policy | P9 Reward | SR | Delay |
|---|---:|---:|---:|
| Max-Rate | **0.3207** | 52.3% | 6.75 s |
| Fixed-Large | 0.3151 | 62.7% | 10.38 s |
| Min-Latency | 0.3053 | 49.0% | 6.16 s |
| Max-Quality / Fixed-TS | 0.2831 | 61.7% | 11.12 s |
| Random | 0.1773 | 55.7% | 12.65 s |

The values match the user-provided P9 references exactly. P8-reward values
remain in `p8/runs/baselines` for cross-stage comparison only.
