# P7-B fixed-policy controls (same first 1,000 P6 tasks)

All policies were run with no learning on the identical task order and seed.
Frozen-PPO is the P6 R3 PPO best checkpoint, evaluated greedily.

## Final metrics

| Policy | Reward | SR | Cumulative delay | MA100 reward relstd | Within ±5% of mean | Fallback |
|---|---:|---:|---:|---:|---:|---:|
| Max-Quality | **0.520** | **58.7%** | 10.66 s | 9.1% | 45.0% | 0 |
| Fixed-TS | 0.520 | 58.7% | 10.66 s | 9.1% | 45.0% | 0 |
| Fixed-Large | 0.517 | 58.3% | 10.57 s | 9.1% | 34.4% | 0 |
| Frozen-PPO (P6 R3) | 0.511 | 58.6% | 11.96 s | 9.8% | 29.0% | 0 |
| Random | 0.460 | 53.9% | 12.63 s | 12.6% | 24.1% | 0 |
| Max-Rate | 0.452 | 49.1% | **6.23 s** | 7.6% | 54.2% | 0 |
| Min-Latency | 0.447 | 48.5% | **6.08 s** | 8.0% | 45.1% | 0 |
| Fixed-Small | 0.350 | 41.2% | 9.87 s | 16.7% | 31.0% | 0 |

- Max-Quality and Fixed-TS are numerically identical (same expert choice).
- Fixed policies differ strongly in SR/delay trade-off: Min-Latency/Max-Rate
  minimize delay but lose 5–7 SR points; Fixed-Small is clearly worse.
- Even fixed policies have MA100 relative std 7.6–16.7% and only 24–54% of
  MA100 values within ±5% of their mean, so task difficulty/order alone
  produces substantial fluctuation.

## Correlation / task difficulty

- Mean pairwise per-episode reward correlation across fixed policies: **0.543**.
- Max-Quality correlations: Random 0.552, Max-Rate 0.553, Min-Latency 0.559,
  Fixed-Small 0.419, Fixed-Large 0.504, Frozen-PPO 0.706.
- The common component is consistent with shared task difficulty; it is not
  specific to DRL.

## DRL vs fixed policies (ΔG, same task order; unshaped return)

| DRL | Fixed | Mean ΔG | Last-100 ΔG |
|---|---|---:|---:|
| P6 R3 PPO | Max-Quality/TS | **−0.023** | **−0.183** |
| P6 R3 PPO | Fixed-Large | −0.022 | −0.114 |
| P6 R3 PPO | Frozen-PPO | −0.015 | −0.101 |
| P6 R3 PPO | Random | +0.030 | −0.066 |
| P6 R3 DQN | Max-Quality/TS | −0.047 | −0.176 |
| P6 R3 DQN | Random | +0.006 | −0.058 |

The DRL training curve is only above Random/Max-Rate in the early phase; it
falls below them and below the fixed expert baselines late. **P6 DRL does not
show a sustained gain over fixed Max-Quality/TS.**

Figures: `p7b/results/fixed_policy_ma100.png`,
`policy_correlation.png`, `delta_g_ma100.png`.
