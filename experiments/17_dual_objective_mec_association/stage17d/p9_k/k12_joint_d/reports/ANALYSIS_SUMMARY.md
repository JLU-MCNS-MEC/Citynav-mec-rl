# K12-Joint-D Analysis Summary

- Generated: 2026-12-31 14:16:56 (Beijing)
- Running status: evaluation complete; all 18 Dev-300 candidate journals (5400 tasks) and 3 Val-Seen journals (7494 tasks) audited and analyzed; ETA: final report/figures remaining.

## Val-Seen 2498 full closed-loop results

| Algo | Ckpt ep | Avg Reward | SR% | Success single-step L (ms) | Success cumulative L (ms) | SLE | Mean P (W) | Mean B (MHz) | JointSat95 | JointExactMax | Mean task energy (J) | Mean tx energy (J) | Min remaining energy (J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-2x256 | 6000 | 0.768383 | 53.52 | 81.711 | 3988.403 | 0.436827 | 0.1829 | 9.1125 | 7.32% | 0.00% | 19646.21 | 0.9869 | 303692.83 |
| DDPG-2x256 | 5000 | 0.810532 | 53.64 | 63.649 | 3233.139 | 0.459607 | 0.1995 | 10.0000 | 99.35% | 94.50% | 20524.21 | 0.8145 | 305223.13 |
| TD3-2x256 | 5500 | 0.798665 | 42.03 | 62.698 | 2400.977 | 0.361040 | 0.1801 | 9.9999 | 79.02% | 43.47% | 15365.81 | 0.5363 | 306062.86 |

Training last500 vs Val-Seen:

| Algo | Train Reward | Val Reward | Train SR% | Val SR% | Train L | Val L | Train SLE | Val SLE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-2x256 | 0.7532 | 0.7684 | 50.20 | 53.52 | 86.14 | 81.71 | 0.4047 | 0.4368 |
| DDPG-2x256 | 0.7905 | 0.8105 | 51.80 | 53.64 | 70.79 | 63.65 | 0.4355 | 0.4596 |
| TD3-2x256 | 0.7840 | 0.7987 | 40.00 | 42.03 | 67.27 | 62.70 | 0.3395 | 0.3610 |

See `data/val_seen_metrics_summary.csv`, `val_seen_resource_stats.csv`, `val_seen_energy_stats.csv`, `dev300_candidate_metrics_full.csv`, `training_reference_metrics.csv`, `analysis_answers.json`.
