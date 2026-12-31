# K12-Joint-D Dev-300 C1 Selection Report

- Generated: 2026-12-31 11:17:52 (Beijing)
- Official historical C1 rule: maximum **full-precision Dev-300 mean K10-A actual_episode_reward over all 300 tasks**; exact tie-break: higher SR, lower successful-task avg single-step latency ms, lower episode. No SLE used for C1, no SR threshold, no Val-Seen used.

## Selected checkpoints

| Algo | Selected Ep | Dev-300 C1 Score (Avg Reward) | SR% | Single-step Latency (ms) | Cumulative Latency (ms) | SLE | Checkpoint SHA256 |
|---|---:|---:|---:|---:|---:|---:|---|
| PPO-2x256 | 6000 | 0.769348 | 52.67 | 82.20 | 3599.11 | 0.4293 | `843b2eb5398a9c44587e54cbf210bcdd16657c84505c4260cc77bcf0a8a9af2b` |
| DDPG-2x256 | 5000 | 0.813591 | 55.00 | 62.27 | 2925.43 | 0.4729 | `776ada3518e9daad414ff3faca5485c9c0b61aea67180782d294e1b3e7345e2b` |
| TD3-2x256 | 5500 | 0.799746 | 40.00 | 60.11 | 2130.96 | 0.3459 | `c3a62843b7ff715d6c82d44c40415b5881a0417450f749654d96ecc73e675df0` |

## All candidate ranking (per algorithm)

| Algo | Rank | Ep | C1 Score | SR% | Latency(ms) | SLE | Selected |
|---|---:|---:|---:|---:|---:|---:|---|
| PPO-2x256 | 1 | 6000 | 0.769348 | 52.67 | 82.20 | 0.4293 | True |
| PPO-2x256 | 2 | 5500 | 0.769053 | 50.33 | 80.10 | 0.4126 | False |
| PPO-2x256 | 3 | 4500 | 0.766712 | 53.00 | 82.93 | 0.4311 | False |
| PPO-2x256 | 4 | 5000 | 0.764157 | 51.00 | 82.09 | 0.4158 | False |
| PPO-2x256 | 5 | 4000 | 0.759861 | 47.67 | 82.80 | 0.3879 | False |
| PPO-2x256 | 6 | 3500 | 0.758088 | 49.00 | 84.38 | 0.3970 | False |
| DDPG-2x256 | 1 | 5000 | 0.813591 | 55.00 | 62.27 | 0.4729 | True |
| DDPG-2x256 | 2 | 5500 | 0.812545 | 53.67 | 60.81 | 0.4632 | False |
| DDPG-2x256 | 3 | 6000 | 0.808732 | 55.33 | 64.04 | 0.4736 | False |
| DDPG-2x256 | 4 | 4500 | 0.799809 | 54.33 | 68.28 | 0.4599 | False |
| DDPG-2x256 | 5 | 4000 | 0.799114 | 50.67 | 68.09 | 0.4290 | False |
| DDPG-2x256 | 6 | 3500 | 0.797152 | 52.67 | 67.27 | 0.4469 | False |
| TD3-2x256 | 1 | 5500 | 0.799746 | 40.00 | 60.11 | 0.3459 | True |
| TD3-2x256 | 2 | 5000 | 0.796784 | 40.33 | 62.22 | 0.3469 | False |
| TD3-2x256 | 3 | 6000 | 0.795428 | 37.67 | 59.52 | 0.3262 | False |
| TD3-2x256 | 4 | 4500 | 0.794326 | 40.00 | 62.55 | 0.3437 | False |
| TD3-2x256 | 5 | 4000 | 0.782801 | 39.00 | 67.56 | 0.3307 | False |
| TD3-2x256 | 6 | 3500 | 0.771683 | 39.00 | 74.38 | 0.3247 | False |

- Full metrics: `dev300/all_18_checkpoint_metrics.csv`, `dev300/c1_ranking.csv`; machine-readable selections: `dev300/selected_checkpoints.json`.
- Val-Seen is run only on each algorithm's C1-selected checkpoint; Val-Seen is not used to re-select or alter selection.
