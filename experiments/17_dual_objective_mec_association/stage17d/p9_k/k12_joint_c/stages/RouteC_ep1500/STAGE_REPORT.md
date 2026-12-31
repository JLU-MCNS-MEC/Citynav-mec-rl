# K12-Joint-C Stage Report — Episode 1500

- Time: 2026-12-31 09:07:44 (Beijing)
- Running status: completed; progress: PPO-3x256 6000/6000, DDPG-2x256 6000/6000, TD3-2x256 6000/6000 (18000/18000, 100%); ETA: no further training (stage export reconstructed from immutable history rows).
- Network-depth ablation: PPO-3x256, DDPG-2x256, TD3-2x256 (fresh Ep0->6000; all comparisons include historical 2x/3x groups at full 6000 in final analysis).
- Stage export reconstructed from immutable per-episode history rows with episode <= 1500 (training completed; exact historical records; window 1001–1500).

| Algorithm | n | Reward mean | Reward std | SR% | L_success(ms) | SLE | MeanP(W) | MeanBw(MHz) | PowerSat95 | BwSat95 | JointSat95 | MaxNodeShare | Entropy | last LR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-3x256 | 500 | 0.6778 | 0.0721 | 51.20 | 119.31 | 0.3746 | 0.1274 | 8.011 | 11.99% | 21.71% | 2.90% | 0.283 | 0.831 | 0.00035006251562890724 |
| DDPG-2x256 | 500 | 0.6484 | 0.0731 | 52.60 | 133.72 | 0.3677 | 0.1371 | 7.408 | 26.21% | 34.56% | 21.62% | 0.296 | 0.859 | 5e-05 |
| TD3-2x256 | 500 | 0.6273 | 0.0677 | 47.40 | 142.81 | 0.3217 | 0.1279 | 6.963 | 12.28% | 22.98% | 6.14% | 0.319 | 0.850 | 0.0001 |
