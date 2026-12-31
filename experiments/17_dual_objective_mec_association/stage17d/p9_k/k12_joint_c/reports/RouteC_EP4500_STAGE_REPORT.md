# K12-Joint-C Stage Report — Episode 4500

- Time: 2026-12-31 09:08:02 (Beijing)
- Running status: completed; progress: PPO-3x256 6000/6000, DDPG-2x256 6000/6000, TD3-2x256 6000/6000 (18000/18000, 100%); ETA: no further training (stage export reconstructed from immutable history rows).
- Network-depth ablation: PPO-3x256, DDPG-2x256, TD3-2x256 (fresh Ep0->6000; all comparisons include historical 2x/3x groups at full 6000 in final analysis).
- Stage export reconstructed from immutable per-episode history rows with episode <= 4500 (training completed; exact historical records; window 4001–4500).

| Algorithm | n | Reward mean | Reward std | SR% | L_success(ms) | SLE | MeanP(W) | MeanBw(MHz) | PowerSat95 | BwSat95 | JointSat95 | MaxNodeShare | Entropy | last LR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-3x256 | 500 | 0.7429 | 0.0687 | 45.80 | 89.33 | 0.3659 | 0.1452 | 9.106 | 10.78% | 44.41% | 3.36% | 0.520 | 0.551 | 9.999999999999999e-05 |
| DDPG-2x256 | 500 | 0.7813 | 0.0628 | 49.20 | 74.77 | 0.4092 | 0.1943 | 9.821 | 93.66% | 95.38% | 93.33% | 0.614 | 0.418 | 5e-05 |
| TD3-2x256 | 500 | 0.7721 | 0.0615 | 38.40 | 72.81 | 0.3211 | 0.1756 | 9.518 | 71.75% | 86.39% | 66.80% | 0.672 | 0.347 | 0.0001 |
