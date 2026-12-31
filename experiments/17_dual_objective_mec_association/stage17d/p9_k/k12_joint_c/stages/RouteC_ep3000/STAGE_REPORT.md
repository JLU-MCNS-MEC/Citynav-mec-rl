# K12-Joint-C Stage Report — Episode 3000

- Time: 2026-12-31 09:07:52 (Beijing)
- Running status: completed; progress: PPO-3x256 6000/6000, DDPG-2x256 6000/6000, TD3-2x256 6000/6000 (18000/18000, 100%); ETA: no further training (stage export reconstructed from immutable history rows).
- Network-depth ablation: PPO-3x256, DDPG-2x256, TD3-2x256 (fresh Ep0->6000; all comparisons include historical 2x/3x groups at full 6000 in final analysis).
- Stage export reconstructed from immutable per-episode history rows with episode <= 3000 (training completed; exact historical records; window 2501–3000).

| Algorithm | n | Reward mean | Reward std | SR% | L_success(ms) | SLE | MeanP(W) | MeanBw(MHz) | PowerSat95 | BwSat95 | JointSat95 | MaxNodeShare | Entropy | last LR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-3x256 | 500 | 0.7033 | 0.0678 | 49.80 | 107.98 | 0.3770 | 0.1370 | 8.322 | 16.36% | 30.01% | 4.57% | 0.337 | 0.739 | 0.0002000250062515629 |
| DDPG-2x256 | 500 | 0.7243 | 0.0686 | 50.20 | 99.79 | 0.3893 | 0.1717 | 8.732 | 65.32% | 68.03% | 63.28% | 0.492 | 0.656 | 5e-05 |
| TD3-2x256 | 500 | 0.7028 | 0.0661 | 42.20 | 107.49 | 0.3199 | 0.1543 | 8.212 | 42.47% | 53.97% | 33.85% | 0.531 | 0.617 | 0.0001 |
