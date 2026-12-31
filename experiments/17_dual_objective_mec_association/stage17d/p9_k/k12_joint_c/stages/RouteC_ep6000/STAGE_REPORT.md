# K12-Joint-C Stage Report — Episode 6000

- Time: 2026-12-31 09:08:14 (Beijing)
- Running status: completed; progress: PPO-3x256 6000/6000, DDPG-2x256 6000/6000, TD3-2x256 6000/6000 (18000/18000, 100%); ETA: no further training (stage export reconstructed from immutable history rows).
- Network-depth ablation: PPO-3x256, DDPG-2x256, TD3-2x256 (fresh Ep0->6000; all comparisons include historical 2x/3x groups at full 6000 in final analysis).
- Stage export reconstructed from immutable per-episode history rows with episode <= 6000 (training completed; exact historical records; window 5501–6000).

| Algorithm | n | Reward mean | Reward std | SR% | L_success(ms) | SLE | MeanP(W) | MeanBw(MHz) | PowerSat95 | BwSat95 | JointSat95 | MaxNodeShare | Entropy | last LR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-3x256 | 500 | 0.7524 | 0.0656 | 45.60 | 84.98 | 0.3688 | 0.1520 | 9.091 | 10.60% | 32.24% | 1.15% | 0.577 | 0.490 | 9.999999999999999e-05 |
| DDPG-2x256 | 500 | 0.7905 | 0.0647 | 51.80 | 70.79 | 0.4355 | 0.1822 | 9.812 | 83.78% | 95.19% | 83.48% | 0.664 | 0.363 | 5e-05 |
| TD3-2x256 | 500 | 0.7840 | 0.0623 | 40.00 | 67.27 | 0.3395 | 0.1765 | 9.824 | 75.71% | 95.52% | 75.39% | 0.653 | 0.358 | 0.0001 |
