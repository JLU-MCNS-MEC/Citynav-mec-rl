# K12-Joint-B Route B Stage Report — Episode 6000

- Generated: 2026-12-30 19:28:05 (Beijing)
- Route B (full-state continuation Ep4000->6000); all algorithms in this route completed at least 6000 episodes.
- Metrics window Ep5501–6000 (500 raw episodes); basic training/resource statistics only (no closed-loop tests, no full counterfactual/deterministic diagnostic).

| Algorithm | n | Reward mean | Reward std | SR% | L_success(ms) | SLE_train | MeanP(W) | MeanBw(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | MaxNodeShare | ActionEntropy | last LR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-Continue6000 | 500 | 0.7532 | 0.0681 | 50.20 | 86.14 | 0.4047 | 0.1742 | 9.043 | 36.41% | 23.50% | 11.05% | 0.603 | 0.476 | 9.999999999999999e-05 |
| DDPG-Continue6000 | 500 | 0.7866 | 0.0655 | 51.20 | 71.38 | 0.4298 | 0.1728 | 9.647 | 73.79% | 89.90% | 70.38% | 0.652 | 0.376 | 5e-05 |
| TD3-Continue6000 | 500 | 0.7750 | 0.0647 | 42.40 | 73.87 | 0.3535 | 0.1830 | 9.773 | 82.75% | 94.68% | 82.13% | 0.734 | 0.284 | 0.0001 |
