# K12-Joint-B Route B Stage Report — Episode 5000

- Generated: 2026-12-30 18:37:23 (Beijing)
- Route B (full-state continuation Ep4000->6000); all algorithms in this route completed at least 5000 episodes.
- Metrics window Ep4501–5000 (500 raw episodes); basic training/resource statistics only (no closed-loop tests, no full counterfactual/deterministic diagnostic).

| Algorithm | n | Reward mean | Reward std | SR% | L_success(ms) | SLE_train | MeanP(W) | MeanBw(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | MaxNodeShare | ActionEntropy | last LR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-Continue6000 | 500 | 0.7505 | 0.0691 | 53.80 | 87.98 | 0.4315 | 0.1672 | 8.850 | 27.02% | 20.59% | 6.51% | 0.578 | 0.496 | 9.999999999999999e-05 |
| DDPG-Continue6000 | 500 | 0.7944 | 0.0582 | 53.60 | 70.70 | 0.4507 | 0.1753 | 9.818 | 77.86% | 95.37% | 77.62% | 0.649 | 0.369 | 5e-05 |
| TD3-Continue6000 | 500 | 0.7724 | 0.0636 | 39.60 | 73.24 | 0.3307 | 0.1819 | 9.738 | 81.71% | 93.22% | 80.27% | 0.752 | 0.267 | 0.0001 |
