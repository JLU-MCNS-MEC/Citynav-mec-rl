# K12-Joint-B Route A Stage Report — Episode 1000

- Generated: 2026-12-30 18:40:43 (Beijing)
- Route A (restored original hyperparameters, fresh Ep0->4000); all algorithms in this route completed at least 1000 episodes.
- Metrics window Ep501–1000 (500 raw episodes); basic training/resource statistics only (no closed-loop tests, no full counterfactual/deterministic diagnostic).

| Algorithm | n | Reward mean | Reward std | SR% | L_success(ms) | SLE_train | MeanP(W) | MeanBw(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | MaxNodeShare | ActionEntropy | last LR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SAC-Original | 500 | 0.7279 | 0.0884 | 56.00 | 97.14 | 0.4376 | 0.1408 | 8.343 | 14.36% | 33.53% | 5.53% | 0.579 | 0.465 | 0.00024993748437109276 |
| DDQN-Original | 500 | 0.5710 | 0.0877 | 54.00 | 166.93 | 0.3372 | 0.1269 | 6.045 | 25.37% | 17.75% | 3.93% | 0.217 | 0.913 | 7.913478369592398e-05 |
| DQN-Original | 500 | 0.5624 | 0.0835 | 56.00 | 172.99 | 0.3420 | 0.1257 | 5.924 | 24.83% | 17.44% | 4.07% | 0.226 | 0.907 | 8.151537884471118e-05 |
