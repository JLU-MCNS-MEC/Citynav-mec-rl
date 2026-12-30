# K12-Joint-B Route A Stage Report — Episode 2000

- Generated: 2026-12-30 19:39:06 (Beijing)
- Route A (restored original hyperparameters, fresh Ep0->4000); all algorithms in this route completed at least 2000 episodes.
- Metrics window Ep1501–2000 (500 raw episodes); basic training/resource statistics only (no closed-loop tests, no full counterfactual/deterministic diagnostic).

| Algorithm | n | Reward mean | Reward std | SR% | L_success(ms) | SLE_train | MeanP(W) | MeanBw(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | MaxNodeShare | ActionEntropy | last LR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SAC-Original | 500 | 0.6767 | 0.0834 | 52.00 | 123.52 | 0.3755 | 0.1228 | 7.749 | 11.26% | 28.24% | 4.07% | 0.520 | 0.508 | 0.00019912478119529878 |
| DDQN-Original | 500 | 0.5639 | 0.0887 | 52.00 | 170.23 | 0.3208 | 0.1277 | 6.019 | 26.20% | 17.21% | 4.16% | 0.316 | 0.837 | 5.630907726931733e-05 |
| DQN-Original | 500 | 0.5400 | 0.0979 | 49.20 | 179.57 | 0.2932 | 0.1250 | 5.834 | 23.94% | 16.20% | 3.96% | 0.326 | 0.823 | 5.987996999249813e-05 |
