# K12-Joint-B Route A Stage Report — Episode 3000

- Generated: 2026-12-30 20:32:06 (Beijing)
- Route A (restored original hyperparameters, fresh Ep0->4000); all algorithms in this route completed at least 3000 episodes.
- Metrics window Ep2501–3000 (500 raw episodes); basic training/resource statistics only (no closed-loop tests, no full counterfactual/deterministic diagnostic).

| Algorithm | n | Reward mean | Reward std | SR% | L_success(ms) | SLE_train | MeanP(W) | MeanBw(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | MaxNodeShare | ActionEntropy | last LR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SAC-Original | 500 | 0.6716 | 0.0932 | 51.80 | 124.14 | 0.3733 | 0.1340 | 7.407 | 17.18% | 27.94% | 5.01% | 0.537 | 0.501 | 0.00014836209052263065 |
| DDQN-Original | 500 | 0.5573 | 0.0997 | 50.00 | 173.05 | 0.3053 | 0.1221 | 5.917 | 24.43% | 17.60% | 3.73% | 0.407 | 0.732 | 3.551387846961741e-05 |
| DQN-Original | 500 | 0.5266 | 0.1170 | 48.80 | 183.69 | 0.2863 | 0.1257 | 5.502 | 24.87% | 13.13% | 3.15% | 0.474 | 0.673 | 4.3740935233808445e-05 |
