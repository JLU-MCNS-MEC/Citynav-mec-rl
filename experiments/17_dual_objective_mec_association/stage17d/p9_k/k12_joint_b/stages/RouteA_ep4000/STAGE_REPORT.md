# K12-Joint-B Route A Stage Report — Episode 4000

- Generated: 2026-12-30 21:27:34 (Beijing)
- Route A (restored original hyperparameters, fresh Ep0->4000); all algorithms in this route completed at least 4000 episodes.
- Metrics window Ep3501–4000 (500 raw episodes); basic training/resource statistics only (no closed-loop tests, no full counterfactual/deterministic diagnostic).

| Algorithm | n | Reward mean | Reward std | SR% | L_success(ms) | SLE_train | MeanP(W) | MeanBw(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | MaxNodeShare | ActionEntropy | last LR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SAC-Original | 500 | 0.6493 | 0.1231 | 55.00 | 134.93 | 0.3830 | 0.1370 | 6.953 | 18.69% | 26.33% | 4.72% | 0.548 | 0.480 | 9.999999999999999e-05 |
| DDQN-Original | 500 | 0.5514 | 0.1184 | 52.40 | 174.46 | 0.3183 | 0.1268 | 5.767 | 27.18% | 13.81% | 3.90% | 0.489 | 0.592 | 2.9999999999999997e-05 |
| DQN-Original | 500 | 0.4590 | 0.1449 | 45.60 | 213.84 | 0.2366 | 0.1327 | 4.571 | 29.82% | 7.40% | 2.08% | 0.633 | 0.431 | 2.9999999999999997e-05 |
