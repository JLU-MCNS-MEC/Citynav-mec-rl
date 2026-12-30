# K12-Joint-A Stage Report — Episode 3000

- Generated: 2026-12-30 15:39:21
- Scope: training-only intermediate milestone; all six algorithms have completed at least 3000 episodes (user-revised target 4000 episodes/algorithm; original plan 6000 preserved in config backup).
- Metrics table uses window Ep2501–3000 (500 episodes) per algorithm; no Dev-300/C1/Val-Seen/Val-Unseen/Test.
- All plots use strict rolling windows (M100/M150/M200) without secondary smoothing; x-axis 0–6000.

## Stage metrics (Ep2501–3000)

| Algorithm | n | Reward | SR% | L_success(ms) | SLE_train | MeanPower(W) | MeanBw(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | MaxNodeShare | Entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-Joint-A | 500 | 0.7240 | 51.60% | 100.48 | 0.3993 | 0.1612 | 8.796 | 24.61% | 26.31% | 6.68% | 0.444 | 0.643 |
| SAC-Joint-A | 500 | 0.6790 | 53.40% | 121.84 | 0.3876 | 0.1340 | 7.712 | 17.11% | 29.08% | 5.16% | 0.533 | 0.499 |
| DDQN-Joint-A | 500 | 0.5669 | 49.20% | 166.81 | 0.3073 | 0.1252 | 6.214 | 28.63% | 17.24% | 5.30% | 0.545 | 0.617 |
| DDPG-Joint-A | 500 | 0.7199 | 51.60% | 102.29 | 0.3972 | 0.1734 | 8.707 | 66.81% | 67.59% | 64.67% | 0.516 | 0.634 |
| DQN-Joint-A | 500 | 0.5131 | 47.00% | 189.91 | 0.2692 | 0.1225 | 5.552 | 24.99% | 13.33% | 3.94% | 0.411 | 0.726 |
| TD3-Joint-A | 500 | 0.6993 | 41.80% | 105.76 | 0.3185 | 0.1566 | 8.452 | 49.71% | 60.78% | 44.41% | 0.542 | 0.611 |

## Figures

- `plots/stage_ep3000_reward_m100_m150_m200.png`
- `plots/stage_ep3000_sr_latency_sle_m200.png`
- `plots/stage_ep3000_resource_m200.png`

- 未开展任何闭环评测；训练SR/SLE不代表Val-Seen泛化结果。

