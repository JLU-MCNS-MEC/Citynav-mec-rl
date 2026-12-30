# K12-Joint-A Stage Report — Episode 1500

- Generated: 2026-12-30 13:58:38
- Scope: training-only intermediate milestone; all six algorithms have completed at least 1500 episodes (user-revised target 4000 episodes/algorithm; original plan 6000 preserved in config backup).
- Metrics table uses window Ep1001–1500 (500 episodes) per algorithm; no Dev-300/C1/Val-Seen/Val-Unseen/Test.
- All plots use strict rolling windows (M100/M150/M200) without secondary smoothing; x-axis 0–6000.

## Stage metrics (Ep1001–1500)

| Algorithm | n | Reward | SR% | L_success(ms) | SLE_train | MeanPower(W) | MeanBw(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | MaxNodeShare | Entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-Joint-A | 500 | 0.6862 | 54.00% | 117.46 | 0.3973 | 0.1433 | 7.984 | 16.82% | 19.49% | 3.66% | 0.254 | 0.861 |
| SAC-Joint-A | 500 | 0.7224 | 52.00% | 99.95 | 0.4031 | 0.1415 | 8.536 | 20.19% | 41.49% | 11.13% | 0.570 | 0.461 |
| DDQN-Joint-A | 500 | 0.5766 | 50.40% | 163.70 | 0.3184 | 0.1291 | 6.228 | 26.31% | 18.82% | 5.01% | 0.268 | 0.879 |
| DDPG-Joint-A | 500 | 0.6522 | 53.40% | 131.38 | 0.3761 | 0.1457 | 7.411 | 33.04% | 34.96% | 28.77% | 0.329 | 0.843 |
| DQN-Joint-A | 500 | 0.5565 | 50.20% | 176.11 | 0.3031 | 0.1250 | 5.956 | 24.87% | 17.80% | 4.21% | 0.277 | 0.874 |
| TD3-Joint-A | 500 | 0.6309 | 48.80% | 139.00 | 0.3354 | 0.1366 | 7.205 | 21.40% | 28.42% | 14.84% | 0.327 | 0.844 |

## Figures

- `plots/stage_ep1500_reward_m100_m150_m200.png`
- `plots/stage_ep1500_sr_latency_sle_m200.png`
- `plots/stage_ep1500_resource_m200.png`

- 未开展任何闭环评测；训练SR/SLE不代表Val-Seen泛化结果。

