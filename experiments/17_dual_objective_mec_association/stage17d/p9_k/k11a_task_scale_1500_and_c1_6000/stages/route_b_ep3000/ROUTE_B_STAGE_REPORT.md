# Route B 1500×4 Stage Training Report — Ep1–3000

- Generated: 2026-12-29 15:30:47
- All six algorithms reached prefix length at least 3000; same task mapping/orders used.
- Training reward curves: M100/M150/M200 strict backward windows, raw episode_reward, x0–6000, y0.5–0.8, solid lines, fixed colors.

| Algorithm | Episode prefix | Last500 Reward mean | Last500 Reward std | Last500 SR | Last500 L_success(ms) | Last500 Training SLE | Last500 maxshare | Last500 entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO | 3000 | 0.647920 | 0.078538 | 52.20% | 133.144 | 0.365622 | 0.5228 | 0.5891 |
| SAC | 3000 | 0.670703 | 0.075305 | 41.60% | 117.905 | 0.305641 | 0.5793 | 0.4427 |
| TD3 | 3000 | 0.588920 | 0.098526 | 44.80% | 153.660 | 0.293110 | 0.6928 | 0.5013 |
| DDQN | 3000 | 0.576780 | 0.092594 | 47.40% | 160.915 | 0.302385 | 0.3746 | 0.7502 |
| DDPG | 3000 | 0.637469 | 0.080610 | 48.40% | 135.527 | 0.336411 | 0.5083 | 0.6311 |
| DQN | 3000 | 0.571175 | 0.101345 | 52.00% | 165.609 | 0.326237 | 0.3778 | 0.7443 |

Files: `training_stage_metrics.csv`, `route_b_ep{ms}_reward_curves.png/pdf`.
