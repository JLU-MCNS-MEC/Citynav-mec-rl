# Route B 1500×4 Stage Training Report — Ep1–1500

- Generated: 2026-12-29 14:18:06
- All six algorithms reached prefix length at least 1500; same task mapping/orders used.
- Training reward curves: M100/M150/M200 strict backward windows, raw episode_reward, x0–6000, y0.5–0.8, solid lines, fixed colors.

| Algorithm | Episode prefix | Last500 Reward mean | Last500 Reward std | Last500 SR | Last500 L_success(ms) | Last500 Training SLE | Last500 maxshare | Last500 entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO | 1500 | 0.618586 | 0.085002 | 53.40% | 146.380 | 0.358124 | 0.4388 | 0.7033 |
| SAC | 1500 | 0.594205 | 0.108955 | 41.60% | 151.735 | 0.273976 | 0.7387 | 0.2775 |
| TD3 | 1500 | 0.573569 | 0.087985 | 52.40% | 166.517 | 0.327677 | 0.3771 | 0.8185 |
| DDQN | 1500 | 0.566116 | 0.090927 | 52.60% | 167.855 | 0.327344 | 0.2513 | 0.8822 |
| DDPG | 1500 | 0.584662 | 0.081851 | 50.00% | 162.946 | 0.316686 | 0.3417 | 0.8342 |
| DQN | 1500 | 0.555190 | 0.093743 | 50.80% | 172.228 | 0.311144 | 0.2524 | 0.8844 |

Files: `training_stage_metrics.csv`, `route_b_ep{ms}_reward_curves.png/pdf`.
