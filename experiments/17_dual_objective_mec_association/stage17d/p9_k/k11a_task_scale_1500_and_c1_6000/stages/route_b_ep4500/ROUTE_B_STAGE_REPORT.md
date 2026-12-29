# Route B 1500×4 Stage Training Report — Ep1–4500

- Generated: 2026-12-29 16:49:09
- All six algorithms reached prefix length at least 4500; same task mapping/orders used.
- Training reward curves: M100/M150/M200 strict backward windows, raw episode_reward, x0–6000, y0.5–0.8, solid lines, fixed colors.

| Algorithm | Episode prefix | Last500 Reward mean | Last500 Reward std | Last500 SR | Last500 L_success(ms) | Last500 Training SLE | Last500 maxshare | Last500 entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO | 4500 | 0.656994 | 0.087277 | 49.60% | 127.696 | 0.353492 | 0.6256 | 0.4163 |
| SAC | 4500 | 0.681616 | 0.073731 | 39.20% | 111.932 | 0.293276 | 0.5540 | 0.4677 |
| TD3 | 4500 | 0.597346 | 0.113386 | 39.00% | 148.461 | 0.259725 | 0.9535 | 0.0935 |
| DDQN | 4500 | 0.609213 | 0.106812 | 45.80% | 143.701 | 0.309916 | 0.5325 | 0.5070 |
| DDPG | 4500 | 0.684900 | 0.077088 | 46.40% | 113.489 | 0.345518 | 0.6785 | 0.3344 |
| DQN | 4500 | 0.588925 | 0.108097 | 50.20% | 156.294 | 0.325465 | 0.5176 | 0.5255 |

Files: `training_stage_metrics.csv`, `route_b_ep{ms}_reward_curves.png/pdf`.
