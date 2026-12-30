# K12-Joint-A Stage4 Analysis Summary

- Time: 2026-12-30 17:09:49
- Scope: six algorithms first 4000 episodes (1000 tasks x 4 complete rounds; user-revised target 4000 from original 6000 plan) training-only; no Dev-300/C1/Val-Seen/Val-Unseen/Test.
- Fixed-resource baseline metrics computed from historical formal histories; new joint resource results from actual training logs.

## Last500 training metrics and resource saturation

| Algorithm | Reward | SR% | L(ms) | SLE_train | MeanP(W) | MeanBw(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | RankReward | RankSR | RankL(lower) | RankSLE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-Joint-A | 0.7343 | 52.00 | 95.87 | 0.4078 | 0.1596 | 8.951 | 0.2128 | 0.2568 | 0.0624 | 3 | 3 | 3 | 2 |
| SAC-Joint-A | 0.6508 | 55.40 | 132.94 | 0.3883 | 0.1266 | 7.473 | 0.1406 | 0.2637 | 0.0453 | 4 | 1 | 4 | 3 |
| DDQN-Joint-A | 0.5576 | 46.00 | 168.93 | 0.2852 | 0.1219 | 5.915 | 0.2263 | 0.1411 | 0.0316 | 5 | 5 | 5 | 5 |
| DDPG-Joint-A | 0.7606 | 54.00 | 86.13 | 0.4354 | 0.1729 | 9.209 | 0.7245 | 0.7866 | 0.6327 | 1 | 2 | 2 | 1 |
| DQN-Joint-A | 0.4557 | 48.60 | 216.95 | 0.2488 | 0.1222 | 4.683 | 0.2241 | 0.0825 | 0.0206 | 6 | 4 | 6 | 6 |
| TD3-Joint-A | 0.7519 | 39.80 | 83.85 | 0.3229 | 0.1720 | 9.483 | 0.6972 | 0.8719 | 0.6810 | 2 | 6 | 1 | 4 |

## Fixed vs joint last500

| Algorithm | OldReward | NewReward | ΔReward | OldSR% | NewSR% | ΔSRpp | OldL | NewL | ΔL | OldSLE | NewSLE | ΔSLE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-Joint-A | 0.6580 | 0.7343 | 0.0763 | 52.40 | 52.00 | -0.40 | 129.06 | 95.87 | -33.19 | 0.3718 | 0.4078 | 0.0360 |
| SAC-Joint-A | 0.6751 | 0.6508 | -0.0243 | 40.20 | 55.40 | 15.20 | 117.57 | 132.94 | 15.37 | 0.2957 | 0.3883 | 0.0926 |
| DDQN-Joint-A | 0.6170 | 0.5576 | -0.0594 | 50.40 | 46.00 | -4.40 | 145.47 | 168.93 | 23.45 | 0.3390 | 0.2852 | -0.0539 |
| DDPG-Joint-A | 0.6294 | 0.7606 | 0.1311 | 42.80 | 54.00 | 11.20 | 140.49 | 86.13 | -54.36 | 0.2927 | 0.4354 | 0.1426 |
| DQN-Joint-A | 0.5885 | 0.4557 | -0.1328 | 52.40 | 48.60 | -3.80 | 157.71 | 216.95 | 59.24 | 0.3381 | 0.2488 | -0.0893 |
| TD3-Joint-A | 0.5958 | 0.7519 | 0.1561 | 40.00 | 39.80 | -0.20 | 152.51 | 83.85 | -68.66 | 0.2627 | 0.3229 | 0.0602 |

## Deterministic offline policy saturation audit

| Algorithm | Actual PowerSat95 | Det PowerSat95 | Actual BandwidthSat95 | Det BandwidthSat95 | Actual JointSat95 | Det JointSat95 | n_states |
|---|---:|---:|---:|---:|---:|---:|---:|
| PPO-Joint-A | 0.2037 | 0.0069 | 0.2288 | 0.1448 | 0.0540 | 0.0069 | 145 |
| SAC-Joint-A | 0.1506 | 0.2819 | 0.2468 | 0.1409 | 0.0439 | 0.1074 | 149 |
| DDQN-Joint-A | 0.2395 | 0.0000 | 0.1744 | 0.1556 | 0.0322 | 0.0000 | 135 |
| DDPG-Joint-A | 0.7676 | 0.5570 | 0.7446 | 0.7987 | 0.6697 | 0.4899 | 149 |
| DQN-Joint-A | 0.2244 | 0.0274 | 0.1247 | 0.0000 | 0.0254 | 0.0000 | 146 |
| TD3-Joint-A | 0.6280 | 0.6918 | 0.7972 | 1.0000 | 0.5985 | 0.6918 | 146 |

## Counterfactual latency regret/gain (same-state offline; not closed-loop)

| Algorithm | LatencyRegret_max mean(ms) | p95 | LatencyGain_ref mean(ms) | p95 | Ref deadline viol | Ref energy infeas |
|---|---:|---:|---:|---:|---:|---:|
| PPO-Joint-A | 26.900 | 98.833 | 50.248 | 107.976 | 0.0000 | 0.0000 |
| SAC-Joint-A | 33.228 | 126.782 | 36.961 | 97.236 | 0.0000 | 0.0000 |
| DDQN-Joint-A | 77.864 | 226.540 | 4.251 | 93.891 | 0.0000 | 0.0000 |
| DDPG-Joint-A | 35.875 | 142.708 | 38.011 | 103.456 | 0.0000 | 0.0000 |
| DQN-Joint-A | 89.666 | 242.688 | -7.399 | 88.400 | 0.0000 | 0.0000 |
| TD3-Joint-A | 39.879 | 147.812 | 34.608 | 102.292 | 0.0000 | 0.0000 |

## Audits

- Reward K10-A full history identity: max_abs_error=8.881784197001252e-16, abnormal=0/24000.
- Completeness/order/DONE: all_pass=True.
- Step feasibility (bounds/deadline/energy): all_pass=True.
- Note: for DQN/DDQN discrete actions, the 240-action mask filters each (m,P,B) by exact actual physics; the node-level conditional feasible rectangle (used for continuous mapping and diagnostics) can be narrower, so discrete actions may lie outside that diagnostic rectangle while satisfying coverage/400ms/energy and the discrete set. Such steps are recorded as conditional_rectangle_outside_action_steps, not violations.
- Raw step logs stay on server; paths/sizes/SHA256 in `reports/raw_step_log_manifest.csv` and `data/raw_step_log_manifest.csv`.
- Caveat: new experiment permits larger max resources (P up to 0.2W, B up to 10MHz) than fixed baseline (0.1W,5MHz); not all improvements attributable to optimization.

