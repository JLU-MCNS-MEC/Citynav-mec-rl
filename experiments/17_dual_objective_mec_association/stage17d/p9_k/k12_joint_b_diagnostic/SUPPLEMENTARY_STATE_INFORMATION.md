# Supplementary: 159-d State Information Sufficiency Audit

- Time: 2026-12-30 23:16:56 (Beijing)
- 159-d K11-A state features: [0:4] UAV pos/step/recent e2e; [4:74] 10 nodes × (dx,dy,distance/500, old comm/100, inf/25, old e2e/100, available); [74:77] energy; [77:87] candidate service latency/400 at reference P=0.1W,B=5MHz; [87:97] candidate energy at reference; [97:107] deadline valid; [107:117] coverage; [117:127] joint-feasible node mask; [127:129] cumulative latency/history SR; [129:154] frozen predictor outputs; [154:159] frozen expert SR prior.
- Not in state: selected action P/B, per-node channel gain, feasible P_lo/B_lo lower bounds, maximum-resource minimum latency, sensitivity of latency to resource changes. Mask used only as feasibility filter; continuous agents use p_lo/b_lo in meta outside state.

## Reference (0.1W,5MHz) vs actual vs max-resource latency from real steps

| Algorithm | Tag | Steps | Ref mean ms | Actual mean ms | Max mean ms | MAE actual-ref | RMSE actual-ref | Spearman actual-ref | Max-ref Spearman | Ref MAE/actual % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO | Ep1-4000 | 270108 | 167.980 | 117.732 | 90.832 | 55.656 | 62.868 | 0.871 | 0.995 | 47.27 |
| PPO | Ep4001-6000 | 135352 | 151.611 | 92.373 | 81.630 | 59.310 | 64.288 | 0.974 | 0.997 | 64.21 |
| SAC | Ep1-4000 | 289990 | 153.238 | 122.630 | 84.176 | 47.177 | 55.384 | 0.786 | 0.992 | 38.47 |
| DDQN | Ep1-4000 | 272010 | 176.859 | 176.606 | 95.912 | 51.173 | 67.900 | 0.659 | 0.993 | 28.98 |
| DDPG | Ep1-4000 | 276362 | 160.127 | 122.116 | 86.241 | 52.626 | 60.887 | 0.817 | 0.996 | 43.10 |
| DDPG | Ep4001-6000 | 142027 | 127.691 | 75.920 | 70.074 | 53.185 | 58.183 | 0.956 | 0.992 | 70.05 |
| DQN | Ep1-4000 | 269524 | 178.291 | 190.351 | 96.586 | 56.994 | 74.736 | 0.605 | 0.993 | 29.94 |
| TD3 | Ep1-4000 | 231736 | 162.023 | 127.415 | 87.536 | 51.146 | 59.779 | 0.800 | 0.996 | 40.14 |
| TD3 | Ep4001-6000 | 101051 | 131.401 | 77.556 | 71.184 | 56.590 | 61.648 | 0.937 | 0.998 | 72.97 |

## MEC latency ordering: reference vs resource-changed (offline_states real states, deterministic policy resource)

| Algorithm | States | Episode range | 10-node Spearman mean | Pairwise order agreement | Ref-min node = actual-resource-min node rate | Selected MEC ref/actual/max ms |
|---|---:|---|---:|---:|---:|---|
| PPO | 70 | 4500-6000 | 0.9830 | 0.9733 | 1.0000 | 158.33/89.48/84.33 |
| SAC | 146 | 500-4000 | 0.9885 | 0.9820 | 0.9589 | 134.02/103.07/73.76 |
| DDQN | 149 | 500-4000 | 0.9862 | 0.9773 | 0.9530 | 127.32/144.87/71.06 |
| DDPG | 69 | 4500-6000 | 0.9905 | 0.9836 | 1.0000 | 79.81/50.85/46.91 |
| DQN | 150 | 500-4000 | 0.9913 | 0.9847 | 0.9867 | 147.90/145.98/79.50 |
| TD3 | 54 | 4500-6000 | 0.9897 | 0.9831 | 1.0000 | 96.66/54.08/52.85 |

Interpretation is data-bound: reference-feature mismatch does not by itself prove non-Markovianity; joint action P/B is not explicitly represented, candidate latency/energy use reference resources, and resource-dependent latency sensitivity is absent from state.

