# TD3 — Dev-300 C1 Selection Report (Six Candidates 3500–6000)

- Generated: 2026-12-29 09:13:04
- Candidates: 3500,4000,4500,5000,5500,6000; each 300 Dev-300 tasks, fixed original task order.
- Selection rule: maximize unrounded Dev-300 mean K10-A reward J_C1=(1/300)sum R_i over C1_CANDIDATES=[3500,4000,4500,5000,5500,6000]; tie: higher SR -> lower success single-step latency -> lower episode -> fixed algorithm order (PPO,SAC,TD3,DDQN,DDPG,DQN); SLE auxiliary only; exclude <=3000 and >6000; no Val-Seen feedback
- **Selected: Episode 3500**; Dev AvgReward **0.6229209587**; SR 46.33%; L_success 139.35846045125663 ms; C_success 5548.84282698132 ms; SLE(aux) 0.3180521383128983
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/stage_3500.pt` SHA `767c64db7564ecdc7a11d681482342428d863c3442ec9e698a67e4304b414433`; server selected copy `/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000/selected_checkpoints/td3/TD3-C1.pt` SHA `767c64db7564ecdc7a11d681482342428d863c3442ec9e698a67e4304b414433`.
- Resolved sources: Ep3500=reused_k11a_baseline_final_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_final/dev300/td3/ep3500), Ep4000=reused_k11a_baseline_final_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_final/dev300/td3/ep4000), Ep4500=reused_k11a_baseline_final_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_final/dev300/td3/ep4500), Ep5000=reused_k11a_baseline_final_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_final/dev300/td3/ep5000), Ep5500=reused_k11a_baseline_final_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_final/dev300/td3/ep5500), Ep6000=reused_k11a_baseline_final_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_final/dev300/td3/ep6000)

| Rank | Ep | AvgReward | SR% | L ms | C ms | SLE(aux) | maxshare | entropy | Selected | Source |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 3500 | 0.6229209587 | 46.33 | 139.35846045125663 | 5548.84282698132 | 0.3180521383128983 | 1.0 | -0.0 | YES | reused_k11a_baseline_final_verified |
| 2 | 4000 | 0.6229209587 | 46.33 | 139.35846045125663 | 5548.84282698132 | 0.3180521383128983 | 1.0 | -0.0 |  | reused_k11a_baseline_final_verified |
| 3 | 4500 | 0.6229209587 | 46.33 | 139.35846045125663 | 5548.84282698132 | 0.3180521383128983 | 1.0 | -0.0 |  | reused_k11a_baseline_final_verified |
| 4 | 5000 | 0.6229209587 | 46.33 | 139.35846045125663 | 5548.84282698132 | 0.3180521383128983 | 1.0 | -0.0 |  | reused_k11a_baseline_final_verified |
| 5 | 5500 | 0.6229209587 | 46.33 | 139.35846045125663 | 5548.84282698132 | 0.3180521383128983 | 1.0 | -0.0 |  | reused_k11a_baseline_final_verified |
| 6 | 6000 | 0.6229209587 | 46.33 | 139.35846045125663 | 5548.84282698132 | 0.3180521383128983 | 1.0 | -0.0 |  | reused_k11a_baseline_final_verified |
