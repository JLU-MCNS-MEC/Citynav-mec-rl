# PPO — Val-Seen Complete 2498 Closed-Loop Report

- Generated: 2026-12-29 09:13:09
- Selected C1 checkpoint: Episode 5500 (C1 candidates strictly 3500–6000)
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/stage_5500.pt` SHA256 `8a94bfd8b90deebbfe58e6c612a1f7cbcaa38abd55367bac251da74dd4bd0eb9`
- Result source: **reused_k11a_ppo_e_lr5_val_seen_verified**; source dir `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/val_seen/ppo_lr5_decay`; tasks=2498 (expected 2498), unique=2498, order_match=True, audit_pass=True
- **AvgReward=0.6985019334; SR=54.1233% (1352/2498); L_success=112.8042 ms; C_success=5710.2194 ms; SLE=0.403863**
- Action concentration: node=8, max_node_share=0.25363034805411205, norm_entropy=0.8375603791307057, HHI=0.16239273369010296
- Failure stats: [{'algorithm_key': 'ppo', 'termination_reason': 'success', 'count': 1352, 'share': 0.5412329863891113}, {'algorithm_key': 'ppo', 'termination_reason': 'out_of_bounds', 'count': 785, 'share': 0.3142514011208967}, {'algorithm_key': 'ppo', 'termination_reason': 'step_cap', 'count': 210, 'share': 0.08406725380304243}, {'algorithm_key': 'ppo', 'termination_reason': 'premature_stop', 'count': 151, 'share': 0.06044835868694956}]

