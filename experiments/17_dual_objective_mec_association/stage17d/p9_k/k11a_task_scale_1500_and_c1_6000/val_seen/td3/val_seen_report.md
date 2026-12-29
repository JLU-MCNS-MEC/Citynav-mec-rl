# TD3 — Val-Seen Complete 2498 Closed-Loop Report

- Generated: 2026-12-29 09:13:12
- Selected C1 checkpoint: Episode 3500 (C1 candidates strictly 3500–6000)
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/stage_3500.pt` SHA256 `767c64db7564ecdc7a11d681482342428d863c3442ec9e698a67e4304b414433`
- Result source: **reused_k11a_td3_c1_late_val_seen_verified**; source dir `/data/citynav_mec/runs/p9_k/k11a_sac_entropy_ppo_f/td3_c1_late/val_seen_2498_ep3500`; tasks=2498 (expected 2498), unique=2498, order_match=True, audit_pass=True
- **AvgReward=0.6081866908; SR=41.7934% (1044/2498); L_success=144.9441 ms; C_success=6103.1701 ms; SLE=0.281636**
- Action concentration: node=5, max_node_share=1.0, norm_entropy=-0.0, HHI=1.0
- Failure stats: [{'algorithm_key': 'td3', 'termination_reason': 'out_of_bounds', 'count': 1181, 'share': 0.47277822257806246}, {'algorithm_key': 'td3', 'termination_reason': 'success', 'count': 1044, 'share': 0.41793434747798236}, {'algorithm_key': 'td3', 'termination_reason': 'premature_stop', 'count': 200, 'share': 0.08006405124099279}, {'algorithm_key': 'td3', 'termination_reason': 'step_cap', 'count': 71, 'share': 0.02842273819055244}, {'algorithm_key': 'td3', 'termination_reason': 'collision', 'count': 2, 'share': 0.0008006405124099279}]

