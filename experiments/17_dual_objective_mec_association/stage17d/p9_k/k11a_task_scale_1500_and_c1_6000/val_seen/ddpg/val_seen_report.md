# DDPG — Val-Seen Complete 2498 Closed-Loop Report

- Generated: 2026-12-29 11:00:48
- Selected C1 checkpoint: Episode 6000 (C1 candidates strictly 3500–6000)
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000/stage_6000.pt` SHA256 `8c2e54c88e552c0640da692e86d748765f9bbd8eb791b7ebfb7f2282a687fe61`
- Result source: **new_route_a_val_seen_20261229**; source dir `/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000/val_seen/ddpg/ep6000`; tasks=2498 (expected 2498), unique=2498, order_match=True, audit_pass=True
- **AvgReward=0.6868586960; SR=45.0761% (1126/2498); L_success=116.0955 ms; C_success=4864.5685 ms; SLE=0.333015**
- Action concentration: node=5, max_node_share=0.3349756599335644, norm_entropy=0.7193158657985711, HHI=0.2237285667068354
- Failure stats: [{'algorithm_key': 'ddpg', 'termination_reason': 'out_of_bounds', 'count': 1164, 'share': 0.46597277822257804}, {'algorithm_key': 'ddpg', 'termination_reason': 'success', 'count': 1126, 'share': 0.45076060848678945}, {'algorithm_key': 'ddpg', 'termination_reason': 'premature_stop', 'count': 164, 'share': 0.0656525220176141}, {'algorithm_key': 'ddpg', 'termination_reason': 'step_cap', 'count': 44, 'share': 0.017614091273018415}]

