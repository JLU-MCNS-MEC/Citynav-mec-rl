# DQN — Val-Seen Complete 2498 Closed-Loop Report

- Generated: 2026-12-29 11:40:17
- Selected C1 checkpoint: Episode 6000 (C1 candidates strictly 3500–6000)
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-DQN-B64-LR1e3-6000/stage_6000.pt` SHA256 `0cfd17f98f087ec7eec17008c73e5d2463b0d834d388dd4dc184f1d04f5cacb0`
- Result source: **new_route_a_val_seen_20261229**; source dir `/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000/val_seen/dqn/ep6000`; tasks=2498 (expected 2498), unique=2498, order_match=True, audit_pass=True
- **AvgReward=0.6340014193; SR=54.8038% (1369/2498); L_success=138.0410 ms; C_success=7113.3254 ms; SLE=0.377822**
- Action concentration: node=8, max_node_share=0.7116861117793281, norm_entropy=0.4867637563255569, HHI=0.5226274126549331
- Failure stats: [{'algorithm_key': 'dqn', 'termination_reason': 'success', 'count': 1369, 'share': 0.5480384307445957}, {'algorithm_key': 'dqn', 'termination_reason': 'out_of_bounds', 'count': 654, 'share': 0.2618094475580464}, {'algorithm_key': 'dqn', 'termination_reason': 'step_cap', 'count': 328, 'share': 0.1313050440352282}, {'algorithm_key': 'dqn', 'termination_reason': 'premature_stop', 'count': 147, 'share': 0.0588470776621297}]

