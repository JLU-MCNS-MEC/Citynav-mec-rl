# PPO — Val-Seen Complete 2498-task Closed-Loop Report

- Generated: 2026-12-28 22:59:05
- Selected C1 checkpoint: Episode 4000 (C1 candidates only [3500, 4000, 4500, 5000])
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/stage_4000.pt` SHA256 `dfcef92b15e8b8353dd4d16c2440bad7c5b52d753b093e9f808a37f8a0f711c6`
- Result source: **historical_reused**; tasks=2498 (expected2498), unique=2498, audit_pass=True
- **AvgReward=0.695235; SR=52.2018% (1304/2498); L_success=113.8634 ms; C_success=5508.3249 ms; SLE=0.388281**
- Action concentration: most_selected_node=8, max_node_share=0.2952171096704185, normalized_entropy=0.8867928745473981, HHI=0.15437195379539242
- Failure statistics: [{'algorithm_key': 'ppo', 'termination_reason': 'success', 'count': 1304, 'share': 0.522017614091273}, {'algorithm_key': 'ppo', 'termination_reason': 'out_of_bounds', 'count': 856, 'share': 0.34267413931144913}, {'algorithm_key': 'ppo', 'termination_reason': 'step_cap', 'count': 177, 'share': 0.07085668534827862}, {'algorithm_key': 'ppo', 'termination_reason': 'premature_stop', 'count': 161, 'share': 0.0644515612489992}]

