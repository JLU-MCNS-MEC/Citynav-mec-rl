# DDPG — Val-Seen Complete 2498-task Closed-Loop Report

- Generated: 2026-12-29 00:28:07
- Selected C1 checkpoint: Episode 4500 (C1 candidates only [3500, 4000, 4500, 5000])
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000/stage_4500.pt` SHA256 `3b94174a5ec4ecc992157f1844db2c722f17b567edd0b3d13ea8879e2a7dd950`
- Result source: **newly_evaluated**; tasks=2498 (expected2498), unique=2498, audit_pass=True
- **AvgReward=0.653425; SR=40.4724% (1011/2498); L_success=125.6133 ms; C_success=4538.7906 ms; SLE=0.290337**
- Action concentration: most_selected_node=5, max_node_share=0.36393527261857855, normalized_entropy=0.5439260065410433, HHI=0.3045405452185734
- Failure statistics: [{'algorithm_key': 'ddpg', 'termination_reason': 'out_of_bounds', 'count': 1342, 'share': 0.5372297838270617}, {'algorithm_key': 'ddpg', 'termination_reason': 'success', 'count': 1011, 'share': 0.4047237790232186}, {'algorithm_key': 'ddpg', 'termination_reason': 'premature_stop', 'count': 115, 'share': 0.04603682946357086}, {'algorithm_key': 'ddpg', 'termination_reason': 'step_cap', 'count': 30, 'share': 0.01200960768614892}]

