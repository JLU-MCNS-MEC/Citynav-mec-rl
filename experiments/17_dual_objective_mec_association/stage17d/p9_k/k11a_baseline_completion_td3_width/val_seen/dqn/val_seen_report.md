# DQN — Val-Seen Complete 2498-task Closed-Loop Report

- Generated: 2026-12-29 02:56:26
- Selected C1 checkpoint: Episode 4000 (C1 candidates only [3500, 4000, 4500, 5000])
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-DQN-B64-LR1e3-6000/stage_4000.pt` SHA256 `19c72b91b22f2c95f6c5163634e620bf19e64b6846c90d0d36f8e9ca88ba794e`
- Result source: **newly_evaluated**; tasks=2498 (expected2498), unique=2498, audit_pass=True
- **AvgReward=0.607845; SR=51.5212% (1287/2498); L_success=148.4241 ms; C_success=7656.4133 ms; SLE=0.343155**
- Action concentration: most_selected_node=9, max_node_share=0.5147549290822315, normalized_entropy=0.6634407938667847, HHI=0.3174668454199222
- Failure statistics: [{'algorithm_key': 'dqn', 'termination_reason': 'success', 'count': 1287, 'share': 0.5152121697357886}, {'algorithm_key': 'dqn', 'termination_reason': 'out_of_bounds', 'count': 691, 'share': 0.2766212970376301}, {'algorithm_key': 'dqn', 'termination_reason': 'step_cap', 'count': 292, 'share': 0.11689351481184948}, {'algorithm_key': 'dqn', 'termination_reason': 'premature_stop', 'count': 228, 'share': 0.09127301841473179}]

