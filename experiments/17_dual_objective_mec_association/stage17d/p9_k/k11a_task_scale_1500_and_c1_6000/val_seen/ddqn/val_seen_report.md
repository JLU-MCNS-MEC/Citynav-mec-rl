# DDQN — Val-Seen Complete 2498 Closed-Loop Report

- Generated: 2026-12-29 09:29:33
- Selected C1 checkpoint: Episode 4500 (C1 candidates strictly 3500–6000)
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDQN-B64-LR1e3-6000/stage_4500.pt` SHA256 `e608d0e2b2cb88bb49eae723d3c74b17a81f604c83dd6ad1b3480037bb4da447`
- Result source: **reused_k11a_baseline_completion_val_seen_verified**; source dir `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/val_seen/ddqn/ep4500`; tasks=2498 (expected 2498), unique=2498, order_match=True, audit_pass=True
- **AvgReward=0.6554747727; SR=50.0801% (1251/2498); L_success=125.3051 ms; C_success=6241.6173 ms; SLE=0.359607**
- Action concentration: node=3, max_node_share=0.27638248408857047, norm_entropy=0.749297217719457, HHI=0.22201898580481083
- Failure stats: [{'algorithm_key': 'ddqn', 'termination_reason': 'success', 'count': 1251, 'share': 0.5008006405124099}, {'algorithm_key': 'ddqn', 'termination_reason': 'out_of_bounds', 'count': 869, 'share': 0.34787830264211367}, {'algorithm_key': 'ddqn', 'termination_reason': 'step_cap', 'count': 202, 'share': 0.08086469175340272}, {'algorithm_key': 'ddqn', 'termination_reason': 'premature_stop', 'count': 175, 'share': 0.07005604483586869}, {'algorithm_key': 'ddqn', 'termination_reason': 'collision', 'count': 1, 'share': 0.00040032025620496394}]

