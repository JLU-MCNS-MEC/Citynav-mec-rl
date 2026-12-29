# SAC — Val-Seen Complete 2498 Closed-Loop Report

- Generated: 2026-12-29 09:27:28
- Selected C1 checkpoint: Episode 4000 (C1 candidates strictly 3500–6000)
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-SAC-S3-Eta03-AlphaMax003/stage_4000.pt` SHA256 `d69959e53ec0459ccc5417e828461649e2ee258d590d43179cc90be3ecff43d1`
- Result source: **reused_k11a_baseline_completion_val_seen_verified**; source dir `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/val_seen/sac/ep4000`; tasks=2498 (expected 2498), unique=2498, order_match=True, audit_pass=True
- **AvgReward=0.6973446417; SR=43.6749% (1091/2498); L_success=106.9123 ms; C_success=4305.6022 ms; SLE=0.331688**
- Action concentration: node=8, max_node_share=0.2623333820062997, norm_entropy=0.830216320815867, HHI=0.16964987657650327
- Failure stats: [{'algorithm_key': 'sac', 'termination_reason': 'out_of_bounds', 'count': 1272, 'share': 0.5092073658927142}, {'algorithm_key': 'sac', 'termination_reason': 'success', 'count': 1091, 'share': 0.43674939951961567}, {'algorithm_key': 'sac', 'termination_reason': 'premature_stop', 'count': 117, 'share': 0.04683746997598078}, {'algorithm_key': 'sac', 'termination_reason': 'step_cap', 'count': 18, 'share': 0.007205764611689352}]

