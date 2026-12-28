# K11-A-TD3-T1-LR5e5-B128 — Stage Report Episode 2000

- Generated: 2026-12-28 16:50:45
- Scope: K11-A training-only (fresh Episode 0, seed42); **no Dev-300/C1/Val-Seen/Val-Unseen/Test/closed-loop**. Not closed-loop performance.
- Progress: 2000/5000 episodes; last episode=2000; DONE=False
- Actual config: algorithm=td3; hidden_dims=[256, 256, 256]; LR=5e-05/5e-05 fixed; batch=128; episodes=5000; seed=42; TD3 policy_delay=2; target policy smoothing categorical; exploration epsilon schedule unchanged
- Last row actual LR actor/critic=5e-05/5e-05; actual_batch_size=128; lr_check_ok=True
- Integrity: nonfinite update diagnostics count=0; reward identity max abs error=7.771561172376096e-16

## Current windows (original episode reward; strict complete windows)

- First500 (n=500): Reward=0.549082, SR=47.60%, L=176.4183057115865 ms, C=7746.571194394273 ms, SLE_train=0.2870559945828909, max_node_share_mean=0.20031624328547348, action_entropy=0.922505839035492
- Last100 (n=100): Reward=0.573973, SR=48.00%, L=161.9761415319028 ms, C=6021.301377563629 ms, SLE_train=0.30506576714554495, max_node_share_mean=0.4984495129310698, action_entropy=0.7031796988547171
- Last200 (n=200): Reward=0.570277, SR=47.50%, L=163.6280465684756 ms, C=7062.1504176031185 ms, SLE_train=0.3001225252299417, max_node_share_mean=0.5028574502406027, action_entropy=0.7075680036415092
- Last500 (n=500): Reward=0.574166, SR=49.00%, L=163.37923589900868 ms, C=7458.389452676678 ms, SLE_train=0.3098743924213429, max_node_share_mean=0.48113056865401754, action_entropy=0.7301569543174673
- Last1000 (n=1000): Reward=0.572904, SR=49.30%, L=163.76194931210776 ms, C=7106.675989925232 ms, SLE_train=0.31134705772554444, max_node_share_mean=0.42788418883284046, action_entropy=0.7750195649892837
- Last500 action concentration: {"max_node_share_mean": 0.4812861233568717, "max_node_share_max": 1.0, "normalized_action_entropy_mean": 0.7299670965254301, "expert_selection_counts": {"small": 17303, "medium": 3774, "ts": 3827, "tm": 3790, "large": 3817}, "feasible_action_count_mean": 9.974619450651668}

## TD3 diagnostics (last500 means unless noted)

- Q_mean=0.5696293776283103; Q_max max=1.2150033712387085; Q1_mean=0.5759715826768219; Q2_mean=0.5759679582209929; Q1-Q2 abs diff=0.012114743727973545; TargetQ_mean=0.5769947581591723; TD_error=0.020953402904949594; critic_loss=0.001816856771718933; actor_loss=-0.5728283675320729; grad_norm=0.0782781926561112
- policy_delay=2; total critic_updates=32408.0; actor_updates=16204.0; target_updates=16204.0
- exploration_noise(last)=0.5251187796949237; deterministic max_prob mean=0.9999997332360867; action agreement(executed vs deterministic) mean=0.47564445754290646; exploration step fraction=0.5852176243172079
- last row executed_actions/deterministic_actions counts: executed={'0': 0, '1': 0, '2': 1, '3': 0, '4': 0, '5': 2, '6': 0, '7': 1, '8': 0, '9': 1}; deterministic={'0': 0, '1': 0, '2': 0, '3': 0, '4': 0, '5': 5, '6': 0, '7': 0, '8': 0, '9': 0}; actor_output_distribution_mean(last)=[4.2866468774604985e-08, 2.144409961601923e-07, 3.135228752171315e-08, 3.7679280140423543e-08, 7.344306283130208e-08, 0.9999985933303833, 9.603296348359437e-07, 1.515425367415446e-08, 1.6555560655717726e-08, 9.429249026027264e-09]
- Note: exploration noise is original epsilon-greedy exploration; deterministic action is argmax of actor logits after removing exploration. Offline deterministic action diagnostics at checkpoints 3000/3500/4000/4500/5000 are generated separately (fixed seeded probe set from prior TD3 audit, no new environment rollout).

## Checkpoints and artifacts

- Checkpoints saved (server): [('stage_500.pt', 'a95a903cf5179325'), ('stage_1000.pt', '8bc7d6623c36bd36'), ('stage_1500.pt', 'e6fec7386bf8b70b'), ('stage_2000.pt', 'f148b049d613261f')]
- Files: `training_reward_raw.csv`, `training_curves_source.csv`, `training_metrics.csv`, `history.jsonl.gz`, `config.json`, `checkpoint_manifest.csv`
- Stage/final curves: `plots/stages/T1_ep2000_stage_curves.png` / `.pdf`; source CSV `training_curves_source.csv`; export script `scripts/hp_export.py`
