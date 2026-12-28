# K11-A-TD3-T2-LR1e4-B64 — Stage Report Episode 3000

- Generated: 2026-12-28 17:38:21
- Scope: K11-A training-only (fresh Episode 0, seed42); **no Dev-300/C1/Val-Seen/Val-Unseen/Test/closed-loop**. Not closed-loop performance.
- Progress: 3000/5000 episodes; last episode=3000; DONE=False
- Actual config: algorithm=td3; hidden_dims=[256, 256, 256]; LR=0.0001/0.0001 fixed; batch=64; episodes=5000; seed=42; TD3 policy_delay=2; target policy smoothing categorical; exploration epsilon schedule unchanged
- Last row actual LR actor/critic=0.0001/0.0001; actual_batch_size=64; lr_check_ok=True
- Integrity: nonfinite update diagnostics count=0; reward identity max abs error=7.771561172376096e-16

## Current windows (original episode reward; strict complete windows)

- First500 (n=500): Reward=0.549058, SR=47.60%, L=176.43263233674915 ms, C=7746.9007067730145 ms, SLE_train=0.28704065076734164, max_node_share_mean=0.20033128087945842, action_entropy=0.9224267243740112
- Last100 (n=100): Reward=0.578203, SR=36.00%, L=153.86541403100804 ms, C=6698.222735581217 ms, SLE_train=0.23536901463488347, max_node_share_mean=0.7192271763388682, action_entropy=0.46972118926328066
- Last200 (n=200): Reward=0.590564, SR=38.50%, L=152.95306905161056 ms, C=6281.98120245368 ms, SLE_train=0.25250440393404233, max_node_share_mean=0.7100056201407056, action_entropy=0.4784147388987485
- Last500 (n=500): Reward=0.584125, SR=42.40%, L=159.3194434627115 ms, C=6610.1725354592945 ms, SLE_train=0.27200925093657324, max_node_share_mean=0.6860102731933788, action_entropy=0.5094261762288268
- Last1000 (n=1000): Reward=0.586055, SR=45.00%, L=157.10447485555738 ms, C=6636.875212085464 ms, SLE_train=0.29093171920874816, max_node_share_mean=0.6334481721333948, action_entropy=0.5704069651461964
- Last500 action concentration: {"max_node_share_mean": 0.6861357915296848, "max_node_share_max": 1.0, "normalized_action_entropy_mean": 0.509277790339818, "expert_selection_counts": {"small": 22877, "medium": 2236, "ts": 2274, "tm": 2190, "large": 2217}, "feasible_action_count_mean": 9.977375611115555}

## TD3 diagnostics (last500 means unless noted)

- Q_mean=0.6725274228679856; Q_max max=1.3712456226348877; Q1_mean=0.679311051184861; Q2_mean=0.679372858864808; Q1-Q2 abs diff=0.012795071605694127; TargetQ_mean=0.6802121407582206; TD_error=0.01817444185565276; critic_loss=0.0010129101393954283; actor_loss=-0.674777225982741; grad_norm=0.051863545104412115
- policy_delay=2; total critic_updates=48485.0; actor_updates=24242.0; target_updates=24242.0
- exploration_noise(last)=0.287559389847462; deterministic max_prob mean=0.9999999997921748; action agreement(executed vs deterministic) mean=0.6840102731933788; exploration step fraction=0.35349294139235193
- last row executed_actions/deterministic_actions counts: executed={'0': 2, '1': 3, '2': 0, '3': 7, '4': 3, '5': 58, '6': 3, '7': 3, '8': 4, '9': 3}; deterministic={'0': 0, '1': 0, '2': 0, '3': 0, '4': 0, '5': 86, '6': 0, '7': 0, '8': 0, '9': 0}; actor_output_distribution_mean(last)=[2.486552024068359e-12, 5.93719646928249e-10, 6.393633739973499e-12, 2.4737101367219657e-11, 1.812244775474375e-11, 1.0, 5.360683765427473e-10, 2.1823641986887293e-12, 2.00653602033831e-12, 5.088308524323974e-13]
- Note: exploration noise is original epsilon-greedy exploration; deterministic action is argmax of actor logits after removing exploration. Offline deterministic action diagnostics at checkpoints 3000/3500/4000/4500/5000 are generated separately (fixed seeded probe set from prior TD3 audit, no new environment rollout).

## Checkpoints and artifacts

- Checkpoints saved (server): [('stage_500.pt', '7b847834dc23b400'), ('stage_1000.pt', '3dd76102aaf48cfa'), ('stage_1500.pt', '18ad4a8d3a945bb2'), ('stage_2000.pt', '48daeee34e41a6e6'), ('stage_2500.pt', 'be40d8e19dc6119f'), ('stage_3000.pt', '0ad54dff12c0373b')]
- Files: `training_reward_raw.csv`, `training_curves_source.csv`, `training_metrics.csv`, `history.jsonl.gz`, `config.json`, `checkpoint_manifest.csv`
- Stage/final curves: `plots/stages/T2_ep3000_stage_curves.png` / `.pdf`; source CSV `training_curves_source.csv`; export script `scripts/hp_export.py`
