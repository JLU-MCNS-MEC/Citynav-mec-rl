# K11-A-SAC-S3-Eta03-AlphaMax003 — Stage Report Episode 2000

- Generated: 2026-12-28 16:32:50
- Scope: K11-A training-only (fresh Episode 0, seed42); **no Dev-300/C1/Val-Seen/Val-Unseen/Test/closed-loop**. Not closed-loop performance.
- Progress: 2000/4000 episodes; last episode=2000; DONE=False
- Actual config: algorithm=sac; hidden_dims=[256, 256, 256]; LR=0.0001/0.0001 fixed; batch=128; episodes=4000; seed=42; sac_eta=0.3; alpha_init=0.0003; alpha_min=1e-05; alpha_max=0.003; alpha_optimizer_lr=0.0001; auto_alpha=True
- Last row actual LR actor/critic=0.0001/0.0001; actual_batch_size=128; lr_check_ok=True
- Integrity: nonfinite update diagnostics count=0; reward identity max abs error=6.106226635438361e-16

## Current windows (original episode reward; strict complete windows)

- First500 (n=500): Reward=0.547416, SR=34.40%, L=170.93785257853355 ms, C=5766.180519587491 ms, SLE_train=0.21169410210421502, max_node_share_mean=0.924169345455662, action_entropy=0.08804120478154126
- Last100 (n=100): Reward=0.659475, SR=44.00%, L=121.4402560862719 ms, C=4133.876885211983 ms, SLE_train=0.3197741464745908, max_node_share_mean=0.5899593914034282, action_entropy=0.449732058712857
- Last200 (n=200): Reward=0.650703, SR=39.50%, L=120.86025673038814 ms, C=4708.626368639951 ms, SLE_train=0.2875854468308675, max_node_share_mean=0.5742359067579305, action_entropy=0.4594308818131782
- Last500 (n=500): Reward=0.654136, SR=39.60%, L=121.71852081529525 ms, C=4697.945378801191 ms, SLE_train=0.28754879795357197, max_node_share_mean=0.5820716940412861, action_entropy=0.45230623198765174
- Last1000 (n=1000): Reward=0.645820, SR=40.30%, L=128.9552621478928 ms, C=4866.643039806742 ms, SLE_train=0.28606981604739823, max_node_share_mean=0.6248885226832063, action_entropy=0.3963451011026596
- Last500 action concentration: {"max_node_share_mean": 0.5821482712856118, "max_node_share_max": 1.0, "normalized_action_entropy_mean": 0.4520495073006493, "expert_selection_counts": {"small": 1485, "medium": 12127, "ts": 4657, "tm": 8906, "large": 1630}, "feasible_action_count_mean": 9.973070721066355}

## SAC temperature/entropy diagnostics

- alpha last=0.0008201683522202075; log_alpha=-7.106000900268555; alpha_min=1e-05; alpha_max=0.003; alpha_lr=0.0001
- last500 mean alpha=0.0011209388729184866; min alpha(last500 history)=0.0008201683522202075; max alpha(last500)=0.0014656716957688332; std alpha(last500)=0.00020619870132074274
- last500 actual_policy_entropy=0.7932325756086172; target_entropy=0.6900098488788412; entropy_gap=0.1032407011965041; temp_loss=-0.7049979612080245; alpha_loss=-0.7049979612080245
- update-level clamp counts all updates=26701: alpha_clamp_low=0; alpha_clamp_high=0; bound_hit=0; ratios=0.0/0.0/0.0
- last500 action entropy=0.4520495073006493; max_node_share=0.5821482712856118; feasible_count=9.973070721066355; selected_expert_counts={'small': 1485, 'medium': 12127, 'ts': 4657, 'tm': 8906, 'large': 1630}
- update-level alpha clamp ratios are also retained per update in server `updates_diag.jsonl`; no per-episode-only approximation is used for formal update clamp statistics.

## Checkpoints and artifacts

- Checkpoints saved (server): [('stage_500.pt', 'bd39f8bc4879dd92'), ('stage_1000.pt', 'a75e1d73ae1f66ee'), ('stage_1500.pt', 'f3605db77a356917'), ('stage_2000.pt', '8a3c3a534315a058')]
- Files: `training_reward_raw.csv`, `training_curves_source.csv`, `training_metrics.csv`, `history.jsonl.gz`, `config.json`, `checkpoint_manifest.csv`
- Stage/final curves: `plots/stages/S3_ep2000_stage_curves.png` / `.pdf`; source CSV `training_curves_source.csv`; export script `scripts/hp_export.py`
