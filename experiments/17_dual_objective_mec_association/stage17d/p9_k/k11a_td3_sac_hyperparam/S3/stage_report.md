# K11-A-SAC-S3-Eta03-AlphaMax003 — Stage Report Episode 1000

- Generated: 2026-12-28 15:50:27
- Scope: K11-A training-only (fresh Episode 0, seed42); **no Dev-300/C1/Val-Seen/Val-Unseen/Test/closed-loop**. Not closed-loop performance.
- Progress: 1000/4000 episodes; last episode=1000; DONE=False
- Actual config: algorithm=sac; hidden_dims=[256, 256, 256]; LR=0.0001/0.0001 fixed; batch=128; episodes=4000; seed=42; sac_eta=0.3; alpha_init=0.0003; alpha_min=1e-05; alpha_max=0.003; alpha_optimizer_lr=0.0001; auto_alpha=True
- Last row actual LR actor/critic=0.0001/0.0001; actual_batch_size=128; lr_check_ok=True
- Integrity: nonfinite update diagnostics count=0; reward identity max abs error=6.106226635438361e-16

## Current windows (original episode reward; strict complete windows)

- First500 (n=500): Reward=0.547416, SR=34.40%, L=170.93785257853355 ms, C=5766.180519587491 ms, SLE_train=0.21169410210421502, max_node_share_mean=0.924169345455662, action_entropy=0.08804120478154126
- Last100 (n=100): Reward=0.590230, SR=28.00%, L=143.98497753072743 ms, C=5118.664765248542 ms, SLE_train=0.18928946415564174, max_node_share_mean=0.7744532578154448, action_entropy=0.23846034662242083
- Last200 (n=200): Reward=0.586955, SR=32.00%, L=149.7449017855413 ms, C=4762.126518919367 ms, SLE_train=0.2121836707144103, max_node_share_mean=0.8135194671358883, action_entropy=0.19385483120071648
- Last500 (n=500): Reward=0.589736, SR=35.80%, L=150.1346057647769 ms, C=5129.629961154334 ms, SLE_train=0.2370665750564722, max_node_share_mean=0.8649434794068969, action_entropy=0.13617215662041648
- Last1000 (n=1000): Reward=0.568576, SR=35.10%, L=160.32878938861208 ms, C=5441.557870130125 ms, SLE_train=0.22438033858034362, max_node_share_mean=0.8945564124312795, action_entropy=0.11210668070097884
- Last500 action concentration: {"max_node_share_mean": 0.8647639163304668, "max_node_share_max": 1.0, "normalized_action_entropy_mean": 0.13628411632682683, "expert_selection_counts": {"small": 645, "medium": 21802, "ts": 197, "tm": 2952, "large": 609}, "feasible_action_count_mean": 9.984302381050785}

## SAC temperature/entropy diagnostics

- alpha last=0.0009296401985920966; log_alpha=-6.980712890625; alpha_min=1e-05; alpha_max=0.003; alpha_lr=0.0001
- last500 mean alpha=0.000716732638888061; min alpha(last500 history)=0.0005224712658673525; max alpha(last500)=0.0009296401985920966; std alpha(last500)=0.00012467221859768684
- last500 actual_policy_entropy=0.19656186335275444; target_entropy=0.6901016366602194; entropy_gap=-0.4935545796808873; temp_loss=3.5992715635883292; alpha_loss=3.5992715635883292
- update-level clamp counts all updates=12616: alpha_clamp_low=0; alpha_clamp_high=0; bound_hit=0; ratios=0.0/0.0/0.0
- last500 action entropy=0.13628411632682683; max_node_share=0.8647639163304668; feasible_count=9.984302381050785; selected_expert_counts={'small': 645, 'medium': 21802, 'ts': 197, 'tm': 2952, 'large': 609}
- update-level alpha clamp ratios are also retained per update in server `updates_diag.jsonl`; no per-episode-only approximation is used for formal update clamp statistics.

## Checkpoints and artifacts

- Checkpoints saved (server): [('stage_500.pt', 'bd39f8bc4879dd92'), ('stage_1000.pt', 'a75e1d73ae1f66ee')]
- Files: `training_reward_raw.csv`, `training_curves_source.csv`, `training_metrics.csv`, `history.jsonl.gz`, `config.json`, `checkpoint_manifest.csv`
- Stage/final curves: `plots/stages/S3_ep1000_stage_curves.png` / `.pdf`; source CSV `training_curves_source.csv`; export script `scripts/hp_export.py`
