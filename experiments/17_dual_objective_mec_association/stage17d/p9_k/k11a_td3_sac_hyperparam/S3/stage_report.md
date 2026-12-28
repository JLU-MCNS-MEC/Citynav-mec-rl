# K11-A-SAC-S3-Eta03-AlphaMax003 — Stage Report Episode 3000

- Generated: 2026-12-28 17:17:20
- Scope: K11-A training-only (fresh Episode 0, seed42); **no Dev-300/C1/Val-Seen/Val-Unseen/Test/closed-loop**. Not closed-loop performance.
- Progress: 3000/4000 episodes; last episode=3000; DONE=False
- Actual config: algorithm=sac; hidden_dims=[256, 256, 256]; LR=0.0001/0.0001 fixed; batch=128; episodes=4000; seed=42; sac_eta=0.3; alpha_init=0.0003; alpha_min=1e-05; alpha_max=0.003; alpha_optimizer_lr=0.0001; auto_alpha=True
- Last row actual LR actor/critic=0.0001/0.0001; actual_batch_size=128; lr_check_ok=True
- Integrity: nonfinite update diagnostics count=0; reward identity max abs error=6.661338147750939e-16

## Current windows (original episode reward; strict complete windows)

- First500 (n=500): Reward=0.547416, SR=34.40%, L=170.93785257853355 ms, C=5766.180519587491 ms, SLE_train=0.21169410210421502, max_node_share_mean=0.924169345455662, action_entropy=0.08804120478154126
- Last100 (n=100): Reward=0.660865, SR=34.00%, L=116.87959012136146 ms, C=4574.700017649826 ms, SLE_train=0.2505871135571585, max_node_share_mean=0.5646194006603383, action_entropy=0.46267313448206115
- Last200 (n=200): Reward=0.665368, SR=35.00%, L=115.47708464728402 ms, C=4004.318673705082 ms, SLE_train=0.25906179584026384, max_node_share_mean=0.5924007687155652, action_entropy=0.4350565145504451
- Last500 (n=500): Reward=0.670015, SR=36.80%, L=115.03740521214635 ms, C=4152.852399966803 ms, SLE_train=0.2727490284843428, max_node_share_mean=0.5966721433742437, action_entropy=0.42919826517018683
- Last1000 (n=1000): Reward=0.672253, SR=39.20%, L=116.04129466193822 ms, C=4247.567166486456 ms, SLE_train=0.2896515781081705, max_node_share_mean=0.5880469193862295, action_entropy=0.4365116669565198
- Last500 action concentration: {"max_node_share_mean": 0.5966459230251723, "max_node_share_max": 1.0, "normalized_action_entropy_mean": 0.42927181786262475, "expert_selection_counts": {"small": 803, "medium": 10471, "ts": 6492, "tm": 7563, "large": 2454}, "feasible_action_count_mean": 9.979007410428517}

## SAC temperature/entropy diagnostics

- alpha last=0.000622087623924017; log_alpha=-7.382429599761963; alpha_min=1e-05; alpha_max=0.003; alpha_lr=0.0001
- last500 mean alpha=0.0006531037647509948; min alpha(last500 history)=0.0006194983725436032; max alpha(last500)=0.000685208011418581; std alpha(last500)=1.895486977955872e-05
- last500 actual_policy_entropy=0.6906999886604815; target_entropy=0.6899658668950859; entropy_gap=0.0007732412690453751; temp_loss=-0.005690780180712708; alpha_loss=-0.005690780180712708
- update-level clamp counts all updates=40543: alpha_clamp_low=0; alpha_clamp_high=0; bound_hit=0; ratios=0.0/0.0/0.0
- last500 action entropy=0.42927181786262475; max_node_share=0.5966459230251723; feasible_count=9.979007410428517; selected_expert_counts={'small': 803, 'medium': 10471, 'ts': 6492, 'tm': 7563, 'large': 2454}
- update-level alpha clamp ratios are also retained per update in server `updates_diag.jsonl`; no per-episode-only approximation is used for formal update clamp statistics.

## Checkpoints and artifacts

- Checkpoints saved (server): [('stage_500.pt', 'bd39f8bc4879dd92'), ('stage_1000.pt', 'a75e1d73ae1f66ee'), ('stage_1500.pt', 'f3605db77a356917'), ('stage_2000.pt', '8a3c3a534315a058'), ('stage_2500.pt', 'ac79d39c148dd7d9'), ('stage_3000.pt', 'bf27b2d5292a1145')]
- Files: `training_reward_raw.csv`, `training_curves_source.csv`, `training_metrics.csv`, `history.jsonl.gz`, `config.json`, `checkpoint_manifest.csv`
- Stage/final curves: `plots/stages/S3_ep3000_stage_curves.png` / `.pdf`; source CSV `training_curves_source.csv`; export script `scripts/hp_export.py`
