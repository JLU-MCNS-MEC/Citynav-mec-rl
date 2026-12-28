# K11-A-SAC-S3-Eta03-AlphaMax003 — FINAL Task Report

- Generated: 2026-12-28 18:25:01
- Scope: K11-A training-only (fresh Episode 0, seed42); **no Dev-300/C1/Val-Seen/Val-Unseen/Test/closed-loop**. Not closed-loop performance.
- Progress: 4000/4000 episodes; last episode=4000; DONE=True
- Actual config: algorithm=sac; hidden_dims=[256, 256, 256]; LR=0.0001/0.0001 fixed; batch=128; episodes=4000; seed=42; sac_eta=0.3; alpha_init=0.0003; alpha_min=1e-05; alpha_max=0.003; alpha_optimizer_lr=0.0001; auto_alpha=True
- Last row actual LR actor/critic=0.0001/0.0001; actual_batch_size=128; lr_check_ok=True
- Integrity: nonfinite update diagnostics count=0; reward identity max abs error=6.661338147750939e-16

## Current windows (original episode reward; strict complete windows)

- First500 (n=500): Reward=0.547416, SR=34.40%, L=170.93785257853355 ms, C=5766.180519587491 ms, SLE_train=0.21169410210421502, max_node_share_mean=0.924169345455662, action_entropy=0.08804120478154126
- Last100 (n=100): Reward=0.667867, SR=38.00%, L=114.54437782755485 ms, C=3805.6858553233146 ms, SLE_train=0.2820645569574406, max_node_share_mean=0.6092804935475986, action_entropy=0.42966040255662263
- Last200 (n=200): Reward=0.676235, SR=42.00%, L=116.34941865058991 ms, C=4028.7047025570264 ms, SLE_train=0.3100497993751925, max_node_share_mean=0.5942427982428616, action_entropy=0.434378239422672
- Last500 (n=500): Reward=0.675098, SR=40.20%, L=117.57036253606995 ms, C=4232.218827113998 ms, SLE_train=0.29565760708612476, max_node_share_mean=0.5858042124637234, action_entropy=0.441730371360441
- Last1000 (n=1000): Reward=0.677199, SR=40.10%, L=115.56471526174388 ms, C=4188.475189577366 ms, SLE_train=0.29673173565509164, max_node_share_mean=0.5830661600216388, action_entropy=0.445120152019879
- Last500 action concentration: {"max_node_share_mean": 0.5862330888979296, "max_node_share_max": 1.0, "normalized_action_entropy_mean": 0.4413249944277948, "expert_selection_counts": {"small": 1314, "medium": 8601, "ts": 5404, "tm": 8511, "large": 2419}, "feasible_action_count_mean": 9.981011270680359}

## SAC temperature/entropy diagnostics

- alpha last=0.0006559313624165952; log_alpha=-7.32945442199707; alpha_min=1e-05; alpha_max=0.003; alpha_lr=0.0001
- last500 mean alpha=0.0006392756160348654; min alpha(last500 history)=0.0006022557499818504; max alpha(last500)=0.0006616952596232295; std alpha(last500)=1.9603798492579828e-05
- last500 actual_policy_entropy=0.6849324871931565; target_entropy=0.6900234111325296; entropy_gap=-0.005066449917490846; temp_loss=0.03727022088895067; alpha_loss=0.03727022088895067
- update-level clamp counts all updates=54195: alpha_clamp_low=0; alpha_clamp_high=0; bound_hit=0; ratios=0.0/0.0/0.0
- last500 action entropy=0.4413249944277948; max_node_share=0.5862330888979296; feasible_count=9.981011270680359; selected_expert_counts={'small': 1314, 'medium': 8601, 'ts': 5404, 'tm': 8511, 'large': 2419}
- update-level alpha clamp ratios are also retained per update in server `updates_diag.jsonl`; no per-episode-only approximation is used for formal update clamp statistics.

## Checkpoints and artifacts

- Checkpoints saved (server): [('stage_500.pt', 'bd39f8bc4879dd92'), ('stage_1000.pt', 'a75e1d73ae1f66ee'), ('stage_1500.pt', 'f3605db77a356917'), ('stage_2000.pt', '8a3c3a534315a058'), ('stage_2500.pt', 'ac79d39c148dd7d9'), ('stage_3000.pt', 'bf27b2d5292a1145'), ('stage_3500.pt', 'ae3e05dfe03c5a96'), ('stage_4000.pt', 'd69959e53ec0459c')]
- Files: `training_reward_raw.csv`, `training_curves_source.csv`, `training_metrics.csv`, `history.jsonl.gz`, `config.json`, `checkpoint_manifest.csv`
- Stage/final curves: `plots/stages/S3_ep4000_stage_curves.png` / `.pdf`; source CSV `training_curves_source.csv`; export script `scripts/hp_export.py`

## Final task status

- Task reached target episodes: 4000/4000; no automatic extension. Training-only; no Dev-300/C1/Val-Seen/Test/closed-loop.
- Server run dir: `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-SAC-S3-Eta03-AlphaMax003` (large checkpoints stay on server; SHA manifest above).
