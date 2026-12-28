# K11-A-TD3-T3-128-128-128 — STAGE training export (prefix Ep1000)

- Generated: 2026-12-28 21:26:59 (BJT); algorithm=td3; rows in prefix=1000; target episodes=5000; training target completed=False
- Actual config: actor_lr/critic_lr=0.0001/0.0001; batch=128; hidden_dims=[128, 128, 128]; reward_family=K10
- Supplement training reward mean(raw episode 4501–5000): **None** (n=0, complete_500=False)
- Last500 (strict complete window) avg_reward=0.5709774496768434, raw_reward_std=0.08842143310018724, SR=52.400000000000006%, L_success=166.60028205801092 ms, C_success=7499.7433156370125 ms, SLE_train=0.3275782674536052, M100_std=0.007147641018666831, M200_std=0.008196792130852745
- All rolling windows M100 start Ep100, M150 start Ep150, M200 start Ep200; raw episode reward only, no secondary smoothing, no fabricated fields.
- Latest row: episode=1000, task_id=cambridge_block_28:20689, success=False, reward_raw=0.548694200872093
- Checkpoints: 5 files listed in `checkpoint_manifest.csv`; large weights remain server-side.
- Files: `training_reward_raw.csv`, `training_reward_raw_slim.csv`, `training_curves_source.csv`, `training_window_metrics.csv`, `history.jsonl.gz`, `runtime_config.json`, `config_audit.json`, `action_distribution.csv`, `checkpoint_manifest.csv`, stage plot.

