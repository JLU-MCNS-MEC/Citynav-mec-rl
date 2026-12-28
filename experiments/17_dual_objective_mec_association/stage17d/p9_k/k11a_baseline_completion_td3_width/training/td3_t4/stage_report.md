# K11-A-TD3-T4-128-256-128 — STAGE training export (prefix Ep3000)

- Generated: 2026-12-28 23:07:29 (BJT); algorithm=td3; rows in prefix=3000; target episodes=5000; training target completed=False
- Actual config: actor_lr/critic_lr=0.0001/0.0001; batch=128; hidden_dims=[128, 256, 128]; reward_family=K10
- Supplement training reward mean(raw episode 4501–5000): **None** (n=0, complete_500=False)
- Last500 (strict complete window) avg_reward=0.584125033430512, raw_reward_std=0.0979636030551485, SR=42.4%, L_success=159.3194434627115 ms, C_success=6610.1725354592945 ms, SLE_train=0.27200925093657324, M100_std=0.011088498683112498, M200_std=0.003264237111561873
- All rolling windows M100 start Ep100, M150 start Ep150, M200 start Ep200; raw episode reward only, no secondary smoothing, no fabricated fields.
- Latest row: episode=3000, task_id=cambridge_block_9:10294, success=False, reward_raw=0.48220790613908193
- Checkpoints: 11 files listed in `checkpoint_manifest.csv`; large weights remain server-side.
- Files: `training_reward_raw.csv`, `training_reward_raw_slim.csv`, `training_curves_source.csv`, `training_window_metrics.csv`, `history.jsonl.gz`, `runtime_config.json`, `config_audit.json`, `action_distribution.csv`, `checkpoint_manifest.csv`, stage plot.

