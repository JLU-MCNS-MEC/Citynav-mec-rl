# K11-A-TD3-T3-128-128-128 — STAGE training export (prefix Ep4000)

- Generated: 2026-12-28 23:50:51 (BJT); algorithm=td3; rows in prefix=4000; target episodes=5000; training target completed=False
- Actual config: actor_lr/critic_lr=0.0001/0.0001; batch=128; hidden_dims=[128, 128, 128]; reward_family=K10
- Supplement training reward mean(raw episode 4501–5000): **None** (n=0, complete_500=False)
- Last500 (strict complete window) avg_reward=0.5957997821340325, raw_reward_std=0.10785942485384449, SR=40.0%, L_success=152.51376924977419 ms, C_success=6510.232180083907 ms, SLE_train=0.2627376076752032, M100_std=0.00913507849977006, M200_std=0.004831651501764969
- All rolling windows M100 start Ep100, M150 start Ep150, M200 start Ep200; raw episode reward only, no secondary smoothing, no fabricated fields.
- Latest row: episode=4000, task_id=cambridge_block_20:16751, success=True, reward_raw=0.7660920053237485
- Checkpoints: 14 files listed in `checkpoint_manifest.csv`; large weights remain server-side.
- Files: `training_reward_raw.csv`, `training_reward_raw_slim.csv`, `training_curves_source.csv`, `training_window_metrics.csv`, `history.jsonl.gz`, `runtime_config.json`, `config_audit.json`, `action_distribution.csv`, `checkpoint_manifest.csv`, stage plot.

