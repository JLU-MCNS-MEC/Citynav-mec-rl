# K11-A-DQN-B64-LR1e3-6000 — STAGE training export (prefix Ep2000)

- Generated: 2026-12-28 22:08:59 (BJT); algorithm=dqn; rows in prefix=2000; target episodes=6000; training target completed=False
- Actual config: actor_lr/critic_lr=0.001/0.001; batch=64; hidden_dims=[256, 256, 256]; reward_family=K10
- Supplement training reward mean(raw episode 4501–5000): **None** (n=0, complete_500=False)
- Last500 (strict complete window) avg_reward=0.5524702657065227, raw_reward_std=0.09683064215884282, SR=48.199999999999996%, L_success=172.79433870071736 ms, C_success=8045.871541233599 ms, SLE_train=0.294604539679072, M100_std=0.006635878483101818, M200_std=0.00400976552842613
- All rolling windows M100 start Ep100, M150 start Ep150, M200 start Ep200; raw episode reward only, no secondary smoothing, no fabricated fields.
- Latest row: episode=2000, task_id=birmingham_block_12:6958, success=False, reward_raw=0.6542256453554853
- Checkpoints: 8 files listed in `checkpoint_manifest.csv`; large weights remain server-side.
- Files: `training_reward_raw.csv`, `training_reward_raw_slim.csv`, `training_curves_source.csv`, `training_window_metrics.csv`, `history.jsonl.gz`, `runtime_config.json`, `config_audit.json`, `action_distribution.csv`, `checkpoint_manifest.csv`, stage plot.

