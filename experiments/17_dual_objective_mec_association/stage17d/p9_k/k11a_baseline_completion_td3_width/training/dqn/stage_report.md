# K11-A-DQN-B64-LR1e3-6000 — STAGE training export (prefix Ep5000)

- Generated: 2026-12-29 00:17:03 (BJT); algorithm=dqn; rows in prefix=5000; target episodes=6000; training target completed=False
- Actual config: actor_lr/critic_lr=0.001/0.001; batch=64; hidden_dims=[256, 256, 256]; reward_family=K10
- Supplement training reward mean(raw episode 4501–5000): **0.6229891948657876** (n=500, complete_500=True)
- Last500 (strict complete window) avg_reward=0.6229891948657876, raw_reward_std=0.10134938492409695, SR=50.4%, L_success=142.59569378724845 ms, C_success=6873.885363982686 ms, SLE_train=0.3422964832452603, M100_std=0.010205274559168117, M200_std=0.008844458851709952
- All rolling windows M100 start Ep100, M150 start Ep150, M200 start Ep200; raw episode reward only, no secondary smoothing, no fabricated fields.
- Latest row: episode=5000, task_id=cambridge_block_28:20689, success=False, reward_raw=0.6032283684412583
- Checkpoints: 17 files listed in `checkpoint_manifest.csv`; large weights remain server-side.
- Files: `training_reward_raw.csv`, `training_reward_raw_slim.csv`, `training_curves_source.csv`, `training_window_metrics.csv`, `history.jsonl.gz`, `runtime_config.json`, `config_audit.json`, `action_distribution.csv`, `checkpoint_manifest.csv`, stage plot.

