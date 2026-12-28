# K11-A-DQN-B64-LR1e3-6000 — STAGE training export (prefix Ep4000)

- Generated: 2026-12-28 23:42:11 (BJT); algorithm=dqn; rows in prefix=4000; target episodes=6000; training target completed=False
- Actual config: actor_lr/critic_lr=0.001/0.001; batch=64; hidden_dims=[256, 256, 256]; reward_family=K10
- Supplement training reward mean(raw episode 4501–5000): **None** (n=0, complete_500=False)
- Last500 (strict complete window) avg_reward=0.5991483704378102, raw_reward_std=0.10040639493250532, SR=49.8%, L_success=151.40402559103657 ms, C_success=7231.1954686021845 ms, SLE_train=0.3283517893252435, M100_std=0.00894290879836782, M200_std=0.007683902035049545
- All rolling windows M100 start Ep100, M150 start Ep150, M200 start Ep200; raw episode reward only, no secondary smoothing, no fabricated fields.
- Latest row: episode=4000, task_id=cambridge_block_20:16751, success=False, reward_raw=0.5969347411162496
- Checkpoints: 14 files listed in `checkpoint_manifest.csv`; large weights remain server-side.
- Files: `training_reward_raw.csv`, `training_reward_raw_slim.csv`, `training_curves_source.csv`, `training_window_metrics.csv`, `history.jsonl.gz`, `runtime_config.json`, `config_audit.json`, `action_distribution.csv`, `checkpoint_manifest.csv`, stage plot.

