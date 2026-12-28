# K11-A-DQN-B64-LR1e3-6000 — STAGE training export (prefix Ep3000)

- Generated: 2026-12-28 22:55:58 (BJT); algorithm=dqn; rows in prefix=3000; target episodes=6000; training target completed=False
- Actual config: actor_lr/critic_lr=0.001/0.001; batch=64; hidden_dims=[256, 256, 256]; reward_family=K10
- Supplement training reward mean(raw episode 4501–5000): **None** (n=0, complete_500=False)
- Last500 (strict complete window) avg_reward=0.5700748344219585, raw_reward_std=0.09491659717773566, SR=48.199999999999996%, L_success=164.23589166698073 ms, C_success=7139.187890857805 ms, SLE_train=0.3038861754871594, M100_std=0.006843565162534711, M200_std=0.0036199131207744787
- All rolling windows M100 start Ep100, M150 start Ep150, M200 start Ep200; raw episode reward only, no secondary smoothing, no fabricated fields.
- Latest row: episode=3000, task_id=cambridge_block_9:10294, success=False, reward_raw=0.4901580170192541
- Checkpoints: 11 files listed in `checkpoint_manifest.csv`; large weights remain server-side.
- Files: `training_reward_raw.csv`, `training_reward_raw_slim.csv`, `training_curves_source.csv`, `training_window_metrics.csv`, `history.jsonl.gz`, `runtime_config.json`, `config_audit.json`, `action_distribution.csv`, `checkpoint_manifest.csv`, stage plot.

