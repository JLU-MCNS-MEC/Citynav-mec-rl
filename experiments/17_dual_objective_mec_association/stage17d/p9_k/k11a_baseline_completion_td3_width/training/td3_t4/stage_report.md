# K11-A-TD3-T4-128-256-128 — STAGE training export (prefix Ep2000)

- Generated: 2026-12-28 22:19:06 (BJT); algorithm=td3; rows in prefix=2000; target episodes=5000; training target completed=False
- Actual config: actor_lr/critic_lr=0.0001/0.0001; batch=128; hidden_dims=[128, 256, 128]; reward_family=K10
- Supplement training reward mean(raw episode 4501–5000): **None** (n=0, complete_500=False)
- Last500 (strict complete window) avg_reward=0.5741655961190015, raw_reward_std=0.09253484476683375, SR=49.0%, L_success=163.37923589900868 ms, C_success=7458.389452676678 ms, SLE_train=0.3098743924213429, M100_std=0.008678615854708234, M200_std=0.00398950589869706
- All rolling windows M100 start Ep100, M150 start Ep150, M200 start Ep200; raw episode reward only, no secondary smoothing, no fabricated fields.
- Latest row: episode=2000, task_id=birmingham_block_12:6958, success=False, reward_raw=0.6635560391676683
- Checkpoints: 8 files listed in `checkpoint_manifest.csv`; large weights remain server-side.
- Files: `training_reward_raw.csv`, `training_reward_raw_slim.csv`, `training_curves_source.csv`, `training_window_metrics.csv`, `history.jsonl.gz`, `runtime_config.json`, `config_audit.json`, `action_distribution.csv`, `checkpoint_manifest.csv`, stage plot.

