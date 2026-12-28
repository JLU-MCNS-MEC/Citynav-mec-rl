# K11-A-DQN-B64-LR1e3-6000 — STAGE training export (prefix Ep1000)

- Generated: 2026-12-28 21:21:57 (BJT); algorithm=dqn; rows in prefix=1000; target episodes=6000; training target completed=False
- Actual config: actor_lr/critic_lr=0.001/0.001; batch=64; hidden_dims=[256, 256, 256]; reward_family=K10
- Supplement training reward mean(raw episode 4501–5000): **None** (n=0, complete_500=False)
- Last500 (strict complete window) avg_reward=0.5582312442404641, raw_reward_std=0.08833690934105021, SR=53.400000000000006%, L_success=174.79090550022107 ms, C_success=7834.320600394631 ms, SLE_train=0.3239887270414844, M100_std=0.010611612377030805, M200_std=0.007799610616278902
- All rolling windows M100 start Ep100, M150 start Ep150, M200 start Ep200; raw episode reward only, no secondary smoothing, no fabricated fields.
- Latest row: episode=1000, task_id=cambridge_block_28:20689, success=True, reward_raw=0.7159570176557599
- Checkpoints: 5 files listed in `checkpoint_manifest.csv`; large weights remain server-side.
- Files: `training_reward_raw.csv`, `training_reward_raw_slim.csv`, `training_curves_source.csv`, `training_window_metrics.csv`, `history.jsonl.gz`, `runtime_config.json`, `config_audit.json`, `action_distribution.csv`, `checkpoint_manifest.csv`, stage plot.

