# K11-A-TD3-T4-128-256-128 — FINAL training export (prefix Ep5000)

- Generated: 2026-12-29 00:23:16 (BJT); algorithm=td3; rows in prefix=5000; target episodes=5000; training target completed=True
- Actual config: actor_lr/critic_lr=0.0001/0.0001; batch=128; hidden_dims=[128, 256, 128]; reward_family=K10
- Supplement training reward mean(raw episode 4501–5000): **0.607010677243394** (n=500, complete_500=True)
- Last500 (strict complete window) avg_reward=0.607010677243394, raw_reward_std=0.11321221155630681, SR=42.8%, L_success=146.02191658077595 ms, C_success=5871.276821053337 ms, SLE_train=0.28738089433271274, M100_std=0.01125607526684168, M200_std=0.008223270534107891
- All rolling windows M100 start Ep100, M150 start Ep150, M200 start Ep200; raw episode reward only, no secondary smoothing, no fabricated fields.
- Latest row: episode=5000, task_id=cambridge_block_28:20689, success=False, reward_raw=0.5092235359188368
- Checkpoints: 17 files listed in `checkpoint_manifest.csv`; large weights remain server-side.
- Files: `training_reward_raw.csv`, `training_reward_raw_slim.csv`, `training_curves_source.csv`, `training_window_metrics.csv`, `history.jsonl.gz`, `runtime_config.json`, `config_audit.json`, `action_distribution.csv`, `checkpoint_manifest.csv`, stage plot.

## Final task status

- Rows prefix: 5000/5000; DONE marker: True; no automatic extension beyond planned target.

- Server run dir: `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-TD3-T4-128-256-128`; large weights/replay remain on server with SHA in `checkpoint_manifest.csv`.

