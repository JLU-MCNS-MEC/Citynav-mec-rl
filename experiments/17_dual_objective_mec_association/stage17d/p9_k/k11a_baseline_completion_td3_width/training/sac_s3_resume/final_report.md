# K11-A-SAC-S3-Eta03-AlphaMax003-6000 — FINAL training export (prefix Ep6000)

- Generated: 2026-12-28 22:01:47 (BJT); algorithm=sac; rows in prefix=6000; target episodes=6000; training target completed=True
- Actual config: actor_lr/critic_lr=0.0001/0.0001; batch=128; hidden_dims=[256, 256, 256]; reward_family=K10
- Supplement training reward mean(raw episode 4501–5000): **0.67853966851915** (n=500, complete_500=True)
- Last500 (strict complete window) avg_reward=0.6755371863150467, raw_reward_std=0.0853823860994961, SR=40.8%, L_success=114.88255276709845 ms, C_success=4536.853851499127 ms, SLE_train=0.3025378165598036, M100_std=0.00948929126667893, M200_std=0.007746154860031237
- All rolling windows M100 start Ep100, M150 start Ep150, M200 start Ep200; raw episode reward only, no secondary smoothing, no fabricated fields.
- Latest row: episode=6000, task_id=birmingham_block_12:6958, success=False, reward_raw=0.7001030075034871
- Checkpoints: 8 files listed in `checkpoint_manifest.csv`; large weights remain server-side.
- Files: `training_reward_raw.csv`, `training_reward_raw_slim.csv`, `training_curves_source.csv`, `training_window_metrics.csv`, `history.jsonl.gz`, `runtime_config.json`, `config_audit.json`, `action_distribution.csv`, `checkpoint_manifest.csv`, stage plot.

## Final task status

- Rows prefix: 6000/6000; DONE marker: True; no automatic extension beyond planned target.

- Server run dir: `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-SAC-S3-Eta03-AlphaMax003-6000`; large weights/replay remain on server with SHA in `checkpoint_manifest.csv`.

