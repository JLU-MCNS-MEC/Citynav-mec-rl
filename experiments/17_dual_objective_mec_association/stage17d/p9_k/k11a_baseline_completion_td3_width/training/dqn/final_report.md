# K11-A-DQN-B64-LR1e3-6000 — FINAL training export (prefix Ep6000)

- Generated: 2026-12-29 00:55:36 (BJT); algorithm=dqn; rows in prefix=6000; target episodes=6000; training target completed=True
- Actual config: actor_lr/critic_lr=0.001/0.001; batch=64; hidden_dims=[256, 256, 256]; reward_family=K10
- Supplement training reward mean(raw episode 4501–5000): **0.6229891948657876** (n=500, complete_500=True)
- Last500 (strict complete window) avg_reward=0.6133958138312912, raw_reward_std=0.10625340438000043, SR=51.6%, L_success=145.20645660426504 ms, C_success=7051.079956733381 ms, SLE_train=0.3474153038824483, M100_std=0.012515604870168983, M200_std=0.005505056399352348
- All rolling windows M100 start Ep100, M150 start Ep150, M200 start Ep200; raw episode reward only, no secondary smoothing, no fabricated fields.
- Latest row: episode=6000, task_id=birmingham_block_12:6958, success=False, reward_raw=0.6173450219511005
- Checkpoints: 20 files listed in `checkpoint_manifest.csv`; large weights remain server-side.
- Files: `training_reward_raw.csv`, `training_reward_raw_slim.csv`, `training_curves_source.csv`, `training_window_metrics.csv`, `history.jsonl.gz`, `runtime_config.json`, `config_audit.json`, `action_distribution.csv`, `checkpoint_manifest.csv`, stage plot.

## Final task status

- Rows prefix: 6000/6000; DONE marker: True; no automatic extension beyond planned target.

- Server run dir: `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-DQN-B64-LR1e3-6000`; large weights/replay remain on server with SHA in `checkpoint_manifest.csv`.

