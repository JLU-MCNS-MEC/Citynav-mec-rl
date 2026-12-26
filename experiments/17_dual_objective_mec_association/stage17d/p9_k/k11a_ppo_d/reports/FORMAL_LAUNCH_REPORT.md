# Formal Launch Report — K11-A-PPO-D
- Time: 2026-12-26 16:04:40 BJT
- Mode: full automatic managed training, 3 formal tasks only, exactly 5000 episodes each (total 15000).
- Preflight audits/smoke tests ALL PASS (see audit/ and reports/SMOKE_TEST_REPORT.md).
- Fresh Episode 0 random initialization; no historical weights/optimizer/buffer; large checkpoints/replays kept server-only.
- No closed-loop evaluation / no Dev-300 / no C1 / no Val-Seen / no Val-Unseen / no Test / no non-PPO retraining / no Original PPO retraining as a fourth task / no PPO-E / no reward/state/action/expert/predictor changes.

## Launch state
- K11-A-PPO-NetDepth-FixedLR (netdepth_fixedlr): pid=3007929, gpu=0, mode=fresh, run_dir=/data/citynav_mec/runs/p9_k/k11a_ppo_d/runs/K11-A-PPO-NetDepth-FixedLR, log=/data/citynav_mec/logs/p9_k/k11a_ppo_d/train_netdepth_fixedlr.log
- K11-A-PPO-D1 (d1): pid=3007999, gpu=1, mode=fresh, run_dir=/data/citynav_mec/runs/p9_k/k11a_ppo_d/runs/K11-A-PPO-D1, log=/data/citynav_mec/logs/p9_k/k11a_ppo_d/train_d1.log
- K11-A-PPO-D3 (d3): pid=3008072, gpu=2, mode=fresh, run_dir=/data/citynav_mec/runs/p9_k/k11a_ppo_d/runs/K11-A-PPO-D3, log=/data/citynav_mec/logs/p9_k/k11a_ppo_d/train_d3.log
- Ops scheduler: `scripts/pd_ops.py` in own tmux session `citynav_k11a_ppo_d` window ops; watchdog: `scripts/pd_watchdog.py` window watchdog; 30-min reporting via `scripts/pd_state.py` and session cron; 45-min stale-report check+refresh in watchdog.
- Original PPO baseline for comparison: K11-A-PPO-Gradient-Diagnostic verified 5000-episode real history (read-only); NetDepth-FixedLR non-PPO baselines read-only from k11a_netdepth_fixedlr.
- Server ops state: `/data/citynav_mec/runs/p9_k/k11a_ppo_d/ops/state.json`; RECOVERY_LOG.md maintained.
