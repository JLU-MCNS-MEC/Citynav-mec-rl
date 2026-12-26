# Formal Launch Report — K11-A-PPO-FixedLR
- Time: 2026-12-26 20:38:37 BJT
- Mode: full automatic managed training; exactly two formal tasks; 6000 episodes each (total 12000).
- Preflight audits and smoke tests ALL PASS (see audit/ and reports/SMOKE_TEST_REPORT.md).
- Fresh Episode 0 random initialization; no historical weights/optimizer/buffer; no closed-loop evaluation; no other training tasks.
- Initial ops launch command contained a stale script filename pd_train.py and exited before starting any training; fixed to fl_train.py at 20:38:58 and relaunched fresh Episode 0 (recorded in server ops/RECOVERY_LOG.md). No data/checkpoint affected.

## Launch state
- K11-A-PPO-FixedLR-2 (fixedlr_2): fixed_lr=0.0002, gpu=0, pid=3547184, mode=fresh, run_dir=/data/citynav_mec/runs/p9_k/k11a_ppo_fixedlr/runs/K11-A-PPO-FixedLR-2, log=/data/citynav_mec/logs/p9_k/k11a_ppo_fixedlr/train_fixedlr_2.log
- K11-A-PPO-FixedLR-3 (fixedlr_3): fixed_lr=0.0003, gpu=1, pid=3547252, mode=fresh, run_dir=/data/citynav_mec/runs/p9_k/k11a_ppo_fixedlr/runs/K11-A-PPO-FixedLR-3, log=/data/citynav_mec/logs/p9_k/k11a_ppo_fixedlr/train_fixedlr_3.log
- Ops scheduler `scripts/fl_ops.py` in own tmux session `citynav_k11a_ppo_fixedlr` window ops; watchdog `scripts/fl_watchdog.py` window watchdog; autopilot `scripts/fl_autopilot.py`; 30-min reporting via `scripts/fl_state.py` + session cron; 45-min stale-report check/refresh in watchdog.
- Server ops state: `/data/citynav_mec/runs/p9_k/k11a_ppo_fixedlr/ops/state.json`; RECOVERY_LOG.md maintained.
