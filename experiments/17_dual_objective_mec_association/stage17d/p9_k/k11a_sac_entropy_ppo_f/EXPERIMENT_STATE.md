# EXPERIMENT_STATE — K11-A-SAC-Entropy-PPO-F

- 2026-12-28 10:22–10:35 CST: independent directory/server roots created; config + protocols written; PPO-F dual-value/asymmetric-clip core implemented and preflight tests all pass; TD3 late-checkpoint 12-check consistency audit passes, C1_LATE_3500_6000 selects Ep3500; SAC-Entropy03/07 trainer derived from NetDepth-FixedLR SAC with only sac_eta change + extra entropy/alpha/Q/loss diagnostics; PPO-F trainer implemented; config audit 23/23 pass.
- No formal training of prior D1–D4 touched/modified. Prior D1 finished; D2 nearing 6000; D3/D4 running. New experiment scheduler will use safe GPU slots only, never terminate/duplicate prior jobs.
- Monitoring: new independent ops/watchdog/autopilot; reports every 30min (`monitor/latest.md`). Recovery/repair only own checkpoints/services; never alter hyperparameters; true numerical divergence preserved and reported.
