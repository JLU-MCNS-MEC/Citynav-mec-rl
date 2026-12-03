# P9 progress

Updated: 2026-12-03 09:36

- P8 complete; no P8/P9 formal training was active at P9 start; GPU idle.
- Reviewed remote draft `exp/stage17d-p9-diagnostics`; reused reward/update
  scaffolds after audit fixes; current stage17d/p9 is isolated.
- P9 reward implemented (0.3 delay weight), unit telescope test PASS.
- Reference Dev-300 baselines recomputed from P8 per-task records and match
  the user-provided values exactly: Fixed-Large 0.3151, Max-Quality 0.2831,
  Max-Rate 0.3207, Min-Latency 0.3053, Random 0.1773.
- DQN target sync fixed to 200 gradient updates; update cadence 4 env steps;
  PPO GAE .99/entropy .001 and no nan_to_num; SAC alpha 3e-4 with dynamic
  target entropy and checkpoint handling; all three actual resume tests
  running.
- Smoke: DQN 40 (86 updates), PPO 40+residual (2 update events), SAC 40
  (148 updates); no NaN/Inf/OOM.
- Formal P9 4000-episode training will start automatically via tmux after all
  three resume tests pass.

## 2026-12-03 14:16 — recovery and formal training start

- Recovery audit: no running P9 process; GPU idle; only resume-test
  checkpoints; no formal run existed.
- Exit 144 was the Claude waiting shell hitting its 120 s foreground limit;
  smoke Python runs completed with 40 episodes each and finite updates.
- DQN/SAC resume passed exactly. PPO initially failed because the save-only
  test (`--episodes 20`) performed a final residual rollout update. Added
  `--no-final-residual`; rerun passed exactly (15/15 episodes after resume).
- Added CUDA RNG to checkpoints (PPO/SAC sampling), effective_config.json,
  and fixed PPO residual ordering.
- Formal training started 14:16 in persistent tmux session `p9_train`:
  DQN and PPO running two-way; SAC auto-starts when a slot frees.
