# K11-A-Baseline-Final LR Consistency Audit

- Time (Beijing): 2026-12-27 20:13:47
- Requirement: all optimizer parameter-group learning rates exactly 1e-4 for every episode 5001..6000 (and confirmed for historical prefix 1..5000), including DDQN Q optimizer, DDPG/TD3 actor/critic optimizers, and SAC alpha optimizer; no LR scheduler/decay/warmup.
- SAC temperature alpha remains automatically learned (initial 3e-4, clamped 1e-5..1e-3, alpha optimizer LR=1e-4); it is not fixed.
- Epsilon schedule remains the original linear 1.0->0.05 over 4000 episodes (constant 0.05 after 4000); not extended/changed.
- Audit episodes required: [5000, 5001, 5100, 5250, 5500, 5750, 6000] (Episode 5000 restore source plus new-run points); optimizer states additionally inspected at available saved checkpoints 5000/5500/6000.
- Evidence: merged histories 1..6000 (24,000 real episode rows), saved checkpoints optimizer state dicts, trainer per-episode lr_report enforcement (`LR_FAILURE.json` absent), and resume logs.

## Summary

| Algorithm | Rows 1–5000 | Rows 5001–6000 | Rows 1–6000 | Actor LR min/max/mean | Critic LR min/max/mean | Alpha-opt LR min/max/mean | LR deviation eps | Epsilon deviation eps | All OK |
|---|---:|---:|---:|---|---|---|---:|---:|---|
| DDQN | 5000 | 1000 | 6000 | 0.0001/0.0001/0.0001 | 0.0001/0.0001/0.0001 | None/None/None (N/A) | 0 | 0 | **True** |
| DDPG | 5000 | 1000 | 6000 | 0.0001/0.0001/0.0001 | 0.0001/0.0001/0.0001 | None/None/None (N/A) | 0 | 0 | **True** |
| TD3 | 5000 | 1000 | 6000 | 0.0001/0.0001/0.0001 | 0.0001/0.0001/0.0001 | None/None/None (N/A) | 0 | 0 | **True** |
| SAC | 5000 | 1000 | 6000 | 0.0001/0.0001/0.0001 | 0.0001/0.0001/0.0001 | 0.0001/0.0001/0.0001 | 0 | 0 | **True** |

## Episode/update audit points (actual logged LR + optimizer state)

| Algorithm | Episode | global_step | Updates | Actual actor LR | Actual critic LR | Actual alpha-opt LR | Epsilon | SAC alpha | lr_check_ok | Checkpoint optimizer LRs | Role |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| DDQN | 5000 | 344559 | 85639 | 0.0001 | 0.0001 | None | 0.05 | None | True | {"opt": [0.0001]} | restore_source_episode_5000 |
| DDQN | 5001 | 344677 | 85669 | 0.0001 | 0.0001 | None | 0.05 | None | True | — | new_history_row_only |
| DDQN | 5100 | 351113 | 87278 | 0.0001 | 0.0001 | None | 0.05 | None | True | — | new_history_row_only |
| DDQN | 5250 | 361292 | 89823 | 0.0001 | 0.0001 | None | 0.05 | None | True | — | new_history_row_only |
| DDQN | 5500 | 380133 | 94533 | 0.0001 | 0.0001 | None | 0.05 | None | True | {"opt": [0.0001]} | new_stage_checkpoint |
| DDQN | 5750 | 397122 | 98780 | 0.0001 | 0.0001 | None | 0.05 | None | True | — | new_history_row_only |
| DDQN | 6000 | 415206 | 103301 | 0.0001 | 0.0001 | None | 0.05 | None | True | {"opt": [0.0001]} | new_stage_checkpoint |
| DDPG | 5000 | 339261 | 84316 | 0.0001 | 0.0001 | None | 0.05 | None | True | {"opt_q": [0.0001], "opt_pi": [0.0001]} | restore_source_episode_5000 |
| DDPG | 5001 | 339461 | 84366 | 0.0001 | 0.0001 | None | 0.05 | None | True | — | new_history_row_only |
| DDPG | 5100 | 346684 | 86172 | 0.0001 | 0.0001 | None | 0.05 | None | True | — | new_history_row_only |
| DDPG | 5250 | 357929 | 88983 | 0.0001 | 0.0001 | None | 0.05 | None | True | — | new_history_row_only |
| DDPG | 5500 | 376429 | 93608 | 0.0001 | 0.0001 | None | 0.05 | None | True | {"opt_q": [0.0001], "opt_pi": [0.0001]} | new_stage_checkpoint |
| DDPG | 5750 | 394150 | 98038 | 0.0001 | 0.0001 | None | 0.05 | None | True | — | new_history_row_only |
| DDPG | 6000 | 411914 | 102479 | 0.0001 | 0.0001 | None | 0.05 | None | True | {"opt_q": [0.0001], "opt_pi": [0.0001]} | new_stage_checkpoint |
| TD3 | 5000 | 315596 | 78400 | 0.0001 | 0.0001 | None | 0.05 | None | True | {"opt_q": [0.0001], "opt_pi": [0.0001]} | restore_source_episode_5000 |
| TD3 | 5001 | 315670 | 78418 | 0.0001 | 0.0001 | None | 0.05 | None | True | — | new_history_row_only |
| TD3 | 5100 | 321194 | 79799 | 0.0001 | 0.0001 | None | 0.05 | None | True | — | new_history_row_only |
| TD3 | 5250 | 330159 | 82040 | 0.0001 | 0.0001 | None | 0.05 | None | True | — | new_history_row_only |
| TD3 | 5500 | 344991 | 85748 | 0.0001 | 0.0001 | None | 0.05 | None | True | {"opt_q": [0.0001], "opt_pi": [0.0001]} | new_stage_checkpoint |
| TD3 | 5750 | 358954 | 89239 | 0.0001 | 0.0001 | None | 0.05 | None | True | — | new_history_row_only |
| TD3 | 6000 | 374645 | 93162 | 0.0001 | 0.0001 | None | 0.05 | None | True | {"opt_q": [0.0001], "opt_pi": [0.0001]} | new_stage_checkpoint |
| SAC | 5000 | 285770 | 70943 | 0.0001 | 0.0001 | 0.0001 | None | 0.0009337924420833588 | True | {"opt_q": [0.0001], "opt_pi": [0.0001], "opt_alpha": [0.0001]} | restore_source_episode_5000 |
| SAC | 5001 | 285844 | 70962 | 0.0001 | 0.0001 | 0.0001 | None | 0.0009327942389063537 | True | — | new_history_row_only |
| SAC | 5100 | 291827 | 72457 | 0.0001 | 0.0001 | 0.0001 | None | 0.0009401291026733816 | True | — | new_history_row_only |
| SAC | 5250 | 301071 | 74768 | 0.0001 | 0.0001 | 0.0001 | None | 0.0009345474536530674 | True | — | new_history_row_only |
| SAC | 5500 | 317252 | 78814 | 0.0001 | 0.0001 | 0.0001 | None | 0.0008826697594486177 | True | {"opt_q": [0.0001], "opt_pi": [0.0001], "opt_alpha": [0.0001]} | new_stage_checkpoint |
| SAC | 5750 | 332261 | 82566 | 0.0001 | 0.0001 | 0.0001 | None | 0.0009186011156998575 | True | — | new_history_row_only |
| SAC | 6000 | 348088 | 86523 | 0.0001 | 0.0001 | 0.0001 | None | 0.0008969285991042852 | True | {"opt_q": [0.0001], "opt_pi": [0.0001], "opt_alpha": [0.0001]} | new_stage_checkpoint |

## Per-episode and per-update LR records
- `training/lr_audit_per_episode.csv`: all 24,000 real episode rows with actual actor/critic/alpha LRs, update counts, epsilon, SAC alpha and LR/epsilon checks.
- Each history row's update_count is the cumulative optimizer update counter at that episode; the saved checkpoints at Episodes 5000 (historical restore source), 5500 and 6000 were loaded and every optimizer param group LR checked exactly 1e-4.
- All four algorithms: **PASS** (0 LR deviations, 0 epsilon-schedule deviations).
- Note: historical NetDepth checkpoints did not persist some logging-only counters (documented in CHECKPOINT_RESUME_AUDIT.md); this did not affect optimizer/replay/RNG/weights and was restored explicitly without altering training dynamics.
