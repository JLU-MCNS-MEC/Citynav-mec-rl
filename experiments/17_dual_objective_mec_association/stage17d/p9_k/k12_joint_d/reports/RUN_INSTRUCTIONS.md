# K12-Joint-D Run Instructions

- **Status**: code/config/audit ready; formal evaluation scheduled by `scripts/d_ops.py` in tmux session `citynav_k12_joint_d`; progress/ETA in `reports/PROGRESS_LATEST.md`.
- **Environment**: `/home/zhangty/envs/citynav-mec/bin/python` (torch cu128, RTX5090 sm_120); GPU 0/1/2 memory-aware; never touch other users/processes.
- **Launch (detached)**: `tmux new-session -d -s citynav_k12_joint_d -n ops 'cd <this dir> && /home/zhangty/envs/citynav-mec/bin/python -I scripts/d_ops.py --interval 10'`; additional windows `report` (`d_reporter.py --interval 1800`) and `watch` (`d_watchdog.py --interval 300 --stuck-min 45`).
- **Scheduler**: 18 Dev-300 jobs (3 algos × 6 eps 3500..6000) each one process × 300 tasks; after all 6 completed for an algorithm, `d_select.py` applies official C1 and scheduler immediately adds one Val-Seen job (2498 tasks continuous single process) for that algorithm; max 6 own workers, max 2 per GPU, min free memory check, 4 torch threads/worker.
- **Worker command**: `python -I scripts/d_eval_worker.py --split dev300|val_seen --algorithm ppo|ddpg|td3 --episode <3500..6000> --device cuda:<gpu> --out <server out dir> --seed 42 --threads 4`.
- **Resume**: worker validates existing journal rows (task order, checkpoint SHA, reward identity, energy identity, history SR) and continues from first missing task; no sharding across processes; if validation fails, worker refuses and does not splice inconsistent segments.
- **Selection**: `python -I scripts/d_select.py --algorithm all`; outputs `dev300/selected_checkpoints.json`, `dev300/all_18_checkpoint_metrics.csv`, `dev300/c1_ranking.csv`, `dev300/C1_SELECTION_REPORT.md`.
- **Monitoring**: `ops/ops_state.json`, `ops/heartbeat.json`, `watchdog_state.json`, `reports/PROGRESS_LATEST.md`, `RECOVERY_LOG.md`; 30min progress report; 5min watchdog with 45min stuck check.
- **Stop**: after final acceptance+GitHub remote verification, `scripts/d_cleanup.py` stops only this experiment's own tmux/ops/reporter/watchdog/worker processes; retains all results/logs/checkpoints; never start next stage.
