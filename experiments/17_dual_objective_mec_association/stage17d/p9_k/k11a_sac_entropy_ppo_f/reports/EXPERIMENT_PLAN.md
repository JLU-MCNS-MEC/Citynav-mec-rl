# K11-A-SAC-Entropy-PPO-F Experiment Plan

- Started: 2026-12-28 (Asia/Shanghai). Independent from prior experiments; prior D1–D4 continue untouched.
- Tasks/protocols: see `configs/config.json` and `audit/CONFIG_AUDIT.md`.
- Priority: (1) TD3 consistency check (done, selected Ep3500) → (2) SAC-Entropy03 → (3) SAC-Entropy07 → (4) PPO-F formal → (5) TD3 full Val-Seen 2498 → (6) SAC Dev-300 diagnostics (3 checkpoints × 2 eta) → (7) PPO-F late C1 Dev-300 (6 checkpoints) → PPO-F full Val-Seen 2498.
- GPU scheduler `sf_ops.py`: independent locks/PIDs; only own processes; fresh nvidia-smi; max 3 concurrent new tasks; at most 2 own tasks/GPU and second only if free ≥ task_est+6000MiB; first task requires fresh free ≥12000MiB; never touch other users/experiments. Priority order above, launches when safe resources exist without waiting for all GPUs idle.
- Watchdog `sf_watchdog.py` every 300s: process/heartbeat/duplicate/progress/log/OOM/NaN/checkpoint/disk/report freshness; repairs own ops/report only. Reports via cron every 30min and session CronCreate job; `sf_state.py` writes `monitor/latest.md`.
- Autopilot `sf_autopilot.py`: staged selective GitHub pushes: Stage1 design/config audit/PPO-F tests/TD3 consistency/launch; Stage2 per-1000 training stages + D1/D2 five-algorithm plots; Stage3 SAC results/entropy analysis/checkpoint diagnostics/reward curves; TD3 closed-loop results separate; Stage4 PPO-F full training/C1/Val-Seen; Stage5 final report/CSV/plots/scripts/manifest/reproduce; remote verification each push. All three new trainings + all evals complete then stop own services only.
- Acceptance: see directive; final report must answer 14 questions, distinguish training/Dev-300/Val-Seen, and state real data without presupposed improvement.
