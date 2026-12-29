# K11-A Task-Scale 1500x4 + C1 6000 (Independent Experiment)

- Experiment: `K11-A-Task-Scale-1500x4-And-C1-6000`
- Branch: `exp/citynav-mec-fixed50m-topdown`
- Local dir: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_task_scale_1500_and_c1_6000`
- Server runs: `/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000`
- Server logs: `/data/citynav_mec/logs/p9_k/k11a_task_scale_1500_and_c1_6000`

## Scope
- **Route A (1000×6)**: reuse six formal baselines (PPO-LR5-Decay, SAC-S3, TD3-T0, DDQN-D3, DDPG-D2, Standard DQN); unified Dev-300 C1 over six candidates `[3500,4000,4500,5000,5500,6000]` (36 candidate evaluations total; reuse verified historical results, run missing 5500/6000 Dev-300 for SAC/DDQN/DDPG/DQN); full Val-Seen 2498 for selected checkpoints (reuse only if exact checkpoint SHA/config/tasks/order/deterministic journal match), plus three audited fixed strategies (Min-Latency, Max-Quality-SR, RAGA-SR) → nine-strategy closed-loop comparison.
- **Route B (1500×4)**: build nested `Train1500 = Train1000 ∪ Extra500` from original validated pool, 4 independent round permutations, six algorithms fresh Ep0 seed42, 6000 episodes each (36,000 total), same network/reward/hyperparameters as formal baselines, task count/order configurable only; training/diagnostics only — no Dev-300/C1/Val-Seen for route B.

## Key artifacts
- `configs/`: root config, compare config, train1000_reference/extra500/train1500 tasks, round_orders_1500, episode_task_mapping_6000.csv, task_overlap_audit, train1500_manifest.
- `BASELINE_CONFIG_AUDIT.md`, `baseline_config_registry.json`, `baseline_config_comparison.csv`
- `reports/TRAIN1500_CONSTRUCTION_REPORT.md`, `audit/CONFIG_AND_ENVIRONMENT_AUDIT.md`
- `scripts/ts_*`: scheduler, watchdog, autopilot, state/report, C1/Val export, trainers, pipeline, plots, final report.
- `monitor/latest.md`, `monitor/progress.json`, `progress.json`
- Final report: `K11A_TASK_SCALE_1500_AND_C1_6000_FINAL_REPORT.md`

## Automation
- tmux session `citynav_k11a_task_scale_1500_and_c1_6000` (ops/watchdog/autopilot)
- 3-GPU dynamic scheduler: max 2 own workers/GPU, max 6 total, memory safety checks; never touches other users/experiments.
- 30-min reporting via session cron + own crontab line; 5-min watchdog repairs only own services; staged selective Git pushes with remote verification.
