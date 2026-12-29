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

## Supplemental directive 2026-12-29 09:23 — Route C Batch128 ablation & priority
- New independent experiment: `../k11a_batch128_ablation/` (`K11-A-Batch128-Ablation`), server `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/`, logs `/data/citynav_mec/logs/p9_k/k11a_batch128_ablation/`.
- Three fresh Ep0 seed42 single-variable baseline ablations only batch64→128: `K11-A-DDQN-D3-B128`, `K11-A-DQN-B128`, `K11-A-DDPG-D2-B128`; original 1000×6 tasks/orders; original fixed LRs 1e-3/1e-3/5e-5 (NOT unified 1e-4); hidden [256,256,256]; 6000 episodes each; no closed-loop evaluation for Route C.
- Priority in shared scheduler `scripts/ts_ops.py`: Tier 1 (parallel) Route A existing C1/Dev-300/Val-Seen + Route C Batch128; Tier 2 Route B 1500×4. No new 1500×4 launch before all three Batch128 started. Own Route B 1500×4 tasks were safely paused only at checkpoint boundary as `PAUSED_FOR_PRIORITY` (SIGTERM, never kill -9), with checkpoint/history verified; auto-resume from own `last.pt` when resources/priority allow. PPO continued running at time of switch; SAC-S3/TD3-T0/DDQN-D3 paused @Ep200 while three Batch128 launched; remaining paused tasks fill freed GPU slots by priority after Route A/C capacity.
- Scheduler priority record: `../k11a_batch128_ablation/docs/SCHEDULING_PRIORITY_CHANGE_RECORD.md`.
- Existing watchdog/autopilot/30-min report service reused; `ts_watchdog.py` recognizes `PAUSED_FOR_PRIORITY`; `ts_state.py` includes Route C focus (episode/6000, M100 Reward/SR/L, actual batch/LR, speed, ETA) and Route B paused/queue/ETA; autopilot triggers B128 independent pipeline Stages C0/C1/C2 (no duplicate services).
- Route C Stage C0 pushed and remote verified: commit `690ae7b0247b41811a9b5a3932dd6c969b524285` (2026-12-29 09:42:07); Stage1 setup/data/audit remote verified: commit `baaca0cc405cf4db0b86a2d3c823c002617ac2fb` (09:41:01).
