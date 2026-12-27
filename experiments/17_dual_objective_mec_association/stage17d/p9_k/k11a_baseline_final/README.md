# K11-A-Baseline-Final

Independent experiment directory for strict resume of four non-PPO DRL baselines
(DDQN, DDPG, TD3, SAC) from the exact K11-A-NetDepth-FixedLR configuration E:
hidden layers [256,256,256] ReLU, fixed LR 1e-4 all optimizers (including SAC alpha optimizer),
state 159, actions 10, K10-A reward G_i=0.1*S_i+0.9*(1-L_i/400), epsilon schedule over 4000 episodes unchanged.

## Allowed formal work

- Strict resume Episode 5000 -> 6000: exactly 1000 new episodes per algorithm (4x1000=4000 new episodes), first new 5001, last 6000.
- Dev-300 C1 screening: 4 algorithms x 11 candidate episodes = 44 checkpoints x 300 tasks = 13200 tasks.
- Val-Seen full closed-loop test: 4 C1-selected checkpoints x 2498 tasks = 9992 tasks.
- Analysis, figures 1-8, final report, GitHub stages 1-5, verification.
- No fresh Ep0 training, no PPO training, no new architecture/LR/hyperparameter/reward/state/action expert/predictor changes, no Val-Unseen/Test, no sharding, no SLE selection.

## Directory layout

- `configs/config.json`: complete protocol/path configuration.
- `scripts/`: trainer (`bl_train.py` adapted exact copy of NetDepth-FixedLR mechanics), eval worker, C1, analysis, plots, report, ops/watchdog/autopilot/git push.
- `audit/`: source confirmations and checkpoint/resume audit.
- `training/`: merged histories 1..6000 (gz), metadata, LR audit, training audits, checkpoint manifest.
- `dev300/`: Dev-300 C1 all candidates/selected/report/per-task logs.
- `val_seen/`: Val-Seen per-task logs, complete summaries, audits.
- `data/`: all summary/analysis CSVs and JSON.
- `plots/`, `plots/source/`: Figures 1-8 (PNG>=300dpi + PDF) and source CSVs.
- `reports/`: stage reports and final report.
- `monitor/`: 30-min progress reports (`latest.md`) and watchdog states.

## Key audit/protocol files

- `CHECKPOINT_RESUME_AUDIT.md`, `checkpoint_resume_audit.csv`
- `LR_CONSISTENCY_AUDIT.md`, `lr_consistency_summary.csv`
- `DEV300_C1_SELECTION_REPORT.md`, `dev300_c1_all_candidates.csv`, `dev300_c1_selected_checkpoints.csv`, `checkpoint_selection_manifest.json`
- `CLOSED_LOOP_METRICS_AUDIT.md`, `val_seen_completeness_audit.csv`, `reward_consistency_audit.csv`, `sle_consistency_audit.csv`
- `K11A_BASELINE_FINAL_REPORT.md`, `K11A_BASELINE_FINAL_COMPLETION_MANIFEST.json`
- `checkpoint_manifest.csv`

## Server locations (large checkpoints stay outside Git)

- New run dirs: `/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-{DDQN,DDPG,TD3,SAC}`
- Dev-300 jobs: `/data/citynav_mec/runs/p9_k/k11a_baseline_final/dev300/<algo>/ep<episode>`
- Val-Seen jobs: `/data/citynav_mec/runs/p9_k/k11a_baseline_final/val_seen/<algo>`
- Ops/logs: `/data/citynav_mec/runs/p9_k/k11a_baseline_final/ops`, `/data/citynav_mec/logs/p9_k/k11a_baseline_final`
- Historical K11-A-NetDepth-FixedLR dirs are read-only and never modified.

