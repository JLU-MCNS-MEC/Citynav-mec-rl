# K12-Joint-D — Dev-300 C1 Checkpoint Screening and Val-Seen Full Closed-loop Evaluation

- **Running status**: IN PROGRESS — Stage 0 audit complete (18/18 checkpoints strict-load PASS, 16-d item audit OK, smoke PPO/DDPG/TD3 2 tasks each pass); formal Dev-300 screening and Val-Seen evaluation not yet started at this commit.
- **Progress**: audit 100%; formal evaluation 0/12894 tasks at Stage 1 commit (Dev-300 0/5400, Val-Seen 0/7494).
- **ETA**: To be updated dynamically from measured tasks/min in 30-minute progress reports (`reports/PROGRESS_LATEST.md`).
- **Scope**: only Dev-300 C1 screening of 3 algorithms × 6 checkpoints (Ep3500/4000/4500/5000/5500/6000; 18 × 300 = 5400 tasks) and Val-Seen full closed-loop (3 selected checkpoints × 2498 = 7494 tasks). No training, no continuation, no network/reward/constraint change, no extra experiments, no sharding.
- **Models**: PPO-2x256 = K12-Joint-B PPO-Continue6000 (K12-A Ep3500/4000 + K12-B Ep4500–6000); DDPG-2x256 = K12-Joint-C DDPG-2x256; TD3-2x256 = K12-Joint-C TD3-2x256; all hidden [256,256], state 159, joint action (m,P,B).
- **C1 rule (official historical K11-A)**: max full-precision Dev-300 mean K10-A reward over all 300 tasks; exact tie-break higher SR, lower successful avg single-step latency, lower episode; Val-Seen never used for selection.
- **Evaluation**: original K12 joint-action environment/state/reward code; deterministic explore=False; actual policy P/B applied via `JointEnv.step_joint`; no fixed 0.1W/5MHz override; per-job history SR empty start Beta(0.5,20) window100; full per-task journal and server-side per-step log.

## Key paths
- Config: `configs/config.json`; frozen task manifests: `configs/dev300_manifest.json` (300, SHA `a1477d25…`), `configs/val_seen_manifest.json` (2498, SHA `2da37816…`).
- Audit: `audit/SOURCE_MODEL_AUDIT.md`, `C1_DEFINITION_AUDIT.md`, `ENVIRONMENT_CONSISTENCY_AUDIT.md`, `ACTION_MAPPING_AUDIT.json`, `ENERGY_ACCOUNTING_AUDIT.json`, `checkpoint_inventory.csv/.json`, `task_manifest.json`.
- Code: `scripts/d_common.py`, `d_eval_worker.py`, `d_ops.py`, `d_select.py`, `d_reporter.py`, `d_watchdog.py`, `d_git_push.py`.
- Server results/logs: `/data/citynav_mec/runs/p9_k/k12_joint_d/`, `/data/citynav_mec/logs/p9_k/k12_joint_d/`.
- Instructions: `reports/RUN_INSTRUCTIONS.md`; reproduction: `REPRODUCE.md`.
