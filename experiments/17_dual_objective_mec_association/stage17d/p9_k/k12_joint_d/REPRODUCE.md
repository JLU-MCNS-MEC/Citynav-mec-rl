# K12-Joint-D Reproduce

- Environment: `/home/zhangty/envs/citynav-mec/bin/python` (torch cu128, RTX5090 sm_120); repo `JLU-MCNS-MEC/Citynav-mec-rl`, branch `exp/citynav-mec-fixed50m-topdown`.
- Config: `configs/config.json`; frozen task manifests `configs/dev300_manifest.json` (300 tasks, SHA256 `a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239`) and `configs/val_seen_manifest.json` (2498 tasks filtered split=val_seen, SHA256 `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`).
- Stage 0 audit: `python -I scripts/d00_audit.py` → `audit/SOURCE_MODEL_AUDIT.md`, `C1_DEFINITION_AUDIT.md`, `ENVIRONMENT_CONSISTENCY_AUDIT.md`, `ACTION_MAPPING_AUDIT.json`, `ENERGY_ACCOUNTING_AUDIT.json`, `checkpoint_inventory.csv/.json`, `task_manifest.json`.
- Evaluation worker (one process per checkpoint / Val-Seen split; never shard): `python -I scripts/d_eval_worker.py --split dev300 --algorithm ppo --episode 3500 --device cuda:0 --out <server dir> --seed 42 --threads 4`; Val-Seen analogous with `--split val_seen` and C1-selected episode.
- Scheduler/ops: `python -I scripts/d_ops.py --interval 10`; reporter `python -I scripts/d_reporter.py --interval 1800`; watchdog `python -I scripts/d_watchdog.py --interval 300 --stuck-min 45`.
- C1 selection: `python -I scripts/d_select.py --algorithm all`; official rule max full-precision Dev-300 mean K10-A reward (tie: higher SR, lower successful-task avg single-step latency ms, lower episode).
- Analysis/plots/final report/acceptance scripts and outputs will be listed in the final report and final_status. Raw checkpoints/logs remain server-side under `/data/citynav_mec/runs/p9_k/k12_joint_d/` and `/data/citynav_mec/logs/p9_k/k12_joint_d/`.
- Final status/commit: to be updated after all evaluations, acceptance and GitHub remote verification.
