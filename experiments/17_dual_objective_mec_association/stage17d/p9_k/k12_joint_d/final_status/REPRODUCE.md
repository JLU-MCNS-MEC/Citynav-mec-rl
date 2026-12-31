# K12-Joint-D Reproduce

- Environment: `/home/zhangty/envs/citynav-mec/bin/python` (torch cu128, RTX5090 sm_120); repo `JLU-MCNS-MEC/Citynav-mec-rl`, branch `exp/citynav-mec-fixed50m-topdown`.
- Config: `configs/config.json`; frozen task manifests `configs/dev300_manifest.json` (300 tasks, SHA `a1477d25…`) and `configs/val_seen_manifest.json` (2498 val_seen tasks, SHA `2da37816…`).
- Stage 0 audit: `python -I scripts/d00_audit.py`; outputs `audit/SOURCE_MODEL_AUDIT.md`, `C1_DEFINITION_AUDIT.md`, `ENVIRONMENT_CONSISTENCY_AUDIT.md`, `ACTION_MAPPING_AUDIT.json`, `ENERGY_ACCOUNTING_AUDIT.json`, `checkpoint_inventory.csv/.json`, `task_manifest.json`.
- Evaluation worker (never shard; one process per checkpoint / Val-Seen run): `python -I scripts/d_eval_worker.py --split dev300 --algorithm ppo --episode 3500 --device cuda:0 --out <server dir> --seed 42 --threads 4`; Val-Seen `--split val_seen --algorithm <a> --episode <selected>`.
- Scheduler/ops: `python -I scripts/d_ops.py --interval 10`; reporter `python -I scripts/d_reporter.py --interval 1800`; watchdog `python -I scripts/d_watchdog.py --interval 300 --stuck-min 45`.
- C1 selection: `python -I scripts/d_select.py --algorithm all` (official rule: max full-precision Dev-300 mean K10-A reward; tie higher SR, lower successful avg single-step latency, lower episode).
- Export/analysis/reports/plots: `python -I scripts/d_export.py --all-completed`; `python -I scripts/d_analysis.py`; `python -I scripts/d_plots.py`; per-val report `python -I scripts/d_val_report.py --algorithm <a>`; final `python -I scripts/d_final_report.py` / `--post-push`.
- Results: `dev300/` (18 candidate journals ×300 tasks + C1 selection), `val_seen/` (3 selected journals ×2498 tasks + task_results.csv + reports), `data/`, `plots/`, `K12_JOINT_D_FINAL_REPORT.md`, `final_status/`.
- Raw checkpoints/step logs remain server-side under `/data/citynav_mec/runs/p9_k/k12_joint_d/` and logs `/data/citynav_mec/logs/p9_k/k12_joint_d/`; SHA256 manifests in `final_status/checkpoint_manifest.*`.
- Final recorded stage commit: `36ee9917ab0f8fc4e3e3705fdd43ed461baaec60` (Stage5_all_results_energy_figures_final_report, remote_verified=True).
