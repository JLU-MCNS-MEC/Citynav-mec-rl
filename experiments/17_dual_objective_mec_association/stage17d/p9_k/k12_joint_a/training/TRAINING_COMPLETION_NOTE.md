# K12-Joint-A Training Completion Note (target 4000 episodes/algorithm)

- Time: 2026-12-30 16:58:50 (Beijing)
- Training target: 4000 episodes/algorithm, total 24000 episodes (user-revised from 6000; first 4000 rows of unchanged official 1000×6 mapping = 1000 tasks × 4 complete rounds).
- All six algorithms completed to durable Ep4000 checkpoints: see `training/run_manifest.json`, `training/effective_config_*.json`, `training/final_training_completion.json`, and per-algorithm `training/<aid>/history.csv.gz` + `rolling_windows.csv`.
- `training/final_training_summary.csv` contains lightweight last-500 (Ep3501-4000) training metrics computed directly from training histories.
- Per user instruction at 2026-12-30 ~16:51 BJT, the 90-minute diagnostic analysis package (resource-saturation deep diagnostics, deterministic offline policy audit, counterfactual analysis, Figures 1–10, final report/acceptance package) is **temporarily deferred**; this commit only pushes this stage's code, configs, documentation and training results. No closed-loop/Dev/Val/Test evaluation was performed.
- Raw training logs/checkpoints remain on server `/data/citynav_mec/runs/p9_k/k12_joint_a/runs/<run>/` (`history.jsonl`, `steps.jsonl.gz`, `offline_states.jsonl`, `last.pt`, `stage_500..4000.pt`, `DONE`).
