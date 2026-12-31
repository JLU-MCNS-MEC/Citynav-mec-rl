# K12-Joint-C Reproduce

- Environment: `/home/zhangty/envs/citynav-mec/bin/python` (torch cu128, RTX5090 sm_120); repo `JLU-MCNS-MEC/Citynav-mec-rl`, branch `exp/citynav-mec-fixed50m-topdown`.
- Config: `configs/config.json`; identical shared training tasks/mapping `configs/train1000_tasks.json` (SHA256 `651d9eab...`) and `configs/episode_task_mapping_6000.csv` (SHA256 `b514e4ed...`).
- Scope: only three new fresh Ep0→6000 jobs (PPO-3x256, DDPG-2x256, TD3-2x256), seed42; all other hyperparameters/state159/action(m,P,B)/K10-A reward frozen; no closed-loop tests; no extra seeds.
- Validation (16/16): `/home/zhangty/envs/citynav-mec/bin/python -I scripts/j_validate_c.py`
- Server-only rerun (do NOT overwrite existing histories/checkpoints): per algorithm
  `python -I scripts/j_train.py --algorithm <ppo|ddpg|td3> --episodes 6000 --seed 42 --device cuda --out <new_run_dir>`;
  scheduling: `scripts/j_ops_c.py --interval 10` (memory-aware max 3 own processes; never touches other users/experiments).
- Export: `python -I scripts/j_train_export_c.py` (reads completed server histories; writes training/, stages/RouteC_ep1500..6000/, data/RouteC_ep*_metrics.csv, reports/RouteC_EP*_STAGE_REPORT.md).
- Analysis: `python -I scripts/j_analysis_c.py` (six groups, 12×500 windows, last500/last1000, depth pairs, unified2/3, stability diagnostics, completeness/LR/epsilon/reward/historical traceability audit).
- Figures 1–8: `python -I scripts/j_plots_c.py` (PNG300dpi+PDF+source CSV+script under plots/ and plots/source/, manifest plots/plots_manifest.json).
- Final report/acceptance/manifests: `python -I scripts/j_final_report_c.py`; after staged pushes refresh with `python -I scripts/j_final_report_c.py --post-push`.
- Expected: three new C histories 6000 unique contiguous rows each (18000 new), fresh_origin=true, hidden dims PPO[256,256,256]/DDPG[256,256]/TD3[256,256]; historical B histories unchanged (merged Ep1–6000, Ep1–4000 prefix byte-identical to K12-A); six-group analysis, Figures1–8, 19-question report, 21/21 final acceptance; remote verified stage commits recorded in `final_status/GITHUB_VERIFY.json`.
- Checkpoints/logs remain server-side under `/data/citynav_mec/runs/p9_k/k12_joint_c/` and `/data/citynav_mec/logs/p9_k/k12_joint_c/`; large `.pt` files are not in Git; paths/sizes/SHA256 in `final_status/checkpoint_manifest.csv/json`.
- Final verified stage commit: `9ea03af962522aa7b4b9b6245c45ef5ed360d1f9` (stage `Stage4_full6000_training_records_and_analysis`, remote_verified=False).
