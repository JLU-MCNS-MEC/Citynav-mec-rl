# Reproduce / Re-run Notes (training-only)

- Experiment root: `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam`; server runs: `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam`; server logs: `/data/citynav_mec/logs/p9_k/k11a_td3_sac_hyperparam`.
- Python: `/home/zhangty/envs/citynav-mec/bin/python` (torch cu128, RTX 5090 sm_120).
- Configuration: `configs/config.json` (schema `k11a_td3_sac_hyperparam_config_v1`), plus `CONFIG_AUDIT.md` and `audit/config_audit.json` documenting the single planned difference per task.
- Training entry points (already completed; do NOT re-run without explicit user authorization):
  - `scripts/hp_td3_train.py` (T1/T2; fresh Ep0 seed42; 3x256; fixed LR; batch; 5000 episodes; checkpoints every 100 save-every / stage every 500; DONE marker at 5000)
  - `scripts/hp_sac_train.py` (S3/S4; fresh Ep0 seed42; 3x256; fixed LR1e-4; B128; eta0.3; auto alpha; init3e-4; min1e-5; alpha_max3e-3/1e-2; alpha_lr1e-4; 4000 episodes; DONE at 4000)
- Automation (this run used own independent services only):
  - `scripts/hp_ops.py` dynamic GPU scheduler (max_concurrent4, max_per_gpu2, first free>=12000MiB, collocation free>=9600MiB)
  - `scripts/hp_watchdog.py` (300s checks), `scripts/hp_autopilot.py` (120s), `scripts/hp_state.py` (30-min/progress reports)
  - `scripts/hp_export.py` (per-task exports/stage reports), `scripts/hp_pipeline.py` (staged idempotent selective Git pushes), `scripts/hp_git_push.py`
- Diagnostics:
  - `scripts/hp_td3_probe.py --once`: fixed probe `torch.manual_seed(20261228); torch.randn(500,159)`; evaluates Ep3000/3500/4000/4500/5000 actor `argmax`; outputs `data/td3_offline_probe.json`, `audit/td3_offline_probe.csv`.
  - `scripts/hp_plots.py --all`: regenerates Figures 1–7 PNG/PDF/source CSV/scripts from histories.
  - `scripts/hp_final_report.py`: rebuilds final report, metrics, acceptance checklist, completion manifest, checkpoint SHA manifest, final audit.
  - `scripts/hp_final_report.py --post-push`: updates acceptance/audit with final GitHub verify result after Stage5/Stage5b.
- Strict rolling-window definitions: M100 starts at Episode 100, M150 at 150, M200 at 200; mean of raw episode reward in the exact last W episodes; no secondary smoothing; no extrapolation of historical Figure 7 curves past their true history endpoints.
- Large checkpoints and raw server histories remain on server with SHA-256 in `final_status/checkpoint_manifest.json` and `final_status/completion_manifest.json`; never committed to Git.
- Safety constraints honored: no sudo/system changes; no other user's files/processes touched; no other experiment modified/terminated; no force push; no `git add .`; only own experiment files selectively pushed.
