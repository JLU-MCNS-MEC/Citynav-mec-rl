# K11-A TD3/SAC Hyperparameter Sensitivity (independent experiment)

- Experiment: `K11-A-TD3-SAC-Hyperparam`
- Independent repo dir: `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam`
- Independent server run/log roots: `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam`, `/data/citynav_mec/logs/p9_k/k11a_td3_sac_hyperparam`
- Four fresh Ep0 training runs, training + offline training-state actor diagnostics only; **no** Dev-300/C1/Val-Seen/Val-Unseen/Test/closed-loop evaluation:
  - T1: `K11-A-TD3-T1-LR5e5-B128` — TD3 3×256, fixed LR 5e-5, B128, 5000ep
  - T2: `K11-A-TD3-T2-LR1e4-B64` — TD3 3×256, fixed LR 1e-4, B64, 5000ep
  - S3: `K11-A-SAC-S3-Eta03-AlphaMax003` — SAC 3×256, fixed LR 1e-4, B128, eta0.3, alpha_max=0.003, 4000ep
  - S4: `K11-A-SAC-S4-Eta03-AlphaMax010` — SAC 3×256, fixed LR 1e-4, B128, eta0.3, alpha_max=0.010, 4000ep
- Candidate baseline registry: `BASELINE_REGISTRY.md`.
- Run/automation entry points: `scripts/hp_ops.py`, `scripts/hp_watchdog.py`, `scripts/hp_autopilot.py`, `scripts/hp_state.py`.
- Stage/final artifacts: reports/plots/source CSVs/audit; large checkpoints stay on server with SHA in manifest.
