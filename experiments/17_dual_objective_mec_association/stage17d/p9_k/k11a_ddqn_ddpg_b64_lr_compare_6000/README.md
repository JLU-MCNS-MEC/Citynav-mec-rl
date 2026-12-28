# K11-A-DDQN-DDPG-B64-LR-Compare-6000

Independent K11-A fixed-LR comparison experiment (training only; no Dev-300/C1/Val-Seen).

- D1: K11-A-DDQN-B64-LR5e5-6000 — strict resume prior B64-LR5e5 DDQN Ep5000 → 6000
- D2: K11-A-DDPG-B64-LR5e5-6000 — strict resume prior B64-LR5e5 DDPG Ep5000 → 6000
- D3: K11-A-DDQN-B64-LR1e3-6000 — fresh Ep0 seed42, Batch64, fixed LR 1e-3, 6000 eps
- D4: K11-A-DDPG-B64-LR1e3-6000 — fresh Ep0 seed42, Batch64, fixed LR 1e-3, 6000 eps

Server root: `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000`
Logs: `/data/citynav_mec/logs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000`
Scripts: `scripts/cmp_ops.py`, `cmp_watchdog.py`, `cmp_state.py`, `cmp_autopilot.py`, `bb_train.py`, `cmp_analysis.py`, `cmp_plots.py`, `cmp_audit.py`, `cmp_report.py`, `cmp_finalize.py`, `bb_git_push.py`.
