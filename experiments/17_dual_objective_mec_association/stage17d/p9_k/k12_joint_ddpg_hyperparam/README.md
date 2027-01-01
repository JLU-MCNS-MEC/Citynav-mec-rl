# K12-Joint-DDPG-Hyperparam

2×2 Batch Size × Fixed Learning Rate controlled comparison on original **K12-Joint-C DDPG-2x256**:
- **H0** (reused read-only): Batch 64, fixed LR 5e-5 (`K12-Joint-C-DDPG-2x256`, 6000 episodes).
- **H1**: Batch 128, fixed LR 5e-5 (`K12-Joint-DDPG-H1-B128`, fresh Ep0→6000).
- **H2**: Batch 64, fixed LR 1e-4 (`K12-Joint-DDPG-H2-LR1e4`, fresh Ep0→6000).
- **H3**: Batch 128, fixed LR 1e-4 (`K12-Joint-DDPG-H3-B128-LR1e4`, fresh Ep0→6000).

Only training, diagnostics, convergence/2×2 interaction analysis, 9 figures, final report, GitHub staged pushes and verification. No Dev-300 C1 and no Val-Seen closed-loop testing. No reward/environment/network/action/replay/update hyperparameter changes besides the specified batch/lr cells. H0 is never retrained/modified; other experiments (including DDPG-A Eval) are untouched.
Server runs: `/data/citynav_mec/runs/p9_k/k12_joint_ddpg_hyperparam`; logs: `/data/citynav_mec/logs/p9_k/k12_joint_ddpg_hyperparam`.
Services: independent tmux session `citynav_k12_joint_ddpg_hyperparam` (`h_ops` scheduler, `h_reporter` 30-min, `h_watchdog` 5-min).
