# K12-Joint-DDPG-Improve

Unified baseline: DDPG-H2 (K12-Joint-DDPG-Hyperparam, Batch64, fixed LR1e-4, hidden [256,256], 6000 episodes, reused read-only, never retrained).

Two fresh Ep0→6000 experiments (seed42, independent random init, identical environment/action/state/reward/replay/exploration/task mapping as H2):
- **DDPG-C — K12-Joint-DDPG-C-ExpertSharedCritic**: H2 12-d Actor unchanged; structured critic `Q_joint = 0.1*Q_nav(s,e_m) + 0.9*Q_lat(s,m,p,b)` with real node-to-expert mapping `[small,medium,ts,tm,large]*2`; Q_nav receives state and expert category only (same expert nodes share Q_nav structurally); Q_lat receives full joint action.
- **DDPG-D — K12-Joint-DDPG-D-GradientCoordination**: H2 12-d Actor unchanged; validated DDPG-B DualCritic `Q_nav(s,m,p,b)` / `Q_lat(s,m,p,b)` with full joint action; protected raw-gradient projection on shared hidden and MEC-logits actor parameters when weighted gradient harms navigation gradient; power/bandwidth output rows keep weighted gradient unchanged.

Scope: training, training diagnostics, analysis, figures, staged GitHub pushes, final report. **No Dev-300 C1, no Val-Seen close-loop, no H2 retraining, no third training group.**

- Scripts: `scripts/` (`j_train.py`, `j_improve.py`, `j_nets.py`, `smoke_test.py`, `i00_audit.py`, `i_ops.py`, `i_reporter.py`, `i_watchdog.py`, `i_git_push.py`).
- Audit/design: `audit/AUDIT_AND_DESIGN.md`, `audit/audit_summary.json`.
- Server roots: `/data/citynav_mec/runs/p9_k/k12_joint_ddpg_improve`, `/data/citynav_mec/logs/p9_k/k12_joint_ddpg_improve`.
