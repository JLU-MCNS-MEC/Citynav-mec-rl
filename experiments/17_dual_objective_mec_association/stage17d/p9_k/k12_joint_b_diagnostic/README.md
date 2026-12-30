# K12-Joint-B-Diagnostic — Offline Policy Diagnostics

Independent read-only offline diagnostic experiment for K12-Joint-B training results (no new DRL training, no model updates, no optimizer.step, no closed-loop navigation tests, no Dev-300/C1/Val-Seen/Val-Unseen/Test).

Stages: Stage 0 data/code audit; Diagnostic-1 joint action exploration coverage; Diagnostic-2 Q-value monotonicity/ranking and credit assignment; Diagnostic-3 SAC hybrid action/entropy; Diagnostic-4 six-algorithm same-state resource counterfactual; Supplementary 159-d state information audit; Figures 1–17; final report `K12_JOINT_B_DIAGNOSTIC_FINAL_REPORT.md`; acceptance/GitHub verification.

Server large logs/checkpoints remain read-only under `/data/citynav_mec/runs/p9_k/k12_joint_b/` and `/data/citynav_mec/runs/p9_k/k12_joint_a/`; diagnostic outputs under `/data/citynav_mec/runs/p9_k/k12_joint_b_diagnostic/`.
