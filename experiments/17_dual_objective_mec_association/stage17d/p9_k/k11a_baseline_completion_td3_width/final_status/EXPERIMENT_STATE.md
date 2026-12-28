# Experiment State — K11-A-Baseline-Completion-TD3-Width (FINAL)

- Final status time: 2026-12-29 03:01:16
- Status: **pre_push_acceptance_ready_pending_github_verify**; all pre-push mandatory checks pass=True; GitHub remote verified=False.
- Trainings complete: SAC-S3 strict resume 4000→6000; Standard DQN 0→6000; TD3-T3 0→5000; TD3-T4 0→5000.
- C1 candidates restricted to [3500,4000,4500,5000]; selected: PPO=Ep4000, DDQN=Ep4500, DDPG=Ep4500, DQN=Ep4000, SAC=Ep4000.
- Val-Seen complete 2498 unique tasks for 5 DRL (PPO/DDQN/DQN/DDPG/SAC) + 3 fixed strategies reused/audited.
- Figures 1–11 + supplement 1×3 M100/M150/M200 reward convergence and full summary table generated; see plots/plots_manifest.json.
- Final report: K11A_BASELINE_COMPLETION_TD3_WIDTH_FINAL_REPORT.md; acceptance/audit/checkpoint SHA manifest in final_status/.
- Own services cleanup occurs only after Stage5/Stage5b remote verification; other experiments/users untouched.

