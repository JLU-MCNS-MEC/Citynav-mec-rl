# Experiment State — K11-A-Baseline-Completion-TD3-Width

- Started: 2026-12-28 20:27 CST; updated: 2026-12-28 20:57 CST
- Supplement applied 20:40: C1 candidate range restricted to [3500,4000,4500,5000] in config/ops/C1/state code; already-running training jobs not interrupted; PPO historical Dev-300 re-ranked (selected Ep4000; new Val-Seen queued); fixed strategies verified.
- Trainings launched 20:33–20:34: SAC-S3 resume pid1962139 GPU0; TD3-T3 pid1962140 GPU0; DQN pid1962141 GPU1; TD3-T4 pid1962142 GPU1. All running, no OOM/NaN/stall.
- Services: ops pid1972351, watchdog pid1972355, autopilot pid1972359 in tmux `citynav_k11a_baseline_completion_td3_width`; own crontab 30-min report line; session cron edaf7dc4.
- Completed audits: DQN/DDQN target unit tests 9/9 pass; SAC resume source/invariants verified (prefix 1–4000 unchanged); TD3 T3/T4 actual network Linear shape audits pass; PPO four-candidate re-rank audit pass; fixed-strategy journals audit pass.
- SAC resume strict restore from original S3 `stage_4000.pt` SHA d69959e5…; source untouched; new run dir `.../runs/K11-A-SAC-S3-Eta03-AlphaMax003-6000`.
- PPO C1 new selected Ep4000 (DevAvgReward 0.6948938816); historical Ep5500 Val-Seen is now ineligible and excluded from formal comparison; new full 2498 Val-Seen Ep4000 running since 20:51.
- DDQN Dev-300 screening running (Ep3500/4000 done; Ep4500 running; Ep5000 pending); DDPG/DQN/SAC Dev-300 queued as checkpoints/GPU slots become available.
- No GitHub push yet at 20:57; Stage1 push in progress next.

## FINAL STATUS (auto-updated)
- Final status time: 2026-12-29 03:01:16
- Status: **pre_push_acceptance_ready_pending_github_verify**; all pre-push mandatory checks pass=True; GitHub remote verified=False.
- Trainings complete: SAC-S3 strict resume 4000→6000; Standard DQN 0→6000; TD3-T3 0→5000; TD3-T4 0→5000.
- C1 candidates restricted to [3500,4000,4500,5000]; selected: PPO=Ep4000, DDQN=Ep4500, DDPG=Ep4500, DQN=Ep4000, SAC=Ep4000.
- Val-Seen complete 2498 unique tasks for 5 DRL (PPO/DDQN/DQN/DDPG/SAC) + 3 fixed strategies reused/audited.
- Figures 1–11 + supplement 1×3 M100/M150/M200 reward convergence and full summary table generated; see plots/plots_manifest.json.
- Final report: K11A_BASELINE_COMPLETION_TD3_WIDTH_FINAL_REPORT.md; acceptance/audit/checkpoint SHA manifest in final_status/.
- Own services cleanup occurs only after Stage5/Stage5b remote verification; other experiments/users untouched.

