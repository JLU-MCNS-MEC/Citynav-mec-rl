# Experiment State — K11-A-TD3-SAC-Hyperparam

- Updated: 2026-12-28 19:25:59 (BJT)
- Status: all four training tasks completed; final report/figures/manifests/audit generated; Stage5/Stage5b final push handled by `hp_pipeline.py` (remote verification recorded in `final_status/GITHUB_VERIFY.json`).
- T1 `K11-A-TD3-T1-LR5e5-B128`: 5000/5000, DONE=True, run_dir `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-TD3-T1-LR5e5-B128`.
- T2 `K11-A-TD3-T2-LR1e4-B64`: 5000/5000, DONE=True, run_dir `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-TD3-T2-LR1e4-B64`.
- S3 `K11-A-SAC-S3-Eta03-AlphaMax003`: 4000/4000, DONE=True, run_dir `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-SAC-S3-Eta03-AlphaMax003`.
- S4 `K11-A-SAC-S4-Eta03-AlphaMax010`: 4000/4000, DONE=True, run_dir `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-SAC-S4-Eta03-AlphaMax010`.
- Training-only: no Dev-300/C1/Val-Seen/Val-Unseen/Test/closed-loop; no extra training/auto-continuation started.
- Key outputs: `K11A_TD3_SAC_HYPERPARAM_FINAL_REPORT.md`, `plots/`, `data/`, `audit/`, `final_status/`.
- Historical experiments and other users' jobs were not modified; checkpoints remain on server with SHA manifest.
- After final Stage5/Stage5b verified push, own pipeline services can be stopped (only this experiment's own ops/watchdog/autopilot); other experiments' services untouched.


## Final GitHub push verification
- Time: 2026-12-28 19:26:13
- Final result commit: 075ad761f68e28594632d72f2f4ff5114906e31b
- Stage5b verify commit: a795feb0d6ea70131834a34e76d1de21527401bc
- Remote verified: True


## Final GitHub push verification
- Time: 2026-12-28 19:27:15
- Final result commit: 6f228f4167d0a9a3d15e5f6d0cf6eb9c8440789f
- Stage5b verify commit: a795feb0d6ea70131834a34e76d1de21527401bc
- Remote verified: True


## Services cleaned
- Time: 2026-12-28 19:28:29
- Own ops/watchdog/autopilot PIDs 1641783/1642477/1642786 terminated after all done and remote-verified pushes.
- Own tmux session citynav_k11a_td3_sac_hyperparam killed; own crontab report line and session cron c7abb95b removed; other experiments/users untouched.
- Cleanup evidence: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/final_status/SERVICES_CLEANED.json`, `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/final_status/CLEANUP_REPORT.md`.
- Latest remote-verified commit before cleanup: db3c93a083edd1364996029a89528f4d472fea33.
