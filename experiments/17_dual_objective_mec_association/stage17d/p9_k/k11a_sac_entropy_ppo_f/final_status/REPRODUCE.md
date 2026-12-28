# Reproduce / Audit Commands (K11-A-SAC-Entropy-PPO-F)

- Generated: 2026-12-28 15:52:48
- No retraining is needed to regenerate the reports/figures from real logs; all commands are read-only w.r.t. training/eval outputs and write only this experiment's data/plots/reports.
- Server data run roots: `/data/citynav_mec/runs/p9_k/k11a_sac_entropy_ppo_f`; logs: `/data/citynav_mec/logs/p9_k/k11a_sac_entropy_ppo_f`.

```bash
cd /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_sac_entropy_ppo_f
/home/zhangty/envs/citynav-mec/bin/python -I scripts/sf_config_audit.py
/home/zhangty/envs/citynav-mec/bin/python -I scripts/sf_td3_audit.py
/home/zhangty/envs/citynav-mec/bin/python -I scripts/sf_sac_analysis.py
/home/zhangty/envs/citynav-mec/bin/python -I scripts/sf_eval_analysis.py --part all
/home/zhangty/envs/citynav-mec/bin/python -I scripts/sf_ppo_f_analysis.py
/home/zhangty/envs/citynav-mec/bin/python -I scripts/sf_plots.py --only all
/home/zhangty/envs/citynav-mec/bin/python -I scripts/sf_final_report.py
```

Training commands are recorded in each server run directory `training_command.txt` (S1/S2/PF); checkpoints/weights are intentionally not in Git.
Validation artifacts: `audit/config_audit.json`, `audit/ppo_f_preflight_tests.json`, `audit/ppo_f_smoke.json`, `audit/td3_checkpoint_consistency_audit.json`, `final_status/final_audit.json`.