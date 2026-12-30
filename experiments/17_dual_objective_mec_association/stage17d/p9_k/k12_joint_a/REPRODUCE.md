# REPRODUCE — K12-Joint-A (training stage at target 4000, diagnostics deferred)

- Environment: `/home/zhangty/envs/citynav-mec/bin/python` (Python 3.12, torch cu128).
- Branch: `exp/citynav-mec-fixed50m-topdown`; experiment directory: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_a`.
- Target revision: user directed on 2026-12-30 13:23 BJT to train only to **4000 episodes/algorithm** (not 6000). First 4000 rows of unchanged official 1000×6 mapping `configs/episode_task_mapping_6000.csv` = 1000 tasks × 4 complete rounds; task pool `configs/train1000_tasks.json`; original 6000-plan config preserved at `configs/config_original_6000_plan.json`; change record `TARGET_CHANGE_4000.md`.
- Unchanged constraints: K11-A 159-d state, K10-A reward `G_i=0.1*S_i+0.9*(1-L_i/400)`, joint action `(m,P,B)` with P∈[0.05,0.2]W, B∈[2,10]MHz, DQN/DDQN 240 discrete actions; fresh Ep0 seed42; six fixed algorithm hyperparameter configs; no average resource constraints/penalties; no Dev/Val/Test/closed-loop evaluation; no expert/predictor retraining.
- Training commands:
```bash
cd /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_a
/home/zhangty/envs/citynav-mec/bin/python -I scripts/j00_make_configs.py   # original audit/config generation (old 6000 plan; current config already revised to 4000 in configs/config.json)
/home/zhangty/envs/citynav-mec/bin/python -I scripts/j_ops.py --interval 10  # independent scheduler, target 4000, max 2 own workers/GPU
# stop-at-target watcher (sends SIGTERM only after durable Ep4000 checkpoint):
/home/zhangty/envs/citynav-mec/bin/python -I scripts/j_stop_at_target.py
```
- Post-training export (lightweight, no diagnostics): `/home/zhangty/envs/citynav-mec/bin/python -I scripts/j_train_export.py --final` and `/home/zhangty/envs/citynav-mec/bin/python -I scripts/j_export_final_summary.py`; outputs under `training/` including `final_training_summary.csv`, `final_training_completion.json`, `TRAINING_COMPLETION_NOTE.md`.
- Raw logs/checkpoints (server, retained): `/data/citynav_mec/runs/p9_k/k12_joint_a/runs/<run>/{history.jsonl,steps.jsonl.gz,offline_states.jsonl,last.pt,stage_500..4000.pt,DONE}` and logs `/data/citynav_mec/logs/p9_k/k12_joint_a/`.
- **Deferred per user instruction (~2026-12-30 16:51 BJT)**: diagnostic analysis package (resource-saturation deep diagnostics, deterministic offline policy audit, same-state counterfactual analysis, Figures 1–10 + sources, final report, acceptance/audit manifests) is NOT run/pushed in this stage; results shown in `training/` are training-only.
- Recovery notes: `RECOVERY_LOG.md` records scheduler startup OOM fix, target4000 stop/completion recovery (RNG deserialization + GPU OOM engineering fixes; no data/model/reward changes), and service cleanup if performed.
