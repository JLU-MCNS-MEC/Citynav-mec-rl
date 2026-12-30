# REPRODUCE — K12-Joint-A

- Environment: `/home/zhangty/envs/citynav-mec/bin/python` (Python 3.12, torch cu128).
- Branch: `exp/citynav-mec-fixed50m-topdown`; experiment directory: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_a`.
- Data/env: historical Train1000 tasks `configs/train1000_tasks.json` (SHA256 `651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af`), exact 1000×6 mapping `configs/episode_task_mapping_6000.csv` (SHA256 `b514e4ed7f2a091d524e1fef008b789e7c50f68aff73d81147e77f5cddabd642`), env config `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/env500.json`, norm `/data/citynav_mec/features/normalization_statistics_stage14_retrain.json`, deployment `/home/zhangty/workspaces/Citynav-mec-rl/experiments/mec_deployment_feasibility/results/mec_positions_k10.json`, frozen stage14r expert pool; predictors SHA J1A_M `a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe`, J1BC_M `2da1286a09a91d38ff1813bcbc4dfa7f8fa9a604321575553f1aa387d8670bf6`.
- **Target revision (2026-12-30 13:23 BJT)**: user directed training only to **4000 episodes/algorithm** (not 6000) for this assessment; config `training_target_episodes=4000`; first 4000 rows of the unchanged official 1000×6 mapping = 1000 tasks × 4 complete rounds (total 24000 episodes). Original 6000-plan config preserved at `configs/config_original_6000_plan.json` and `TARGET_CHANGE_4000.md`. No reward/state/action/hyperparameter/seed changes.
- Reward: K10-A unchanged `G_i=0.1*S_i+0.9*(1-L_i/400)`, gamma=1; zero-service failure G=0.
- State: K11-A 159-d unchanged layout; candidate latency/energy reference resources 0.1W/5MHz; feasible_mec_mask is joint-feasible node existence mask (documented in STATE_SEMANTICS_AUDIT.md).
- Joint action: `(m,P,B)`; m∈10 MEC; P∈[0.05,0.2]W; B∈[2,10]MHz; DQN/DDQN 240 discrete actions id=m*24+p*6+b; continuous algorithms use single shared actor with tanh + conditional feasible bounds.
- Commands:
```bash
cd /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_a
# Stage 0/1 audit & validation
/home/zhangty/envs/citynav-mec/bin/python -I scripts/j00_make_configs.py
CUDA_VISIBLE_DEVICES=0 /home/zhangty/envs/citynav-mec/bin/python -I scripts/j_validate.py --device cuda
# Formal training (independent scheduler, one process per algorithm; fresh Ep0 seed42; target 4000 episodes per user revision)
/home/zhangty/envs/citynav-mec/bin/python -I scripts/j_ops.py --interval 10
# For a single algorithm:
CUDA_VISIBLE_DEVICES=g /home/zhangty/envs/citynav-mec/bin/python -I scripts/j_train.py --algorithm <ppo|sac|ddqn|ddpg|dqn|td3> --episodes 4000 --seed 42 --device cuda --out <run_dir>
# Milestone/final exports, analysis, plots, report:
python -I scripts/j_train_export.py --milestone 1500  # then 3000; final at 4000
python -I scripts/j_train_export.py --final
python -I scripts/j_analysis.py
python -I scripts/j_plots.py
python -I scripts/j_final_report.py
```
- Resume: `j_train.py --resume last.pt` trims history/updates/steps/offline to checkpoint episode first; checkpoints contain model, optimizer, replay, RNG, episode/counter state.
- Raw step logs (server): `/data/citynav_mec/runs/p9_k/k12_joint_a/runs/<run>/steps.jsonl.gz`; paths/sizes/SHA (including stage_4000.pt) in `reports/raw_step_log_manifest.csv`.
- Training-only scope: no Dev-300/C1/Val-Seen/Val-Unseen/Test; single seed; resources evaluated from training logs only; fixed-resource counterfactual is same-state offline analysis, not closed-loop.
