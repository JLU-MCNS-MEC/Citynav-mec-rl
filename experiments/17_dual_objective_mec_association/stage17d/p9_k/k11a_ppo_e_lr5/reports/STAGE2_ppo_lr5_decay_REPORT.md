# K11-A-PPO-LR5-Decay — Stage2 Training Completion Report

- Generated (Beijing): 2026-12-28 04:20:26
- Full training completed: 6000/6000 episodes continuous; fresh Episode 0 seed=42; hidden [256,256]; action 10; lr_mode=linear_decay_5e-4_to_1e-4_over_4000_then_1e-4; dominance_mask=False.
- Server run dir: `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay`; histories/checkpoint audits: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_e_lr5/ppo_lr5_decay/training_audit.json`, `checkpoint_manifest.csv`; export audit passed (if shown here).
- Training loss/entropy/KL/clip/grad per-episode logs are in `history.jsonl.gz`; Stage2 convergence plot `plots/stage2_ppo_lr5_decay_convergence.png/pdf` and source `plots/source/stage2_ppo_lr5_decay_convergence_source.csv`.

## Window metrics vs Original K11-A PPO (training only; SLE_train auxiliary, not closed-loop)

| Window | Orig Reward | New Reward | ΔReward | Orig SR% | New SR% | ΔSR pp | Orig L ms | New L ms | ΔL ms | New SLE_train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1-500 | 0.5494 | 0.5471 | -0.0023 | 47.20 | 48.80 | 1.60 | 175.09 | 176.07 | 0.97 | 0.2947 |
| 1001-1500 | 0.5940 | 0.5790 | -0.0150 | 51.80 | 48.40 | -3.40 | 155.43 | 161.26 | 5.83 | 0.3084 |
| 2501-3000 | 0.6237 | 0.6432 | 0.0195 | 48.60 | 49.20 | 0.60 | 141.29 | 133.35 | -7.94 | 0.3444 |
| 3501-4000 | 0.6526 | 0.6580 | 0.0054 | 50.80 | 52.40 | 1.60 | 129.35 | 129.06 | -0.29 | 0.3718 |
| 4501-5000 | 0.6717 | 0.6716 | -0.0000 | 55.80 | 52.60 | -3.20 | 123.88 | 124.16 | 0.29 | 0.3791 |
| 5001-5500 | 0.6743 | 0.6714 | -0.0028 | 53.40 | 51.20 | -2.20 | 122.84 | 124.42 | 1.58 | 0.3687 |
| 5501-6000 | 0.6730 | 0.6736 | 0.0007 | 52.60 | 53.60 | 1.00 | 122.50 | 123.45 | 0.95 | 0.3871 |
| 5001-6000 | 0.6736 | 0.6725 | -0.0011 | 53.00 | 52.40 | -0.60 | 122.67 | 123.93 | 1.25 | 0.3779 |

## LR5 closed-loop trigger decision

- qualifies=True; triggered=['last500_5501_6000:D_joint_sle_train', 'F_mid_learning_potential:2501-3000+3001-3500;3001-3500+3501-4000']; report: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_e_lr5/LR5_DECAY_EVALUATION_DECISION.md` (file `LR5_DECAY_EVALUATION_DECISION.md`).

## Notes
- Training curves are not closed-loop generalization; all numbers from actual training rows. Full audit and final report generated at Stage4 after evaluations.
