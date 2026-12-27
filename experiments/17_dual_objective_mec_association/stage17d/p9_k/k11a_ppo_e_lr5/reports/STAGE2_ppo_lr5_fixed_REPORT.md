# K11-A-PPO-LR5-Fixed — Stage2 Training Completion Report

- Generated (Beijing): 2026-12-28 04:34:21
- Full training completed: 6000/6000 episodes continuous; fresh Episode 0 seed=42; hidden [256,256]; action 10; lr_mode=fixed_5e-4; dominance_mask=False.
- Server run dir: `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Fixed`; histories/checkpoint audits: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_e_lr5/ppo_lr5_fixed/training_audit.json`, `checkpoint_manifest.csv`; export audit passed (if shown here).
- Training loss/entropy/KL/clip/grad per-episode logs are in `history.jsonl.gz`; Stage2 convergence plot `plots/stage2_ppo_lr5_fixed_convergence.png/pdf` and source `plots/source/stage2_ppo_lr5_fixed_convergence_source.csv`.

## Window metrics vs Original K11-A PPO (training only; SLE_train auxiliary, not closed-loop)

| Window | Orig Reward | New Reward | ΔReward | Orig SR% | New SR% | ΔSR pp | Orig L ms | New L ms | ΔL ms | New SLE_train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1-500 | 0.5494 | 0.5478 | -0.0016 | 47.20 | 47.00 | -0.20 | 175.09 | 175.51 | 0.41 | 0.2844 |
| 1001-1500 | 0.5940 | 0.5735 | -0.0205 | 51.80 | 46.60 | -5.20 | 155.43 | 164.97 | 9.55 | 0.2930 |
| 2501-3000 | 0.6237 | 0.6150 | -0.0087 | 48.60 | 40.20 | -8.40 | 141.29 | 143.93 | 2.64 | 0.2718 |
| 3501-4000 | 0.6526 | 0.6344 | -0.0182 | 50.80 | 46.60 | -4.20 | 129.35 | 139.70 | 10.35 | 0.3195 |
| 4501-5000 | 0.6717 | 0.6460 | -0.0256 | 55.80 | 46.20 | -9.60 | 123.88 | 133.76 | 9.89 | 0.3230 |
| 5001-5500 | 0.6743 | 0.6493 | -0.0250 | 53.40 | 44.60 | -8.80 | 122.84 | 132.82 | 9.98 | 0.3127 |
| 5501-6000 | 0.6730 | 0.6519 | -0.0211 | 52.60 | 42.20 | -10.40 | 122.50 | 129.52 | 7.02 | 0.2990 |
| 5001-6000 | 0.6736 | 0.6506 | -0.0230 | 53.00 | 43.40 | -9.60 | 122.67 | 131.21 | 8.54 | 0.3059 |

## LR5 closed-loop trigger decision

- qualifies=False; triggered=[]; report: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_e_lr5/LR5_FIXED_EVALUATION_DECISION.md` (file `LR5_FIXED_EVALUATION_DECISION.md`).

## Notes
- Training curves are not closed-loop generalization; all numbers from actual training rows. Full audit and final report generated at Stage4 after evaluations.
