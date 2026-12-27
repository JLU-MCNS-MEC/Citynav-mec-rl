# K11-A-PPO-E — Stage2 Training Completion Report

- Generated (Beijing): 2026-12-28 04:13:08
- Full training completed: 6000/6000 episodes continuous; fresh Episode 0 seed=42; hidden [256,256]; action 10; lr_mode=linear_decay_3e-4_to_1e-4_over_4000_then_1e-4; dominance_mask=True.
- Server run dir: `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-E`; histories/checkpoint audits: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_e_lr5/ppo_e/training_audit.json`, `checkpoint_manifest.csv`; export audit passed (if shown here).
- Training loss/entropy/KL/clip/grad per-episode logs are in `history.jsonl.gz`; Stage2 convergence plot `plots/stage2_ppo_e_convergence.png/pdf` and source `plots/source/stage2_ppo_e_convergence_source.csv`.

## Window metrics vs Original K11-A PPO (training only; SLE_train auxiliary, not closed-loop)

| Window | Orig Reward | New Reward | ΔReward | Orig SR% | New SR% | ΔSR pp | Orig L ms | New L ms | ΔL ms | New SLE_train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1-500 | 0.5494 | 0.6332 | 0.0837 | 47.20 | 48.00 | 0.80 | 175.09 | 139.69 | -35.40 | 0.3291 |
| 1001-1500 | 0.5940 | 0.6525 | 0.0584 | 51.80 | 49.40 | -2.40 | 155.43 | 131.55 | -23.88 | 0.3478 |
| 2501-3000 | 0.6237 | 0.6679 | 0.0442 | 48.60 | 46.80 | -1.80 | 141.29 | 123.14 | -18.15 | 0.3383 |
| 3501-4000 | 0.6526 | 0.6705 | 0.0179 | 50.80 | 45.40 | -5.40 | 129.35 | 122.32 | -7.02 | 0.3290 |
| 4501-5000 | 0.6717 | 0.6814 | 0.0097 | 55.80 | 49.20 | -6.60 | 123.88 | 117.97 | -5.91 | 0.3614 |
| 5001-5500 | 0.6743 | 0.6825 | 0.0082 | 53.40 | 49.00 | -4.40 | 122.84 | 119.46 | -3.38 | 0.3583 |
| 5501-6000 | 0.6730 | 0.6811 | 0.0081 | 52.60 | 48.00 | -4.60 | 122.50 | 119.33 | -3.17 | 0.3511 |
| 5001-6000 | 0.6736 | 0.6818 | 0.0082 | 53.00 | 48.50 | -4.50 | 122.67 | 119.39 | -3.28 | 0.3547 |

## Notes
- Training curves are not closed-loop generalization; all numbers from actual training rows. Full audit and final report generated at Stage4 after evaluations.
