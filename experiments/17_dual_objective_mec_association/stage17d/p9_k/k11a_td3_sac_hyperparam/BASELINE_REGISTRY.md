# K11-A Candidate Baseline Registry (selected candidates; training-stage only)

Generated: 2026-12-28 (BJT). This registry records the three existing candidate baselines selected for the current K11-A stage. They are **candidate baselines for training-stage comparison only**; they are not claimed to be closed-loop-optimal, and no historical experiment/config is deleted or re-trained here. Training budgets differ and are stated explicitly.

| Candidate | Actual task/run name | Server run directory | Actual architecture / hyperparameters | Episodes | Data source / note |
|---|---|---|---|---:|---|
| DDQN | `K11-A-DDQN-B64-LR1e3-6000` | `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDQN-B64-LR1e3-6000` | Hidden `[256,256,256]`; fixed LR `1e-3`; Batch `64`; seed42; K10-A reward | 6000 | Prior D3 experiment (fresh Ep0); read-only reuse |
| DDPG | `K11-A-DDPG-B64-LR5e5-6000` | `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000` | Hidden `[256,256,256]`; Actor LR `5e-5`, Critic LR `5e-5`, fixed; Batch `64`; seed42; K10-A reward | 6000 | Prior D2 experiment (strict resume 5000→6000; inherited 1–5000 + new 5001–6000); read-only reuse |
| PPO | `K11-A-PPO-LR5-Decay` | `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay` | Hidden `[256,256]` ActorCritic17 shared trunk; LR linear `5e-4→1e-4` over Ep1–4000 then constant `1e-4` to 6000; rollout2048; minibatch128; epochs4; clip0.2; entropy0.001; seed42; K10-A reward | 6000 | Prior PPO-LR5-Decay experiment; read-only reuse |

Additional training-only references used for the new hyperparameter experiments:
- **T0**: `K11-A-NetDepth-FixedLR-TD3` (3×256, fixed Actor/Critic LR `1e-4`, Batch `128`), server dir `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3`, history first 5000 episodes read-only.
- **S1**: `K11-A-SAC-Entropy03` (3×256, fixed LR `1e-4`, Batch `128`, `sac_eta=0.3`, auto alpha, alpha_init `3e-4`, alpha_min `1e-5`, alpha_max `1e-3`, alpha optimizer LR `1e-4`), server dir `/data/citynav_mec/runs/p9_k/k11a_sac_entropy_ppo_f/runs/K11-A-SAC-Entropy03`, full 4000 episodes read-only.

All three candidate baselines are recorded only as current-stage candidates; training-stage metrics are not closed-loop performance.
