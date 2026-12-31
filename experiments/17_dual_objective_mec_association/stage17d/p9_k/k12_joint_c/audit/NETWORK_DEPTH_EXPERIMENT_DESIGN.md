# NETWORK_DEPTH_EXPERIMENT_DESIGN — K12-Joint-C

- Goal: single-variable network-depth ablation for PPO (2×256→3×256), DDPG (3×256→2×256), TD3 (3×256→2×256), keeping all other algorithmic hyperparameters, joint action/state/reward/environment/task mapping unchanged.
- Three independent fresh training tasks only: PPO-3x256 (6000), DDPG-2x256 (6000), TD3-2x256 (6000); total 18000 new episodes; seed42; fresh Episode0 random initialization; no historical DRL weights/optimizer/replay.
- Historical controls: K12-Joint-A Ep1–4000 + K12-Joint-B full-state continuation Ep4001–6000 merged6000 for PPO-2x256, DDPG-3x256, TD3-3x256.
- Comparisons: three depth pairs per algorithm; unified 2×256 group (PPO-2x256, DDPG-2x256, TD3-2x256); unified 3×256 group (PPO-3x256, DDPG-3x256, TD3-3x256). Final ranking metric: mean raw episode_reward over Ep5501–6000; extra Ep5001–6000 full 1000-task performance; 12×500 windows.

## Tasks and active changes

| Task | Algorithm | Historical hidden_dims | New hidden_dims | Other hyperparameters | Endpoint |
|---|---|---|---|---|---:|
| C1 | PPO-3x256 | [256,256] | [256,256,256] | Inherited K12-A/B PPO-LR5-Decay: LR5e-4→1e-4 linear over4000 then floor1e-4; minibatch128, rollout2048, epochs4, clip0.2, entropy0.001, GAE0.99, targetKL0.02, value_coef0.5, grad_clip1, Adam, ReLU, gamma1, seed42; shared ActorCritic trunk | 6000 |
| C2 | DDPG-2x256 | [256,256,256] | [256,256] | Inherited K12-A/B DDPG-D2-B64: fixed LR5e-5, batch64, warmup2000, update_every4, replay50000, tau0.005, eps1→0.05 over4000, grad_clip1, Adam, ReLU, gamma1, seed42; actor+critic+targets all [256,256] | 6000 |
| C3 | TD3-2x256 | [256,256,256] | [256,256] | Inherited K12-A/B TD3-T0: fixed LR1e-4, batch128, warmup2000, update_every4, replay50000, tau0.005, policy_delay2, target_noise_std0.2, lock0.5, twin critics, eps1→0.05 over4000, grad_clip1, Adam, ReLU, gamma1, seed42; actor+critics+targets all [256,256] | 6000 |

## Frozen problem definition

- State: 159-d K11-A state; 10 MEC candidates; frozen 5 experts + 2 predictors + visual encoder + expert SR prior; original deployment/channel/pathloss/service latency/energy/feasibility/400ms deadline.
- Joint action: (m_t,P_t,B_t), m∈{1..10}, P∈[0.05,0.20]W, B∈[2,10]MHz; no discretization, no average budgets/penalties/utilization reward; original dynamic conditional bounds and physical mapping.
- Reward: K10-A G=0.1*S+0.9*(1-L/400), alpha0.1, beta0.9, denominator400ms, gamma1; no reward redesign; SLE only for evaluation metric, never training.
- Data: shared `train1000_tasks.json` + `episode_task_mapping_6000.csv` (1000 tasks×6 rounds, SHA verified).

## Diagnostics, plots, reporting, stages

- Basic training/resource diagnostics only; no full counterfactual/deterministic offline policy diagnostic; no closed-loop tests; all new/old six groups retained.
- Figures 1–8 per specification: Figure1 depth reward 2×3 (M100/M200; PPO/DDPG/TD3; blue2×256/orange3×256); Figure2 3×3 depth three metrics; Figure3 2×3 unified depth algorithm comparison; Figure4 1×3 six-group reward M100/M150/M200; Figure5 3×3 six-group resource curves; Figure6 2×2 last500 four-metric bars; Figure7 1×3 last500 resource bars; Figure8 2×3 MEC node-selection heatmaps (consistent color scale). PNG300dpi+PDF+sourceCSV+script.
- Reporting every30min; watchdog every5min, 45min no-progress check; staged GitHub pushes Stage0–Stage5 with remote_verified verification; selective only k12_joint_c; no force push; large checkpoints server-only with SHA256 manifest.

