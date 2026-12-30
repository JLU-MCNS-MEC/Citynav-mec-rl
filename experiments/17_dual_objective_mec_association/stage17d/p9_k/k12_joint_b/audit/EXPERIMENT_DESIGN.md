# EXPERIMENT_DESIGN — K12-Joint-B

## Purpose
Restore original K10-A/K11-A hyperparameters for SAC, DDQN (historical true Double DQN), and Standard DQN under the unchanged K12-Joint-A three-variable joint optimization problem; continue PPO/DDPG/TD3 from K12-Joint-A Ep4000 to Ep6000 without changing their settings.

## Two routes / six processes
- **Route A (fresh Ep0→4000, 1000 tasks ×4 rounds, mapping rows1–4000)**: SAC-Original, DDQN-Original, DQN-Original. Total new episodes=12000.
- **Route B (full-state resume K12-Joint-A Ep4000→6000, mapping rows4001–6000)**: PPO-Continue6000, DDPG-Continue6000, TD3-Continue6000. New episodes=2000 each; total=6000. **Not fresh 6000-from-zero training.**
- Total new episodes=18000; merged records with K12-A prefix for Route B = 6 algorithms × endpoints (3×6000+3×4000)=30000 records.

## Unchanged problem
- State: K11-A 159-d; MEC candidates 10; frozen 5 experts +2 predictors + visual encoder + expert SR prior; deployment/channel/pathloss/latency/energy/feasibility/400ms logic unchanged.
- Joint action `(m,P,B)`: `P∈[0.05,0.2]W`, `B∈[2,10]MHz`; continuous P/B for PPO/SAC/DDPG/TD3 with tanh + state/MEC conditional feasible bounds; DQN/DDQN 240 discrete actions `P∈{0.05,0.10,0.15,0.20}W`, `B∈{2,4,5,6,8,10}MHz`.
- Reward: K10-A `G_i=0.1*S_i+0.9*(1-L_i/400)`, gamma=1 unchanged; no new reward/penalty; no average resource budget.
- No Dev-300/C1/Val-Seen/Val-Unseen/Test closed-loop; no fixed max-resource training; no extra PPO improvements/hyperparameter search; no full counterfactual/deterministic diagnostic in this round; only basic training statistics/resource/convergence and 9 figures + report.

## GPU and operations
- 3 GPUs, at most **2 own processes per GPU** and at most6 total; dynamic resource-aware independent scheduler; stagger large checkpoint/env loads; checkpoint map_location=cpu; no forcing OOM/no batch/width/precision reduction; never touch other users/experiments.
- Independent directories: repo `k12_joint_b`; server `/data/citynav_mec/runs/p9_k/k12_joint_b/`; logs `/data/citynav_mec/logs/p9_k/k12_joint_b/`; smoke under server `/smoke/`.
- Every30min Chinese progress report; independent watchdog every5min and 45min no-progress checks; engineering fixes resume from latest trustworthy checkpoint; research results (degradation/saturation/concentration) not "fixed".
- Stage pushes: Stage0 audit/design; Stage1 code/tests/launch/resume audit; Stage2 route A 1000/2000/3000 and Route B 5000/6000 (independent); Stage3 Route A final4000; Stage4 Route B final6000; Stage5 all six complete comprehensive report/9 figures/acceptance/REPRODUCE. Selective staging only for k12_joint_b; no force push; preserve K12-A.

## Metrics (basic, training-only)
Reward mean, SR, success-task average single-step latency (per-task mean then equal over success), successful cumulative latency, SLE_train=SR*(1-0.9*L_success/400), mean P, mean bandwidth, PowerSat95 (P≥0.19W), BandwidthSat95 (B≥9.5MHz), JointSat95, max node share/action entropy, reward std/M200 trend, actual optimizer LR/epsilon/sac_alpha/global_step/updates.
