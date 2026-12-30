# ORIGINAL_HYPERPARAMETER_AUDIT — K12-Joint-B

- Generated: 2026-12-30 17:30:04 (Beijing)
- K12-Joint-A reference commit: `bef20c2e999ced9dfa53328c4b68988af76a4bfa`
- Historical config/code sources cross-checked (paths/SHA256 in `audit/ORIGINAL_HYPERPARAMETER_AUDIT.json`):
  - `k10_additive_single_step_latency/K10-A/sac/effective_config.json`
  - `k11_expert_quality_prior/k11a_extension/sac/training/effective_config.json`
  - `k11_expert_quality_prior/k11a_sr_replace/training/dqn/effective_config.json`
  - `k11_expert_quality_prior/scripts/train_p9k11.py`
  - `stage17d/p9/scripts/updates_p9.py`, `stage17d/p7/train_p7.py`
  - `dqn_comparison/DQN_IMPLEMENTATION_AUDIT.md`, `DQN_CONFIG_IDENTITY_AUDIT.md`, `scripts/dqn_compare_train.py`, `scripts/dqn_updates.py`, `data/effective_configs/K11-A-DQN_standard_effective_config.json`
  - `k11a_network_size/audit/controlled_variables.csv`, `NETWORK_ARCHITECTURE_AUDIT.md`

## Key findings (history vs K12-Joint-B restoration)
| Algorithm | Historical original (cross-checked) | K12-Joint-A used | K12-Joint-B Route A restores |
|---|---|---|---|
| SAC-Original | hidden [256,256]; actor/critic LR 3e-4→1e-4 linear over4000; alpha optimizer LR fixed3e-4; batch128; replay50000; warmup2000; update_every4; gamma1; tau0.005; gradclip1; Adam; sac_eta0.5; alpha_init3e-4; min1e-5; max1e-3; auto_alpha true | hidden [256,256,256]; fixed LR1e-4 actor/critic/alpha; eta0.3; alpha_max0.003 | Restores original network/LR/eta/alpha settings; **retains K12 hybrid SAC joint action, twin Q, reparameterized tanh resource mapping, conditional bounds and adapted target entropy `H_target(s)=eta*[log(K_feasible)+2log2]`** (original discrete-only `eta*log K` formula is NOT copied blindly) |
| DDQN-Original | hidden [256,256] ReLU; LR 1e-4→3e-5 linear over4000; batch128; replay50000; warmup2000; update_every4; gamma1; clip1; target_sync200; N-step5 via K10NStep(5,K10Replay); eps1→0.05 over4000; Adam; true Double DQN (online argmax+target evaluate) | hidden [256,256,256]; fixed LR1e-3; batch128 | Restores hidden2/LR decay/N-step5/eps; keeps 240-action joint space (10×4×6), true Double target with feasible mask, no Dueling/Prioritized |
| DQN-Original (Standard) | hidden [256,256] ReLU; LR 1e-4→3e-5 linear over4000; batch128; replay50000; warmup2000; update_every4; gamma1; clip1; target_sync200; N-step5; eps1→0.05 over4000; standard target = max_target Q(s',a feasible) | hidden [256,256,256]; fixed LR1e-3; batch128 | Same restoration; keeps 240-action joint space; **Standard target uses target network max over feasible next actions, never Double selection**; no Dueling/Prioritized |

## Important historical identity finding
- Historical K10-A/K11-A “DQN” code is **actually Double DQN** (`updates_p9.dqn_target`: online `q` chooses feasible `argmax`, target `qt` gathers), with ordinary `QNet17` (no Dueling, no Prioritized replay).
- K12-Joint-B therefore implements/validates **DDQN-Original** with Double target and **DQN-Original** with Standard target separately, both restoring hidden [256,256], LR decay, epsilon, N-step5, batch128, warmup2000, target sync200, etc.

## Retained K12-Joint-A settings (not restored to single-variable)
- 159-d K11-A state; 10 MEC nodes; frozen 5 experts + 2 predictors + visual encoder + expert SR prior; original MEC deployment/expert mapping; original channel/pathloss/service latency/energy/feasibility; 400ms deadline; K10-A reward `G=0.1*S+0.9*(1-L/400)`, gamma1; joint action `(m,P,B)` with P∈[0.05,0.2]W, B∈[2,10]MHz; DQN/DDQN 240 discrete actions; no average budgets/penalties/extra rules; continuous P/B mapping for PPO/SAC/DDPG/TD3 retained.
