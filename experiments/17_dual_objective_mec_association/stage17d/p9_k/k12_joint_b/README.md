# K12-Joint-B — Original Hyperparameter Restoration and Extended Joint Optimization Training

Independent experiment directory (K12-A historical code/results/logs/checkpoints preserved read-only). Branch `exp/citynav-mec-fixed50m-topdown`. K12-A reference commit `bef20c2e999ced9dfa53328c4b68988af76a4bfa`.

## Routes and endpoints

| Route | Algorithms | Training protocol | Endpoint | New episodes |
|---|---|---|---:|---:|
| A | SAC-Original, DDQN-Original, DQN-Original | Fresh random Ep0 seed42; restored original hyperparameters; mapping rows 1–4000 (1000 tasks × 4 complete rounds) | 4000 each | 12000 |
| B | PPO-Continue6000, DDPG-Continue6000, TD3-Continue6000 | Full-state continuation from K12-Joint-A Ep4000 full checkpoints; Ep4001–6000 new rows; K12-A Ep1–4000 history copied byte-identically as prefix | 6000 merged each (2000 new) | 6000 |

Total new episodes = 18000; merged records = 30000 (3×6000 + 3×4000). Route B is **not** fresh 6000-from-zero.

## Restored Route A hyperparameters

- SAC-Original: hidden `[256,256]`; actor/critic LR 3e-4→1e-4 linear over 4000; alpha optimizer LR fixed 3e-4; batch128, replay50000, warmup2000, update_every4, gamma1, tau0.005, gradclip1, Adam, sac_eta0.5, alpha_init3e-4, min1e-5, max1e-3, auto_alpha true. Retains K12 hybrid joint SAC (10 MEC discrete + continuous P/B, twin Q, reparam tanh, conditional bounds, joint probability, adapted target entropy `H_target(s)=eta*(log K_feasible + 2log2)`).
- DDQN-Original: hidden `[256,256]` ReLU; LR 1e-4→3e-5 linear; batch128, replay50000, warmup2000, update_every4, gamma1, clip1, target_sync200, Adam, eps 1→0.05 over 4000; K10NStep(5)+K10Replay; true Double DQN target with feasible 240 mask; no Dueling/Prioritized.
- DQN-Original (Standard): same restored network/LR/batch/N-step/eps; Standard target `max_target Q(s', a feasible)` over feasible next actions; 240 actions `P=[0.05,0.10,0.15,0.20]W`, `B=[2,4,5,6,8,10]MHz`.

LR formula: `frac=min((ep-1)/(4000-1),1.0)`; actual optimizer param_group LR recorded every episode and audited at Ep1/500/1000/.../4000.

## Route B continuation

- PPO-Continue6000: hidden `[256,256]`; original 5e-4→1e-4 schedule over Ep1–4000 retained, floor 1e-4 for Ep4001–6000; no reset/stretch; load policy/optimizer/counters/RNG/ppo_buf and prefix history.
- DDPG-Continue6000: hidden `[256,256,256]`, fixed LR5e-5, batch64, original exploration/critic/target/mapping; load replay50000/optimizer/critic/targets/RNG.
- TD3-Continue6000: hidden `[256,256,256]`, fixed LR1e-4, batch128, twin critic/policy_delay2/target smoothing/exploration; load full state.

Continuation evidence: `training/resume_origin_*.json`, server `runs/.../resume_origin.json`, prefix SHA checks in `audit/ROUTE_B_POST_TRAIN_INTEGRITY_AUDIT.json`; source K12-A checkpoint/history unchanged.

## Unchanged invariants and scope exclusions

- 159-d K11-A state; 10 MEC; frozen 5 experts + 2 predictors + visual encoder + expert SR prior; original deployment/channel/pathloss/latency/energy/feasibility/400ms deadline; joint action `(m,P,B)` with P∈[0.05,0.2]W, B∈[2,10]MHz; K10-A reward `G=0.1*S+0.9*(1-L/400)`, gamma1; no average resource budgets/penalties/extra rules/heuristics; no fixed-resource restore; no passive suppression of P/B maxima.
- **No** Dev-300/C1/Val-Seen/Val-Unseen/test/closed-loop evaluation; **no** full counterfactual/deterministic offline diagnostic; **no** prior 90-min diagnostic workflow resumed; basic training/resource statistics only.

## Paths

- Experiment: `experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_b/`
- Server runs/checkpoints: `/data/citynav_mec/runs/p9_k/k12_joint_b/`; logs: `/data/citynav_mec/logs/p9_k/k12_joint_b/`
- Config: `configs/config.json`; mapping: `configs/episode_task_mapping_6000.csv` (shared prefix SHA identical to K12-A); tasks: `configs/train1000_tasks.json`.

## Automation

- `scripts/j_ops_b.py`: memory-aware scheduler, max6 own total; per-GPU process count not hard-capped (user directive 2026-12-30 ~17:52 BJT: allow multiple own processes per GPU when free memory headroom suffices; one launch per loop + 30s same-GPU cooling stagger).
- `scripts/j_watchdog_b.py`: every 5min independent health/no-progress checks; `scripts/j_autopilot_b.py`: every 2min state report + pipeline `--once`; `scripts/j_pipeline_b.py`: staged selective GitHub pushes; `scripts/j_state_b.py`: 30-min report generator.
- `scripts/j_train_export_b.py`: per-route exports; `scripts/j_analysis_b.py`: basic statistics/comparisons/audits (routeA/routeB/all); `scripts/j_plots_b.py`: Figures1–9; `scripts/j_final_report_b.py`: final report + 21-condition acceptance + manifests; `scripts/j_cleanup_services_b.py`: final own-service cleanup.

## Reproduce / evidence

- Validation: `scripts/j_validate_b.py` (14 tests), `scripts/j_smoke_route_b.py` (Route B 5-ep continuation smoke), `scripts/j01_route_b_audit.py` (source checkpoint audit).
- Final files: `K12_JOINT_B_FINAL_REPORT.md`, `final_status/{acceptance_checklist.json,completion_manifest.json,final_audit.json,checkpoint_manifest.csv,checkpoint_manifest.json,GITHUB_VERIFY.json,REPRODUCE.md}`, `plots/plots_manifest.json`, `audit/`, `data/`, `training/`, `reports/`.
