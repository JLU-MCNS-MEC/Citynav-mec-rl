# K11-A-Baseline-Final LR Consistency Pre-Check (Stage 1)

- Time (Beijing): 2026-12-27 19:32:54
- Requirement: fixed LR 1e-4 for all optimizer parameter groups (DDQN Q; DDPG/TD3 actor+critic; SAC actor+critic+alpha optimizer), no scheduler/decay/warmup; SAC alpha itself auto-learned; epsilon schedule remains original linear 1.0->0.05 over 4000 episodes.

## Checkpoint optimizer state pre-check (Episode 5000 restore sources)

| Algorithm | Optimizer param-group LRs | Actor/Critic/Alpha | Fixed LR 1e-4 |
|---|---|---|---|
| DDQN | `{"opt": [0.0001]}` | {"opt": 85639} | **yes** |
| DDPG | `{"opt_q": [0.0001], "opt_pi": [0.0001]}` | {"opt_q": 84316, "opt_pi": 84316} | **yes** |
| TD3 | `{"opt_q": [0.0001], "opt_pi": [0.0001]}` | {"opt_q": 78400, "opt_pi": 39200} | **yes** |
| SAC | `{"opt_q": [0.0001], "opt_pi": [0.0001], "opt_alpha": [0.0001]}` | {"opt_q": 70943, "opt_pi": 70943, "opt_alpha": 70943} | **yes** |

## Trainer enforcement
- `bl_train.py` applies fixed LR 1e-4 at every episode and checks every optimizer param group via `lr_report`; any mismatch writes `LR_FAILURE.json` and stops.
- Planned audit episodes: 5000 (restore source), 5001, 5100, 5250, 5500, 5750, 6000; final `LR_CONSISTENCY_AUDIT.md` and `lr_consistency_summary.csv` will be produced from real Episode 1..6000 history rows and saved checkpoints (5000/5500/6000 optimizer states).
- No post-training LR results are claimed in this Stage 1 pre-check; final LR audit is generated after strict resume completes.

