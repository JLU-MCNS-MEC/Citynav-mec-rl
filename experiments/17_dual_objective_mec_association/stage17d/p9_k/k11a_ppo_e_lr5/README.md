# K11-A-PPO-E-LR5

Independent three-group PPO supplement experiment (fresh Episode 0 seed=42, each 6000 episodes):

1. **K11-A-PPO-E** — Original K11-A PPO + physical-dominance-aware action mask (10-dim MEC action space unchanged; original reward/state/network unchanged).
2. **K11-A-PPO-LR5-Decay** — original PPO, LR 5e-4 linear decay to 1e-4 over episodes 1..4000 then 1e-4 to 6000.
3. **K11-A-PPO-LR5-Fixed** — original PPO, fixed LR 5e-4 all 6000 episodes.

All other settings inherit Original K11-A PPO: ActorCritic17 `[256,256]` ReLU shared trunk, pi 10 / v 1 (109,579 params); state 159; action 10; ppo_rollout 2048; minibatch 128; epochs 4; clip 0.2; entropy 0.001; value loss 0.5; target KL 0.02 (early stop 1.5x); GAE 0.99; gamma 1.0; grad clip 1.0; Adam; K10-A reward `G_i=0.1*S_i+0.9*(1-L_i/400)` via original `k11_common.make_k11_reward()`; frozen stage14r experts + predictors; seed 42; original env/tasks/order.

- **Never** loads historical weights/optimizer/rollout buffer for fresh training; only own checkpoints may resume after own crash.
- Historical Original PPO / PPO-A/B/C/D1/D3 / FixedLR-2/3 are read-only references, never retrained or modified.
- No changes to reward/state/action/experts/predictors; no other hyperparameter search; no Val-Unseen/Test.
- PPO-E always proceeds to Dev-300 C1 + full Val-Seen 2498 closed loop. LR5 groups proceed only if pre-registered training criteria A–F (last500/last1000 or two adjacent mid windows vs Original PPO same windows) are met; independent decision reports `LR5_DECAY_EVALUATION_DECISION.md`, `LR5_FIXED_EVALUATION_DECISION.md`.
- C1 uses only Dev-300 mean original K10-A reward (max full precision; tie: SR -> lower L_succ -> lower episode -> fixed order); no SLE-assisted selection; no Val-Seen feedback.
- Val-Seen: 2498 tasks continuous per selected checkpoint, no sharding, deterministic argmax with mask_final (PPO-E same dominance rule; LR5 original feasible mask); metrics from actual per-task rows: AvgReward, SR, L_success (task-equal successful only), C_success, SLE both formulas, action behavior.

## Directories

- `configs/config.json` — task config, manifests/SHAs, historical references, dominance definition, LR modes, C1/LR5 rules, GPU scheduler.
- `scripts/` — `pe_common.py` (shared constants/env/state/reward/mask/diagnostics), `pe_ppo.py` (verified original PPO update with per-minibatch logging), `pe_train.py` (three-task trainer with PPO-E mask & LR modes), `pe_config_audit.py`, `pe_eval_worker.py` (Dev-300/Val-Seen), `pe_ops.py` (GPU-aware independent scheduler/recovery), `pe_watchdog.py`, `pe_state.py`, plus decision/C1/analysis/plots/report/finalize/autopilot/git push scripts.
- `tests/test_ppo_e.py` — unit tests (11/11 pass).
- `audit/` — config consistency audit, unit tests, smoke evidence, later per-run audits.
- `ppo_e/`, `ppo_lr5_decay/`, `ppo_lr5_fixed/` — local exported histories/configs/audits; actual full training runs & checkpoints on server `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/<task>`.
- `data/`, `plots/`, `plots/source/`, `reports/`, `monitor/`, `dev300/`, `val_seen/`, `closed_loop/`, `final_status/`.

## Server roots

- Run root: `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5` (`runs/`, `ops/`, `smoke/`, `dev300/`, `val_seen/`, `selected_checkpoints/`)
- Log root: `/data/citynav_mec/logs/p9_k/k11a_ppo_e_lr5`

## Automation

Independent tmux session `citynav_k11a_ppo_e_lr5` (ops/watchdog/autopilot), independent ops lock/PID/state, independent 30-min cron tag `K11-A-PPO-E-LR5-report`. Existing Baseline-Final, DDQN/DDPG-B64-LR5e5, other users and their watchdogs/reports are never modified. GPU scheduler reserves headroom for existing schedulers and never launches when safe memory insufficient.
