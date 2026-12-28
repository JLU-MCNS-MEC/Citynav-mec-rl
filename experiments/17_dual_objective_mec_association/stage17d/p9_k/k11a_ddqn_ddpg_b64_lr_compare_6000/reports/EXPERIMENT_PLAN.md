# K11-A-DDQN-DDPG-B64-LR-Compare-6000 — Experiment Plan & Initial Launch Status

## Scope

Four fixed-LR training comparison tasks only (no Dev-300/C1/Val-Seen/Val-Unseen/Test):

| ID | Task | Algorithm | Hidden | Batch | Fixed LR | Episodes | Seed | Mode |
|---|---|---|---|---:|---:|---:|---:|---|
| D1 | K11-A-DDQN-B64-LR5e5-6000 | DDQN (true Double DQN) | [256,256,256] | 64 | 5e-5 | 6000 | 42 | strict resume from prior K11-A-DDQN-B64-LR5e5 Ep5000 → 6000 |
| D2 | K11-A-DDPG-B64-LR5e5-6000 | DDPG (original single-critic) | [256,256,256] | 64 | 5e-5 | 6000 | 42 | strict resume from prior K11-A-DDPG-B64-LR5e5 Ep5000 → 6000 |
| D3 | K11-A-DDQN-B64-LR1e3-6000 | DDQN (true Double DQN) | [256,256,256] | 64 | 1e-3 | 6000 | 42 | fresh Ep0 random init |
| D4 | K11-A-DDPG-B64-LR1e3-6000 | DDPG (original single-critic) | [256,256,256] | 64 | 1e-3 | 6000 | 42 | fresh Ep0 random init |

## Background & reason for this continuation

Previously K11-A-DDQN-DDPG-B64-LR5e5 trained DDQN/DDPG at Batch64 fixed 5e-5 for 5000 episodes
(and only the Ep4000 stage was visible on GitHub at an earlier point). This experiment
(a) strictly resumes those two runs from Episode 5000 to 6000 unchanged, and
(b) launches new Batch64 fixed 1e-3 DDQN/DDPG runs from Episode 0 for 6000 episodes.

## Inherited invariants

State 159, action 10, K10-A reward G=0.1S+0.9(1-L/400) via original `make_k11_reward`,
stage14r experts/predictors frozen, Adam, gamma=1.0, warmup=2000, replay_cap=50000,
update_every=4, epsilon linear 1.0→0.05 over 4000 then 0.05, tau=0.005,
target_sync_steps=200, n-step=5, DDQN true Double DQN, DDPG original single-critic/target nets,
hidden [256,256,256] ReLU, seed 42. No LR scheduler/decay/warmup for any of the four tasks.

## Execution and auto-hosting

- Independent ops scheduler `scripts/cmp_ops.py` (1 own task/GPU, max 3 concurrent, fresh free-memory margin ≥12000MiB (config gpu_scheduler.required_free_mib=12000; estimated task memory 9000MiB + 3000 reserve), priority D3→D4→D1→D2; D2 starts when a slot frees).
- Independent watchdog `scripts/cmp_watchdog.py` (5-min checks; repairs own ops/report only).
- Independent state/report `scripts/cmp_state.py`; 30-min scheduled reporting via independent crontab line + session schedule.
- Autopilot `scripts/cmp_autopilot.py`: initial push; per-1000-episode milestone push; per-task completion push; final audit/analysis/plots/report/manifest/Stage4 push and own-only cleanup.

## Pre-registered deliverables

Training logs & exports per task; LR/Batch audit at Episodes 1/100/500/1000/2000/3000/4000/5000/5500/6000;
window statistics for 1–500, 501–1000, 1501–2000, 2501–3000, 3501–4000, 4501–5000, 5001–5500, 5501–6000, 5001–6000;
stability diagnostics (Q, target Q, TD error, losses, grad norms, action entropy/concentration);
Figures 1–6 (PNG 300dpi + PDF + source CSV); final report `K11A_DDQN_DDPG_B64_LR_COMPARE_6000_FINAL_REPORT.md`;
completion manifest; recovery log; GitHub staged pushes with remote verification.
