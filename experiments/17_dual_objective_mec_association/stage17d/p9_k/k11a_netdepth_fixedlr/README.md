# K11-A-NetDepth-FixedLR

Independent K11-A baseline network-depth + fixed-learning-rate experiment.

## Default convention for future K11-A Baseline experiments (recorded as requested)

For future experiments on **DDQN, DDPG, TD3, SAC** baseline network structure and algorithm-distinction studies, unless explicitly changed by the user:

- **Learning rate = 1e-4, fixed** (no linear/cosine decay, no warmup, no adaptive scheduler).
- **Training episodes = 4000**.
- No 5000-episode or 6000-episode baseline runs; no LR decay.
- This default applies only to the four Baselines above and does **not** affect PPO or PPO-improvement experiments, which keep their own independent configurations.

This experiment follows that convention: all four algorithms train independently from Episode 0 for exactly 4000 episodes (seed 42), with all optimizer learning rates fixed at 1e-4, hidden layers `[256, 256, 256]` (three hidden layers, ReLU).

## Scope

- Training + training-log analysis only.
- No Dev-300, C1 checkpoint screening, Val-Seen, Val-Unseen, Test, fixed-policy evaluation, PPO retraining, other architectural/hyperparameter training, or continuation past 4000 episodes.
- Four formal tasks only (D1–D4): DDQN, DDPG, TD3, SAC, each 256-256-256 + FixedLR 1e-4.
- Historical configurations A–D are read from real logs and truncated to Episode 1–4000; no missing curves are fabricated. FixedLR historical DDQN is `N/A`; historical FixedLR SAC alpha optimizer LR is 3e-4 vs 1e-4 here (explicitly noted in comparisons).

## Structure

- `scripts/nd_nets.py`: independent three-hidden-layer network classes (QNet and ActorCritic with original auxiliary heads; no LayerNorm/BatchNorm/Dropout/Attention/Residual/Dueling).
- `scripts/nd_train.py`: independent trainer adapted from the original K11-A algorithm/update path; all optimizer LRs fixed 1e-4 including SAC alpha optimizer LR; epsilon decay over 4000 episodes preserved.
- `scripts/nd_smoke.py`: architecture/LR/update/reward/checkpoint smoke tests (temporary dirs; not part of formal training).
- `scripts/nd_audit.py`: network parameter/MACs/FLOPs audit, config comparison, LR audit.
- `scripts/nd_ops.py`, `nd_watchdog.py`, `nd_state.py`, `nd_autopilot.py`: independent three-GPU dynamic scheduler, watchdog, progress reporting, staged GitHub push.
- `scripts/nd_export.py`, `nd_analysis.py`, `nd_plot.py`, `nd_report.py`, `nd_finalize.py`: post-training export, statistics, figures, final report, acceptance manifest.
- `configs/config.json`: experiment configuration, historical sources and hashes, GPU scheduler policy.
- Server runtime: `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/`; logs: `/data/citynav_mec/logs/p9_k/k11a_netdepth_fixedlr/`.
- tmux session: `citynav_k11a_netdepth_fixedlr`.

## Non-interference

Only this experiment's processes/files are managed. PPO gradient diagnostic, PPO closed-loop, NetSize, FixedLR, other experiments and other users' processes are never terminated/modified. GPU2's active PPO gradient diagnostic is protected by limiting new NetDepth tasks on that GPU to one and requiring free memory before launch. No `sudo`, no system changes, no `git add .`, no force push, no checkpoints uploaded to GitHub.
