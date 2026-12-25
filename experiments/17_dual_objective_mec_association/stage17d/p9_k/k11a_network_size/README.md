# K11-A-NetSize — Network Capacity & Hidden-Layer Structure Sensitivity Experiment

Independent training-only sensitivity study built on original K11-A (159-d state,
K10-A reward, decayed learning rates, seed 42, 4000 episodes).

## Scope

- **New training (8 tasks, 32000 episodes)**: true DDQN, DDPG, TD3, SAC × hidden layers
  `[128,128]` (N1–N4) and `[256,128]` (N5–N8).
- **Baseline reuse (no retraining)**: original K11-A `[256,256]` first 4000 episodes
  for DDQN (historical name `dqn`, actual Double DQN), DDPG, TD3, SAC.
- **Only changed variables**: two independent hidden widths and training length exactly
  4000 episodes. Original K11-A linear decayed LR schedule (`schedule=4000`), epsilon
  schedule, reward, state, environment, frozen experts/predictors, task order, replay,
  warmup, batch, gamma, n-step, target sync, policy delay, SAC temperature settings all
  unchanged. FixedLR is not used as base.
- **No closed-loop verification** in this experiment: no Dev-300/C1/Val-Seen/Val-Unseen/
  Test/fixed-policy evaluations, no PPO training, no other algorithms/hidden shapes,
  no >4000 continuation.
- **Existing PPO-A/B/C closed-loop evaluation is kept priority**: NetSize scheduler reads
  GPU/PPO state, never touches PPO/other users' processes, and reserves free GPU memory
  for PPO dynamic Val-Seen scheduling while PPO evaluation is active.

## Layout

- `scripts/`: independent network classes (`netsize_nets.py`), trainer (`netsize_train.py`),
  audits (`ns_audit.py`), smoke (`ns_smoke.py`), scheduler (`ns_ops.py`), watchdog
  (`ns_watchdog.py`), reports (`ns_state.py`), export/autopilot/git helper, analysis/plots/report/finalize.
- `configs/config.json`: experiment config, task mapping, historical source paths/SHAs, scheduler policy.
- `audit/`: network architecture/parameter/FLOPs, config consistency, controlled variables,
  original baseline reuse manifest/audit, plus final metrics audits.
- `reports/`: smoke test, preflight audits, progress reports, final report.
- `hidden_128_128/{ddqn,ddpg,td3,sac}/`, `hidden_256_128/{...}/`: per-task lightweight exports
  (history gz, effective config, command, checkpoint manifest, network stats, audits).
- `baseline_256_256/{ddqn,ddpg,td3,sac}/`: original first-4000 baseline lightweight exports.
- `data/`: 12-group statistics, M100 curves, action concentration, analysis summary.
- `plots/`: PNG≥300dpi + PDF + source CSV + plots manifest.
- Server runtime: `/data/citynav_mec/runs/p9_k/k11a_network_size` (checkpoints/replay on server);
  logs: `/data/citynav_mec/logs/p9_k/k11a_network_size`.
- Independent tmux session: `citynav_k11a_network_size`; no PPO scripts modified.

## Run commands (examples)

```bash
# Preflight audits + unit tests + CPU smoke already run before formal training
/home/zhangty/envs/citynav-mec/bin/python -I scripts/ns_audit.py
/home/zhangty/envs/citynav-mec/bin/python -I scripts/ns_smoke.py
# Formal scheduler/watchdog/autopilot under independent tmux
python -I scripts/ns_ops.py
python -I scripts/ns_watchdog.py
python -I scripts/ns_autopilot.py
```

Final deliverables: `K11A_NETSIZE_FINAL_REPORT.md`,
`K11A_NETSIZE_COMPLETION_MANIFEST.json`.
