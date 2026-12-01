# Stage 17-P4 · Updated Heterogeneous MEC Expert Pool

Timestamp: 2026-12-01T09:24:14+08:00
Phase: **P4_FIVE_ALGORITHM_TRAINING**

## Stage 14 Small-R3 (waiting / prerequisite)

- Status: **FINISHED**
- Epochs done: 20 · current epoch: 19 · update: 9000/9804
- Best: 0.6107 @ epoch 16
- Epoch duration (recent): 31.8 min
- Training ETA: —
- Best checkpoint: `/mnt/hdd2t/workspaces/Citynav-mec-rl-fixed50m/experiments/14_mec_expert_retraining/small_r3_original_architecture/checkpoints/Small-R3/best.pt`
- Best SHA256: `b875e5a894308ff8143b9f28c154f7e00c95b0a72e5a95093855b9cb36e13c12`

- Small-R3 Val-Seen eval: **FINISHED** (two shards 1,249 + 1,249, then merge)
  - merged SR 0.4376 · OSR 0.4464 · SPL 0.4084 · NE 92.90 m

## P4 expert pool

- Frozen: **YES**
- Manifest: /mnt/hdd2t/workspaces/Citynav-mec-rl-fixed50m/experiments/17_dual_objective_mec_association/configs/expert_pool_p4.json

## DRL algorithms

| Algorithm | Status | Episode | Train SR MA100 | Reward MA100 | Dev SR | Best Dev Score | Eval | ETA (min) |
|---|---|---:|---:|---:|---:|---:|---|---:|
| DQN | FINISHED | 4000 | 0.6100 | 0.5367 | 0.5667 | 0.5912 | QUEUED | 0.0 |
| DDPG | FINISHED | 4000 | 0.6300 | 0.5536 | 0.6833 | 0.6067 | QUEUED | 0.0 |
| TD3 | RUNNING | 900 | 0.4900 | 0.4113 | 0.6000 | 0.5280 | QUEUED | 139.9 |
| SAC | RUNNING | 716 | 0.5900 | 0.5144 | 0.5500 | 0.5647 | QUEUED | 230.1 |
| PPO | QUEUED | — | — | — | — | — | QUEUED | None |

## GPU / system

- GPU: 28074 / 32607 MiB used, 4027 free · 57% · 44°C · 123 W
- CPU: load1 64.66 (32 cores) · RAM avail 51.7 GB · disk free 1396 GB
- Active DRL training processes: 2

## Notes

- Server-side report only; no push channel is configured. Status is derived from real processes, histories and checkpoints (never from tmux or GPU idleness).
- QUEUED means not started; FINISHED requires an explicit completion marker/checkpoint, not merely a missing process.
