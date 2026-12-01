#!/bin/bash
# Resume the deferred P4 closed-loop evaluations (DQN/DDPG/TD3/SAC).
# NOT run automatically. DQN shard A is already complete and is NOT rerun.
set -euo pipefail
cd "$(dirname "$0")"
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python

# DQN: shard A already complete -> only shard B + merge
$PY -I evaluate_p4_val_seen.py --ckpt dqn/best.pt --algorithm dqn --pool p4 \
  --task-file configs/val_seen_ids_b.txt --out-dir evaluation/dqn_shard_b \
  --baselines "" --device cuda
$PY -I merge_p4_eval.py --shard-a evaluation/dqn_shard_a \
  --shard-b evaluation/dqn_shard_b --out-dir evaluation/dqn --method dqn

for A in ddpg td3 sac; do
  for S in a b; do
    $PY -I evaluate_p4_val_seen.py --ckpt $A/best.pt --algorithm $A --pool p4 \
      --task-file configs/val_seen_ids_$S.txt --out-dir evaluation/${A}_shard_$S \
      --baselines "" --device cuda
  done
  $PY -I merge_p4_eval.py --shard-a evaluation/${A}_shard_a \
    --shard-b evaluation/${A}_shard_b --out-dir evaluation/$A --method $A
done

echo "deferred evaluations complete"
