#!/usr/bin/env bash
set -u
P9K=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k
P9J=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_j
PY=/home/zhangty/envs/citynav-mec/bin/python
T=$P9J/scripts/train_predictor.py
LOGD=/data/citynav_mec/logs/p9_k4
A=$P9K/k4_predictor_enhancement/data_ablation
MIX=$A/j1_mix
R=/data/citynav_mec/runs/p9_j/j1_data
mkdir -p "$LOGD"
run() { # name data task device out extra
  local name=$1 data=$2 task=$3 dev=$4 out=$5; shift 5
  P9J_J1_DATA="$data" S17C_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    setsid "$PY" -I "$T" --task "$task" --mode M --epochs 30 --patience 8 \
    --batch 4096 --lr 1e-3 --wd 1e-4 --seed 42 --hidden 256 --device "$dev" \
    --out-dir "$out" "$@" >> "$LOGD/$name.log" 2>&1 &
  echo "$name pid=$!"
}
run B0_action_M "$R" action cuda:0 "$A/B0_action_M"
run B0_agree_M "$R" agreement cuda:1 "$A/B0_agree_M" --disagree-head
run B1_action_M "$MIX" action cuda:0 "$A/B1_action_M"
run B1_agree_M "$MIX" agreement cuda:1 "$A/B1_agree_M" --disagree-head
