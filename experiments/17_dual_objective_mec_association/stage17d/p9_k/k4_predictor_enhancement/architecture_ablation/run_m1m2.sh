#!/usr/bin/env bash
set -u
P9K=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k
PY=/home/zhangty/envs/citynav-mec/bin/python
T=$P9K/k4_predictor_enhancement/architecture_ablation/train_predictor_k4.py
MIX=$P9K/k4_predictor_enhancement/data_ablation/j1_mix
A=$P9K/k4_predictor_enhancement/architecture_ablation
LOGD=/data/citynav_mec/logs/p9_k4
mkdir -p "$LOGD"
run() { # name arch task device
  local name=$1 arch=$2 task=$3 dev=$4; shift 4
  P9J_J1_DATA="$MIX" S17C_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    setsid "$PY" -I "$T" --task "$task" --mode M --arch "$arch" \
    --epochs 30 --patience 8 --batch 4096 --lr 1e-3 --wd 1e-4 \
    --seed 42 --hidden 256 --device "$dev" --gpu-cache \
    --out-dir "$A/$name" "$@" >> "$LOGD/$name.log" 2>&1 &
  echo "$name $arch $task $dev pid=$!"
}
run M1_action M1 action cuda:0
run M1_agree M1 agreement cuda:1 --disagree-head
run M2_action M2 action cuda:2
run M2_agree M2 agreement cuda:0 --disagree-head
