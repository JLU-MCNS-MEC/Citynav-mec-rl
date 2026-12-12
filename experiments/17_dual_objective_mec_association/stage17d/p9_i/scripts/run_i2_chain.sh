#!/usr/bin/env bash
# P9-I2 chain: runs after the last I1 job, single process on GPU0 only
# (user instruction: do not use extra idle memory on GPU1/GPU2).
set -u
P9I=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_i
PY=/home/zhangty/envs/citynav-mec/bin/python
LOGD=/data/citynav_mec/logs/p9i
mkdir -p "$LOGD"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export S17C_THREADS=8

until [ -f /data/citynav_mec/runs/p9_i/max_quality/closed/shard1/DONE ]; do
  sleep 60
done
echo "[$(date '+%F %T')] I1 done; start I2 collection" >> "$LOGD/i2_chain.log"

"$PY" -I "$P9I/scripts/collect_disagreement.py" \
  --num-tasks 150 --refs weighted05,max_quality --device cuda:0 \
  --out "$P9I/i2_counterfactual/collect" \
  >> "$LOGD/i2_collect.log" 2>&1
echo "[$(date '+%F %T')] collection rc=$?" >> "$LOGD/i2_chain.log"

"$PY" -I "$P9I/scripts/select_states.py" \
  >> "$LOGD/i2_select.log" 2>&1
echo "[$(date '+%F %T')] selection rc=$?" >> "$LOGD/i2_chain.log"

"$PY" -I "$P9I/scripts/run_counterfactual.py" --device cuda:0 \
  --out "$P9I/i2_counterfactual/results" \
  >> "$LOGD/i2_cf.log" 2>&1
echo "[$(date '+%F %T')] counterfactual rc=$?" >> "$LOGD/i2_chain.log"

"$PY" -I "$P9I/scripts/i2_analyze.py" >> "$LOGD/i2_analyze.log" 2>&1
"$PY" -I "$P9I/scripts/i2_report.py" >> "$LOGD/i2_report.log" 2>&1
echo "[$(date '+%F %T')] I2_CHAIN_DONE" >> "$LOGD/i2_chain.log"
