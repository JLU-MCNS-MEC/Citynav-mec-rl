#!/usr/bin/env bash
# P9-J after J1: overhead, dev screening, selection, full Val-Seen eval, report.
set -u
P9J=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_j
PY=/home/zhangty/envs/citynav-mec/bin/python
LOGD=/data/citynav_mec/logs/p9j
mkdir -p "$LOGD"
until grep -q "J1_CHAIN_DONE" "$LOGD/j1_chain.log" 2>/dev/null; do sleep 120; done
echo "[$(date '+%F %T')] J1 done; J3 overhead" >> "$LOGD/j2_chain.log"
$PY -I "$P9J/scripts/j3_overhead.py" >> "$LOGD/j3_overhead.log" 2>&1
echo "[$(date '+%F %T')] j3 overhead rc=$?" >> "$LOGD/j2_chain.log"
bash "$P9J/scripts/run_j2_dev.sh" >> "$LOGD/j2_dev_outer.log" 2>&1
echo "[$(date '+%F %T')] j2 dev rc=$?" >> "$LOGD/j2_chain.log"
$PY -I "$P9J/scripts/select_j2.py" >> "$LOGD/j2_select.log" 2>&1
NAME=$($PY -I -c "import json;print(json.load(open('$P9J/j2_closed_loop/dev_selection.json'))['selected']['name'])")
echo "[$(date '+%F %T')] selected $NAME" >> "$LOGD/j2_chain.log"
if [ -z "$NAME" ] || [ "$NAME" = "None" ]; then
  echo "[$(date '+%F %T')] SELECT_FAILED; abort full J2" >> "$LOGD/j2_chain.log"
  exit 1
fi
case "$NAME" in
  BC_M_t095) MODEL="disagreement_detection/J1BC_M"; TAU=0.95; GATE=0 ;;
  BC_M_t099) MODEL="disagreement_detection/J1BC_M"; TAU=0.99; GATE=0 ;;
  BC_M_t095_g05) MODEL="disagreement_detection/J1BC_M"; TAU=0.95; GATE=0.5 ;;
  B_M_t095) MODEL="agreement_prediction/J1B_M"; TAU=0.95; GATE=0 ;;
  A_M_t095) MODEL="action_prediction/J1A_M"; TAU=0.95; GATE=0 ;;
  *) MODEL="disagreement_detection/J1BC_M"; TAU=0.95; GATE=0 ;;
esac
bash "$P9J/scripts/run_j2_full.sh" "$NAME" "$MODEL" "$TAU" "$GATE" >> "$LOGD/j2_full_outer.log" 2>&1
echo "[$(date '+%F %T')] j2 full rc=$?" >> "$LOGD/j2_chain.log"
$PY -I "$P9J/scripts/j2_report.py" --run-dir "/data/citynav_mec/runs/p9_j/j2_eval/$NAME" >> "$LOGD/j2_report.log" 2>&1
$PY -I "$P9J/scripts/final_report.py" >> "$LOGD/final_report.log" 2>&1
echo "[$(date '+%F %T')] J2_CHAIN_DONE $NAME" >> "$LOGD/j2_chain.log"
