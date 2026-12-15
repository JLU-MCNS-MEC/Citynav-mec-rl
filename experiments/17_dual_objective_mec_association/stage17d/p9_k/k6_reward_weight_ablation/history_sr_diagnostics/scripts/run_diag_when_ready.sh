#!/bin/bash
# Wait for the 5 old selected K6-B dynamic Dev-300 runs, pause orchestrator launches,
# run state collection/sensitivity/closed-loop + fixed equivalence smoke, publish.
set -u
P=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k6_reward_weight_ablation
PY=/home/zhangty/envs/citynav-mec/bin/python
ROOT=/data/citynav_mec/runs/p9_k/k6dyn_eval/k6b/dev300
LOGD=/data/citynav_mec/logs/p9_k6dyn
LOG=/data/citynav_mec/logs/p9_k6d/history_diag_runner.log
mkdir -p /data/citynav_mec/logs/p9_k6d
echo "[$(date '+%F %T')] runner started; waiting old5 dev300" >> $LOG
while true; do
  ok=1
  for m in k6b_ddpg_ep4500 k6b_dqn_ep4500 k6b_ppo_ep4500 k6b_sac_ep4500 k6b_td3_ep1000; do
    n=$(wc -l < "$ROOT/$m/journal.jsonl" 2>/dev/null || echo 0)
    if [ "$n" -lt 300 ] || [ ! -f "$ROOT/$m/complete.json" ]; then ok=0; fi
  done
  if [ "$ok" = "1" ]; then break; fi
  sleep 20
done
echo "[$(date '+%F %T')] old5 dev300 complete -> setting PAUSE_ORCH" >> $LOG
touch $LOGD/PAUSE_ORCH
# wait for currently running eval job(s) to finish (orchestrator gate stops new launches)
while pgrep -f "k6dyn_eval.py" >/dev/null 2>&1; do sleep 5; done
sleep 50  # let orchestrator observe the pause gate
while pgrep -f "k6dyn_eval.py" >/dev/null 2>&1; do sleep 5; done
echo "[$(date '+%F %T')] GPU free for diagnostics; running history_sr_diag --all" >> $LOG
export S17C_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -I $P/history_sr_diagnostics/scripts/history_sr_diag.py --all --device cuda:0 >> $LOG 2>&1
rc1=$?
echo "[$(date '+%F %T')] history_sr_diag rc=$rc1; running fixed equiv smoke" >> $LOG
$PY -I $P/dynamic_sr_evaluation/scripts/k6dyn_fixed_reuse_audit.py --run-equivalence-smoke --device cuda:0 >> $LOG 2>&1
rc2=$?
echo "[$(date '+%F %T')] fixed audit rc=$rc2; releasing PAUSE_ORCH" >> $LOG
rm -f $LOGD/PAUSE_ORCH
if [ "$rc1" = "0" ] && [ "$rc2" = "0" ]; then
  $PY -I $P/dynamic_sr_evaluation/scripts/k6_publish.py --message "K6 history-SR diagnostics: state sensitivity, Dev-300 fixed0.5 vs dynamic, fixed reuse audit" --paths experiments/17_dual_objective_mec_association/stage17d/p9_k/k6_reward_weight_ablation/history_sr_diagnostics experiments/17_dual_objective_mec_association/stage17d/p9_k/k6_reward_weight_ablation/dynamic_sr_evaluation/scripts/k6dyn_fixed_reuse_audit.py experiments/17_dual_objective_mec_association/stage17d/p9_k/k6_reward_weight_ablation/dynamic_sr_evaluation/comparison/reports/k6_fixed_strategies_dynamic_rewards.csv experiments/17_dual_objective_mec_association/stage17d/p9_k/k6_reward_weight_ablation/dynamic_sr_evaluation/comparison/reports/K6_FIXED_STRATEGY_REUSE_AUDIT.md --retries 2 --sleep 20 >> $LOG 2>&1
  echo "[$(date '+%F %T')] publish rc=$?" >> $LOG
else
  echo "[$(date '+%F %T')] SKIP publish due rc1=$rc1 rc2=$rc2" >> $LOG
fi
