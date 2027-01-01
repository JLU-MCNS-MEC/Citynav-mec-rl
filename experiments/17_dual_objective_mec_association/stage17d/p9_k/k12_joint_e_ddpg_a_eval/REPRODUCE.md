# Reproduce / entrypoints

```bash
PY=/home/zhangty/envs/citynav-mec/bin/python
cd experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval
$PY -I scripts/a00_audit.py                # Stage0/1 model/config/action-mapping/strict-load/source-equivalence audit
$PY -I scripts/a01_smoke_report.py         # append isolated real-env 2-task smoke test result
bash scripts/a_start_services.sh           # own tmux: a_ops (scheduler) + a_reporter (1800s) + a_watchdog (300s)
# scheduler runs a_eval_worker.py for 6 Dev-300 checkpoints then a_select.py then Val-Seen then a_val_analysis.py
$PY -I scripts/a_select.py                 # manual re-run C1 selection after 6 Dev DONE
$PY -I scripts/a_val_analysis.py --algorithm ddpg_a
$PY -I scripts/a_compare7.py               # seven-algo unified comparison + DDPG-A vs DDPG paired/behavior/Pareto
$PY -I scripts/a_plots.py                  # Figures 1-11 PNG/PDF/source CSV/plot code
$PY -I scripts/a_final_report.py           # K12_JOINT_E_DDPG_A_EVAL_FINAL_REPORT.md
$PY -I scripts/a_git_push.py --stage <stage> --message <msg> --key <paths...>
```
