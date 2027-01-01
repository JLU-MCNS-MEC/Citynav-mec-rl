# Reproduce / entrypoints

```bash
PY=/home/zhangty/envs/citynav-mec/bin/python
cd experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam
$PY -I scripts/h00_audit.py             # Stage0 config/network/init/mapping/optimizer/smoke audit
bash scripts/h_start_services.sh        # own tmux: h_ops scheduler + h_reporter 1800s + h_watchdog 300s
# h_ops runs scripts/j_train.py --algorithm ddpg --variant h1|h2|h3 --episodes 6000 --seed 42 --save-every 100
$PY -I scripts/h_export.py --group h1   # per-group export/analysis/figures after completion (Stage1)
$PY -I scripts/h_analysis.py            # Stage2 four-group unified analysis + 2x2 interaction + convergence efficiency
$PY -I scripts/h_plots.py               # Figures 1-9 PNG/PDF/source CSV/plot code
$PY -I scripts/h_final_report.py        # K12_JOINT_DDPG_HYPERPARAM_FINAL_REPORT.md
$PY -I scripts/h_git_push.py --stage <stage> --message <msg> --key <paths>
```
