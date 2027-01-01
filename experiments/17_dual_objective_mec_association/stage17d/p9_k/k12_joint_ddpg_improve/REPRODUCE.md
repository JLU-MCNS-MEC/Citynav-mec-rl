# Reproduce / entrypoints

```bash
PY=/home/zhangty/envs/citynav-mec/bin/python
cd experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_improve
$PY -I scripts/smoke_test.py --with-trainer-smoke --device cuda:1   # 18-item smoke + isolated 1-episode trainer smoke
$PY -I scripts/i00_audit.py                                        # Stage0 audit / design
bash scripts/i_start_services.sh                                   # own tmux: i_ops + i_reporter(1800s) + i_watchdog(300s)
# formal launches (handled automatically by i_ops when GPU free memory is sustained >=14GB):
$PY -I scripts/j_train.py --algorithm ddpg_c --variant c --episodes 6000 --seed 42 --device cuda:N --out /data/citynav_mec/runs/p9_k/k12_joint_ddpg_improve/runs/K12-Joint-DDPG-C-ExpertSharedCritic --save-every 100
$PY -I scripts/j_train.py --algorithm ddpg_d --variant d --episodes 6000 --seed 42 --device cuda:N --out /data/citynav_mec/runs/p9_k/k12_joint_ddpg_improve/runs/K12-Joint-DDPG-D-GradientCoordination --save-every 100
# recovery: add --resume <latest valid checkpoint>. Never reload historical H2/DDPG-A/DDPG-B weights.
```
