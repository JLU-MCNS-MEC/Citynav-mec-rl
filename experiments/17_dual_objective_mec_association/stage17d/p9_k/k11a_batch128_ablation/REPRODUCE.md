# Batch128 Ablation REPRODUCE

All commands use `/home/zhangty/envs/citynav-mec/bin/python -I`; original 1000×6 task/order files are read-only inputs.

1. Static audit: `python -I scripts/b128_audit_static.py`
2. Smoke (optional): `python -I scripts/b128_ddqn_ddpg_train.py --variant K11-A --algorithm ddqn --task-id ddqn_b128 --hidden-dims 256,256,256 --episodes 1 --seed 42 --device cuda --out /data/citynav_mec/runs/p9_k/k11a_batch128_ablation/smoke/ddqn_smoke --save-every 100 --schedule 4000 --batch 128 --warmup 60 --smoke --tasks-file <ORIG_TASKS> --orders-file <ORIG_ORDERS>` (analogous for dqn/ddpg)
3. Formal training: scheduler `ts_ops.py` in parent experiment launches three jobs exactly as recorded in `/data/citynav_mec/logs/p9_k/k11a_task_scale_1500_and_c1_6000/jobs/b128_*.log`; fresh Ep0 seed42, 6000 episodes, batch128, fixed LR (DDQN/DQN 1e-3; DDPG 5e-5), original tasks/orders. Checkpoints at 500..6000+last.pt.
4. Runtime validation: `python -I scripts/b128_runtime_validation.py --include-smoke`
5. Export: `python -I scripts/b128_train_export.py --final` (or `--milestone 2000/4000`)
6. Plots: `python -I scripts/b128_plots.py`
7. Final report/manifests: `python -I scripts/b128_final_report.py`
8. GitHub staged push: `python -I scripts/b128_git_push.py --stage C0|C1|C2` (selective only own B128 experiment files; remote verify).

Data hashes: tasks SHA `651d9eabb519a306106890a605a7163457367a7d306d4dbff5a566c3f0ccd4af`; orders SHA `83701280e8fec0a0a27a331a8e2790b000f49ddfb5119e8f372ed899fca1a41d` (see configs/task_order_audit.json).
