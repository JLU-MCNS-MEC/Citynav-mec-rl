# B128 Closed-Loop DPQN/DQN REPRODUCE

Use `/home/zhangty/envs/citynav-mec/bin/python -I` and branch `exp/citynav-mec-fixed50m-topdown`.

1. Audit existing B128 training/checkpoints: `python -I scripts/b128cl_audit_setup.py`
2. Dev-300 C1 evaluation (12 jobs, 6 per algorithm, candidates 3500–6000) via shared scheduler `k11a_task_scale_1500_and_c1_6000/scripts/ts_ops.py` using `scripts/b128cl_eval_worker.py`; one job = all 300 tasks in manifest order, no sharding; commands are built from `ops/extra_eval_jobs.json` and logged in parent server logs/jobs.
3. C1 selection per algorithm: `python -I scripts/b128cl_c1.py --algorithm ddqn_b128|dqn_b128`
4. Full Val-Seen 2498 per selected checkpoint via shared scheduler/`b128cl_eval_worker.py`; then export/audit: `python -I scripts/b128cl_val_export.py --algorithm ddqn_b128|dqn_b128`
5. Figures: `python -I scripts/b128cl_plots.py` (Figure1–5 + separate Figure4 left/right)
6. Report/manifests: `python -I scripts/b128cl_final_report.py`
7. Staged selective GitHub push & remote verify: `python -I scripts/b128cl_pipeline.py --once` (Stage1 setup/C1 code; Stage2 12 Dev-300+C1+Figure1; Stage3 Val-Seen 2498+comparison+nine-strategy+figures+report/acceptance).

Inputs: DDQN-D3-B128 `K11-A-DDQN-D3-B128`, DQN `K11-A-DQN-B128` from `k11a_batch128_ablation`; DDPG remains D2-B64; fixed tasks/order manifests unchanged.
