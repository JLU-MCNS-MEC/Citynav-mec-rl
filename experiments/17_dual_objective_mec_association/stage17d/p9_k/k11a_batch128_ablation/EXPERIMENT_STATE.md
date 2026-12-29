# Experiment State — K11-A Batch128 Ablation

- Status: ACTIVE（3组B128正式训练进行中；见父实验 `monitor/latest.md` 与 `ops/ops_state.json`）
- Start: 2026-12-29 09:34（DDQN-B128 GPU1）/ 09:35（DQN-B128 GPU2）/ 09:37（DDPG-B128 GPU2）
- Runs: `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/{K11-A-DDQN-D3-B128,K11-A-DQN-B128,K11-A-DDPG-D2-B128}`
- Completed: B64 vs B128 config diff/task order audit(`b128_audit_static.py`)，smoke三组+正式runtime batch128校验通过（见 `batch128_runtime_audit.json`）。
- Paused for priority (Route B own 1500×4): SAC-S3/TD3-T0/DDQN-D3 @Ep200 safe checkpoint boundary，记录在父实验 `ops/pause_results/`；PPO继续运行。
- Next: monitor to 6000; milestone export 2000/4000; C1–C6 plots; final report/acceptance; Stage C0/C1/C2 selective push & remote verify.
