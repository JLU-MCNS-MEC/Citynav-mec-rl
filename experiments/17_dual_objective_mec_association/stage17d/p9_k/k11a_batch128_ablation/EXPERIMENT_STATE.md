# Experiment State — K11-A Batch128 Ablation

- Status: ACTIVE（3组B128正式训练进行中；见父实验 `monitor/latest.md` 与 `ops/ops_state.json`）
- Start: 2026-12-29 09:34（DDQN-B128 GPU1）/ 09:35（DQN-B128 GPU2）/ 09:37（DDPG-B128 GPU2）
- Runs: `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/{K11-A-DDQN-D3-B128,K11-A-DQN-B128,K11-A-DDPG-D2-B128}`
- Completed: B64 vs B128 config diff/task order audit(`b128_audit_static.py`)，smoke三组+正式runtime batch128校验通过（见 `batch128_runtime_audit.json`）。
- Paused for priority (Route B own 1500×4): SAC-S3/TD3-T0/DDQN-D3 @Ep200 safe checkpoint boundary，记录在父实验 `ops/pause_results/`；PPO继续运行。
- Next: monitor to 6000; milestone export 2000/4000; C1–C6 plots; final report/acceptance; Stage C0/C1/C2 selective push & remote verify.
- 2026-12-29 09:46:55: DQN-B128 first attempt safely paused at Ep300 (checkpoint verified SHA `98363e1d…`) and archived at `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs_archive/K11-A-DQN-B128_pre_logfix_ep300_20261229_094655` because DQN epsilon/Qmax raw diagnostics were missing; patched logging (no hyperparameter change), fresh Ep0 restart pending freed GPU slot; see `docs/DQN_LOG_DIAGNOSTICS_RESTART_NOTE.md`.
- 2026-12-29 09:46:57: DDPG Val-Seen Ep6000 full 2498任务新测评已启动（pid2850423 GPU2，无分片），用于路线A DDPG C1选中checkpoint（Ep6000 Dev-300 AvgReward 0.689896）。
- 2026-12-29 09:47:07: scheduler restart pid2850695 (resume cleanup fix; still priority RouteA+C > RouteB); watchdog pid2840038, autopilot pid2846616 active.

- 2026-12-29 09:50:32: fresh patched DQN-B128 launched pid2853853 GPU0 (fresh_origin fresh Ep0 seed42 batch128 LR1e-3); first effective update ep27/global_step2004 batch128 verified; runtime validation PASS all3; DQN Dev-300 ep5500/6000 both DONE -> autopilot C1 handling.
