# Experiment State — K11-A-Task-Scale-1500x4-And-C1-6000 (+ Route C Batch128 supplement)

- Started: 2026-12-29 09:02 CST; initial execution 09:12–09:20 CST.
- Supplemental directive executed 2026-12-29 09:23–09:42 CST: Route A + Route C (Batch128) first priority, Route B 1500×4 second; see README/../k11a_batch128_ablation/docs/SCHEDULING_PRIORITY_CHANGE_RECORD.md.
- Train1500 built & audited (Train1000 1000 + Extra500 500 =1500 unique; 4 rounds; each task4 times); 6 route-B trainers smoke-tested. Environment/reward consistency audit PASS (env_consistency_check.json; fixed ref_k10a arg order); Stage1 pushed & remote verified commit `baaca0cc405cf4db0b86a2d3c823c002617ac2fb`.
- Route A status (2026-12-29 09:42): fixed strategies audited PASS. C1 selected: PPO Ep5500 (Val reused), TD3 Ep3500 (Val reused), SAC Ep4000 (Val reused), DDQN Ep4500 (Val reused), DDPG Ep6000 (new full Val-Seen 2498 queued `val_seen:ddpg:ep6000`). DQN C1 pending completion of new Dev-300 Ep5500/6000 evaluations (running GPU0). 28/36 historical candidates reused; 8 new Dev-300 jobs: SAC/DDQN/DDPG completed, DQN in progress.
- Route B status: PPO-1500x4 running (GPU1, ~590+ eps); SAC-S3/TD3-T0/DDQN-D3 safely paused `PAUSED_FOR_PRIORITY` @Ep200 with verified checkpoint+history (pause_results/*.json; SHAs recorded), auto-resume later from own last.pt; DDPG-D2/DQN not started (blocked until all Batch128 started; now all3 started; remain queued behind Route A/C capacity).
- Route C status: independent experiment `../k11a_batch128_ablation`; all three B128 launched fresh Ep0 seed42 1000×6 batch128: DDQN-D3-B128 pid2837245 GPU1 (09:34:16), DQN-B128 pid2838324 GPU2 (09:35:13), DDPG-D2-B128 pid2841165 GPU2 (09:37:32). B64 vs B128 single-variable config diff/task-order audit PASS; runtime actual batch128/optimizer LR validation PASS for all3; smoke PASS; Stage C0 pushed & remote verified commit `690ae7b0247b41811a9b5a3932dd6c969b524285`.
- Active services: tmux session ops/watchdog/autopilot; ops pid2831629 (updated priority code), watchdog pid2840038 (updated), autopilot pid2846616 (updated calls B128 pipeline). 30min session cron updated with Route C focus; crontab line preserved.
- No kill -9 used; no other user/experiment processes touched; Route A evals uninterrupted.
- Next: Route A DQN Dev-300 -> C1 -> new Val if needed; DDPG Val-Seen 2498 running/queued; B128 to 6000 with milestone exports 2000/4000 + C2 final report/plots/push immediately on completion; then Route B resume/finish; final overall report/acceptance/cleanup only after all done+verified.

- 2026-12-29 09:50:43: Route A DQN C1 completed: selected Ep6000 (Dev-300 AvgReward=0.6418672780, checkpoint SHA `0cfd17f9…`); all six algorithms C1 selected; DQN needs new full Val-Seen 2498 (existing reuse only Ep4000), autopilot queues `val_seen:dqn:ep6000`. DDPG C1 selected Ep6000; new Val running (~332/2498 at09:53).
- 2026-12-29 09:52: Batch128 Stage C0b pushed & remote verified commit `311a37ab221c1e6fae0fbeec7ecfb189b48f8070` (DQN diagnostics logfix, fresh restart, runtime batch128 validation all3 PASS).

## FINAL STATUS (auto-updated)
- Final status time: 2026-12-29 19:32:12
- Status: **pre_push_acceptance_ready_pending_github_verify**; pre-push all pass=True; GitHub remote verified=False; final all pass=False.
- Route A: six DRL six-candidate C1 [3500..6000] complete (36 Dev-300); formal nine-strategy Val-Seen 2498 complete/reused+audited; fixed Min-Latency/Max-Quality-SR/RAGA-SR reused.
- Route B: Train1500 nested (Train1000+Extra500, overlap audit pass) × 4 rounds; six algorithms fresh Ep0 seed42 complete 6000 episodes each (36,000 episodes); checkpoints Ep500..6000 + last.pt retained on server; no route-B closed-loop.
- Final report: K11A_TASK_SCALE_1500_AND_C1_6000_FINAL_REPORT.md; acceptance/audit/checkpoint SHA manifest/completion manifest in final_status/.
- Own services cleanup only after Stage5/Stage5b remote verification; other experiments/users untouched.

