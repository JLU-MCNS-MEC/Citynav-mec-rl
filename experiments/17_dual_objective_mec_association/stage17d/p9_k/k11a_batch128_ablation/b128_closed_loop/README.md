# K11-A B128 DDQN/DQN Closed-Loop Supplement (`b128_closed_loop`)

Independent supplemental closed-loop evaluation for the finalized 1000×6 formal six DRL baselines.
- Evaluated algorithms: **DDQN-D3-B128** and **Standard-DQN-B128** only (existing completed B128 checkpoints; no retraining).
- C1: candidates strictly `[3500,4000,4500,5000,5500,6000]`; new Dev-300 300 tasks each (12 jobs = 3600 tasks); selection by max unrounded Dev-300 AvgReward, tie higher SR -> lower successful single-step latency -> lower episode.
- Val-Seen: full 2498 tasks for each selected checkpoint (2 × 2498 = 4996 tasks); no sharding, deterministic, no exploration/online learning/replay updates, original K11-A 159-d state / 10 MEC actions / frozen experts+predictors / K10-A reward unchanged.
- New total closed-loop tasks: 3600 + 4996 = 8596.
- DDPG remains **D2-B64**; PPO/SAC/TD3/fixed strategies reused from audited parent Route A results; historical nine-strategy version preserved; new formal nine-strategy summary written separately.
- 1500×4 trainings are NOT paused or modified; new jobs use the existing shared scheduler (`k11a_task_scale_1500_and_c1_6000/scripts/ts_ops.py`) and wait for free resources; no duplicate scheduler/watchdog.
- Final report: `K11A_B128_DDQN_DQN_CLOSED_LOOP_FINAL_REPORT.md`; figures Figure1–5; staged GitHub pushes Stage1/Stage2/Stage3.
