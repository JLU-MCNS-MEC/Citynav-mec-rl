# Experiment State — K11-A-Task-Scale-1500x4-And-C1-6000

- Started: 2026-12-29 09:02 CST; initial execution 09:12–09:20 CST.
- Independent dirs created; no historical experiment modified.
- Train1500 built: Train1000 1000 + Extra500 500 = 1500 unique tasks; nested/disjoint; isolation from Dev-300/Val-Seen/Val-Unseen/Test audited; 4 round orders complete, each task exactly 4 times across Ep1–6000; SHA manifest recorded.
- Six route-B trainers copied/adapted for task-scale config, smoke-tested on GPU2 (2 episodes each, no crashes): PPO-LR5-Decay, SAC-S3, TD3-T0, DDQN-D3, DDPG-D2, Standard DQN.
- Route-A existing C1 reused/audited: PPO Ep5500 selected (Dev 0.7001124425, Val reused 0.6985019); TD3 Ep3500 selected (Dev 0.6229210, Val reused 0.6081867). SAC/DDQN/DDPG/DQN candidates 3500–5000 historical ready; new Dev-300 Ep5500/6000 jobs running/queued.
- Scheduler ops pid 2816517 (tmux `citynav_k11a_task_scale_1500_and_c1_6000:ops`), watchdog 2818651, autopilot 2818653; report/state generator active.
- Active initial GPU jobs: PPO-1500x4 training GPU1; Dev-300 SAC Ep5500 GPU0, SAC Ep6000 GPU1, DDQN Ep5500 GPU2, DDQN Ep6000 GPU0. Additional route-B trainings/evals queued dynamically.
- Baseline configs/reference historical rewards audited (all six Ep5501–6000 raw means match references).
- Staged Git push pipeline configured; Stage1 pending completion of env consistency audit.
