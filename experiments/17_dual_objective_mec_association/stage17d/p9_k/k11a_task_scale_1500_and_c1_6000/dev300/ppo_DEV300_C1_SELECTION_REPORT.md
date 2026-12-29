# PPO — Dev-300 C1 Selection Report (Six Candidates 3500–6000)

- Generated: 2026-12-29 09:13:00
- Candidates: 3500,4000,4500,5000,5500,6000; each 300 Dev-300 tasks, fixed original task order.
- Selection rule: maximize unrounded Dev-300 mean K10-A reward J_C1=(1/300)sum R_i over C1_CANDIDATES=[3500,4000,4500,5000,5500,6000]; tie: higher SR -> lower success single-step latency -> lower episode -> fixed algorithm order (PPO,SAC,TD3,DDQN,DDPG,DQN); SLE auxiliary only; exclude <=3000 and >6000; no Val-Seen feedback
- **Selected: Episode 5500**; Dev AvgReward **0.7001124425**; SR 50.67%; L_success 110.1231621602649 ms; C_success 4733.258970807333 ms; SLE(aux) 0.3811262618039647
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/stage_5500.pt` SHA `8a94bfd8b90deebbfe58e6c612a1f7cbcaa38abd55367bac251da74dd4bd0eb9`; server selected copy `/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000/selected_checkpoints/ppo/PPO-C1.pt` SHA `8a94bfd8b90deebbfe58e6c612a1f7cbcaa38abd55367bac251da74dd4bd0eb9`.
- Resolved sources: Ep3500=reused_k11a_ppo_e_lr5_verified(/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/dev300/ppo_lr5_decay/ep3500), Ep4000=reused_k11a_ppo_e_lr5_verified(/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/dev300/ppo_lr5_decay/ep4000), Ep4500=reused_k11a_ppo_e_lr5_verified(/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/dev300/ppo_lr5_decay/ep4500), Ep5000=reused_k11a_ppo_e_lr5_verified(/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/dev300/ppo_lr5_decay/ep5000), Ep5500=reused_k11a_ppo_e_lr5_verified(/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/dev300/ppo_lr5_decay/ep5500), Ep6000=reused_k11a_ppo_e_lr5_verified(/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/dev300/ppo_lr5_decay/ep6000)

| Rank | Ep | AvgReward | SR% | L ms | C ms | SLE(aux) | maxshare | entropy | Selected | Source |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 5500 | 0.7001124425 | 50.67 | 110.1231621602649 | 4733.258970807333 | 0.3811262618039647 | 0.21737782828804628 | 0.8431420049535913 | YES | reused_k11a_ppo_e_lr5_verified |
| 2 | 4000 | 0.6948938816 | 48.33 | 110.71343688559621 | 4393.5677571020415 | 0.3629324707202475 | 0.2765606721259173 | 0.8861281504399803 |  | reused_k11a_ppo_e_lr5_verified |
| 3 | 3500 | 0.6901285839 | 49.33 | 113.71260472198446 | 4982.770949635676 | 0.36711234209193055 | 0.3157865937072503 | 0.7684911016878523 |  | reused_k11a_ppo_e_lr5_verified |
| 4 | 4500 | 0.6896479609 | 48.33 | 114.4630772573767 | 4710.370030869477 | 0.35885473681593616 | 0.25128792215226103 | 0.7698802577234692 |  | reused_k11a_ppo_e_lr5_verified |
| 5 | 5000 | 0.6860454013 | 47.00 | 115.22110963415999 | 5106.724260192627 | 0.3481536765618758 | 0.303530237689299 | 0.7205409864124057 |  | reused_k11a_ppo_e_lr5_verified |
| 6 | 6000 | 0.6843021054 | 48.67 | 114.78923192402756 | 4968.680968051529 | 0.3609724577098565 | 0.33628946434905993 | 0.6946827710429425 |  | reused_k11a_ppo_e_lr5_verified |
