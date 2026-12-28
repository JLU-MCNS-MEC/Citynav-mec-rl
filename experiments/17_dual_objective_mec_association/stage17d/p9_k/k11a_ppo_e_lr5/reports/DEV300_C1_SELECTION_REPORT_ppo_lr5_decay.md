# K11-A-PPO-LR5-Decay — Dev-300 C1 Selection Report

- Generated (Beijing): 2026-12-28 05:28:18
- Candidates: 11 ([1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000]); each 300 Dev-300 tasks, continuous original order; PPO-E mask active=no (original PPO feasible mask)
- C1 rule: C1 max full-precision Dev-300 mean original K10-A reward; tie: higher SR -> lower L_success -> lower episode -> fixed task order; no SLE/SR-only/aux/Val-Seen
- **Selected checkpoint: Episode 5500** (rank 1); Dev-300 AvgReward **0.7001124425**, SR **50.67%**, L_success 110.1231621602649, C_success 4733.258970807333 ms, SLE 0.3811262618039645 (auxiliary listing only, not used for selection)
- Checkpoint path: `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/stage_5500.pt`; SHA256 `8a94bfd8b90deebbfe58e6c612a1f7cbcaa38abd55367bac251da74dd4bd0eb9`; selected copy `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/selected_checkpoints/ppo_lr5_decay/K11-A-PPO-LR5-Decay-C1.pt` (sha_match=True)

| Rank | Episode | Dev-300 AvgReward | SR% | L_success ms | C_success ms | SLE(aux) | Selected |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 5500 | 0.7001124425 | 50.67 | 110.1231621602649 | 4733.258970807333 | 0.3811262618039645 | **True** |
| 2 | 4000 | 0.6948938816 | 48.33 | 110.71343688559621 | 4393.5677571020415 | 0.36293247072024737 | **False** |
| 3 | 3000 | 0.6908780748 | 46.67 | 111.62427564249985 | 5010.920529249682 | 0.34946117724204184 | **False** |
| 4 | 3500 | 0.6901285839 | 49.33 | 113.71260472198446 | 4982.770949635676 | 0.3671123420919304 | **False** |
| 5 | 4500 | 0.6896479609 | 48.33 | 114.4630772573767 | 4710.370030869477 | 0.358854736815936 | **False** |
| 6 | 5000 | 0.6860454013 | 47.00 | 115.22110963415999 | 5106.724260192627 | 0.3481536765618757 | **False** |
| 7 | 6000 | 0.6843021054 | 48.67 | 114.78923192402756 | 4968.680968051529 | 0.36097245770985675 | **False** |
| 8 | 2000 | 0.6813986499 | 47.00 | 118.3618270467283 | 4977.846532869199 | 0.34483236789808475 | **False** |
| 9 | 2500 | 0.6781399345 | 46.00 | 117.31748174980562 | 4821.869714713635 | 0.33857640638895115 | **False** |
| 10 | 1500 | 0.6708143907 | 48.00 | 120.16330042502685 | 5367.976394676453 | 0.3502236355409709 | **False** |
| 11 | 1000 | 0.6221121423 | 48.33 | 145.09643303409976 | 6353.8982015888205 | 0.32554096240874986 | **False** |
