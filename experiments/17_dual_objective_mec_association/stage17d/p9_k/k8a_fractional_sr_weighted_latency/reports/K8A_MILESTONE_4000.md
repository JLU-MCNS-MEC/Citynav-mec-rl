# K8-A ~4000-Episode Milestone Report (2026-12-17 17:00 UTC+8)

Five algorithms training concurrently. DQN 3985/5000 (latest update ep3500), SAC 4054/5000 (ep4000), TD3 4115/5000 (ep4000), DDPG 2411/5000 (ep2000), PPO 2604/5000 (ep2500). All eta updates exact `D_avg_k/SR_k`, no warnings/clipping.

## Latest completed block vs block1

| Algo | blocks | SR b1->latest | D_avg ms | SR-weighted E2E ms | success D/single-step ms | failure D/single-step ms | failure mean steps | failure types latest | K8-A fixed ref latest | eta_next latest |
|---|---|---|---|---|---|---|---|---|---|---|
| DQN | 1-500 -> 3001-3500 | 46.2% -> 50.0% | 12928 -> 11387 | 27983 -> 22773 | 7894/179.7 -> 7032/163.0 | 17251/183.9 -> 15741/172.9 | 93.8 -> 91.0 | OOB189/premat36/stepcap25 | 0.0139 | 22773.0 |
| SAC | 1-500 -> 3501-4000 | 41.6% -> 41.4% | 11266 -> 7351 | 27081 -> 17757 | 6402/166.8 -> 4916/134.3 | 14730/176.4 -> 9072/136.4 | 83.5 -> 66.5 | OOB266/premat27/stepcap0 | 0.0375 | 17756.6 |
| TD3 | 1-500 -> 3501-4000 | 46.6% -> 37.4% | 12292 -> 7204 | 26379 -> 19262 | 7546/178.3 -> 4376/132.7 | 16435/181.3 -> 8893/136.0 | 90.7 -> 65.4 | OOB286/premat26/stepcap1 | 0.0268 | 19261.7 |
| DDPG | 1-500 -> 1501-2000 | 47.6% -> 49.6% | 12119 -> 11592 | 25459 -> 23370 | 7820/179.8 -> 7460/157.3 | 16024/182.8 -> 15658/163.8 | 87.7 -> 95.6 | OOB179/premat34/stepcap39 | 0.0101 | 23370.4 |
| PPO | 1-500 -> 2001-2500 | 45.2% -> 52.0% | 12245 -> 11366 | 27092 -> 21858 | 7286/179.9 -> 7379/171.9 | 16336/181.7 -> 15685/181.4 | 89.9 -> 86.5 | OOB174/premat37/stepcap29 | 0.0204 | 21857.6 |

- Fast-failure signal: SAC/TD3 failure steps keep shortening (SAC 83.5->66.5, TD3 90.7->65.4) and step-cap failures nearly vanish while OOB share grows; TD3 SR declined to 37.4% block, SAC ~41.4%; DQN ~50% stable, DDPG/PPO 49.6%/52.0%.
- Current M100 at 16:59: DQN SR55.0% D_avg9694; SAC SR41.0% D_avg7209; TD3 SR34.0% D_avg6836; DDPG SR46.0% D_avg10351; PPO SR51.0% D_avg13077.
