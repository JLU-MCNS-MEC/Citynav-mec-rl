# K11-A-PPO-E — Dev-300 C1 Selection Report

- Generated (Beijing): 2026-12-28 04:38:27
- Candidates: 11 ([1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000]); each 300 Dev-300 tasks, continuous original order; PPO-E mask active=yes
- C1 rule: C1 max full-precision Dev-300 mean original K10-A reward; tie: higher SR -> lower L_success -> lower episode -> fixed task order; no SLE/SR-only/aux/Val-Seen
- **Selected checkpoint: Episode 6000** (rank 1); Dev-300 AvgReward **0.6935659760**, SR **48.00%**, L_success 115.0101472437411, C_success 4736.8049977176415 ms, SLE 0.35578904097675956 (auxiliary listing only, not used for selection)
- Checkpoint path: `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-E/stage_6000.pt`; SHA256 `d584779e49acc92d867a441d9456f92f52a9636278483eb285849cebb6b6393d`; selected copy `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/selected_checkpoints/ppo_e/K11-A-PPO-E-C1.pt` (sha_match=True)

| Rank | Episode | Dev-300 AvgReward | SR% | L_success ms | C_success ms | SLE(aux) | Selected |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 6000 | 0.6935659760 | 48.00 | 115.0101472437411 | 4736.8049977176415 | 0.35578904097675956 | **True** |
| 2 | 2500 | 0.6914415269 | 48.67 | 115.38224826694508 | 4871.303353161445 | 0.36032310481436186 | **False** |
| 3 | 5500 | 0.6911642877 | 45.00 | 114.21337328447325 | 4605.212202719403 | 0.33435895954947076 | **False** |
| 4 | 3000 | 0.6907600967 | 46.67 | 114.23441127244762 | 4588.218259088803 | 0.34672053483059667 | **False** |
| 5 | 4000 | 0.6895114591 | 45.67 | 115.14726566464016 | 4690.4404307261275 | 0.3383528511962487 | **False** |
| 6 | 2000 | 0.6893912412 | 46.33 | 114.52282573714336 | 4872.103364892646 | 0.34394328750236125 | **False** |
| 7 | 5000 | 0.6888281955 | 45.33 | 116.09935525486875 | 4731.245802871142 | 0.33491199097336716 | **False** |
| 8 | 4500 | 0.6874130167 | 45.00 | 116.51945501941388 | 4561.470973427866 | 0.3320240517928432 | **False** |
| 9 | 1500 | 0.6871432383 | 50.33 | 115.49438354114932 | 4815.448371615988 | 0.37253594397298156 | **False** |
| 10 | 3500 | 0.6832566920 | 43.67 | 118.15772211998657 | 4606.113809376903 | 0.32057670468377986 | **False** |
| 11 | 1000 | 0.6715950983 | 49.33 | 123.83325316952525 | 4966.73068370728 | 0.35587842231516037 | **False** |
