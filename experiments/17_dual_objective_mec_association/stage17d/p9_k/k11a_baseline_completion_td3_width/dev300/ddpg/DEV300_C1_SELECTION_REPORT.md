# DDPG — Dev-300 C1 Selection Report

- Generated: 2026-12-28 22:58:58
- Candidates: 3500,4000,4500,5000,5500,6000 (all 300 Dev-300 tasks each, fixed original order)
- Selection rule: maximize unrounded Dev-300 mean K10-A reward J_C1=(1/300)sum R_i over ONLY C1_CANDIDATES=[3500,4000,4500,5000]; tie: higher SR -> lower success single-step latency -> lower episode -> fixed historical algorithm order (PPO, DDQN, DDPG, DQN, SAC); SLE auxiliary only; exclude <=3000 and >5000; no Val-Seen feedback; supplement directive applied 2026-12-28
- **Selected checkpoint: Episode 4500**; Dev-300 AvgReward **0.6648627145**, SR 40.00%, L_success 117.79749597283164 ms, C_success 4020.066521194011 ms, SLE(aux) 0.2939822536244515
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000/stage_4500.pt` SHA256 `3b94174a5ec4ecc992157f1844db2c722f17b567edd0b3d13ea8879e2a7dd950` paramSHA `e7ea32535b6ef750761725f7b6047e7b347b226243572f66e30d439491d3dc9f`
- Selected server copy: `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/selected_checkpoints/ddpg/DDPG-C1.pt` SHA256 `3b94174a5ec4ecc992157f1844db2c722f17b567edd0b3d13ea8879e2a7dd950` (match=True)
- Duplicate-result diagnostics: none (all candidate checkpoint param hashes distinct)

| Rank | Episode | AvgReward(unrounded) | SR% | L_success ms | C_success ms | SLE(aux) | max_node_share | norm_entropy | Selected |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 4500 | 0.6648627145 | 40.00 | 117.79749597283164 | 4020.066521194011 | 0.2939822536244515 | 0.3646633242368471 | 0.5511393864227976 | YES |
| 2 | 5000 | 0.6641349101 | 42.33 | 123.59686864120229 | 4402.141836591773 | 0.30560731595258817 | 0.28360922999749183 | 0.6779363805237733 |  |
| 3 | 4000 | 0.6476881361 | 36.67 | 124.84021502419183 | 4283.010838812028 | 0.26367348927170836 | 0.4878485072785591 | 0.5154657709478961 |  |
| 4 | 3500 | 0.6323727970 | 40.33 | 134.61793945062044 | 4974.048605948415 | 0.2811675532818953 | 0.32119347892956013 | 0.59467442846261 |  |
