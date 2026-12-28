# DDQN — Dev-300 C1 Selection Report

- Generated: 2026-12-28 21:27:26
- Candidates: 3500,4000,4500,5000,5500,6000 (all 300 Dev-300 tasks each, fixed original order)
- Selection rule: maximize unrounded Dev-300 mean K10-A reward J_C1=(1/300)sum R_i over ONLY C1_CANDIDATES=[3500,4000,4500,5000]; tie: higher SR -> lower success single-step latency -> lower episode -> fixed historical algorithm order (PPO, DDQN, DDPG, DQN, SAC); SLE auxiliary only; exclude <=3000 and >5000; no Val-Seen feedback; supplement directive applied 2026-12-28
- **Selected checkpoint: Episode 4500**; Dev-300 AvgReward **0.6699643177**, SR 49.33%, L_success 117.21570970071514 ms, C_success 4929.866199884098 ms, SLE(aux) 0.3632238955655395
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDQN-B64-LR1e3-6000/stage_4500.pt` SHA256 `e608d0e2b2cb88bb49eae723d3c74b17a81f604c83dd6ad1b3480037bb4da447` paramSHA `f40ced4f0cf7b0ff5df83572307500a00a6714e5a9352348382eac47b1b6c8d6`
- Selected server copy: `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/selected_checkpoints/ddqn/DDQN-C1.pt` SHA256 `e608d0e2b2cb88bb49eae723d3c74b17a81f604c83dd6ad1b3480037bb4da447` (match=True)
- Duplicate-result diagnostics: none (all candidate checkpoint param hashes distinct)

| Rank | Episode | AvgReward(unrounded) | SR% | L_success ms | C_success ms | SLE(aux) | max_node_share | norm_entropy | Selected |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 4500 | 0.6699643177 | 49.33 | 117.21570970071514 | 4929.866199884098 | 0.3632238955655395 | 0.24435801928133216 | 0.8038325988126918 | YES |
| 2 | 5000 | 0.6576831750 | 45.67 | 121.51470471538093 | 4913.399076548272 | 0.3318103075716128 | 0.25865889212827986 | 0.8076527416406128 |  |
| 3 | 3500 | 0.6525277107 | 49.33 | 130.33870186233622 | 5816.309093452939 | 0.34865737426614013 | 0.30516406377537136 | 0.7846721461775286 |  |
| 4 | 4000 | 0.6279863571 | 53.67 | 140.10738338232133 | 6608.885430084455 | 0.36748700123251365 | 0.5709683913831286 | 0.5593683629209316 |  |
