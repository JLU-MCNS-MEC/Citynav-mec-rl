# DDQN — Dev-300 C1 Selection Report (Six Candidates 3500–6000)

- Generated: 2026-12-29 09:27:30
- Candidates: 3500,4000,4500,5000,5500,6000; each 300 Dev-300 tasks, fixed original task order.
- Selection rule: maximize unrounded Dev-300 mean K10-A reward J_C1=(1/300)sum R_i over C1_CANDIDATES=[3500,4000,4500,5000,5500,6000]; tie: higher SR -> lower success single-step latency -> lower episode -> fixed algorithm order (PPO,SAC,TD3,DDQN,DDPG,DQN); SLE auxiliary only; exclude <=3000 and >6000; no Val-Seen feedback
- **Selected: Episode 4500**; Dev AvgReward **0.6699643177**; SR 49.33%; L_success 117.21570970071514 ms; C_success 4929.866199884098 ms; SLE(aux) 0.3632238955655395
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDQN-B64-LR1e3-6000/stage_4500.pt` SHA `e608d0e2b2cb88bb49eae723d3c74b17a81f604c83dd6ad1b3480037bb4da447`; server selected copy `/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000/selected_checkpoints/ddqn/DDQN-C1.pt` SHA `e608d0e2b2cb88bb49eae723d3c74b17a81f604c83dd6ad1b3480037bb4da447`.
- Resolved sources: Ep3500=reused_k11a_baseline_completion_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/dev300/ddqn/ep3500), Ep4000=reused_k11a_baseline_completion_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/dev300/ddqn/ep4000), Ep4500=reused_k11a_baseline_completion_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/dev300/ddqn/ep4500), Ep5000=reused_k11a_baseline_completion_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/dev300/ddqn/ep5000), Ep5500=new_route_a_eval_20261229(/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000/dev300/ddqn/ep5500), Ep6000=new_route_a_eval_20261229(/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000/dev300/ddqn/ep6000)

| Rank | Ep | AvgReward | SR% | L ms | C ms | SLE(aux) | maxshare | entropy | Selected | Source |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 4500 | 0.6699643177 | 49.33 | 117.21570970071514 | 4929.866199884098 | 0.3632238955655395 | 0.24435801928133216 | 0.8038325988126918 | YES | reused_k11a_baseline_completion_verified |
| 2 | 5000 | 0.6576831750 | 45.67 | 121.51470471538093 | 4913.399076548272 | 0.3318103075716128 | 0.25865889212827986 | 0.8076527416406128 |  | reused_k11a_baseline_completion_verified |
| 3 | 5500 | 0.6542194293 | 43.00 | 127.80781092137228 | 4926.299410741833 | 0.3063459429335723 | 0.37135549872122764 | 0.7833863945794941 |  | new_route_a_eval_20261229 |
| 4 | 3500 | 0.6525277107 | 49.33 | 130.33870186233622 | 5816.309093452939 | 0.34865737426614013 | 0.30516406377537136 | 0.7846721461775286 |  | reused_k11a_baseline_completion_verified |
| 5 | 6000 | 0.6377176830 | 47.33 | 134.02264057709678 | 5539.473163849654 | 0.33059922111872525 | 0.3626830982109075 | 0.8157656093564284 |  | new_route_a_eval_20261229 |
| 6 | 4000 | 0.6279863571 | 53.67 | 140.10738338232133 | 6608.885430084455 | 0.36748700123251365 | 0.5709683913831286 | 0.5593683629209316 |  | reused_k11a_baseline_completion_verified |
