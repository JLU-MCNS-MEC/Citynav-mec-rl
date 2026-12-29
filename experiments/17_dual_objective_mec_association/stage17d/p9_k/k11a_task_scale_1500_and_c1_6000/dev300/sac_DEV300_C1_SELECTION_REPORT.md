# SAC — Dev-300 C1 Selection Report (Six Candidates 3500–6000)

- Generated: 2026-12-29 09:25:25
- Candidates: 3500,4000,4500,5000,5500,6000; each 300 Dev-300 tasks, fixed original task order.
- Selection rule: maximize unrounded Dev-300 mean K10-A reward J_C1=(1/300)sum R_i over C1_CANDIDATES=[3500,4000,4500,5000,5500,6000]; tie: higher SR -> lower success single-step latency -> lower episode -> fixed algorithm order (PPO,SAC,TD3,DDQN,DDPG,DQN); SLE auxiliary only; exclude <=3000 and >6000; no Val-Seen feedback
- **Selected: Episode 4000**; Dev AvgReward **0.6982236842**; SR 40.33%; L_success 102.21218345703785 ms; C_success 3705.397573738104 ms; SLE(aux) 0.31057577684607146
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-SAC-S3-Eta03-AlphaMax003/stage_4000.pt` SHA `d69959e53ec0459ccc5417e828461649e2ee258d590d43179cc90be3ecff43d1`; server selected copy `/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000/selected_checkpoints/sac/SAC-C1.pt` SHA `d69959e53ec0459ccc5417e828461649e2ee258d590d43179cc90be3ecff43d1`.
- Resolved sources: Ep3500=reused_k11a_baseline_completion_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/dev300/sac/ep3500), Ep4000=reused_k11a_baseline_completion_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/dev300/sac/ep4000), Ep4500=reused_k11a_baseline_completion_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/dev300/sac/ep4500), Ep5000=reused_k11a_baseline_completion_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/dev300/sac/ep5000), Ep5500=new_route_a_eval_20261229(/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000/dev300/sac/ep5500), Ep6000=new_route_a_eval_20261229(/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000/dev300/sac/ep6000)

| Rank | Ep | AvgReward | SR% | L ms | C ms | SLE(aux) | maxshare | entropy | Selected | Source |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 4000 | 0.6982236842 | 40.33 | 102.21218345703785 | 3705.397573738104 | 0.31057577684607146 | 0.21916027557519824 | 0.8485948690418104 | YES | reused_k11a_baseline_completion_verified |
| 2 | 5500 | 0.6947964532 | 40.00 | 105.93252149153226 | 3490.1806034179017 | 0.304660730657621 | 0.30645048080297604 | 0.7906067300468953 |  | new_route_a_eval_20261229 |
| 3 | 3500 | 0.6947849626 | 41.67 | 105.41492611909003 | 3905.183421340555 | 0.3178401734300198 | 0.2460590334090172 | 0.8161546922148737 |  | reused_k11a_baseline_completion_verified |
| 4 | 6000 | 0.6934397990 | 44.00 | 113.17774823519468 | 4266.7272946914545 | 0.3279540292471573 | 0.26405932147778727 | 0.8027836802194691 |  | new_route_a_eval_20261229 |
| 5 | 5000 | 0.6933877666 | 42.00 | 107.76967564280599 | 4061.8029783378006 | 0.31815765651754835 | 0.28771713855833675 | 0.8115735637684112 |  | reused_k11a_baseline_completion_verified |
| 6 | 4500 | 0.6919292925 | 40.67 | 107.71098507157724 | 3998.0466105900446 | 0.30811111532617347 | 0.220863309352518 | 0.8611176542742599 |  | reused_k11a_baseline_completion_verified |
