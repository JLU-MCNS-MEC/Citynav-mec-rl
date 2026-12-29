# DDPG — Dev-300 C1 Selection Report (Six Candidates 3500–6000)

- Generated: 2026-12-29 09:39:48
- Candidates: 3500,4000,4500,5000,5500,6000; each 300 Dev-300 tasks, fixed original task order.
- Selection rule: maximize unrounded Dev-300 mean K10-A reward J_C1=(1/300)sum R_i over C1_CANDIDATES=[3500,4000,4500,5000,5500,6000]; tie: higher SR -> lower success single-step latency -> lower episode -> fixed algorithm order (PPO,SAC,TD3,DDQN,DDPG,DQN); SLE auxiliary only; exclude <=3000 and >6000; no Val-Seen feedback
- **Selected: Episode 6000**; Dev AvgReward **0.6898962183**; SR 46.67%; L_success 113.09271106965677 ms; C_success 4168.403268828333 ms; SLE(aux) 0.3479193200435271
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000/stage_6000.pt` SHA `8c2e54c88e552c0640da692e86d748765f9bbd8eb791b7ebfb7f2282a687fe61`; server selected copy `/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000/selected_checkpoints/ddpg/DDPG-C1.pt` SHA `8c2e54c88e552c0640da692e86d748765f9bbd8eb791b7ebfb7f2282a687fe61`.
- Resolved sources: Ep3500=reused_k11a_baseline_completion_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/dev300/ddpg/ep3500), Ep4000=reused_k11a_baseline_completion_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/dev300/ddpg/ep4000), Ep4500=reused_k11a_baseline_completion_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/dev300/ddpg/ep4500), Ep5000=reused_k11a_baseline_completion_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/dev300/ddpg/ep5000), Ep5500=new_route_a_eval_20261229(/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000/dev300/ddpg/ep5500), Ep6000=new_route_a_eval_20261229(/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000/dev300/ddpg/ep6000)

| Rank | Ep | AvgReward | SR% | L ms | C ms | SLE(aux) | maxshare | entropy | Selected | Source |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 6000 | 0.6898962183 | 46.67 | 113.09271106965677 | 4168.403268828333 | 0.3479193200435271 | 0.30698974836905873 | 0.7464013076825939 | YES | new_route_a_eval_20261229 |
| 2 | 4500 | 0.6648627145 | 40.00 | 117.79749597283164 | 4020.066521194011 | 0.2939822536244515 | 0.3646633242368471 | 0.5511393864227976 |  | reused_k11a_baseline_completion_verified |
| 3 | 5000 | 0.6641349101 | 42.33 | 123.59686864120229 | 4402.141836591773 | 0.30560731595258817 | 0.28360922999749183 | 0.6779363805237733 |  | reused_k11a_baseline_completion_verified |
| 4 | 5500 | 0.6621283907 | 47.00 | 122.66109093277903 | 4740.204886766306 | 0.34028589633858614 | 0.2941535829922414 | 0.7275437477876154 |  | new_route_a_eval_20261229 |
| 5 | 4000 | 0.6476881361 | 36.67 | 124.84021502419183 | 4283.010838812028 | 0.26367348927170836 | 0.4878485072785591 | 0.5154657709478961 |  | reused_k11a_baseline_completion_verified |
| 6 | 3500 | 0.6323727970 | 40.33 | 134.61793945062044 | 4974.048605948415 | 0.2811675532818953 | 0.32119347892956013 | 0.59467442846261 |  | reused_k11a_baseline_completion_verified |
