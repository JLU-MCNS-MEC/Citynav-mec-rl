# DQN — Dev-300 C1 Selection Report (Six Candidates 3500–6000)

- Generated: 2026-12-29 09:50:43
- Candidates: 3500,4000,4500,5000,5500,6000; each 300 Dev-300 tasks, fixed original task order.
- Selection rule: maximize unrounded Dev-300 mean K10-A reward J_C1=(1/300)sum R_i over C1_CANDIDATES=[3500,4000,4500,5000,5500,6000]; tie: higher SR -> lower success single-step latency -> lower episode -> fixed algorithm order (PPO,SAC,TD3,DDQN,DDPG,DQN); SLE auxiliary only; exclude <=3000 and >6000; no Val-Seen feedback
- **Selected: Episode 6000**; Dev AvgReward **0.6418672780**; SR 52.33%; L_success 130.16742396490253 ms; C_success 6060.023355095909 ms; SLE(aux) 0.37006119161466056
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-DQN-B64-LR1e3-6000/stage_6000.pt` SHA `0cfd17f98f087ec7eec17008c73e5d2463b0d834d388dd4dc184f1d04f5cacb0`; server selected copy `/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000/selected_checkpoints/dqn/DQN-C1.pt` SHA `0cfd17f98f087ec7eec17008c73e5d2463b0d834d388dd4dc184f1d04f5cacb0`.
- Resolved sources: Ep3500=reused_k11a_baseline_completion_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/dev300/dqn/ep3500), Ep4000=reused_k11a_baseline_completion_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/dev300/dqn/ep4000), Ep4500=reused_k11a_baseline_completion_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/dev300/dqn/ep4500), Ep5000=reused_k11a_baseline_completion_verified(/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/dev300/dqn/ep5000), Ep5500=new_route_a_eval_20261229(/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000/dev300/dqn/ep5500), Ep6000=new_route_a_eval_20261229(/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000/dev300/dqn/ep6000)

| Rank | Ep | AvgReward | SR% | L ms | C ms | SLE(aux) | maxshare | entropy | Selected | Source |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 6000 | 0.6418672780 | 52.33 | 130.16742396490253 | 6060.023355095909 | 0.37006119161466056 | 0.6577395577395577 | 0.5417591248601994 | YES | new_route_a_eval_20261229 |
| 2 | 5500 | 0.6341293535 | 47.67 | 134.628238329858 | 6087.719924539797 | 0.332277881057894 | 0.5349509803921568 | 0.7110500897567607 |  | new_route_a_eval_20261229 |
| 3 | 4000 | 0.6272124264 | 50.00 | 141.16993541722172 | 6544.959294720713 | 0.3411838226556255 | 0.5007356031946196 | 0.6986064786893826 |  | reused_k11a_baseline_completion_verified |
| 4 | 5000 | 0.6202848737 | 49.67 | 141.07675453190205 | 6245.328369809086 | 0.3390133934772661 | 0.5087640449438202 | 0.6855516175804013 |  | reused_k11a_baseline_completion_verified |
| 5 | 3500 | 0.6152442128 | 45.67 | 141.76977330025022 | 5838.794699389636 | 0.31099822460065957 | 0.4729673713507432 | 0.5297758513932768 |  | reused_k11a_baseline_completion_verified |
| 6 | 4500 | 0.6089199287 | 49.33 | 144.17838750427367 | 6504.400508926765 | 0.33329532320358957 | 0.5293132328308208 | 0.6506151670166305 |  | reused_k11a_baseline_completion_verified |
