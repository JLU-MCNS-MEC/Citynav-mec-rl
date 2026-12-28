# DQN — Dev-300 C1 Selection Report

- Generated: 2026-12-29 00:30:37
- Candidates: 3500,4000,4500,5000,5500,6000 (all 300 Dev-300 tasks each, fixed original order)
- Selection rule: maximize unrounded Dev-300 mean K10-A reward J_C1=(1/300)sum R_i over ONLY C1_CANDIDATES=[3500,4000,4500,5000]; tie: higher SR -> lower success single-step latency -> lower episode -> fixed historical algorithm order (PPO, DDQN, DDPG, DQN, SAC); SLE auxiliary only; exclude <=3000 and >5000; no Val-Seen feedback; supplement directive applied 2026-12-28
- **Selected checkpoint: Episode 4000**; Dev-300 AvgReward **0.6272124264**, SR 50.00%, L_success 141.16993541722172 ms, C_success 6544.959294720713 ms, SLE(aux) 0.3411838226556255
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-DQN-B64-LR1e3-6000/stage_4000.pt` SHA256 `19c72b91b22f2c95f6c5163634e620bf19e64b6846c90d0d36f8e9ca88ba794e` paramSHA `ab31bf44f57cccd35311b017fa1432b686f04ae761886d50cf91bb04bf136962`
- Selected server copy: `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/selected_checkpoints/dqn/DQN-C1.pt` SHA256 `19c72b91b22f2c95f6c5163634e620bf19e64b6846c90d0d36f8e9ca88ba794e` (match=True)
- Duplicate-result diagnostics: none (all candidate checkpoint param hashes distinct)

| Rank | Episode | AvgReward(unrounded) | SR% | L_success ms | C_success ms | SLE(aux) | max_node_share | norm_entropy | Selected |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 4000 | 0.6272124264 | 50.00 | 141.16993541722172 | 6544.959294720713 | 0.3411838226556255 | 0.5007356031946196 | 0.6986064786893826 | YES |
| 2 | 5000 | 0.6202848737 | 49.67 | 141.07675453190205 | 6245.328369809086 | 0.3390133934772661 | 0.5087640449438202 | 0.6855516175804013 |  |
| 3 | 3500 | 0.6152442128 | 45.67 | 141.76977330025022 | 5838.794699389636 | 0.31099822460065957 | 0.4729673713507432 | 0.5297758513932768 |  |
| 4 | 4500 | 0.6089199287 | 49.33 | 144.17838750427367 | 6504.400508926765 | 0.33329532320358957 | 0.5293132328308208 | 0.6506151670166305 |  |
