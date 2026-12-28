# SAC — Dev-300 C1 Selection Report

- Generated: 2026-12-28 23:42:03
- Candidates: 3500,4000,4500,5000,5500,6000 (all 300 Dev-300 tasks each, fixed original order)
- Selection rule: maximize unrounded Dev-300 mean K10-A reward J_C1=(1/300)sum R_i over ONLY C1_CANDIDATES=[3500,4000,4500,5000]; tie: higher SR -> lower success single-step latency -> lower episode -> fixed historical algorithm order (PPO, DDQN, DDPG, DQN, SAC); SLE auxiliary only; exclude <=3000 and >5000; no Val-Seen feedback; supplement directive applied 2026-12-28
- **Selected checkpoint: Episode 4000**; Dev-300 AvgReward **0.6982236842**, SR 40.33%, L_success 102.21218345703785 ms, C_success 3705.397573738104 ms, SLE(aux) 0.31057577684607146
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-SAC-S3-Eta03-AlphaMax003/stage_4000.pt` SHA256 `d69959e53ec0459ccc5417e828461649e2ee258d590d43179cc90be3ecff43d1` paramSHA `6856f7a052ae8eae1bd0ea5dfa6a86d86b47c52f9ae0a01e780151b651b9252d`
- Selected server copy: `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/selected_checkpoints/sac/SAC-C1.pt` SHA256 `d69959e53ec0459ccc5417e828461649e2ee258d590d43179cc90be3ecff43d1` (match=True)
- Duplicate-result diagnostics: none (all candidate checkpoint param hashes distinct)

| Rank | Episode | AvgReward(unrounded) | SR% | L_success ms | C_success ms | SLE(aux) | max_node_share | norm_entropy | Selected |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 4000 | 0.6982236842 | 40.33 | 102.21218345703785 | 3705.397573738104 | 0.31057577684607146 | 0.21916027557519824 | 0.8485948690418104 | YES |
| 2 | 3500 | 0.6947849626 | 41.67 | 105.41492611909003 | 3905.183421340555 | 0.3178401734300198 | 0.2460590334090172 | 0.8161546922148737 |  |
| 3 | 5000 | 0.6933877666 | 42.00 | 107.76967564280599 | 4061.8029783378006 | 0.31815765651754835 | 0.28771713855833675 | 0.8115735637684112 |  |
| 4 | 4500 | 0.6919292925 | 40.67 | 107.71098507157724 | 3998.0466105900446 | 0.30811111532617347 | 0.220863309352518 | 0.8611176542742599 |  |
