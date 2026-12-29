# DDQN-D3-B128 — Dev-300 C1 Selection Report (B128 Closed-Loop Supplement)

- Generated: 2026-12-29 19:37:08
- Candidates: 3500,4000,4500,5000,5500,6000 (all 300 Dev-300 tasks each, fixed original order; new B128 checkpoints only)
- Selection rule: maximize unrounded mean K10-A reward over fixed 300 Dev-300 tasks; tie: higher SR -> lower successful single-step latency -> lower episode
- **Selected checkpoint: Episode 4000**; Dev-300 AvgReward 0.6528206817, SR 46.67%, L_success 127.92987040383952 ms, C_success 5045.890523796915 ms, SLE(aux) 0.33234030274263515
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DDQN-D3-B128/stage_4000.pt` SHA256 `2f6b51765b6a11011d509eac0491c171fa8936cd8d12084b1b9854a7b8a33e8a`

| Rank | Episode | Dev-300 AvgReward(unrounded) | SR% | L_success ms | C_success ms | SLE(aux) | max_node_share | norm_entropy | Audit | Selected |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 4000 | 0.6528206817 | 46.67 | 127.92987040383952 | 5045.890523796915 | 0.33234030274263515 | 0.26862071045172187 | 0.8307333555639349 | PASS | YES |
| 2 | 5500 | 0.6509431448 | 48.00 | 129.38666953718317 | 5609.765325034968 | 0.34026239689984217 | 0.23240509082997934 | 0.8706842538355329 | PASS |  |
| 3 | 6000 | 0.6331980469 | 53.00 | 139.85695572520376 | 5860.413283778079 | 0.36322058029769455 | 0.20447321954090641 | 0.8978580076308855 | PASS |  |
| 4 | 5000 | 0.6316477657 | 48.00 | 138.174628301104 | 5344.767977380614 | 0.33077140143480765 | 0.40481956890288207 | 0.718910932418633 | PASS |  |
| 5 | 4500 | 0.6157705692 | 45.00 | 141.01538551271713 | 5130.423677410105 | 0.30722192216837396 | 0.351483512852706 | 0.8150669624837403 | PASS |  |
| 6 | 3500 | 0.5867423158 | 48.33 | 150.65634339340332 | 6102.854069916867 | 0.31949455989300724 | 0.6497060868465963 | 0.5753298408398998 | PASS |  |
