# Standard-DQN-B128 — Dev-300 C1 Selection Report (B128 Closed-Loop Supplement)

- Generated: 2026-12-29 19:55:54
- Candidates: 3500,4000,4500,5000,5500,6000 (all 300 Dev-300 tasks each, fixed original order; new B128 checkpoints only)
- Selection rule: maximize unrounded mean K10-A reward over fixed 300 Dev-300 tasks; tie: higher SR -> lower successful single-step latency -> lower episode
- **Selected checkpoint: Episode 6000**; Dev-300 AvgReward 0.6753470033, SR 52.00%, L_success 116.75157202006129 ms, C_success 4986.07044449737 ms, SLE(aux) 0.38340066073652834
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DQN-B128/stage_6000.pt` SHA256 `6dbb7958621496ed6a22f392f582050b83486880e8bb6c522cab2b90766cc2cd`

| Rank | Episode | Dev-300 AvgReward(unrounded) | SR% | L_success ms | C_success ms | SLE(aux) | max_node_share | norm_entropy | Audit | Selected |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 6000 | 0.6753470033 | 52.00 | 116.75157202006129 | 4986.07044449737 | 0.38340066073652834 | 0.29518658734451053 | 0.7931490748414307 | PASS | YES |
| 2 | 5500 | 0.6432406018 | 49.67 | 130.04356335602964 | 6059.300243136853 | 0.35134298461630353 | 0.2425592225146791 | 0.8887590601629934 | PASS |  |
| 3 | 5000 | 0.6196961701 | 48.67 | 140.97075448291181 | 6218.736124498732 | 0.3323036905078782 | 0.25686012302754746 | 0.8575534953630769 | PASS |  |
| 4 | 4500 | 0.5885667878 | 56.00 | 159.1857053618363 | 7167.397742410601 | 0.3594260112440863 | 0.4914708212305255 | 0.7267831670538818 | PASS |  |
| 5 | 3500 | 0.5849769001 | 55.00 | 159.59309952236322 | 7040.776104174673 | 0.35250353934107553 | 0.5778666947457092 | 0.6285867910419364 | PASS |  |
| 6 | 4000 | 0.5795443181 | 46.00 | 164.4350807024632 | 6555.716970544904 | 0.2898096914729506 | 0.41578816817561703 | 0.75475452622819 | PASS |  |
