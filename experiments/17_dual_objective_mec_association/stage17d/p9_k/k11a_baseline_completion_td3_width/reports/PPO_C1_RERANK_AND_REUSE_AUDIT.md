# PPO-LR5-Decay — C1 Re-ranking and Val-Seen Reuse Audit (Supplement: candidates [3500,4000,4500,5000])

- Generated: 2026-12-28 20:40:55
- Algorithm: `K11-A-PPO-LR5-Decay` (original PPO = 2-layer [256,256], linear LR 5e-4->1e-4 over Ep1-4000 then constant1e-4 to6000, 6000 episodes, no dominance mask).
- Eligible candidates only: [3500, 4000, 4500, 5000] (<=3000 and >5000 excluded).
- Existing Dev-300 results reused read-only after independent 300-task raw-journal audit; no re-evaluation needed for these four.
- **New C1 selection within four candidates: Episode 4000** — Dev-300 AvgReward **0.6948938816**, SR 48.33%, L_success 110.71343688559621 ms, C_success 4393.5677571020415 ms, SLE(aux) 0.3629324707202475.
- Previous larger-range C1 selected Ep5500 (historical only; now ineligible). Historical Val-Seen Ep5500 audit (not used in formal comparison): `{"historical_checkpoint_episode": 5500, "eligible_under_new_c1": false, "reuse_for_formal_comparison": false, "path": "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_e_lr5/val_seen/ppo_lr5_decay", "rows": 2498, "audit_pass": true, "metrics": {"n": 2498, "avg_reward": 0.6985019334389014, "sr": 0.5412329863891113, "sr_pct": 54.12329863891113, "L_success_ms": 112.80423824405446, "C_success_ms": 5710.219383226449, "sle_primary": 0.4038628932192099}}`
- Selected Ep4000 Val-Seen complete result exists already: **False**; new Val-Seen required=True. If required, scheduler runs full 2498-task val_seen for PPO Ep4000 with original feasible mask (no PPO-E dominance mask).
- Selected checkpoint path: `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/stage_4000.pt`; SHA256 `dfcef92b15e8b8353dd4d16c2440bad7c5b52d753b093e9f808a37f8a0f711c6`; canonical copy `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/selected_checkpoints/ppo/PPO-C1.pt` SHA256 `dfcef92b15e8b8353dd4d16c2440bad7c5b52d753b093e9f808a37f8a0f711c6`.

| Rank | Episode | Dev-300 AvgReward | SR% | L_success ms | C_success ms | SLE(aux) | max_node_share | norm_entropy | Selected |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 4000 | 0.6948938816 | 48.33 | 110.71343688559621 | 4393.5677571020415 | 0.3629324707202475 | 0.2765606721259173 | 0.8861281504399803 | YES |
| 2 | 3500 | 0.6901285839 | 49.33 | 113.71260472198446 | 4982.770949635676 | 0.36711234209193055 | 0.3157865937072503 | 0.7684911016878523 |  |
| 3 | 4500 | 0.6896479609 | 48.33 | 114.4630772573767 | 4710.370030869477 | 0.35885473681593616 | 0.25128792215226103 | 0.7698802577234692 |  |
| 4 | 5000 | 0.6860454013 | 47.00 | 115.22110963415999 | 5106.724260192627 | 0.3481536765618758 | 0.303530237689299 | 0.7205409864124057 |  |

- Note: `new Val-Seen required` is determined only by whether the selected Ep4000 has a verified complete 2498-task result in this experiment's independent directory; historical Ep5500 result remains preserved but excluded from formal comparison.

