# CONFIG_AND_ENVIRONMENT_AUDIT — K11-A Task-Scale 1500x4 + C1 6000

Generated: 2026-12-29 09:31:22

- Overall environment/reward consistency: **True** (device=cpu).
- All route-B trainers and route-A evaluation worker reuse the historical K11-A environment/state/reward/expert/predictor modules read-only; the only experimental change is training task set/order (Train1500, 4 independent rounds) and independent output/config directories.
- State dim=159, action dim=10 (10 candidate MEC nodes, expert mapping preserved), 5 frozen stage14r experts and two frozen predictors preserved; K10-A reward `R_i=0.1*S_i+0.9*(1-L_i/400)` and zero-service handling unchanged.
- Predictor SHA config match: True; predictor_sha={'J1A_M': 'a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe', 'J1BC_M': '2da1286a09a91d38ff1813bcbc4dfa7f8fa9a604321575553f1aa387d8670bf6'}; pool_checkpoints={'small': '/data/citynav_mec/runs/stage14/small_r3/checkpoints/Small-R3/best.pt', 'medium': '/data/citynav_mec/runs/stage14/medium/checkpoints/Medium/best.pt', 'ts': '/data/citynav_mec/runs/stage14/ts_ext/ts/seed42/checkpoints/best.pt', 'tm': '/data/citynav_mec/runs/stage14/tm_r3/tm/seed42/checkpoints/best.pt', 'large': '/data/citynav_mec/runs/stage14/large_r4/large/seed42/checkpoints/best.pt'}.
- Env config: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/env500.json` sha `251e71b36eb063e5aecfb82addfffd106c81f569afd89f1c214dbef9616c2ac5`, d_max_ms=400.0, max_steps=200, coverage_m=500.0.
- Reward identity checks (K10Reward.components vs ref_k10a): all match.

## Sampled task old-wrapper vs new-wrapper comparison
- Checkpoint used: DQN Ep4000 `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-DQN-B64-LR1e3-6000/stage_4000.pt` (frozen eval mode).

| Sample | Task | Reward | Success | D(ms) | T | L(ms) | Term | Key fields match |
|---|---|---:|---|---:|---:|---:|---|---|
| Train1000 | cambridge_block_21:18045 | 0.6904426230 | True | 5228.080145442547 | 38 | None | success | True |
| Extra500 | cambridge_block_21:17657 | 0.5361267253 | False | 23611.33249070181 | 146 | None | out_of_bounds | True |
| Dev300 | birmingham_block_1:2503 | 0.7192602340 | True | 2370.6913576008683 | 19 | None | success | True |

All fields compared (old vs new, and two independent new runs): success, actual_episode_reward, sum_step_rewards, valid_mec_service_count, cumulative_e2e_ms, success_single_step_latency_ms, navigation_steps, termination_reason, selected_mec_counts, expert_selection_counts, history_sr_before, history_sr_after, no_feasible_mec_count, zero_service_task. Details: `audit/env_consistency_check.json`.

