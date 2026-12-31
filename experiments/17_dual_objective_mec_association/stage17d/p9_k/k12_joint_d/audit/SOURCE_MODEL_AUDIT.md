# SOURCE_MODEL_AUDIT — K12-Joint-D fixed 2×256 models

- Generated: 2026-12-31 10:22:00 (Beijing)
- Scope: audit only; no retraining, no continuation, no weight modification; 18 candidate checkpoints Ep3500/4000/4500/5000/5500/6000 for PPO/DDPG/TD3.

## 1. Fixed sources (read from actual training artifacts)

| Algorithm | Required source | Selected source run | Hidden dims | State | Action space | Episode candidates |
|---|---|---|---:|---:|---|---|
| PPO-2x256 | K12-Joint-B PPO-Continue6000 (K12-A Ep1–4000 + K12-B continuation Ep4001–6000) | `/data/citynav_mec/runs/p9_k/k12_joint_a/runs/K12-Joint-A-PPO-LR5-Decay` (Ep3500,4000) + `/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-PPO-Continue6000` (Ep4500–6000) | [256,256] | 159 | joint_3var (10 MEC + P + B) | 3500,4000,4500,5000,5500,6000 |
| DDPG-2x256 | K12-Joint-C DDPG-2x256 fresh Ep0→6000 | `/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-DDPG-2x256` | [256,256] | 159 | joint_3var | 3500,4000,4500,5000,5500,6000 |
| TD3-2x256 | K12-Joint-C TD3-2x256 fresh Ep0→6000 | `/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-TD3-2x256` | [256,256] | 159 | joint_3var | 3500,4000,4500,5000,5500,6000 |

Explicitly excluded: K12-Joint-C PPO-3x256; original 3-layer DDPG/TD3; Ep≤3000; other PPO/DDPG/TD3 experiments; any retrained replacement.

## 2. Cross-verification evidence

- K12-A effective config: hidden_dims=[256, 256], state_dim=159, action_space=joint_3var, action_dim=None, reward=K10-A, seed=42.
- K12-B PPO effective config: hidden_dims=[256, 256], route=B, start/end=4000/6000, hidden unchanged in continuation; `resume_origin.json` exists=True; source_checkpoint=`/data/citynav_mec/runs/p9_k/k12_joint_a/runs/K12-Joint-A-PPO-LR5-Decay/last.pt`; source_checkpoint_sha256=`2b6ef4f863796ee165d778f7b04f3db6372d2a7a43c5c3f9154d36812b0b8534`; source_history_sha256=`f6d0a95d9056dab35cf66c1283d5940d256ae7b019615a7713636612a8abb4cd`; complete_state_loaded=['policy', 'optimizers', 'counters', 'hist_sr', 'rng_state', 'ppo_buf'].
- K12-B PPO history Ep1–4000 prefix byte-identical to K12-A history: **True** (21246270 bytes compared); K12-B history rows=6000; K12-A history rows=4000.
- K12-B `ROUTE_B_RESUME_CHECKPOINT_AUDIT.json` all_pass=True (source checkpoint A `last.pt` Ep4000 SHA 2b6ef4f8…; A `stage_4000.pt` exists SHA 82c3bbcb…). Independent check: policy state_dict of A `stage_4000.pt` is identical to A `last.pt` policy weights (all tensors equal: True; both episode=4000, global_step=270108, updates=131). K12-D PPO Ep3500/Ep4000 candidates use K12-Joint-A stage_3500.pt / stage_4000.pt (same original chain; B continued from its Ep4000 policy); K12-B Ep4500–6000 candidates use K12-Joint-B stage_4500..6000.pt.
- K12-C DDPG effective config: hidden_dims=[256, 256], route=C, start/end=0/6000, seed=42.
- K12-C TD3 effective config: hidden_dims=[256, 256], route=C, start/end=0/6000, seed=42.
- run_manifest.json: K12-A present (`training/run_manifest.json`, config_sha256=b7b213ac58acbff8b277b07da649e2463bdac73f565ee3a06a064c81715f3f68, tasks_sha256=651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af, mapping_sha256=b514e4ed7f2a091d524e1fef008b789e7c50f68aff73d81147e77f5cddabd642); K12-B present (`training/run_manifest.json`, config_sha256=f2ac177d1bfc7b829acadba04a397f5012c487bfe2877c898c3c386f8a30e251, tasks_sha256=651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af, mapping_sha256=b514e4ed7f2a091d524e1fef008b789e7c50f68aff73d81147e77f5cddabd642); K12-C `training/run_manifest.json` is NOT present in the historical K12-C tree (actual artifacts used instead: effective_config.json, fresh_origin.json, history.jsonl, final_status/checkpoint_manifest.csv/json, audit/route_c_validation_results.json, K12_JOINT_C_FINAL_REPORT.md). Recorded honestly, not fabricated.
- Checkpoint manifests: K12-A `final_status/checkpoint_manifest.csv` (rows=54), K12-B `final_status/checkpoint_manifest.csv` (rows=42), K12-C `final_status/checkpoint_manifest.csv` (rows=54); recorded SHA256 matched for all 18 candidates: **True**.
- Actual checkpoint state_dict strict load (strict=True; all policy networks loaded): **18/18 PASS**; errors=[].
- Actual hidden dims from weights: all PPO ac body=[256, 256]; DDPG pi/pit/q/qt=[256,256]; TD3 pi/pit/q1/q2/q1t/q2t=[256,256]; state_dim=159 in all checkpoints; joint action metadata `joint_3var/hybrid_10x2cont` in all.

## 3. Code-path citations (read-only, exact evaluation path)

- Training network: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/scripts/j_nets.py` — `JointActorCritic` (PPO shared trunk stochastic=True with_value=True; DDPG/TD3 deterministic stochastic=False), `JointCritic` (input state159 + action12 =171).
- Joint action/physics: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/scripts/j_action.py` — `P_MIN_W=0.05`, `P_MAX_W=0.20`, `B_MIN_HZ=2e6`, `B_MAX_HZ=10e6`, `N_MEC=10`, `JointPhysics.node_bounds`, `continuous_to_physical`.
- Joint environment/state: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/scripts/j_env.py` — `JointEnv.step_joint` (actual selected P/B applied through cfg override), `make_joint_env`, `build_state_joint`, `make_reward` (K11-A 159-d state, K10-A reward).
- Deterministic action execution reused unchanged: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/scripts/j_train.py` — `execute_action_continuous(..., explore=False)`; PPO uses masked softmax argmax + tanh(mu); DDPG/TD3 deterministic actor raw tanh output; conditional feasible bounds; no epsilon/no noise/no target noise when explore=False.
- Closed-loop loop protocol reference: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts/k11_eval_worker.py` — `eval_one_task_drl` (per-episode reward/history begin/end, env.start/clear_cache/perceive/prepare, build_state per step, deterministic act, reward.step accumulate, terminal identity checks); adapted in K12-D worker to `step_joint` and full energy/resource step records.
- K10-A reward: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts/k10_common.py`? actual `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts/k10_common.py` — `K10Reward` / `ref_k10a`; `k11_common.make_k11_reward` creates exact K10-A (alpha0.1,beta0.9,lambda_hist0,d_ref400, window100, prior20).
- Environment base: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/src/env17.py` (`EpisodeEnv17.start/step/candidate_table`) and `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/src/energy17.py` (`e_coll_j`, `e_motion_j`, `step_energy_j`).

## 4. Per-candidate inventory summary

| Algorithm | Episode | Source | SHA256 (head) | Size bytes | Hidden | Strict load | History rows/last | Manifest SHA match |
|---|---:|---|---|---:|---|---|---|---|
| PPO-2x256 | 3500 | K12-Joint-A | `46f0f34445fb087e…` | 4006775 | [256, 256] | PASS(strict=True) | 4000/4000 | True |
| PPO-2x256 | 4000 | K12-Joint-A | `82c3bbcb911e8775…` | 5207799 | [256, 256] | PASS(strict=True) | 4000/4000 | True |
| PPO-2x256 | 4500 | K12-Joint-B | `0b2f546822a18e96…` | 3091831 | [256, 256] | PASS(strict=True) | 6000/6000 | True |
| PPO-2x256 | 5000 | K12-Joint-B | `aed06c6c4e7f81fc…` | 5292855 | [256, 256] | PASS(strict=True) | 6000/6000 | True |
| PPO-2x256 | 5500 | K12-Joint-B | `ff910e7420f03d91…` | 2244023 | [256, 256] | PASS(strict=True) | 6000/6000 | True |
| PPO-2x256 | 6000 | K12-Joint-B | `843b2eb5398a9c44…` | 5589495 | [256, 256] | PASS(strict=True) | 6000/6000 | True |
| DDPG-2x256 | 3500 | K12-Joint-C | `31e770a31271c09c…` | 107016201 | [256, 256] | PASS(strict=True) | 6000/6000 | True |
| DDPG-2x256 | 4000 | K12-Joint-C | `c136101bd029832f…` | 106975881 | [256, 256] | PASS(strict=True) | 6000/6000 | True |
| DDPG-2x256 | 4500 | K12-Joint-C | `eb23b4aeb5438dfe…` | 106951689 | [256, 256] | PASS(strict=True) | 6000/6000 | True |
| DDPG-2x256 | 5000 | K12-Joint-C | `776ada3518e9daad…` | 106921737 | [256, 256] | PASS(strict=True) | 6000/6000 | True |
| DDPG-2x256 | 5500 | K12-Joint-C | `d746db3de381a117…` | 106959241 | [256, 256] | PASS(strict=True) | 6000/6000 | True |
| DDPG-2x256 | 6000 | K12-Joint-C | `13de1a4def1e82ca…` | 106941641 | [256, 256] | PASS(strict=True) | 6000/6000 | True |
| TD3-2x256 | 3500 | K12-Joint-C | `19078411a2298422…` | 108808603 | [256, 256] | PASS(strict=True) | 6000/6000 | True |
| TD3-2x256 | 4000 | K12-Joint-C | `12626274f0bd8fe8…` | 108757659 | [256, 256] | PASS(strict=True) | 6000/6000 | True |
| TD3-2x256 | 4500 | K12-Joint-C | `f61c5674fa5b8260…` | 108701531 | [256, 256] | PASS(strict=True) | 6000/6000 | True |
| TD3-2x256 | 5000 | K12-Joint-C | `da53cb7f8849438c…` | 108747739 | [256, 256] | PASS(strict=True) | 6000/6000 | True |
| TD3-2x256 | 5500 | K12-Joint-C | `c3a62843b7ff715d…` | 108768091 | [256, 256] | PASS(strict=True) | 6000/6000 | True |
| TD3-2x256 | 6000 | K12-Joint-C | `0fc002b1eb559f81…` | 108735387 | [256, 256] | PASS(strict=True) | 6000/6000 | True |

- Full inventory: `audit/checkpoint_inventory.csv` / `.json` (13 columns requested + verification details).
- Note: checkpoint `seed` field inside checkpoint payload is None for historical schema, but every checkpoint's `config.seed = 42` (verified per candidate); training seed recorded as 42 from actual configs.
