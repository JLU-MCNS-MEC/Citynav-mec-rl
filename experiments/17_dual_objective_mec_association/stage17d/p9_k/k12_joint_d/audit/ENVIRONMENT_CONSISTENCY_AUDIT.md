# ENVIRONMENT_CONSISTENCY_AUDIT — K12-Joint-D

- Generated: 2026-12-31 10:22:00 (Beijing)
- Actual training/eval config: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/env500.json` SHA256 `251e71b36eb063e5aecfb82addfffd106c81f569afd89f1c214dbef9616c2ac5` (loaded by `j_env.make_joint_env` via `train17c.load_config`).
- Environment required values match actual: **True**

| Key | Expected | Actual | Match |
|---|---:|---:|---|
| battery_capacity_wh | 100.0 | 100.0 | True |
| initial_energy_j | 360000.0 | 360000.0 | True |
| task_energy_budget_j | 360000.0 | 360000.0 | True |
| max_steps | 200 | 200 | True |
| d_max_ms | 400.0 | 400.0 | True |
| enforce_energy | True | True | True |
| enforce_deadline | True | True | True |
| enforce_coverage | True | True | True |

- Other actual values: state_dim=159; 10 MEC; P∈[0.05,0.20]W; B∈[2,10]MHz; coverage=500m; P_hover=P0+Pi=79.86+88.63=168.49W; p_enc=15W; p_tx=config p_tx_w override per selected action; p_rx=0; include_downlink=False; battery_safety_margin=0.
- Exact joint action semantics and environment path verified in K12-D worker (`scripts/d_eval_worker.py`): each decision uses `env.prepare`, `execute_action_continuous(..., explore=False)`, `env.step_joint(mec,P,B,action_meta)`, then rebuilds 159-d state; P and B are applied via `self.cfg.with_overrides(p_tx_w=P_w, bandwidth_hz=B_hz)` inside original `EpisodeEnv17.step`; no fixed 0.1W/5MHz evaluation env used.
- No fixed-resource closed-loop; no resource penalty/budget/cap; no SEML/manual correction; no postprocessing of policy output.
- Smoke validation: PPO/DDPG/TD3 2 tasks each in `audit/smoke/`; P/B actually vary and mapping/physics/energy identities pass (details in ACTION_MAPPING_AUDIT.json / ENERGY_ACCOUNTING_AUDIT.json).
- Actual code citations: `src/env17.py` EpisodeEnv17.start/step/candidate_table/_record; `p9_k/scripts/k_common.py` K2Env; `k12_joint_c/scripts/j_env.py` JointEnv.step_joint/build_state_joint/make_joint_env; `k12_joint_c/scripts/j_action.py` JointPhysics; `k10_additive_single_step_latency/scripts/k10_common.py` K10Reward; `k11_expert_quality_prior/scripts/k11_common.py` build_state_k11/make_k11_reward/load_pool_k11.

## Smoke check summary (real worker, 2 tasks each, server dirs smoke_test_*)

| Algo | tasks | service steps | P range (W) | B range (MHz) | oob | nonfinite | energy identity err (J) | reward identity err | pass |
|---|---:|---:|---|---|---:|---:|---:|---:|---|
| ppo | 2 | 315 | 0.1067–0.1764 | 8.587–9.538 | 0 | 0 | 1.57e-09 | 1.11e-16 | True |
| ddpg | 2 | 123 | 0.2000–0.2000 | 10.000–10.000 | 0 | 0 | 8.15e-10 | 1.11e-16 | True |
| td3 | 2 | 165 | 0.0504–0.2000 | 2.553–10.000 | 0 | 0 | 1.05e-09 | 1.11e-16 | True |
