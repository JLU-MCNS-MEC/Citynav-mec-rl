# Standard DQN vs DDQN-D3 Implementation & Configuration Audit

- Generated: 2026-12-28 20:35:18
- Unit tests: **PASS** (9/9 passed)
- Reference DDQN-D3 checkpoint: `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDQN-B64-LR1e3-6000/stage_6000.pt`
- Reference D3 SHA256: `47fd828f90e202aea7119a09a2653ff9a135b580ad9eddeb0f024df3e5eab2e6`
- New task: `K11-A-DQN-B64-LR1e3-6000` (fresh Ep0, seed42).

## Core finding

- DDQN-D3 implementation is true Double DQN (online q selects feasible argmax, target qt evaluates): **True**.
- D3/QNet17 architecture actual hidden dims: `[256, 256, 256]`; policy keys `['q', 'qt']`; Dueling present: **False**.
- New Standard DQN uses identical 3x256 QNet/QTarget, optimizer Adam lr0.001, batch64, warmup2000, replay50000, n-step5, update_every4, target_sync200, gamma1, tau0.005, SmoothL1, grad-clip1.0, epsilon schedule and task/environment/reward.
- Only planned change: TD target uses `max_{a' feasible} Q_target(s',a')` (target network both selects and evaluates); DDQN uses online q argmax then target qt evaluation.
- No Dueling, PER, NoisyNet, n-step-return change, extra failure penalty, reward/state/action change introduced.

## Unit test summary

- **T1_construct_online_target_argmax_differ**: PASS — `{"online_feasible_argmax": 1, "target_feasible_argmax": 0, "online_q": [0.0, 5.0, 99.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "target_q": [10.0, 2.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}`
- **T2_standard_dqn_target_uses_target_max**: PASS — `{"computed": 10.300000190734863, "expected": 10.3, "formula": "r + gamma*max_{a in feasible} Q_target(s2,a)"}`
- **T3_ddqn_target_uses_online_argmax_target_eval**: PASS — `{"computed": 2.299999952316284, "expected": 2.3, "online_argmax_action": 1, "target_q_at_online_action": 2.0, "ddqn_ref_source": "updates_p9.dqn_target (historical D3)"}`
- **T4_standard_and_ddqn_use_different_targets**: PASS — `{"standard": 10.300000190734863, "ddqn": 2.299999952316284, "abs_diff": 8.000000238418579}`
- **T5_infeasible_actions_masked**: PASS — `{"infeasible_action2_online_q": 99.0, "online_argmax": 1, "target_argmax": 0, "standard_target_all_infeasible": 0.30000001192092896, "ddqn_target_all_infeasible": 0.30000001192092896}`
- **T6_terminal_no_bootstrap**: PASS — `{"standard_terminal": 0.30000001192092896, "ddqn_terminal": 0.30000001192092896, "terminal_reward": 0.3}`
- **T6b_target_network_gradient_isolation**: PASS — `{"qt_requires_grad": [true, true, true, true, true, true, true, true], "standard_target_requires_grad": false, "note": "target function wrapped in torch.no_grad; qt parameters excluded from opt (opt only q.parameters)"}`
- **T7_network_structure_and_planned_params_equal**: PASS — `{"new_q_shapes": {"net.0.weight": [256, 159], "net.0.bias": [256], "net.2.weight": [256, 256], "net.2.bias": [256], "net.4.weight": [256, 256], "net.4.bias": [256], "net.6.weight": [10, 256], "net.6.bias": [10]}, "d3_q_shapes": {"net.0.weight": [256, 159], "net.0.bias": [256], "net.2.weight": [256, 256], "net.2.bias": [256], "net.4.weight": [256, 256], "net.4.bias": [256], "net.6.weight": [10, 256], "net.6.bias": [10]}, "dueling_in_D3": false, "dueling_in_new": false, "same_linear_structure": tr`
- **T8_historical_DDQN_D3_true_double_dqn**: PASS — `{"source_file": "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9/scripts/updates_p9.py", "source_sha256": "fc305dad6277c50baf09a78726606702acfc554d11440780b09beb460b5ffc60", "double_dqn_implementation_metadata": "online q selects argmax next action; target qt evaluates selected action", "online_q_selects": true, "target_qt_evaluates": true}`

## Config diff vs DDQN-D3

| Field | DDQN-D3 actual | Standard DQN | Match |
|---|---|---|---|
| algorithm_rule | DDQN: a*=argmax_feasible Q_online(s2,a); y=r+gamma(1-d)*Q_target(s2,a*) | Standard DQN: y=r+gamma(1-d)*max_{a feasible} Q_target(s2,a) | EXPECTED_DIFF |
| hidden_dims | [256, 256, 256] | [256, 256, 256] | EQUAL |
| activation | ReLU | ReLU | EQUAL |
| state_dim | 159 | 159 | EQUAL |
| action_dim | 10 | 10 | EQUAL |
| optimizer | Adam | Adam | EQUAL |
| fixed_lr | 0.001 | 0.001 | EQUAL |
| lr_schedule | disabled_fixed_0.001_all_episodes | fixed_0.001_all_episodes | EQUAL |
| batch_size | 64 | 64 | EQUAL |
| episodes | 6000 | 6000 | EQUAL |
| start_episode | 0 | 0 | EQUAL |
| seed | 42 | 42 | EQUAL |
| warmup | 2000 | 2000 | EQUAL |
| replay_cap | 50000 | 50000 | EQUAL |
| gamma | 1.0 | 1.0 | EQUAL |
| tau | 0.005 | 0.005 | EQUAL |
| target_sync_steps | 200 | 200 | EQUAL |
| update_every | 4 | 4 | EQUAL |
| n_step_replay | K10NStep(5, replay) (dqn path) | K10NStep(5, replay) (same dqn path) | EQUAL |
| epsilon_schedule | linear 1.0->0.05 over 4000; constant 0.05 after | linear 1.0->0.05 over 4000; constant 0.05 after | EQUAL |
| loss | SmoothL1 (same dqn_update_p9) | SmoothL1 (standard target only) | EQUAL |
| grad_clip_norm | 1.0 | 1.0 | EQUAL |
| dueling | false | false | EQUAL |
| PER | false | false | EQUAL |
| NoisyNet | false | false | EQUAL |
| reward | K10-A R=0.1*S+0.9*(1-L/400) unchanged | K10-A unchanged | EQUAL |
| task_sampling_order | K11-A train1000 tasks + round_orders (same files/SHA) | same files/SHA | EQUAL |
| environment_experts_predictors | K11-A stage14r frozen | same | EQUAL |

- Full machine-readable diff: `DQN_DDQN_CONFIG_DIFF.csv`; unit test details: `DQN_DDQN_TARGET_UNIT_TEST.json`.

