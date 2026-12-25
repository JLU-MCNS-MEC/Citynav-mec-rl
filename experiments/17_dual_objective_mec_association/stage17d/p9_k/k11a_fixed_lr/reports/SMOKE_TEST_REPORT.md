# K11-A-FixedLR Smoke Test 报告

- 时间：2026-12-25 15:27:38
- 结果：16/16 PASS；all_passed=True

| test | result | detail |
|---|---|---|
| config_original_consistency | PASS | all common original config params equal across ddpg/td3/sac and unspecified changes |
| isolation_paths | PASS | server root=/data/citynav_mec/runs/p9_k/k11a_fixed_lr; experiment root=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_fixed_lr |
| ddpg_config_state_action_dims | PASS | state_dim=159 action_dim=10 batch=128 replay_cap=50000 |
| ddpg_initial_lr_1e-4 | PASS | {'actor_lr': 0.0001, 'critic_lr': 0.0001, 'alpha_lr': None} |
| ddpg_simulated_episodes_lr_fixed | PASS | [{'episode': 1, 'actor_lr': 0.0001, 'critic_lr': 0.0001, 'alpha_lr': None, 'ok': True}, {'episode': 1000, 'actor_lr': 0.0001, 'critic_lr': 0.0001, 'alpha_lr': None, 'ok': True}, {'episode': 2000, 'actor_lr': 0.0001, 'critic_lr': 0.0001, 'alpha_lr': None, 'ok': True}, {'episode': 4000, 'actor_lr': 0. |
| td3_config_state_action_dims | PASS | state_dim=159 action_dim=10 batch=128 replay_cap=50000 |
| td3_initial_lr_1e-4 | PASS | {'actor_lr': 0.0001, 'critic_lr': 0.0001, 'alpha_lr': None} |
| td3_simulated_episodes_lr_fixed | PASS | [{'episode': 1, 'actor_lr': 0.0001, 'critic_lr': 0.0001, 'alpha_lr': None, 'ok': True}, {'episode': 1000, 'actor_lr': 0.0001, 'critic_lr': 0.0001, 'alpha_lr': None, 'ok': True}, {'episode': 2000, 'actor_lr': 0.0001, 'critic_lr': 0.0001, 'alpha_lr': None, 'ok': True}, {'episode': 4000, 'actor_lr': 0. |
| sac_config_state_action_dims | PASS | state_dim=159 action_dim=10 batch=128 replay_cap=50000 |
| sac_initial_lr_1e-4 | PASS | {'actor_lr': 0.0001, 'critic_lr': 0.0001, 'alpha_lr': 0.0003} |
| sac_alpha_lr_3e-4 | PASS | alpha_lr=0.0003 |
| sac_simulated_episodes_lr_fixed | PASS | [{'episode': 1, 'actor_lr': 0.0001, 'critic_lr': 0.0001, 'alpha_lr': 0.0003, 'ok': True}, {'episode': 1000, 'actor_lr': 0.0001, 'critic_lr': 0.0001, 'alpha_lr': 0.0003, 'ok': True}, {'episode': 2000, 'actor_lr': 0.0001, 'critic_lr': 0.0001, 'alpha_lr': 0.0003, 'ok': True}, {'episode': 4000, 'actor_l |
| network_output_action_dim_10 | PASS | logits=(2, 10) q=(2, 10) |
| reward_formula_k10a_unchanged | PASS | [{'case': 'success', 'D': 800.0, 'T': 4, 'success': True, 'reward': 0.55, 'formula': '0.1*S+0.9*(1-L/400), T>0; T=0 -> 0', 'ok': True}, {'case': 'success_fast', 'D': 400.0, 'T': 4, 'success': True, 'reward': 0.775, 'formula': '0.1*S+0.9*(1-L/400), T>0; T=0 -> 0', 'ok': True}, {'case': 'failure_servi |
| replay_and_network_updates | PASS | {'ddpg': {'keys': ['loss_q', 'grad_q', 'loss_pi', 'grad_pi', 'actor_logits_std', 'actor_max_prob', 'actor_entropy', 'q_action_std', 'q_action_range', 'actor_param_delta'], 'finite': True, 'lr_ok': True}, 'td3': {'keys': ['loss_q', 'grad_q', 'critic_updates', 'actor_updates', 'target_updates'], 'fini |
| checkpoint_save_load_resume | PASS | {'ddpg': {'fixed_lr_flag': True, 'experiment': 'K11-A-FixedLR', 'lr_after_resume_ok': True, 'episode': 1}, 'td3': {'fixed_lr_flag': True, 'experiment': 'K11-A-FixedLR', 'lr_after_resume_ok': True, 'episode': 1}, 'sac': {'fixed_lr_flag': True, 'experiment': 'K11-A-FixedLR', 'lr_after_resume_ok': True |
