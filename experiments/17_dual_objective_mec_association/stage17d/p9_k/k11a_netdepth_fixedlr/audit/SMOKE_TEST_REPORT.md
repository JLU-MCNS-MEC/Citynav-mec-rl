# K11-A-NetDepth-FixedLR Smoke Test Report

- Time: 2026-12-26 09:49:55
- Tests: 44/44 passed; all_passed=True
- Elapsed: 357.8s

| Test | Pass | Detail |
|---|---|---|
| ddqn_three_hidden_256 | True | lin_counts=[4, 4] relu_counts=[3, 3] dims=True |
| ddqn_relu_only | True | relu_counts=[3, 3] forbidden=False |
| ddqn_io_dims | True | shape=(4, 10) |
| ddqn_target_match | True | target state_dict equals online |
| ddqn_init_lr_1e-4 | True | {'opt': [0.0001]} |
| ddqn_adam_no_scheduler | True | ['opt'] |
| ddqn_simulated_lr_constant_1e-4 | True | {1: (0.0001, 0.0001, None), 1000: (0.0001, 0.0001, None), 2000: (0.0001, 0.0001, None), 3000: (0.0001, 0.0001, None), 4000: (0.0001, 0.0001, None)} |
| ddqn_qnet_params_175114 | True | {'q': 175114, 'qt': 175114} |
| ddpg_three_hidden_256 | True | lin_counts=[4, 4, 5, 5] relu_counts=[3, 3, 3, 3] dims=True |
| ddpg_relu_only | True | relu_counts=[3, 3, 3, 3] forbidden=False |
| ddpg_io_dims | True | shape=(4, 10) |
| ddpg_target_match | True | target state_dict equals online |
| ddpg_init_lr_1e-4 | True | {'opt_q': [0.0001], 'opt_pi': [0.0001]} |
| ddpg_adam_no_scheduler | True | ['opt_q', 'opt_pi'] |
| ddpg_simulated_lr_constant_1e-4 | True | {1: (0.0001, 0.0001, None), 1000: (0.0001, 0.0001, None), 2000: (0.0001, 0.0001, None), 3000: (0.0001, 0.0001, None), 4000: (0.0001, 0.0001, None)} |
| ddpg_actor_params_175371 | True | {'q': 175114, 'qt': 175114, 'pi': 175371, 'pit': 175371} |
| td3_three_hidden_256 | True | lin_counts=[4, 4, 4, 4, 5, 5] relu_counts=[3, 3, 3, 3, 3, 3] dims=True |
| td3_relu_only | True | relu_counts=[3, 3, 3, 3, 3, 3] forbidden=False |
| td3_io_dims | True | shape=(4, 10) |
| td3_target_match | True | target state_dict equals online |
| td3_init_lr_1e-4 | True | {'opt_q': [0.0001], 'opt_pi': [0.0001]} |
| td3_adam_no_scheduler | True | ['opt_q', 'opt_pi'] |
| td3_simulated_lr_constant_1e-4 | True | {1: (0.0001, 0.0001, None), 1000: (0.0001, 0.0001, None), 2000: (0.0001, 0.0001, None), 3000: (0.0001, 0.0001, None), 4000: (0.0001, 0.0001, None)} |
| td3_actor_params_175371 | True | {'q1': 175114, 'q2': 175114, 'q1t': 175114, 'q2t': 175114, 'pi': 175371, 'pit': 175371} |
| sac_three_hidden_256 | True | lin_counts=[4, 4, 4, 4, 5] relu_counts=[3, 3, 3, 3, 3] dims=True |
| sac_relu_only | True | relu_counts=[3, 3, 3, 3, 3] forbidden=False |
| sac_io_dims | True | shape=(4, 10) |
| sac_target_match | True | target state_dict equals online |
| sac_init_lr_1e-4 | True | {'opt_q': [0.0001], 'opt_pi': [0.0001], 'opt_alpha': [0.0001]} |
| sac_adam_no_scheduler | True | ['opt_q', 'opt_pi', 'opt_alpha'] |
| sac_simulated_lr_constant_1e-4 | True | {1: (0.0001, 0.0001, 0.0001), 1000: (0.0001, 0.0001, 0.0001), 2000: (0.0001, 0.0001, 0.0001), 3000: (0.0001, 0.0001, 0.0001), 4000: (0.0001, 0.0001, 0.0001)} |
| sac_actor_params_175371 | True | {'q1': 175114, 'q2': 175114, 'q1t': 175114, 'q2t': 175114, 'ac': 175371} |
| ddqn_double_target_formula | True | online_argmax=[7, 7, 7, 0, 0, 0, 0, 7] |
| ddqn_hard_update_before_200 | True | {'loss_q': 0.004339843988418579, 'grad_q': 0.08078719675540924, 'critic_updates': 1, 'target_updates': 0, 'mean_q': 0.0433514304459095, 'mean_target_q': 0.040688201785087585, 'td_error': 0.07860241830348969, 'q_action_range': 0.173389717936 |
| ddqn_hard_update_at_200 | True | cu=200 |
| ddpg_update_and_actor_change | True | {'loss_q': 0.005096753127872944, 'loss_pi': -0.013425011187791824, 'grad_q': 0.08992449178261605, 'grad_pi': 0.02361448334597144} |
| td3_policy_delay_2 | True | r1={'loss_q': 0.007416454143822193, 'grad_q': 0.10591789788307071, 'critic_updates': 1, 'actor_updates': 0, 'target_updates': 0} r2={'loss_q': 0.007984769530594349, 'grad_q': 0.11257043131823172, 'loss_pi': 0.0289592444896698, 'grad_pi': 0. |
| sac_auto_alpha_update_lr_1e-4 | True | alpha0=0.00030000010156072676 alpha1=0.0002999700664076954 alpha_lr=[0.0001] entropy=2.3014779090881348 target=1.1512926816940308 |
| epsilon_schedule_unchanged | True | {1: 1.0, 1000: 0.7626781695423857, 2000: 0.5251187796949237, 3000: 0.287559389847462, 4000: 0.050000000000000044, 5000: 0.05} |
| checkpoint_save_load_and_mismatch_reject | True | same=True bad_rejected=True |
| actual_smoke_ddqn | True | {"rc": 0, "n_rows": 1, "episode": 1, "hidden_dims": [256, 256, 256], "lr": 0.0001, "critic_lr": 0.0001, "alpha_lr": null, "lr_check_ok": true, "epsilon": 1.0, "sac_alpha": null, "reward": 0.47903693639074096, "success": false, "rew_id_err": |
| actual_smoke_ddpg | True | {"rc": 0, "n_rows": 1, "episode": 1, "hidden_dims": [256, 256, 256], "lr": 0.0001, "critic_lr": 0.0001, "alpha_lr": null, "lr_check_ok": true, "epsilon": 1.0, "sac_alpha": null, "reward": 0.47903693639074096, "success": false, "rew_id_err": |
| actual_smoke_td3 | True | {"rc": 0, "n_rows": 1, "episode": 1, "hidden_dims": [256, 256, 256], "lr": 0.0001, "critic_lr": 0.0001, "alpha_lr": null, "lr_check_ok": true, "epsilon": 1.0, "sac_alpha": null, "reward": 0.47903693639074096, "success": false, "rew_id_err": |
| actual_smoke_sac | True | {"rc": 0, "n_rows": 1, "episode": 1, "hidden_dims": [256, 256, 256], "lr": 0.0001, "critic_lr": 0.0001, "alpha_lr": 0.0001, "lr_check_ok": true, "epsilon": null, "sac_alpha": 0.0002994898532051593, "reward": 0.4903727681480711, "success": f |
