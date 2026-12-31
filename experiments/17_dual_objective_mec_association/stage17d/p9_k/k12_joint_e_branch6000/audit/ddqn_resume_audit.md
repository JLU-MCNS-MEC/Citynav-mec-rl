# K12-Joint-E-Branch-6000 Stage0 DDQN-Branch Resume Audit

- Time: 2026-12-31 19:08:23
- All checks passed: **True**

## Checks

- PASS `action_mapping_240_bijection_and_slots`
- PASS `source_files_and_shas`
- PASS `source_checkpoint_complete_full_state`
- PASS `stage4000_equals_last_pt_state`
- PASS `strict_load_cpu_policy_opt_replay_nstep`
- PASS `source_history_4000_unique_mapping_match`
- PASS `source_last500_matches_reference`
- PASS `ddqn_config_diff_only_termination_identity`
- PASS `dqn_ddqn_hyperparameters_identical_except_target_mode`

## Source checkpoint (K12-Joint-E DDQN-Branch Ep4000)

- Path: `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDQN-Branch/stage_4000.pt`
- SHA256: `31d63460d862aa13aba32d6c7939206e460fd933cd9f34dca4ce5a1a8b935060`
- Size: 208828291 bytes
- Episode 4000; global_step 276806; updates 68701; counters={'critic_updates': 68701, 'actor_updates': 0, 'target_updates': 343}
- Policy keys: ['q', 'qt']; optimizer keys: ['opt']
- Replay: size=50000, ptr=26806, RNG present=True; n-step n=5, buffer_len=0
- hist_sr len=100; RNG state keys=['cuda', 'numpy', 'python', 'rng', 'torch']; epsilon=0.050000000000000044; lr={'lr_actor': 2.9999999999999997e-05, 'lr_critic': 2.9999999999999997e-05, 'lr_alpha': None, 'learning_rate': 2.9999999999999997e-05}
- task_position={'last_episode': 4000, 'next_episode': 4001, 'last_task_meta': {}}
- stage_4000.pt vs last.pt state diffs: []

## Source history reference (last500 Ep3501-4000)

- Reward=0.6882533926; SR=53.4000%; success single-step latency=112.635432 ms; SLE_train=0.39866853
- Mean P=0.135615 W; Mean B=7.425295 MHz; Ep1-4000 unique/mapping match=True

## Config diff original K12-Joint-E DDQN-Branch vs new DDQN continuation

- Verdict: **only termination/start/checkpoint-list/identity metadata changed; all algorithm hyperparameters identical**
- Algorithm hyperparameter diffs: {}
- Termination/identity changes: {"route": {"original_E": "E", "new": "E6000"}, "mode": {"original_E": "fresh_ep0", "new": "continuation_ep4000_to_6000"}, "episodes": {"original_E": 4000, "new": 6000}, "start_episode": {"original_E": 0, "new": 4000}, "end_episode": {"original_E": 4000, "new": 6000}, "new_episodes_target": {"original_E": 4000, "new": 2000}, "checkpoints": {"original_E": [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000], "new": [3500, 4000, 4500, 5000, 5500, 6000]}, "task_name": {"original_E": "K12-Joint-E-DDQN-Branch", "new": "K12-Joint-E-DDQN-Branch-6000"}, "modification": {"original_E": "Action-branching structured joint Q network: shared 159->256->256 ReLU, Value head 1 + MEC advantage head 10 + Power advantage head 4 + Bandwidth advantage head 6 = 21 outputs; per-branch mean-centered advantages; Q(s,m,p,b)=V+Am_c+Ap_c+Ab_c broadcast [B,10,4,6] flattened in original action_id=24*m+6*p+b order to 240; final feasible 240 mask; uniform legal random exploration; greedy argmax over feasible 240; true Double DQN online-selected next action and target evaluation; no standard DQN fallback/PER/new reward", "new": "Action-branching structured joint Q network: shared 159->256->256 ReLU, Value head 1 + MEC advantage head 10 + Power advantage head 4 + Bandwidth advantage head 6 = 21 outputs; per-branch mean-centered advantages; Q(s,m,p,b)=V+Am_c+Ap_c+Ab_c broadcast [B,10,4,6] flattened in original action_id=24*m+6*p+b order to 240; final feasible 240 mask; uniform legal random exploration; greedy argmax over feasible 240; true Double DQN online-selected next action and target evaluation; no standard DQN fallback/PER/new reward; continuation from original K12-Joint-E DDQN-Branch Ep4000 full state with unchanged algorithm/hyperparameters; only training termination extended to Ep6000"}}

## DQN-Branch fresh alignment

- DQN vs DDQN non-target hyperparameter diffs: {}

## Outputs

- `audit/ddqn_branch_architecture.md`, `audit/ddqn_branch_effective_config.json`, `audit/action_mapping_audit.json`, `audit/network_parameter_count.csv`, `audit/action_mapping_240.csv`
- `audit/ddqn_resume_audit.json/.md`, `audit/ddqn_prefix_history_verify.json`, `audit/ddqn_resume_config_diff.json`
