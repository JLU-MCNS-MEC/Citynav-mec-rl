# K12-Joint-E-Branch-6000 Recovery Log

All incidents/recoveries for K12-Joint-E-Branch-6000 only. Formal hyperparameters, reward, network
architecture, task sequence and objective are never auto-modified. Original K12-Joint-E results
(including DDQN-Branch Ep4000 source and DQN-Original baseline), K12-Joint-D, K12-Joint-E-SAC6000,
original E DDPG-A/B and other users/experiments are never touched or stopped.

## 2026-12-31 — Stage0 preparation

- New independent directory `k12_joint_e_branch6000/`; source DDQN-Branch Ep4000 checkpoint and
  original 1–4000 history remain read-only in `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDQN-Branch/`.
- Stage0 audit/pre-training validation to be run: architecture/action mapping (240 actions), DDQN
  resume completeness, DQN/DDQN target mechanism unit tests, hyperparameter consistency.
- New training/Dev-300/Val-Seen has not started yet at service setup; no incident yet.

## 2026-12-31 21:43:36 — Auto recovery: K12EB6_dev300_ddqn_branch_ep3500 exited abnormally (attempt 1)

- Exit code: 1
- Kind: dev300
- Algorithm: ddqn_branch
- Run dir: `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/dev300/ddqn_branch/ep3500`
- Log: `/data/citynav_mec/logs/p9_k/k12_joint_e_branch6000/dev300_ddqn_branch_ep3500.log`
- Error tail: `exit_code=1; tail=_cfg0,reward,ctx,ag,algo,ck_cfg,args.device,task,rng,q_sr,q_f1,ep,job_id,oi,ck_sha)
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_branch600`
- Action: scheduler will resume from journal/state (completed tasks never repeated); no hyperparameter/reward/network/checkpoint changes.

## 2026-12-31 21:44:26 — Auto recovery: K12EB6_dev300_ddqn_branch_ep3500 exited abnormally (attempt 2)

- Exit code: 1
- Kind: dev300
- Algorithm: ddqn_branch
- Run dir: `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/dev300/ddqn_branch/ep3500`
- Log: `/data/citynav_mec/logs/p9_k/k12_joint_e_branch6000/dev300_ddqn_branch_ep3500.log`
- Error tail: `exit_code=1; tail=_cfg0,reward,ctx,ag,algo,ck_cfg,args.device,task,rng,q_sr,q_f1,ep,job_id,oi,ck_sha)
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_branch600`
- Action: scheduler will resume from journal/state (completed tasks never repeated); no hyperparameter/reward/network/checkpoint changes.

## 2026-12-31 21:45:16 — Auto recovery: K12EB6_dev300_ddqn_branch_ep3500 exited abnormally (attempt 3)

- Exit code: 1
- Kind: dev300
- Algorithm: ddqn_branch
- Run dir: `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/dev300/ddqn_branch/ep3500`
- Log: `/data/citynav_mec/logs/p9_k/k12_joint_e_branch6000/dev300_ddqn_branch_ep3500.log`
- Error tail: `exit_code=1; tail=_cfg0,reward,ctx,ag,algo,ck_cfg,args.device,task,rng,q_sr,q_f1,ep,job_id,oi,ck_sha)
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_branch600`
- Action: scheduler will resume from journal/state (completed tasks never repeated); no hyperparameter/reward/network/checkpoint changes.


## 2026-12-31 21:42–21:46 CST — DDQN-Branch Dev-300 eval worker KeyError power_index fixed

- **Symptom**: After DDQN-Branch continuation completed Ep6000 (DONE 21:40-ish, updates 105433), first Dev-300 job (Ep3500) failed at first task on attempts 1–3 with `KeyError: 'power_index'` in `s_eval_worker.py:eval_one_task` line148. No task rows were written to journal (0 completed tasks, no repeated tasks).
- **Cause**: `j_train.execute_action_discrete` returns the discrete indices inside `raw_policy_output` (`power_index`/`bandwidth_index`), not as top-level keys of `act`; eval worker assumed top-level keys.
- **Action**: Fixed `s_eval_worker.py` to derive discrete indices from `ja.decode_joint_action(action_id)`/`raw_policy_output` and cross-check with `act["mec"]`/P/B slot mapping; did not change training/algorithm/hyperparameters or completed DDQN training results. Ops auto-retried; attempt4 launched 21:45:37 GPU2 and reached 100/300 tasks at 21:51 with ~20 tasks/min (rate later ongoing) without errors or duplicate tasks.
- **Impact**: DDQN-Branch 6000 training records/checkpoints intact; Stage1A artifact/commit d8aa21b45fcb27ab1aa08d459987cad080ae97aa unaffected; DQN-Branch training continued uninterrupted on GPU0.
