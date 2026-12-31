# K12-Joint-E-SAC-Hybrid-6000 Stage0 Resume Audit

- Time: 2026-12-31 16:23:17
- All checks passed: **True**

## Checks

- PASS `source_files_and_shas`
- PASS `source_checkpoint_complete_full_state`
- PASS `stage4000_equals_last_pt_state`
- PASS `strict_load_cpu_policy_opt_replay`
- PASS `source_history_4000_unique_1_to_4000`
- PASS `mapping_has_ep4001_to_6000`
- PASS `config_diff_only_termination_changed`

## Source checkpoint (K12-Joint-E-SAC-Hybrid Ep4000)

- Path: `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-SAC-Hybrid/stage_4000.pt`
- SHA256: `7fa90880a1dcd77c8d8cd9454031fc42882c7acf092d4b915520b6a33a17783f`
- Size: 108997247 bytes
- Schema: `k12_joint_e_checkpoint_v1`; experiment `K12-Joint-E`; algorithm `sac_hybrid`
- Episode 4000; global_step 258157; updates 64040; hidden [256, 256]
- Policy keys: `ac,log_alpha,q1,q1t,q2,q2t`
- Optimizer keys: `opt_alpha,opt_pi,opt_q`
- log_alpha=-7.6616282463 (alpha=0.00047054)
- Replay size=50000, ptr=8157, keys=b_lo,b_lo2,bn,d,mask,mask2,mec,nav_step,p_lo,p_lo2,pn,ptr,r,r_lat,r_nav,rng,s,s2,size,ub,up
- hist_sr len=100; RNG state keys=cuda,numpy,python,rng,torch
- stage_4000.pt vs last.pt state diffs: []
- Counters: {'critic_updates': 64040, 'actor_updates': 0, 'target_updates': 0}

## Source history metrics (reference)

- Ep3501–4000: reward 0.7566857638, SR 48.6000%, success single-step latency 81.515572 ms, SLE_train 0.39686272
- Ep1–4000 unique contiguous: True

## Config diff (original K12-Joint-E SAC-Hybrid vs new)

- Verdict: **only termination episode/start/checkpoint-list/identity metadata changed**
- Termination/identity changes: `{"route": {"original_E": "E", "new": "E6000"}, "mode": {"original_E": "fresh_ep0", "new": "continuation_ep4000_to_6000"}, "episodes": {"original_E": 4000, "new": 6000}, "start_episode": {"original_E": 0, "new": 4000}, "end_episode": {"original_E": 4000, "new": 6000}, "new_episodes_target": {"original_E": 4000, "new": 2000}, "checkpoints": {"original_E": [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000], "new": [3500, 4000, 4500, 5000, 5500, 6000]}, "task_name": {"original_E": "K12-Joint-E-SAC-Hybrid", "new": "K12-Joint-E-SAC-Hybrid-6000"}}`
- Algorithm hyperparameter diffs: `{}`

## Continuation plan

- Train Episodes 4001–6000 (+2000) from full state; start_episode=4000; prefix Ep1–4000 copied byte-identical
- Checkpoints: existing 3500/4000 preserved; new 4500/5000/5500/6000 + last.pt
- No reward/env/network/hyperparameter change; no retraining of PPO/DDPG/TD3; no Val-Unseen/Test.
