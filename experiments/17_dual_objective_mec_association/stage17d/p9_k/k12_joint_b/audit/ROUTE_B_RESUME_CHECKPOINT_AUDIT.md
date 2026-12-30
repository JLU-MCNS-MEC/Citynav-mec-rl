# ROUTE_B_RESUME_CHECKPOINT_AUDIT

- Time: 2026-12-30 17:30:23
- all_pass: **True**

| Algorithm | ckpt SHA256(prefix) | episode | policy modules | opt state entries | buffer | RNG keys | history4000 | mapping | pass |
|---|---|---:|---|---:|---|---|---|---|---|
| ppo | `2b6ef4f863796ee1…` | 4000 | {'ac': 10} | {'opt': 10} | {'type': 'JointPPOBuffer', 'length_at_checkpoint': 1820, 'keys': ['done', 'log_scale_b', 'log_scale_p', 'logp', 'mask', 'mec', 'r', 's', 's2', 'u_b', 'u_p', 'val', 'z_b', 'z_p'], 'note': 'partial rollout preserved from Ep4000 checkpoint; resumed and continued without reset'} | ['rng', 'torch', 'cuda', 'numpy', 'python'] | True | True | True |
| ddpg | `4a8709f967cb9361…` | 4000 | {'pi': 10, 'pit': 10, 'q': 8, 'qt': 8} | {'opt_q': 8, 'opt_pi': 10} | {'type': 'JointReplay', 'capacity': 50000, 'size': 50000, 'ptr': 26362, 'rng_state_present': True} | ['rng', 'torch', 'cuda', 'numpy', 'python'] | True | True | True |
| td3 | `204f71af254113cd…` | 4000 | {'pi': 10, 'pit': 10, 'q1': 8, 'q2': 8, 'q1t': 8, 'q2t': 8} | {'opt_q': 16, 'opt_pi': 10} | {'type': 'JointReplay', 'capacity': 50000, 'size': 50000, 'ptr': 31736, 'rng_state_present': True} | ['rng', 'torch', 'cuda', 'numpy', 'python'] | True | True | True |

- Checkpoint/optimizer/target/replay/PPO rollout/RNG/counters/history checks above are pre-training source audits; post-training prefix/continuation integrity is audited separately by `j02_route_b_integrity.py`.
