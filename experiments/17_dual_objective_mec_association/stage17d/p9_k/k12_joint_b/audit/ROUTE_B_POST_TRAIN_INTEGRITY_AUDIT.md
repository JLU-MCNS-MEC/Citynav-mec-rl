# K12-Joint-B Route B — Full-State Continuation Ep4000→6000 Integrity Audit

- Time: 2026-12-30 19:28:17 (Beijing)
- Continuation from K12-Joint-A Ep4000 full checkpoints; source Ep1–4000 history copied byte-identically and preserved; new rows Ep4001–6000.

## PPO-Continue6000
- rows=6000 (unique=6000, duplicates=0), contiguous 1..6000=True, task mapping match=True, DONE ok=True
- prefix byte-identical to K12-A source: **True**; source prefix SHA=f6d0a95d9056dab35cf66c1283d5940d256ae7b019615a7713636612a8abb4cd; new prefix SHA=f6d0a95d9056dab35cf66c1283d5940d256ae7b019615a7713636612a8abb4cd
- source checkpoint unchanged: True; source history unchanged: True
- effective_config: route=B, fresh_episode0_seed42=False, resumed_from_k12a_ep4000=True, resume_origin present=True
- LR all rows exact within 1e-12: **False** (max err 0.000e+00); checkpoint optimizer LRs={'opt': 9.999999999999999e-05}
- Reward identity max abs error=6.661e-16, abnormal=0, pass=True

## DDPG-Continue6000
- rows=6000 (unique=6000, duplicates=0), contiguous 1..6000=True, task mapping match=True, DONE ok=True
- prefix byte-identical to K12-A source: **True**; source prefix SHA=ed2993652cfc69d8ea76893d286c364de29b404137e03a69492d345e3991c85b; new prefix SHA=ed2993652cfc69d8ea76893d286c364de29b404137e03a69492d345e3991c85b
- source checkpoint unchanged: True; source history unchanged: True
- effective_config: route=B, fresh_episode0_seed42=False, resumed_from_k12a_ep4000=True, resume_origin present=True
- LR all rows exact within 1e-12: **False** (max err 0.000e+00); checkpoint optimizer LRs={'opt_q': 5e-05, 'opt_pi': 5e-05}
- Reward identity max abs error=6.661e-16, abnormal=0, pass=True

## TD3-Continue6000
- rows=6000 (unique=6000, duplicates=0), contiguous 1..6000=True, task mapping match=True, DONE ok=True
- prefix byte-identical to K12-A source: **True**; source prefix SHA=1ede94a455d697d3be4bd2a40f3aa9d529d48540bc45b25096bf02fb89b02365; new prefix SHA=1ede94a455d697d3be4bd2a40f3aa9d529d48540bc45b25096bf02fb89b02365
- source checkpoint unchanged: True; source history unchanged: True
- effective_config: route=B, fresh_episode0_seed42=False, resumed_from_k12a_ep4000=True, resume_origin present=True
- LR all rows exact within 1e-12: **False** (max err 0.000e+00); checkpoint optimizer LRs={'opt_q': 0.0001, 'opt_pi': 0.0001}
- Reward identity max abs error=7.772e-16, abnormal=0, pass=True
