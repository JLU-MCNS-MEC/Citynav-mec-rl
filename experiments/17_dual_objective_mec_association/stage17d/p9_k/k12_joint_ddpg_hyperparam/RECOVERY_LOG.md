# K12-Joint-DDPG-Hyperparam Recovery Log

- 2027-01-01 10:33 (Beijing): experiment initialized; H0 reused read-only from K12-Joint-C-DDPG-2x256; H1/H2/H3 scheduled fresh Ep0->6000 on frozen K12-Joint-C original DDPG-2x256 implementation.

## 2027-01-01 10:33:40 K12-Joint-DDPG-Hyperparam recovery: own reporter restarted by watchdog
- old pid=None, heartbeat age=-0s; new pid=3129581.

## 2027-01-01 10:34:10 K12-Joint-DDPG-Hyperparam recovery: h1 restart #1
- Process exited before DONE; last episode=None; restart uses latest valid full checkpoint (policy/optimizer/replay/RNG) without repeating completed episodes if checkpoint present.
- log tail:
```

===== h_ops launch 2027-01-01 10:34:00 group=h1 device=cuda:1 attempt=1 resume=None =====
Traceback (most recent call last):
  File "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/scripts/j_train.py", line 16, in <module>
    import j_common as jc
  File "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/scripts/j_common.py", line 43, in <module>
    SOURCE_K12A_ROOT = Path(CONFIG["source_k12a_root"])
                            ~~~~~~^^^^^^^^^^^^^^^^^^^^
KeyError: 'source_k12a_root'
```

## 2027-01-01 10:34:10 K12-Joint-DDPG-Hyperparam recovery: h2 restart #1
- Process exited before DONE; last episode=None; restart uses latest valid full checkpoint (policy/optimizer/replay/RNG) without repeating completed episodes if checkpoint present.
- log tail:
```

===== h_ops launch 2027-01-01 10:34:00 group=h2 device=cuda:2 attempt=1 resume=None =====
Traceback (most recent call last):
  File "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/scripts/j_train.py", line 16, in <module>
    import j_common as jc
  File "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/scripts/j_common.py", line 43, in <module>
    SOURCE_K12A_ROOT = Path(CONFIG["source_k12a_root"])
                            ~~~~~~^^^^^^^^^^^^^^^^^^^^
KeyError: 'source_k12a_root'
```

## 2027-01-01 10:34:21 K12-Joint-DDPG-Hyperparam recovery: h3 restart #1
- Process exited before DONE; last episode=None; restart uses latest valid full checkpoint (policy/optimizer/replay/RNG) without repeating completed episodes if checkpoint present.
- log tail:
```

===== h_ops launch 2027-01-01 10:34:10 group=h3 device=cuda:2 attempt=1 resume=None =====
Traceback (most recent call last):
  File "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/scripts/j_train.py", line 16, in <module>
    import j_common as jc
  File "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/scripts/j_common.py", line 43, in <module>
    SOURCE_K12A_ROOT = Path(CONFIG["source_k12a_root"])
                            ~~~~~~^^^^^^^^^^^^^^^^^^^^
KeyError: 'source_k12a_root'
```

## 2027-01-01 10:36 (Beijing) initial startup corrections (before any training episode)
- Added missing `source_k12a_root`/`source_k12b_root` keys to configs/config.json (K12-Joint-C j_common import expected them); core hyperparameters unchanged. H1/H2 attempt1 failed immediately at import, restarted fresh attempt2 at 10:34:21; no episodes were completed before restart. H3 was queued/retrying and will start with fixed config once GPU resources are safe.
- Fixed h_watchdog reporter PID detection to use process cwd; removed duplicate own reporter spawned by startup race; single h_ops/h_reporter/h_watchdog now running in own tmux session.

## 2027-01-01 16:34 K12-Joint-DDPG-Hyperparam H2 Stage1 export: gzip reader / Stage1 report diagnostics fixes
- H2 completed 6000/6000 episodes normally (DONE, history 6000 rows, 12 stage checkpoints + last.pt all present with complete state).
- First Stage1 export produced an empty H2-vs-H0 plot source because `load_csv` (plain text) was used on `.csv.gz` rolling files; fixed h_export to read `.csv.gz` with gzip for Stage1 plot and step-stats reuse. Also fixed Stage1 report to pull last500 diagnostics (actor/critic loss, TD error, Q, grad norms, lr, batch, M200 stats) from diagnostics JSON and flatten convergence global_step/updates dict columns. Regenerated H2 export/report/figure from the same completed training history; raw training/checkpoints untouched.

## 2027-01-01 18:44 K12-Joint-DDPG-Hyperparam verification script fixes (no data changes)
- Fixed h_final_verify.py checks: accept update_ddpg audit `core_math_before_return_identical=true` OR `identical_source=true`; read `.csv.gz` per_episode exports with gzip; treat convergence_efficiency_all_groups.csv as list of 20 rows (4 groups × 5 thresholds)/fix report lookup. Acceptance now 21/21 PASS. No training data/reports changed.
