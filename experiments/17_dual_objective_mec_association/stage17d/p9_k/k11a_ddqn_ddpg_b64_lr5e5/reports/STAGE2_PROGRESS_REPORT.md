# K11-A-DDQN-DDPG-B64-LR5e5 — Stage2 Milestone Progress Report

- Generated (Beijing): 2026-12-27 22:44:32
- Milestone: **Episode 4000 / 5000**
- Scope: intermediate training progress only; final analysis/plots/audit at Episode 5000.
- Fresh Ep0 seed42; hidden [256,256,256]; batch 64; fixed LR 5e-5 all optimizer param groups; no historical weights/optimizer/replay.

## Milestone Snapshot (per algorithm)

| Algorithm | Rows ≤ milestone | Overall AvgReward | Overall SR% | Last100 AvgReward | Last100 SR% | Last100 L_succ ms | Last200 AvgReward | Last200 SR% | Max node share | High conc share | Updates | Bad batch | Bad LR | last.pt ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DDQN | 4000 | 0.5898 | 51.65 | 0.6645 | 57.00 | 128.02 | 0.6624 | 54.50 | 0.1249 | 0.0307 | 68626 | 0 | 0 | 4000 |
| DDPG | 4000 | 0.5858 | 46.80 | 0.6360 | 39.00 | 126.56 | 0.6409 | 43.50 | 0.3458 | 0.0747 | 61859 | 0 | 0 | 4200 |

## Fixed LR & Batch Verification up to Milestone

- **DDQN**: updates checked=68626, first update batch=64, bad batch rows=0, bad LR rows=0, optimizer LRs observed=[5e-05], last.pt optimizer LRs={'opt': [5e-05]}, audit files=['audit_ep1.json', 'audit_ep100.json', 'audit_ep1000.json', 'audit_ep2000.json', 'audit_ep3000.json', 'audit_ep4000.json', 'audit_ep500.json'].
- **DDPG**: updates checked=61859, first update batch=64, bad batch rows=0, bad LR rows=0, optimizer LRs observed=[5e-05], last.pt optimizer LRs={'opt_q': [5e-05], 'opt_pi': [5e-05]}, audit files=['audit_ep1.json', 'audit_ep100.json', 'audit_ep1000.json', 'audit_ep2000.json', 'audit_ep3000.json', 'audit_ep4000.json', 'audit_ep500.json'].

## Diagnostic Means (last 100 episodes / all rows ≤ milestone)

- **DDQN**: last100 |TD|=0.010758425481617451, Q loss=0.0001347470130349393, critic loss=0.0001347470130349393, actor loss=None, actor grad=None, critic grad=0.0194526138715446, Q mean=0.9327779805660248, target Q=0.9330412656068802, actor logits std=None, max prob=None, entropy=None.
- **DDPG**: last100 |TD|=0.004922114158980548, Q loss=3.304285756712488e-05, critic loss=3.304285756712488e-05, actor loss=-0.9359188997745513, actor grad=0.008717751138332081, critic grad=0.010601902389711386, Q mean=0.9354914432764053, target Q=0.9357273781299591, actor logits std=10.571352186203002, max prob=0.9172991532087326, entropy=0.20915203638374805.

## Files

- `stages/milestone_ep4000.json`, `stages/milestone_ep4000_windows.csv`
- `data/stage2_milestones.csv` (all recorded milestones)
- `plots/stage2_training_curves.png` / `.pdf` + `plots/source/stage2_training_curves_source.csv`
- Scope note: training metrics only; no Dev-300/C1/Val-Seen/Test evaluation in this experiment.
