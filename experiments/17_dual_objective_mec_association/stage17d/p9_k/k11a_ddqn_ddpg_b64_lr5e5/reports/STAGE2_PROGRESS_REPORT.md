# K11-A-DDQN-DDPG-B64-LR5e5 — Stage2 Milestone Progress Report

- Generated (Beijing): 2026-12-27 22:05:26
- Milestone: **Episode 3000 / 5000**
- Scope: intermediate training progress only; final analysis/plots/audit at Episode 5000.
- Fresh Ep0 seed42; hidden [256,256,256]; batch 64; fixed LR 5e-5 all optimizer param groups; no historical weights/optimizer/replay.

## Milestone Snapshot (per algorithm)

| Algorithm | Rows ≤ milestone | Overall AvgReward | Overall SR% | Last100 AvgReward | Last100 SR% | Last100 L_succ ms | Last200 AvgReward | Last200 SR% | Max node share | High conc share | Updates | Bad batch | Bad LR | last.pt ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DDQN | 3000 | 0.5734 | 51.97 | 0.6121 | 52.00 | 148.40 | 0.6161 | 52.50 | 0.1160 | 0.0127 | 51677 | 0 | 0 | 3000 |
| DDPG | 3000 | 0.5734 | 48.10 | 0.5979 | 33.00 | 147.79 | 0.6127 | 39.50 | 0.3150 | 0.0230 | 47327 | 0 | 0 | 3100 |

## Fixed LR & Batch Verification up to Milestone

- **DDQN**: updates checked=51677, first update batch=64, bad batch rows=0, bad LR rows=0, optimizer LRs observed=[5e-05], last.pt optimizer LRs={'opt': [5e-05]}, audit files=['audit_ep1.json', 'audit_ep100.json', 'audit_ep1000.json', 'audit_ep2000.json', 'audit_ep3000.json', 'audit_ep500.json'].
- **DDPG**: updates checked=47327, first update batch=64, bad batch rows=0, bad LR rows=0, optimizer LRs observed=[5e-05], last.pt optimizer LRs={'opt_q': [5e-05], 'opt_pi': [5e-05]}, audit files=['audit_ep1.json', 'audit_ep100.json', 'audit_ep1000.json', 'audit_ep2000.json', 'audit_ep3000.json', 'audit_ep500.json'].

## Diagnostic Means (last 100 episodes / all rows ≤ milestone)

- **DDQN**: last100 |TD|=0.010947544109076262, Q loss=0.00014434517288464122, critic loss=0.00014434517288464122, actor loss=None, actor grad=None, critic grad=0.019168489375151695, Q mean=0.9362996542453765, target Q=0.9366682559251786, actor logits std=None, max prob=None, entropy=None.
- **DDPG**: last100 |TD|=0.005310043692588806, Q loss=4.291776203899644e-05, critic loss=4.291776203899644e-05, actor loss=-0.935167710185051, actor grad=0.005653065902284054, critic grad=0.011727751445002654, Q mean=0.9345973896980285, target Q=0.9341970574855805, actor logits std=7.62294367313385, max prob=0.9097620517015457, entropy=0.24293326914310456.

## Files

- `stages/milestone_ep3000.json`, `stages/milestone_ep3000_windows.csv`
- `data/stage2_milestones.csv` (all recorded milestones)
- `plots/stage2_training_curves.png` / `.pdf` + `plots/source/stage2_training_curves_source.csv`
- Scope note: training metrics only; no Dev-300/C1/Val-Seen/Test evaluation in this experiment.
