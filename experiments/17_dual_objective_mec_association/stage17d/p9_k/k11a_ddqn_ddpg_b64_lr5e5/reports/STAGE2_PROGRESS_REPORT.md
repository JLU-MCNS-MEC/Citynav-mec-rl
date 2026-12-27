# K11-A-DDQN-DDPG-B64-LR5e5 — Stage2 Milestone Progress Report

- Generated (Beijing): 2026-12-27 21:26:03
- Milestone: **Episode 2000 / 5000**
- Scope: intermediate training progress only; final analysis/plots/audit at Episode 5000.
- Fresh Ep0 seed42; hidden [256,256,256]; batch 64; fixed LR 5e-5 all optimizer param groups; no historical weights/optimizer/replay.

## Milestone Snapshot (per algorithm)

| Algorithm | Rows ≤ milestone | Overall AvgReward | Overall SR% | Last100 AvgReward | Last100 SR% | Last100 L_succ ms | Last200 AvgReward | Last200 SR% | Max node share | High conc share | Updates | Bad batch | Bad LR | last.pt ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DDQN | 2000 | 0.5625 | 52.15 | 0.5851 | 61.00 | 165.01 | 0.5765 | 57.50 | 0.1088 | 0.0090 | 33438 | 0 | 0 | 2000 |
| DDPG | 2000 | 0.5662 | 49.65 | 0.5803 | 50.00 | 159.58 | 0.5693 | 46.50 | 0.3041 | 0.0100 | 32300 | 0 | 0 | 2000 |

## Fixed LR & Batch Verification up to Milestone

- **DDQN**: updates checked=33438, first update batch=64, bad batch rows=0, bad LR rows=0, optimizer LRs observed=[5e-05], last.pt optimizer LRs={'opt': [5e-05]}, audit files=['audit_ep1.json', 'audit_ep100.json', 'audit_ep1000.json', 'audit_ep2000.json', 'audit_ep500.json'].
- **DDPG**: updates checked=32300, first update batch=64, bad batch rows=0, bad LR rows=0, optimizer LRs observed=[5e-05], last.pt optimizer LRs={'opt_q': [5e-05], 'opt_pi': [5e-05]}, audit files=['audit_ep1.json', 'audit_ep100.json', 'audit_ep1000.json', 'audit_ep2000.json', 'audit_ep500.json'].

## Diagnostic Means (last 100 episodes / all rows ≤ milestone)

- **DDQN**: last100 |TD|=0.010553374844179913, Q loss=0.0001395372404879185, critic loss=0.0001395372404879185, actor loss=None, actor grad=None, critic grad=0.020299033934457436, Q mean=0.9423155652152168, target Q=0.9427332360335071, actor logits std=None, max prob=None, entropy=None.
- **DDPG**: last100 |TD|=0.006088972631841898, Q loss=5.800513463327661e-05, critic loss=5.800513463327661e-05, actor loss=-0.9210288482904434, actor grad=0.0057553978669836435, critic grad=0.015008414268328982, Q mean=0.9209902548789978, target Q=0.9208946990966796, actor logits std=2.324688172340393, max prob=0.6358592587709427, entropy=1.0974970078468322.

## Files

- `stages/milestone_ep2000.json`, `stages/milestone_ep2000_windows.csv`
- `data/stage2_milestones.csv` (all recorded milestones)
- `plots/stage2_training_curves.png` / `.pdf` + `plots/source/stage2_training_curves_source.csv`
- Scope note: training metrics only; no Dev-300/C1/Val-Seen/Test evaluation in this experiment.
