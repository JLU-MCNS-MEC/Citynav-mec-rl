# K11-A-DDQN-DDPG-B64-LR5e5 — Stage2 Milestone Progress Report

- Generated (Beijing): 2026-12-27 20:47:37
- Milestone: **Episode 1000 / 5000**
- Scope: intermediate training progress only; final analysis/plots/audit at Episode 5000.
- Fresh Ep0 seed42; hidden [256,256,256]; batch 64; fixed LR 5e-5 all optimizer param groups; no historical weights/optimizer/replay.

## Milestone Snapshot (per algorithm)

| Algorithm | Rows ≤ milestone | Overall AvgReward | Overall SR% | Last100 AvgReward | Last100 SR% | Last100 L_succ ms | Last200 AvgReward | Last200 SR% | Max node share | High conc share | Updates | Bad batch | Bad LR | last.pt ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DDQN | 1000 | 0.5554 | 51.90 | 0.5515 | 48.00 | 172.11 | 0.5561 | 50.00 | 0.1021 | 0.0060 | 16265 | 0 | 0 | 1000 |
| DDPG | 1000 | 0.5600 | 50.00 | 0.5613 | 45.00 | 168.51 | 0.5684 | 47.50 | 0.2041 | 0.0090 | 15882 | 0 | 0 | 1000 |

## Fixed LR & Batch Verification up to Milestone

- **DDQN**: updates checked=16265, first update batch=64, bad batch rows=0, bad LR rows=0, optimizer LRs observed=[5e-05], last.pt optimizer LRs={'opt': [5e-05]}, audit files=['audit_ep1.json', 'audit_ep100.json', 'audit_ep1000.json', 'audit_ep500.json'].
- **DDPG**: updates checked=15882, first update batch=64, bad batch rows=0, bad LR rows=0, optimizer LRs observed=[5e-05], last.pt optimizer LRs={'opt_q': [5e-05], 'opt_pi': [5e-05]}, audit files=['audit_ep1.json', 'audit_ep100.json', 'audit_ep1000.json', 'audit_ep500.json'].

## Diagnostic Means (last 100 episodes / all rows ≤ milestone)

- **DDQN**: last100 |TD|=0.011833001812449609, Q loss=0.000181762715944176, critic loss=0.000181762715944176, actor loss=None, actor grad=None, critic grad=0.025068696672943504, Q mean=0.927273913465365, target Q=0.927039131973729, actor logits std=None, max prob=None, entropy=None.
- **DDPG**: last100 |TD|=0.01406944421119988, Q loss=0.00038905310698236913, critic loss=0.00038905310698236913, actor loss=-0.8126378154754639, actor grad=1.453625035833597e-06, critic grad=0.036922718602425, Q mean=0.810008881688118, target Q=0.81009745657444, actor logits std=6.055106449127197, max prob=0.9999937319755554, entropy=7.864173388952623e-05.

## Files

- `stages/milestone_ep1000.json`, `stages/milestone_ep1000_windows.csv`
- `data/stage2_milestones.csv` (all recorded milestones)
- `plots/stage2_training_curves.png` / `.pdf` + `plots/source/stage2_training_curves_source.csv`
- Scope note: training metrics only; no Dev-300/C1/Val-Seen/Test evaluation in this experiment.
