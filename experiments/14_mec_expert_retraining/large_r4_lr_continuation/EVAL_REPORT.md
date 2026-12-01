# Stage 14 Large-R4 · Val-Seen Closed-Loop Evaluation

Date: 2026-11-30

## Setup

| Item | Value |
|---|---|
| Checkpoint | `runs/large/seed42/checkpoints/best.pt` (**epoch 16**, Dev Macro-F1 **0.6305**) |
| Checkpoint SHA256 | `6dce35bc03c81be45260ae35235c0127a4517827384f0fdd9d16169355311b51` |
| Breakpoint preserved | `last.pt` / `last_epoch18.pt` (epoch 18, epoch_done=True) |
| Manifest SHA256 | `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446` |
| Tasks | 2,498 Val-Seen |
| Protocol | success radius 20 m, step cap 200, 4 actions, model-predicted Stop |
| Evaluator | `stability_revision/eval_val_seen_norm.py` + `stability_revision/normalization_statistics.json` (same normalization as training) |
| Shards | A 1,249 (20:11–21:03) + B 1,249 (20:11–21:26), merged 21:27 |
| Completion | **2,498 / 2,498, complete=true, no missing tasks** |
| Output | `evaluation/{journal.jsonl, val_seen_summary.json, failure_analysis.json, val_seen_episode_results.csv, episodes/}` |

Training was stopped after epoch 18 per the user's instruction (epoch 18 Dev F1
0.6233 ≤ best 0.6305 @ epoch 16). The evaluation uses the Dev-selected best.pt.

## Results

| Metric | Value |
|---|---:|
| **SR** | **59.21%** (1,479 / 2,498) |
| OSR | 64.09% |
| SPL | 0.5189 |
| NE | 72.21 m |
| nDTW | 0.5210 |
| Mean steps | 77.53 |
| Stop rate | 67.57% |
| Stop precision | 87.62% |
| Collisions | 0 |
| Out of bounds | 516 |
| Max-step tasks | 294 |
| Early stop (>20 m) | 209 |
| Exceptions | 0 |

### Failure taxonomy

| Outcome | Tasks |
|---|---:|
| success | 1,479 |
| never_stop | 244 |
| premature_stop | 196 |
| out_of_bounds | 457 |
| reached_but_not_stopped | 122 |

## Comparison (same 2,498 tasks, same protocol)

| Model | SR | OSR | SPL | NE (m) | Mean steps | Source |
|---|---:|---:|---:|---:|---:|---|
| **Large-R4 (best ep16)** | **59.21%** | 64.09% | 0.5189 | 72.21 | 77.53 | this report |
| TS (stability) | **63.01%** | 63.97% | 0.5450 | 64.23 | 78.91 | `stability_revision/eval/ts/closed_loop` |
| TM (stability) | 42.51% | 46.16% | 0.3894 | 90.04 | 66.53 | `stability_revision/eval/tm/closed_loop` |
| Old Large (stability) | 33.51% | 36.51% | 0.3254 | 94.93 | 55.40 | `stability_revision/eval/large/closed_loop` |
| Stage 14 SmallPreset | 53.92% | 54.60% | 0.4773 | 75.87 | 64.40 | `results/Small/closed_loop` |
| Stage 11 old Small | 34.67% | 35.19% | 0.3269 | 91.61 | 63.02 | `v4_closed_loop_revalidation/.../small_val_seen_20261103` |

### Deltas vs Large-R4

| Baseline | ΔSR | ΔSPL | ΔNE |
|---|---:|---:|---:|
| TS | −3.80 pp | −0.0261 | +7.98 m |
| TM | **+16.70 pp** | +0.1295 | −17.83 m |
| Old Large | **+25.70 pp** | +0.1935 | −22.72 m |
| SmallPreset | **+5.29 pp** | +0.0416 | −3.66 m |
| Old Small | **+24.54 pp** | +0.1920 | −19.40 m |

## Notes

- Large-R4 is the strongest Large variant by closed-loop SR, second only to TS.
  Despite a higher Dev Macro-F1 than old Large (0.6305 vs 0.6105), TS and TM's
  Dev F1 do not fully predict closed-loop behaviour: TM collapses (42.51%),
  while Large-R4 retains 59.21%.
- The low-LR continuation improved closed-loop SR from 33.51% (old Large) to
  59.21% (+25.70 pp) and cut NE from 94.93 m to 72.21 m.
- Remaining weaknesses: out-of-bounds 457 (18.3%), never-stop 244 (9.8%),
  premature stop 196 (7.8%), reached-but-not-stopped 122 (4.9%);
  step cap reached by 294 (11.8%). No collisions or exceptions.
- Epoch 18 weights were not evaluated (no Dev improvement). The breakpoint is
  preserved at `last_epoch18.pt` if a secondary evaluation is desired.
