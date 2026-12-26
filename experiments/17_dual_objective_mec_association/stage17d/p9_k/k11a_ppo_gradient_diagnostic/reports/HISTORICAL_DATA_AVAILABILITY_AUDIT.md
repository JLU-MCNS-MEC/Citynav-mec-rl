# Historical Data Availability Audit — K11-A-PPO-Gradient-Diagnostic

- Time: 2026-12-26 08:45:41
- Original K11-A PPO run: `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo` (history 5000 rows, 5000-episode run)
- Extended K11-A-7000 PPO run: `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo` (history 7000 rows, 7000-episode run)
- Checkpoints inspected: **28**; with non-empty residual `ppo_buf`: **22**; with incomplete tail rows: **0**
- Historical checkpoints contain: policy state_dict, optimizer state_dict, RNG states (torch/cuda/numpy/python), history SR, residual `ppo_buf.rows_raw`, config, state (perm/ptr/np_rng/perm_rng). They do **not** contain per-update parameter/optimizer snapshots, full historical rollout buffers, minibatch shuffle orders, or full per-transition old logp/advantage/gradient records.

## Checkpoint / buffer inventory summary

| Path | Episode | Updates | Residual buffer rows | Terminal rows | Trailing nonterminal | Meaning |
|---|---:|---:|---:|---:|---:|---|
| `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/checkpoints/milestone_5500.pt` | 5500 | 193 | 494 | 10 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/checkpoints/milestone_6000.pt` | 6000 | 210 | 2042 | 23 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/checkpoints/milestone_6500.pt` | 6500 | 228 | 228 | 3 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/checkpoints/milestone_7000.pt` | 7000 | 247 | 0 | 0 | 0 | empty (cleared after update) |
| `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/checkpoints/pause_checkpoint_ep5600.pt` | 5600 | 196 | 567 | 7 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/last.pt` | 7000 | 247 | 0 | 0 | 0 | empty (cleared after update) |
| `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/prev.pt` | 7000 | 246 | 378 | 3 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/stage_5500.pt` | 5500 | 193 | 494 | 10 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/stage_6000.pt` | 6000 | 210 | 2042 | 23 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/stage_6500.pt` | 6500 | 228 | 228 | 3 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/stage_7000.pt` | 7000 | 247 | 0 | 0 | 0 | empty (cleared after update) |
| `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/checkpoints/milestone_1000.pt` | 1000 | 32 | 963 | 17 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/checkpoints/milestone_2000.pt` | 2000 | 68 | 1414 | 17 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/checkpoints/milestone_3000.pt` | 3000 | 104 | 1780 | 15 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/checkpoints/milestone_4000.pt` | 4000 | 140 | 12 | 1 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/checkpoints/milestone_5000.pt` | 5000 | 176 | 0 | 0 | 0 | empty (cleared after update) |
| `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/last.pt` | 5000 | 176 | 0 | 0 | 0 | empty (cleared after update) |
| `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/prev.pt` | 5000 | 175 | 229 | 4 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_1000.pt` | 1000 | 32 | 963 | 17 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_1500.pt` | 1500 | 50 | 1269 | 21 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_2000.pt` | 2000 | 68 | 1414 | 17 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_2500.pt` | 2500 | 86 | 780 | 14 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_3000.pt` | 3000 | 104 | 1780 | 15 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_3500.pt` | 3500 | 123 | 59 | 1 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_4000.pt` | 4000 | 140 | 12 | 1 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_4500.pt` | 4500 | 158 | 242 | 6 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_500.pt` | 500 | 16 | 1004 | 19 | 0 | unconsumed residual rollout rows after last PPO update (not a complete update buffer) |
| `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_5000.pt` | 5000 | 176 | 0 | 0 | 0 | empty (cleared after update) |

## Reuse level determination

- **Level C for exact full historical training-gradient reconstruction**: historical files lack per-update pre-update parameters, complete rollout buffers used by each update, minibatch shuffle/order/RNG sequence, PPO epoch stop decisions, and per-transition old log-prob/advantage/gradient data. Residual buffers are **unconsumed post-update rows**, not the complete data used for historical PPO updates.
- **Level B for offline proxy analysis**: residual buffers and prior diagnostic counterfactual data may be used as offline auxiliary context only, never described as true historical training gradients.
- **Decision**: run one independent **4000-episode Original K11-A PPO reproduction** (seed 42) with synchronous read-only gradient diagnostics. No historical checkpoint is loaded for initialization; original training/results are not modified.

## Previous diagnostic files checked

- report: exists=True (/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/K11A_PPO_DIAGNOSTIC_FINAL_REPORT.md)
- dual_report: exists=True (/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/reports/DUAL_OBJECTIVE_ADVANTAGE_DIAGNOSTIC.md)
- critic_report: exists=True (/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/reports/CRITIC_VALUE_ERROR_DIAGNOSTIC.md)
- impl_audit: exists=True (/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/reports/PPO_IMPLEMENTATION_AUDIT.md)
- diag_common: exists=True (/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/scripts/diag_common.py)
- diag_branch_analysis: exists=True (/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/scripts/diag_branch_analysis.py)
- diag_branch_worker: exists=True (/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/scripts/diag_branch_worker.py)
- diag_buffer_audit: exists=True (/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/scripts/diag_buffer_audit.py)
- objective_gradient_conflict: exists=True (/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/data/objective_gradient_conflict.csv)
- objective_gradient_minibatch: exists=True (/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/data/objective_gradient_minibatch.csv)
- objective_gradient_layer_summary: exists=True (/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/data/objective_gradient_layer_summary.csv)
- objective_gradient_conflict_by_progress: exists=True (/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/data/objective_gradient_conflict_by_progress.csv)

## Missing data / required handling

- Per-update theta before/after, full rollout buffers, minibatch ordering, PPO epoch/early-stop trace, actual Adam states, per-transition old log-prob/advantage: not available historically → reproduce training 4000 episodes and record these diagnostics synchronously.
- No historical checkpoint overwritten; no PPO-A/B/C or prior diagnostic result modified.
