# Stage 17-P4 · Closed-loop evaluation breakpoint (2026-12-01)

Created: 2026-12-01T14:22:55+08:00

## Decision

- Reward convergence curves of DQN/DDPG/TD3/SAC are not converged.
- Closed-loop evaluation of these four algorithms is **deferred** to avoid wasting GPU.
- **PPO training continues**; no evaluation is started while `EVAL_DEFERRED.json` exists.

## Saved work

- DQN shard A completed: n=1249, SR=0.585268, OSR=0.606886, SPL=0.533216, NE=72.03 m, d_sum=10104.3 ms.
  - `/mnt/hdd2t/workspaces/Citynav-mec-rl-fixed50m/experiments/17_dual_objective_mec_association/stage17d/p4/evaluation/dqn_shard_a/summary.json`
  - `/mnt/hdd2t/workspaces/Citynav-mec-rl-fixed50m/experiments/17_dual_objective_mec_association/stage17d/p4/evaluation/dqn_shard_a/journal.jsonl`
- DQN shard B was aborted mid-run; the evaluator writes journal/CSV/summary only at
  shard completion, so no partial shard-B progress is resumable. It must be rerun.
- DDPG/TD3/SAC evaluations have not started.
- Partial logs archived under `evaluation_deferred_2026-12-01/`.

## Training checkpoints preserved (not deleted, not pushed)

| Algo | best.pt bytes | best.pt SHA256 | last.pt bytes |
|---|---:|---|---:|
| dqn | 1664157 | `b3732dcd20bb4e17…` | 1651229 |
| ddpg | 3293457 | `9b3db3d7f8c1cc9a…` | 3280145 |
| td3 | 4917725 | `eac00b342c1d5893…` | 4905821 |
| sac | 4512629 | `242fd77106843fa5…` | 4499253 |

Full paths/SHAs: `EVAL_BREAKPOINT_2026-12-01.json`.

## PPO

- PID 1259722, status RUNNING, episode 1869.
- Deferral marker: `EVAL_DEFERRED.json`.

## Resume

1. Ensure GPU is free (PPO training finished or stopped).
2. Run `bash resume_deferred_evals.sh` (DQN shard B + merge, then DDPG/TD3/SAC).
   Or remove `EVAL_DEFERRED.json` and restart `orchestrator.py`; its normal eval
   pipeline will rerun all pending algorithms (DQN shard A will be recomputed).

## Note

- Training histories (`history.jsonl`, `dev.jsonl`) and checkpoints remain on disk.
- The four algorithms can be retrained/continued later and re-evaluated from this breakpoint.

## Final decision (2026-12-01)

- **DO NOT RESUME** the four-algorithm closed-loop evaluation.
- Reason: DQN/DDPG/TD3/SAC reward curves did not converge; their closed-loop results are considered meaningless.
- PPO training finished 4,000 episodes (best Dev 0.6100 @ ep100); no evaluation was run.
- `EVAL_DEFERRED.json` is permanent until the algorithms are retrained to convergence and the marker is explicitly removed.
