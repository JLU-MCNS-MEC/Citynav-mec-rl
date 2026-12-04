# P9-E coverage audit

## Start/target geometry (Train-1000)

| radius | start mean | all-10 at start | start none | target none |
|---:|---:|---:|---:|---:|
| 200 m | 5.090 | 5.8% | 0.9% | 1.0% |
| 250 m | 6.683 | 14.3% | 0.1% | 0.2% |
| 300 m | 7.988 | 29.8% | 0% | 0% |
| 350 m | 8.858 | 48.8% | 0% | 0% |
| 500 m | 9.978 | 97.8% | 0% | 0% |

The requested reference values are reproduced exactly.

## Full cleaned-teacher trajectories (73,049 points)

| radius | mean covered | all-10 fraction | no-coverage fraction | min | median | p90 |
|---:|---:|---:|---:|---:|---:|---:|
| 300 m | 8.237 | 31.9% | 0% | 2 | 9 | 10 |
| 500 m | 9.988 | 98.8% | 0% | 9 | 10 | 10 |

- The 300 m trajectory has no geometric coverage hole; minimum is 2 nodes.
- On a 300-task/4,527-point sample, coverage nodes also satisfy the 400 ms
  service deadline (mean feasible 8.08 at 300 m). Energy is not included in
  this offline pointwise count; actual feasible counts will be logged in
  training/smoke. No automatic relaxation is used.
- This is a geometric/trajectory analysis, not a substitute for closed-loop
  feasible-step statistics; the P9-E monitor will add those from real runs.

## Environment code

`coverage_m` is loaded from `env300.json` and passed through
`EpisodeEnv17`; candidate table and all masks derive from the same value.
The previous 500 m `NodeModel.available` path was corrected (see code audit).
