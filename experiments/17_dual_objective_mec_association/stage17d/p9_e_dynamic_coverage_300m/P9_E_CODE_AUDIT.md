# P9-E code audit

- `env17.EpisodeEnv17.metrics` previously created `NodeModel`, whose
  `available` field is the Stage-16 hard-coded 500 m. `candidate_table` used
  `cfg.coverage_m`, but the base 74-d state coverage features still saw 500 m.
  Fixed by setting `m.available = distance <= cfg.coverage_m`; with 500 m this
  is numerically unchanged for P9-D, with 300 m state and masks now agree.
- `candidate_table`, `masks`, DQN/SAC feasible actions, exploration, target
  masks, Critic target masks, target entropy and Latency Regret all read the
  same `candidate_table` output. No separate 500 m path remains in Stage17.
- `env300.json` differs from `default.json` only at `coverage_m`.
- Unit test `tests/test_coverage_masks.py` covers 299/300/301 m, all
  infeasible, and one feasible node; it passes on CPU.
