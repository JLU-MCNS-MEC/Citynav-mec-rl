# K11-A-NetSize — Training Consistency Audit

Generated at: 2026-12-26 04:24:08

- 12 groups × 4000 episodes = 48,000 episode rows; 8 new groups + 4 original baseline first-4000 reuse.
- Task order aligned across all 12 groups: **True**.
- All group validation pass: **True**.

| Structure | Algorithm | Rows | Max reward identity err | Max L identity err | Max LR sched err | Max epsilon sched err | Missing keys | Pass |
|---|---|---:|---:|---:|---:|---:|---:|---|
| baseline_256_256 | ddqn | 4000 | 1.28e-15 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 | PASS |
| baseline_256_256 | ddpg | 4000 | 9.44e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 | PASS |
| baseline_256_256 | td3 | 4000 | 1.17e-15 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 | PASS |
| baseline_256_256 | sac | 4000 | 6.66e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 | PASS |
| hidden_128_128 | ddqn | 4000 | 8.88e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 | PASS |
| hidden_128_128 | ddpg | 4000 | 9.44e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 | PASS |
| hidden_128_128 | td3 | 4000 | 6.66e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 | PASS |
| hidden_128_128 | sac | 4000 | 8.88e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 | PASS |
| hidden_256_128 | ddqn | 4000 | 7.77e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 | PASS |
| hidden_256_128 | ddpg | 4000 | 8.88e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 | PASS |
| hidden_256_128 | td3 | 4000 | 7.22e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 | PASS |
| hidden_256_128 | sac | 4000 | 5.55e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 | PASS |

All metrics/windows/M100 computed from raw per-episode history; baseline uses original K11-A first 4000 rows only; no FixedLR data; no closed-loop verification performed.
