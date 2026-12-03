# P9 reward specification

r_t = 1[successful terminal] − 0.3 × D_coll,t / 10000

G_i = S_i − 0.3 × D_sum,i / 10000, gamma = 1.0.

- Success weight 1.0; delay weight 0.3; delay scale 10,000 ms.
- Success bonus only on a successful terminal; failure terminal adds nothing.
- Every actually executed edge–MEC service contributes its d_coll.
- No progress, historical SR, predicted information, failure penalty, expert
  score, step count or potential term.
- Existing latency/energy/coverage/deadline hard constraints are unchanged.
- Unit test: `tests/test_reward.py` (single steps, failure/success terminals,
  no-service terminal, full-episode telescoping).

## Recalculated Dev-300 fixed baselines

P8 baseline per-task records recomputed with the 0.3 coefficient:

| Policy | P9 reward | P8 reward (0.2) |
|---|---:|---:|
| Fixed-Large | 0.3151 | 0.419 |
| Max-Quality / Fixed-TS | 0.2831 | 0.394 |
| Max-Rate | 0.3207 | 0.388 |
| Min-Latency | 0.3053 | 0.367 |
| Random | 0.1773 | 0.304 |

The P8-reward values are retained for cross-stage comparison only; gradients
use the P9 reward.
