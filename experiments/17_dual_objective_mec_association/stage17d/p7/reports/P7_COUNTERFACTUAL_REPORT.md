# P7-D counterfactual branch report

Base: 78 states from the 1,000 Max-Quality states where the five experts did
not all choose the same navigation action.  For each state we replay the
deterministic Max-Quality trajectory to the exact pre-decision state, force
one expert node, then continue with the same Max-Quality association policy.
The reference is the Max-Quality/TS branch.

## Aggregate

| Metric | Value |
|---|---:|
| Divergent states | 78 / 1,000 (7.8%) |
| Branches (5 experts/state) | 390 |
| States whose final success changes across experts | **29 / 78 (37.2%)** |
| States whose episode length changes | 62 / 78 (79.5%) |
| Mean 5-step position divergence | 2.98 m |
| Mean 10-step position divergence | 6.78 m |

## Per-expert branch outcome (vs Max-Quality/TS reference)

| Expert | Success | Success differs from ref | Mean Δ steps | Mean Δ delay | Δ position 5 / 10 steps |
|---|---:|---:|---:|---:|---:|
| small | 43.6% | 16 | +5.00 | +834 ms | 5.34 / 13.56 m |
| medium | 46.2% | 8 | +6.22 | +1,215 ms | 3.81 / 8.82 m |
| ts (ref) | 51.3% | 0 | 0 | +50 ms | 0 / 0 |
| tm | 46.2% | 12 | +7.96 | +1,177 ms | 3.58 / 8.43 m |
| **large** | **55.1%** | 7 | +3.55 | +488 ms | 2.80 / 5.01 m |

## Interpretation

- Association decisions are **usually action-equivalent** (92.2% all-expert
  agreement), but in the 7.8% divergent states they can matter: **37.2% of
  these states change final success** and 79.5% change episode length.
- Large has the highest branch success (55.1%) at a +0.49 s delay cost versus
  TS; small/medium/tm are both less successful and slower in these states.
  TS remains the delay-optimal choice.
- The offline oracle over these 78 states changes success in 29/1,000 states
  (≈2.9 pp overall); this is an upper bound for state-aware association, not a
  deployable policy.
- A state-aware scorer could only help if it identifies these rare divergent
  states. The overall ceiling is modest and must be weighed against the delay
  increase.

Data: `p7d/branches/branches.jsonl`, `summary.json`, `expert_summary.json`,
`expert_branch_effects.png`. Branches use true expert outputs only for offline
diagnosis; no label is used as an online input.
