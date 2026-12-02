# P7-D action-effectiveness analysis

1,000 decision states were collected from Max-Quality and Frozen-PPO
trajectories (identical first tasks, 30-task pool). At each state all five
frozen experts were evaluated on exactly the same percept.

## Expert agreement

| Metric | Max-Quality trajectories | Frozen-PPO trajectories |
|---|---:|---:|
| States | 1000 | 1000 |
| All five actions equal | **92.2%** | **92.2%** |
| Mean distinct actions | 1.079 | 1.079 |
| 1 / 2 / 3 distinct actions | 922 / 77 / 1 | 922 / 77 / 1 |
| Pairwise agreement range | 94.8–97.0% | 95.3–97.1% |

- Early/mid states: 90.7–94.3% all-agree.
- Late states: Max-Quality 50.0% (n=22), Frozen-PPO 81.3% (n=91), i.e.
  disagreement rises late, but the sample is small.
- Same-action service-latency spread: mean **110–112 ms**, p95 **169–183 ms**
  across expert nodes producing the same navigation action.

## Interpretation

- In the vast majority of states, the five experts choose the same navigation
  action, so the MEC association decision cannot change the immediate
  navigation action.
- Divergence is concentrated in a small fraction (7.7% with ≥2 actions),
  mostly late/ambiguous states. Counterfactual 5/10-step branches on these
  states are the next step to determine how many change final success/length.
- The current P7-B result (DRL not above fixed TS) is consistent with this:
  most association choices are action-equivalent; the remaining differences
  are dominated by service latency, not navigation outcome.

Figures: `p7d/runs/*/results/action_diversity.png`,
`same_action_latency_spread.png`.
