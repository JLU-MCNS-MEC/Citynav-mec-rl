# Stage 17-P8 synthesis

All five algorithms completed 4,000 episodes on the same 4,000-task Train
order and independent Dev-300, with S0 (127-d) and the approved reward
`G = S - 0.2*D_sum/10000`, gamma=1.

## Final 500 / Dev-300 / fixed baselines

| Algorithm | First500 | Last500 | Δ vs first | Dev-300 final | Dev best | Dev SR final |
|---|---:|---:|---:|---:|---:|---:|
| DQN | 0.3167 | 0.3409 | **+0.0241 (+7.6%)** | 0.3713 | 0.3723 (ep3000) | 59.0% |
| PPO | 0.3060 | 0.3009 | −0.0051 (−1.7%) | 0.3497 | **0.4039 (ep3000)** | 61.0% |
| SAC | 0.3481 | 0.2492 | **−0.0989 (−28.4%)** | 0.3567 | 0.3694 (ep2000) | 62.3% |
| TD3 | 0.3099 | 0.1583 | **−0.1516 (−48.9%)** | **0.1328** | 0.3174 (ep500) | 30.0% |
| DDPG | 0.3195 | 0.3509 | **+0.0314 (+9.8%)** | 0.3614 | 0.3614 (ep500) | 61.7% |

Fixed Dev-300: Fixed-Large **0.419**, Max-Quality/TS 0.394, Max-Rate 0.388,
Min-Latency 0.367, Random 0.304.

## Answers

1. **Which algorithms achieve effective convergence?** None of the five meets
   a stable, Dev-improving convergence. DQN and DDPG increase training return
   but their Dev gains are limited (DDPG's greedy Dev is unchanged from
   ep500); PPO has the best Dev but flat training return; SAC declines; TD3
   collapses.
2. **Largest training-return improvement?** DDPG (+9.8% last vs first 500),
   then DQN (+7.6%). PPO is flat; SAC/TD3 are strongly negative.
3. **Best Dev-300?** PPO best checkpoint 0.4039 (ep3000); final DQN 0.3713 is
   the best final value. TD3 is 0.1328.
4. **Closest to / above Max-Quality (0.394)?** PPO's best checkpoint exceeds
   it by +0.0099; DQN best −0.0217; DDPG −0.0326; SAC −0.0246; all remain
   below Fixed-Large (0.419).
5. **SR/delay trade-off?** PPO's best has SR 63.7% at 11.64 s; Max-Quality
   is 61.7% at 11.12 s; Fixed-Large is 62.7% at 10.38 s. PPO gains ~2 SR points
   at a small delay cost versus Max-Quality but is dominated by Fixed-Large.
6. **Collapse/degradation?** TD3 collapses from ep1500 (0.1328/SR30% for all
   later checks); SAC loses 28.4% training return; PPO's final block drops;
   DDPG's deterministic Dev never changes; DQN is volatile.
7. **Best base for future expert-scoring DRL?** PPO: highest Dev checkpoint and
   the only one above Max-Quality, but its instability must be fixed. DDPG/DQN
   are not supported by their Dev curves.

**Conclusion:** P8 does not reach the target of 3–4 credible stable baselines.
Only PPO shows a competitive Dev peak; no algorithm consistently improves
both training and independent Dev under the new reward. Checkpoints and all
per-episode records are preserved for failure analysis; no Val-Seen evaluation
was run.
