# Stage 17-P7 synthesis

## Question 1 — Was P6 training failure caused by NaN or wrong terminals?

Partly. R2/R3 DQN checkpoints are entirely NaN: the first non-finite shaped
reward appeared at episode 768, contaminated replay (18/138 NaN rewards) and
destroyed policy/optimizer; R3 DQN's fixed node-0 is `argmax` of NaN Q values.
The old R2 PPO collapsed at ep792. However, after P6's finite guards, PPO
policies stayed finite, so NaN is not the whole explanation. P7's no-potential
trainer also uses terminal 200-step exhaustion (no bootstrap), zero value on
empty masks and finite-only updates.

## Question 2 — How large is fixed-policy MA100 fluctuation?

Fixed policies on the same 1,000 tasks have MA100 reward relative std
**7.6–16.7%** and only **24–54%** of MA100 values within ±5% of the mean.
Max-Quality/Fixed-TS is the strongest fixed baseline: reward 0.520, SR 58.7%,
delay 10.66 s. P6 R3 PPO is 0.511 / 58.6% / 11.96 s; ΔG vs Max-Quality is
−0.023 mean and −0.183 last-100. P6 DRL has no sustained gain over fixed TS.

## Question 3 — Is the 127-d state redundant or harmful?

Yes, substantially: dx/dy/distance duplicate geometry; comm/inf/e2e duplicate
full service latency; consumed/remaining energy duplicate each other; masks
duplicate feasibility. S1 reduces to 53 dims, S2 adds 7 navigation features
(60 dims). No state redesign was proven superior in P7-E.

## Question 4 — Did compact MEC state improve learning?

No clear evidence. In the fixed-20-task 500-episode test, only **DQN×S0**
improved both training (+0.080) and Dev (+0.130). DDPG/TD3 S0 improved training
(+0.090) but greedy Dev stayed 25%; SAC had high Dev without training gain;
PPO was flat/degrading. S1/S2 did not show a general advantage.

## Question 5 — Can expert association change long-term navigation?

Sometimes. 92.2% of states have identical five-expert actions. In the 78
divergent states, 37.2% change final success and 79.5% change episode length;
5/10-step position divergence is 2.98/6.78 m. Large has the highest branch
success (55.1%) at +0.49 s vs TS; the offline oracle changes ≈29/1,000
successes (≈2.9 pp), a modest upper bound.

## Question 6 — Can complete-task return auxiliary learning help?

Not tested yet; P7 stopped after the learning-capacity and action-effectiveness
diagnostics. The P8 task replaces the reward with the user-approved
`r = -0.2 D_coll/10000 + 1[success terminal]`; it is the next controlled test.

## Question 7 — Which state/reward mechanism should enter the next round?

The user has fixed P8 to **S0 + the new multi-objective reward**, without
potential shaping. P7 provides no evidence to prefer S1/S2. P8 should be judged
by early-vs-late training return, Dev-300 improvement, and comparison to
re-evaluated Max-Quality/TS under the new reward.

## P7 artifacts

- `reports/P7E_REPORT.md`
- `reports/P7_COUNTERFACTUAL_REPORT.md`
- `reports/P7_FIXED_POLICY_REPORT.md`
- `reports/P7_NUMERICAL_AUDIT.md`
- `reports/P7_STATE_DESIGN.md`
- `p7d/branches/branches.jsonl`
- `P7_PROGRESS.md`
