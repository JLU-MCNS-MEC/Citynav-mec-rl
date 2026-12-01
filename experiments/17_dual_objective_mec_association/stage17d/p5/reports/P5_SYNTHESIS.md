# Stage 17-P5 synthesis

Date: 2026-12-01. Inputs: `P5A_REPORT.md`, `P5B_REPORT.md`.
P5 did not modify Stage 14 or Stage 17-P4 results and did not resume P4
closed-loop evaluation.

## Question 1: Is the instability mainly due to latency-reward scale, task
## difficulty, or the DRL training mechanism?

**Answer: primarily the DRL training mechanism; task difficulty is a
secondary shared component; the latency-reward scale is a weak knob, not the
root cause.**

Evidence:

1. **Latency-weight sensitivity (DQN, 1,000 episodes)**
   - λ_D 0.5 → 4.0: SR 53.9% → 52.3%, success delay 8.53 → 8.21 s,
     failure delay 16.5 → 17.3–18.1 s.
   - Dev final reference reward: 0.495 / 0.550 / 0.528 / 0.538 for
     λ_D = 0.5 / 1 / 2 / 4; no monotonic improvement.
   - Premature-stop rate flat at 9.1–9.5%; failure rate does not fall; there
     is no "fail early to reduce delay" behaviour.
   - An 8× weight change produces only a 3.7% success-delay reduction and no
     reliable SR gain. The latency term at λ_D=0.5 is 14–16% of the success
     term, but increasing it is not sufficient to stabilise learning.
2. **Training mechanism**
   - DQN/DDPG/TD3 epsilon reaches 0.05 by episode ~850 of 4,000; most of
     training is almost purely greedy.
   - DQN `grad_q` grows to 60–90 while `loss_q` is tiny.
   - PPO entropy and approx-KL are highly volatile.
   - DDPG ends at 96.2% Large-expert selection; PPO reaches 66.4% late —
     expert-routing collapse.
3. **Task difficulty / task order**
   - All algorithms share the same seeded task order; per-episode reward
     correlations are 0.45–0.54 and success correlations 0.42–0.51.
   - Map identity explains only 1–3% of per-episode success variance;
     within-map task variation dominates.
   - Task difficulty therefore creates visible synchronized fluctuations but
     does not explain the algorithm-specific instability or collapse.

The practical implication is that changing only `lambda_D` will not fix P4;
the next iteration should address exploration length, Q-bootstrap/gradient
stability, entropy regularisation and expert routing, while keeping the
latency term at a moderate value (λ_D≈0.5–1.0 appears reasonable; 4.0 is not
supported by these runs).

## Question 2: Is the five-expert complementarity strong and state-dependent
## enough to support a lightweight state-aware expert-scoring DRL design?

**Answer: yes, but with a modest ceiling. Complementarity is real and
state-dependent, concentrated in turn decisions; it supports a lightweight
state-aware scorer as a next step, not as a guaranteed large gain.**

Evidence (20,000 Train-Dev states):

- Best single expert: TS 0.796; Oracle 0.850; gap **+5.42 pp**
  (Val-Seen: +4.76 pp).
- Per-action Oracle gain: TurnLeft **+9.4 pp**, TurnRight **+8.6 pp**,
  Stop +4.3 pp, Forward +1.9 pp.
- Unique-correct rates are small (0.25–0.70% per expert), but low-complexity
  experts are correct where high-complexity experts are wrong on **3.0–4.0%**
  of states.
- The most complementary pairs are small–tm (8.9%), small–large (8.2%),
  medium–tm (8.0%) and small–ts (7.8%); ts–large/ts–tm are the most redundant.
- State dependence: turns are the weak class for every expert (0.20–0.34 on
  the 20k sample); TS/TM lead on turns; medium/small are competitive on Stop;
  distance and bearing effects are weak; early history states are harder.
- The Oracle is an offline upper bound that uses true labels. It is not an
  online input, and single-step accuracy is not a closed-loop SR.

Design implication: a lightweight scorer should focus on **turn-heavy and
early-stage states**, where the experts disagree and the Oracle gap is
largest. The realistic target is a few percentage points of single-step
accuracy, with a closed-loop evaluation to confirm any navigation benefit.
Always choosing the largest expert is not optimal; always choosing TS is a
strong but not sufficient baseline.

## Recommended next steps (not executed in P5)

1. Fix the training mechanism first: longer/decayed exploration, gradient
   clipping/monitoring, entropy/KL targets, and routing regularisation to
   prevent large-expert collapse; keep λ_D in 0.5–1.0.
2. Train a lightweight state-aware scorer on expert-correctness labels using
   only observable state features (no oracle action at inference); evaluate
   calibration and per-state regret before closed-loop integration.
3. Validate on Dev-60 and then the 2,498 Val-Seen tasks only after convergence;
   keep the P5 offline complementarity analysis as the ceiling estimate.
4. Do not compare rewards across different λ_D without the unified-reference
   reward; use SR, cumulative delay and failure taxonomy together.

## Limitations

- Weight sensitivity uses DQN only, 1,000 episodes, one seed and a 60-task
  Dev set; differences are within noise.
- P5-B is single-step and offline; it does not include closed-loop error
  propagation or MEC-association consequences.
- The four non-PPO algorithms remain unconverged; no closed-loop performance
  claim is made.
