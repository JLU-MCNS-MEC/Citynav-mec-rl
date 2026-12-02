# P7-C: state-space redesign

Status: design + feature extractor (`p7c/state_p7.py`); no large training yet.

## Audit of the original 127-d state

| Block | Dims | Meaning | Issues |
|---|---:|---|---|
| Stage-16 global | 4 | UAV x/y/1500, step/200, mean E2E/NORM_MS | `mean_e2e` is a slow episode-level scalar; weak per-decision signal |
| Stage-16 node block | 70 | 10 × (dx, dy, distance/500, comm/100, inf/25, e2e/100, available) | dx/dy + distance are redundant; comm + inf + e2e duplicate the full service latency; `available` duplicates feasibility |
| Energy | 3 | remaining ratio, consumed ratio, raw remaining/1e5 | consumed = 1 − remaining (duplicate); raw and ratio redundant |
| Candidate latency | 10 | full D_coll/400 per node | directly relevant |
| Candidate energy | 10 | service energy/task budget | directly relevant |
| Deadline mask | 10 | 0/1 | relevant constraint |
| Coverage mask | 10 | 0/1 | relevant constraint |
| Feasible mask | 10 | 0/1 | AND of the two masks; relevant |

No constant dimension is present in the deployed state, but `available` is
usually 1 and `mean_e2e` changes slowly; both add noise.

## S0: original state (control)

127 dims, unchanged `stage17.build_state17`. This is the structural control.

## S1: compact MEC-association state (53 dims)

For each of the 10 MEC nodes:

1. `candidate_service_latency_ms / D_max` — full end-to-end collaboration cost.
2. `service_energy_j / task_energy_budget` — service energy cost.
3. `expert_gflops / 200` — compute complexity of the deployed expert.
4. `expert_quality_prior` — frozen P4 Train-Dev Macro-F1 prior.
5. `feasible` — coverage ∧ deadline ∧ energy mask.

Plus:

6. UAV remaining energy / task budget.
7. step / 200 (remaining-step budget proxy).
8. feasible-node count / 10.

Rationale: the DRL's job is to choose one MEC node. Full latency already
contains communication + compute + downlink; node dx/dy/distance/comm/inf/e2e
and separate deadline/coverage masks are therefore redundant. Compute and
quality are kept as explicit expert attributes because latency alone does not
identify expert reliability. 53 dims instead of 127; no visual tokens.

## S2: S1 + compact navigation context (60 dims)

S1 plus 7 directly observable navigation features:

1. history turn ratio (fraction of TurnLeft/TurnRight in the stored history).
2. revisit fraction (positions within 10 m in history).
3. predicted target distance / 500 (belief-filtered target).
4. heading error to predicted target / π.
5. belief entropy / 5.
6. belief uncertainty / 100.
7. history length / 16.

No success-probability predictor, no remaining-length predictor, no expert
scoring network, no full Stage-14 visual/language tokens. The navigation block
is small and directly observable; it is intended to let the association policy
recognise oscillatory/uncertain states without changing the environment.

## Normalisation

S1/S2 are normalised by physical scales (`D_max`, task energy budget,
200 GFLOPs, 200 steps, 500 m, π, 5/100 for belief quantities); all values are
passed through `nan_to_num`. S0 keeps the Stage-17 normalisation.

## Feature counts

| Space | Dims | Contents |
|---|---:|---|
| S0 | 127 | original Stage-17 state |
| S1 | 53 | 10 × (latency, energy, GFLOPs, quality, feasible) + energy/step/feasible-count |
| S2 | 60 | S1 + 7 navigation-context features |

Feature names: `state_p7.S1_NAMES`, `S2_NAMES`.

## Next

P7-E will test DQN/PPO on S0/S1/S2 with the same 20 fixed tasks, seed,
reward and schedules. No state redesign is declared better until that test.
