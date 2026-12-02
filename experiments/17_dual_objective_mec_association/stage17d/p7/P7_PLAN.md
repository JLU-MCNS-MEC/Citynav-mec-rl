# Stage 17-P7 plan

Independent `stage17d/p7/`; Stage 14/P4/P5/P6 are read-only. P6 large-scale
training is paused and all records/checkpoints are retained. No expert-scoring
network and no potential-based reward are used.

## Fixed setup

Frozen P4 five-expert pool and 10-node deployment; unchanged env, constraints,
λ_Q=1, λ_D=0.5, T_max=200, D_max=400 ms, 100 Wh, γ=1; 10-node action space;
P6 episode-based exploration and 4,000-episode LR schedules retained.

## Work order

1. **P7-A**: numerical/code audit (no retraining): NaN/Inf in weights,
   gradients, optimizer, replay, Q/target; first anomalous episode; R3 DQN
   node-0 lock; PPO entropy vs deterministic concentration; DDPG/TD3/SAC.
   Then termination/mask/GAE/n-step/replay/update fixes and unit tests.
2. **P7-B**: fixed-policy controls on the same first 1,000 tasks and order:
   Random, Max-Rate, Min-Latency, Max-Quality, Fixed-Small/TS/Large,
   Frozen-PPO(R3 PPO). MA100 curves/statistics/correlations and
   ΔG = G_DRL − G_fixed.
3. **P7-C**: state audit and S0/S1/S2 designs (127-dim → compact MEC state,
   plus small navigation features). Design/report first, no large training.
4. **P7-D**: 500–1,000 representative states; five-expert action agreement,
   same-action latency differences, counterfactual 5/10-step branches.
5. **P7-E**: fixed 20-task repeated learning, DQN/PPO × S0/S1/S2, 500–1,000
   episodes, fixed schedules; only expand if learning is demonstrated.
6. **P7-F**: no potential shaping. F1 complete-task return auxiliary targets;
   F2 bounded immediate feedback only if P7-D supports it. Small-scale first.

## Deliverables

`P7_PLAN.md`, `P7_PROGRESS.md`, `P7_NUMERICAL_AUDIT.md`,
`P7_FIXED_POLICY_REPORT.md`, `P7_STATE_DESIGN.md`,
`P7_ACTION_EFFECTIVENESS_REPORT.md`, `P7_REWARD_REPORT.md`,
`P7_SYNTHESIS.md`; code/config/records/figures under `p7/`. Checkpoints stay
on the server.

## Reporting

Every 30 min: completed, running %, key finding, next, stage/overall ETA, GPU.
Any NaN/OOM/collapse is reported immediately with a saved diagnostic.
